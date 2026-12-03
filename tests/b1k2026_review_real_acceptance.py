"""ENG028: verify existing stage traces on CPU, then publish small diagnostics.

Run from the repository root with the existing N1.7 Python environment.
No model/simulator imports, evaluation submission, or human labels.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from datetime import datetime
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np


BASE = Path(__file__).resolve().parents[1]
ENGINEERING = BASE/'Output/B1k2026/engineering/workbench-reliability'
MAPPING = BASE/'Output/B1k2026/v0/v00/train007/step006000/eval/task040/eval001/diagnostics/action_curves/verified_mapping.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equal(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def publish(path, data):
    """Keep an existing valid report until the checked replacement is complete."""
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.eng028-', delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    plan = json.loads((ENGINEERING/'workflow/plan-v001.json').read_text())
    mapping = json.loads(MAPPING.read_text())
    for evidence in mapping['source_evidence']:
        assert sha(Path(evidence['source'])) == evidence['sha256'], evidence['source']
    channels = {r['physical_joints'][0]: r for r in mapping['action_channels']
                if r['group'] in ('torso', 'left_arm', 'right_arm')}
    live = {r['id']: r for r in json.load(urlopen('http://127.0.0.1:8765/api/launch/jobs?benchmark=b1k2026&device=local', timeout=20))['jobs']}
    batches, pending = [], []
    for source in plan['sources']:
        root = BASE/f"Output/B1k2026/v0/v00/{source['run_id'].split('__')[-1]}/step{source['step']:06d}/eval/task040/{source['eval']}"
        job = json.loads((root/'job.json').read_text())
        diagnostic = json.loads((root/'stage_diagnostics.json').read_text())
        assert job['job_id'] == source['job_id']
        assert live[job['job_id']]['state'] == 'complete' and live[job['job_id']]['returncode'] == 0
        assert live[job['job_id']]['checkpoint_sha256'] == job['checkpoint_sha256'] == diagnostic['plan']['checkpoint_sha256']
        behavior = Path(job['evaluator']['cwd'])
        assert subprocess.check_output(['git', '-C', str(behavior), 'rev-parse', 'HEAD'], text=True).strip() == mapping['behavior_revision']
        bundle_path = BASE/'outputs/benchmarks/web'/diagnostic['plan']['bundle_job']/'stage_bundle.json'
        bundle = json.loads(bundle_path.read_text())
        assert sha(bundle_path) == diagnostic['plan']['bundle_sha256']
        assert bundle['identity']['behavior_revision'] == mapping['behavior_revision']
        assert diagnostic['plan']['source_sha256']['benchmarks/b1k2026/evaluation/isaac_stage_backend.py'] == sha(BASE/'benchmarks/b1k2026/evaluation/isaac_stage_backend.py')
        evidence = [root/'job.json', root/'runner.json', root/'stage_diagnostics.json']
        evidence += sorted(root.glob('env*/stage_diagnostics.json')) + sorted(root.glob('env*/progress/*.jsonl'))
        before = {str(p.relative_to(BASE)): sha(p) for p in evidence}
        command = [sys.executable, str(BASE/'scripts/b1k2026_review_digest.py'), str(root), '--verified-mapping', str(MAPPING)]
        result = subprocess.run(command, text=True, capture_output=True, check=True)
        report = json.loads(result.stdout)
        assert report['valid_records'] == report['analyzed_records'] == diagnostic['summary']['recorded_units'] == 10
        assert report['invalid_records'] == diagnostic['summary']['invalid_attempts'] == 0 and not report['missing']
        assert len(report['groups']) == 1
        assert len({u['id'] for u in report['units']}) == 10
        assert sorted(u['seed'] for u in report['units']) == list(range(42, 52))
        assert len(report['review_examples']) <= 6 and len({u['id'] for u in report['review_examples']}) == len(report['review_examples'])
        assert report['mapping_sha256'] == sha(MAPPING)
        for unit in report['units']:
            env, stem = unit['id'].split('/')
            index = json.loads((root/env/'stage_diagnostics.json').read_text())
            record = next(r for r in index['records'] if r['unit_id'] == stem and r['valid'])
            planned = next(u for u in index['plan']['units'] if u['unit_id'] == record['unit_id'])
            assert unit['seed'] == record['seed'] == planned['seed']
            trace = root/env/'progress'/f'{stem}.jsonl'
            rows = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
            assert sha(trace) == unit['trace_sha256']
            assert rows[0]['attempt'] == record['attempt'] == planned['attempt']
            assert record['attempt_index'] == 1  # All five frozen batches have no retries.
            assert unit['success'] == record['sequence_success']
            assert unit['stage'] == '+'.join(s['stage_id'] for s in record['stages'])
            prediction = [r for r in rows if r['event'] == 'model_action']
            steps = [r for r in rows if r['event'] == 'step']
            assert len(prediction) == len(steps) == unit['steps'] == record['steps']
            np.testing.assert_array_equal([r['action'] for r in prediction], [r['action'] for r in steps])
            assert [s['control_tick'] for s in steps] == list(range(1, len(steps)+1))
            assert unit['video'] == f"{env}/{record['video_ref']}" and (root/unit['video']).is_file()
            assert len(unit['joints']) == len(channels) == 18
            for row in unit['joints']:
                channel = channels[row['joint']]
                i, q = channel['action_index'], channel['simulation_qpos_indices'][0]
                p = np.array([r['action'][i] for r in prediction])
                c = np.array([r['action'][i] for r in steps])
                measured = np.array([r['physical_state']['joint_positions'][q] for r in steps])
                lo, hi = channel['joint_position_limits_rad']
                reference = np.minimum(np.maximum(c, lo), hi)
                outside = (c < lo-1e-5) | (c > hi+1e-5)
                assert row['samples'] == len(steps)
                assert row['command_outside_steps'] == int(outside.sum())
                assert row['prediction_outside_steps'] == int(((p < lo-1e-5) | (p > hi+1e-5)).sum())
                assert row['near_limit_at_overshoot_steps'] == int((outside & (abs(measured-reference) <= .001)).sum())
                equal(row['max_overshoot_rad'], max(abs(c-reference)))
                equal(row['raw_residual_mae_rad'], sum(abs(c-measured))/len(c))
                equal(row['clipped_reference_mae_rad'], sum(abs(reference-measured))/len(c))
                equal(row['prediction_command_max_rad'], max(abs(p-c)))
                for field, values in [('prediction', p), ('command', c), ('measured', measured)]:
                    equal(row[f'{field}_second_diff_p95_rad'], np.percentile(abs(values[2:]-2*values[1:-1]+values[:-2]), 95))
        group = report['groups'][0]
        assert group['checkpoint_sha256'] == job['checkpoint_sha256'] and group['stage'] == report['units'][0]['stage']
        assert group['success_among_analyzed'] == sum(r['sequence_success'] for r in diagnostic['records'])
        for joint in group['joints']:
            rows = [next(j for j in u['joints'] if j['joint'] == joint['joint']) for u in report['units']]
            for field in ['samples', 'command_outside_steps', 'prediction_outside_steps', 'near_limit_at_overshoot_steps']:
                assert joint[field] == sum(r[field] for r in rows)
            assert joint['affected_units'] == sum(r['command_outside_steps'] > 0 for r in rows)
            for field in ['raw_residual_mae_rad', 'clipped_reference_mae_rad']:
                equal(joint[field], sum(r[field]*r['samples'] for r in rows)/joint['samples'])
        videos = []
        for example in report['review_examples']:
            video = root/example['video']
            info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=codec_name,width,height,nb_frames,duration', '-of', 'json', str(video)], text=True))['streams'][0]
            assert int(info['nb_frames']) > 0 and float(info['duration']) > 0
            url = 'http://127.0.0.1:8765/api/launch/artifact?'+urlencode(dict(run=str(root.relative_to(BASE)), path=example['video']))
            from urllib.request import Request
            with urlopen(Request(url, headers={'Range': 'bytes=0-31'}), timeout=15) as response:
                assert response.status == 206 and response.headers['Content-Type'].startswith('video/') and len(response.read(32)) == 32
            videos.append(dict(**example, **info, bytes=video.stat().st_size))
        assert before == {str(p.relative_to(BASE)): sha(p) for p in evidence}
        target = root/'diagnostics/review_digest.json'
        assert target.parent.is_dir()  # Provision only through the resource API.
        pending.append((target, report))
        batches.append(dict(source=source, root=str(root.relative_to(BASE)), state='complete', checkpoint_sha256=job['checkpoint_sha256'],
            stage=group['stage'], valid=10, analyzed=10, missing=0, success=group['success_among_analyzed'],
            steps=sum(u['steps'] for u in report['units']), affected_units=sum(any(j['command_outside_steps'] for j in u['joints']) for u in report['units']),
            max_prediction_command_rad=max(j['prediction_command_max_rad'] for u in report['units'] for j in u['joints']),
            largest_overshoot=max(group['joints'], key=lambda j: j['max_overshoot_rad']),
            checked_video_examples=videos, source_sha256=before, original_evidence_unchanged=True))
    # All batches pass before any existing valid digest is replaced.
    for path, report in pending:
        publish(path, report)
    receipt = dict(engineering_id='eng028', status='PASS', tested_at=datetime.now().astimezone().isoformat(),
        agent_session=os.environ.get('CODEX_SESSION_ID'), host=os.uname().nodename, python=sys.executable, numpy=np.__version__,
        source_sha256={str(p.relative_to(BASE)): sha(p) for p in [BASE/'scripts/b1k2026_review_digest.py', BASE/'scripts/plot_b1k2026_stage_actions.py', Path(__file__).resolve(), BASE/'tests/test_b1k2026_review_digest.py']},
        mapping_sha256=sha(MAPPING), mapping_sources_verified=len(mapping['source_evidence']), behavior_revision=mapping['behavior_revision'],
        total_analyzed=sum(b['analyzed'] for b in batches), total_steps=sum(b['steps'] for b in batches), batches=batches,
        new_gpu_jobs=0, new_evaluation_episodes=0, manual_video_reviews=0,
        scope='CLI and existing native stage traces; frontend and automatic terminal archive integration not tested')
    publish(ENGINEERING/'action-review-acceptance.json', receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k != 'batches'}, ensure_ascii=False))
    for batch in batches:
        print(json.dumps({k:v for k,v in batch.items() if k not in ['checked_video_examples', 'source_sha256']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
