"""V114 CPU acceptance evidence only; publishes into an isolated copied unit.

No production manifest writes, GPU, model, simulator or job submissions.
"""
import hashlib
import json
from pathlib import Path
import shutil
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from PIL import Image

from scripts.publish_bound_episode_frames_v112 import BASE, GROUPS, ROOT, verify_decision
from workbench.artifacts.diagnostic_presentation import render_capture, publish_verified_capture
from workbench.artifacts.episode_diagnostics import read, image, _terminal

OUT = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    publication = json.loads((ROOT/'reports/workbench/diagnostics-v112/publication.json').read_text())
    summary = json.loads((BASE/'spatial-lambda-sparse-tenstate-summary.json').read_text())
    bindings = json.loads((BASE/'spatial-lambda-rollout-bindings.json').read_text())
    with urlopen('http://127.0.0.1:8765/api/launch/jobs?benchmark=b1k2026', timeout=40) as r:
        jobs = {j['id']: j for j in json.load(r)['jobs']}
    transfers = {}
    for tag in ('core-rollout-20261206', 'extra-rollout-20261207'):
        m = json.loads((ROOT/f'outputs/resource_transfer_recipes/artifact-eng028-lambda-{tag}.manifest.json').read_text())
        for resource in m['resources']:
            for f in resource['files']:
                transfers['outputs/eng028-lambda-'+tag+'/'+f['path']] = f
    original = json.loads((ROOT/'reports/workbench/diagnostics-v113/preflight.json').read_text())
    assert all(sha(ROOT/p) == digest for p, digest in publication['original_files_unchanged'].items())
    assert all(sha(ROOT/p) == digest for p, digest in original['v112_artifacts'].items())
    cameras = {
        'head': {'layout': 'head', 'raw': 'robot_r1::robot_r1:zed_link:Camera:0::rgb'},
        'left_wrist': {'layout': 'left_wrist', 'raw': 'robot_r1::robot_r1:left_realsense_link:Camera:0::rgb'},
        'right_wrist': {'layout': 'right_wrist', 'raw': 'robot_r1::robot_r1:right_realsense_link:Camera:0::rgb'},
    }
    # Exact nodes used by V112 plots, no inferred arm or gripper aggregates.
    queries = {group: [node] for group, node, _ in GROUPS}
    config = Path('/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/examples/b1k/r1pro.py')
    assert all('"'+k+'": "'+v['raw']+'"' in config.read_text() for k, v in cameras.items())
    evidence = []
    for certified in sorted(publication['rows'], key=lambda x:x['source_episode_id'] != 8187):
        source = next(s for s in summary['rows'] if s['job_id']==certified['job_id'] and s['unit_id']==certified['unit_id'])
        binding = next(b for b in bindings['rows'] if b['job_id']==certified['job_id'] and b['unit_id']==certified['unit_id'])
        job = jobs[certified['job_id']]
        row = next(r for r in job['stage_records'] if r['unit_id']==certified['unit_id'])
        assert row == certified['row'] and job['state']=='complete'
        trace = ROOT/source['trace']
        assert sha(trace)==source['trace_sha256']==certified['identity']['trace_sha256']
        rows = [json.loads(s) for s in trace.read_text().splitlines()]
        first = next(f for f in source['frames'] if f['tick']==0)
        verification = verify_decision(source, first, binding, rows, transfers, bindings['checkpoint_sha256'])
        old = next(f for f in certified['decisions'] if f['tick']==0)
        assert verification['publishable']
        for k in ('capture_sha256','raw_sha256','rgb_sha256','full_observation_sha256'):
            assert verification[k]==old[k]
        data = read(Path(job['output']), row)
        assert data['identity']==certified['identity']
        args = dict(control_tick=0, capture_path=ROOT/verification['capture'], raw_path=ROOT/verification['raw'],
            capture_sha256=verification['capture_sha256'], raw_sha256=verification['raw_sha256'],
            camera_map=cameras, query_nodes=queries)
        rendered = OUT/'rendered'/str(certified['source_episode_id'])
        frames, entry = render_capture(output=rendered, **args)
        assert len(frames)==21 and set(entry['queries'])=={'global','left_arm','right_arm'}
        assert all(not any(values) for values in entry['network']['effective_delta'].values())
        assert any(v>0 for values in entry['network']['raw_delta'].values() for v in values)
        assert len({v['scale_max'] for q in entry['queries'].values() for v in q.values()})==1
        for frame in frames:
            path=rendered/frame['file']
            assert sha(path)==frame['sha256']
            with Image.open(path) as im:
                assert im.size==(224,224) and im.mode=='RGB'
                im.load()
        record = dict(job_id=certified['job_id'], unit_id=row['unit_id'], source_episode_id=row['source_episode_id'],
            identity=data['identity'], target=certified['target'], verification=verification,
            frames=frames, presentation=entry, render_directory=str(rendered), production_published=False)
        if row['source_episode_id']==8187:
            # Copy authentic registration/trace/manifest bytes for one isolated
            # helper test. This is NOT a new job or historical trace mutation.
            clone=OUT/'isolated-unit'
            clone.mkdir(exist_ok=False)
            trace_path,stem,_ = _terminal(Path(job['output']),row)
            clone_trace=clone/trace_path.relative_to(Path(job['output']))
            clone_trace.parent.mkdir(parents=True)
            shutil.copy2(trace_path,clone_trace)
            shutil.copy2(Path(job['output'])/'job.json',clone/'job.json')
            manifest_path=trace_path.parent.parent/'diagnostics'/stem/'manifest.json'
            clone_manifest=clone/manifest_path.relative_to(Path(job['output']))
            clone_manifest.parent.mkdir(parents=True)
            shutil.copy2(manifest_path,clone_manifest)
            manifest=json.loads(manifest_path.read_text())
            for f in manifest['frames']:
                shutil.copy2(manifest_path.parent/f['file'],clone_manifest.parent/f['file'])
            before=dict(manifest_sha256=sha(manifest_path),frames=manifest['frames'])
            result=publish_verified_capture(clone,row,**args)
            assert result['images']==21 and result['identity']==data['identity']
            published=read(clone,row)
            assert published['presentation']==[entry]
            assert published['video_sync'] is None
            for f in frames:
                content=image(clone,row,f['id'])
                assert hashlib.sha256(content).hexdigest()==f['sha256']
            assert sha(manifest_path)==before['manifest_sha256']
            for f in before['frames']:
                assert sha(manifest_path.parent/f['file'])==f['sha256']
            record.update(isolated_helper=result,isolated_directory=str(clone),row=row,before=before)
        evidence.append(record)
        print('CPU real archive',row['source_episode_id'],'21 PNG, shared scale, effective residual zero',flush=True)
    assert all(sha(ROOT/p)==digest for p,digest in original['v112_artifacts'].items())
    result=dict(rows=evidence,rendered_images=sum(len(r['frames']) for r in evidence),
        isolated_published_images=21,production_published_images=0,camera_map=cameras,query_nodes=queries,
        camera_mapping_evidence=dict(path=str(config),sha256=sha(config)),
        v112_artifacts_unchanged=41,simulation=False,model=False,gpu=False)
    (OUT/'real-archives.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
