"""V112: verify archived lambda0 decisions, CPU render, publish without jobs.

Reuses V111 identity/transfer/RGB/post-TE gates. Never edits original traces
or replaces existing PNGs. An existing manifest is backed up byte-for-byte
before an atomic same-identity append. The 36 later ticks require independent
simulator observation evidence, not merely a connection counter/action match.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.parse import urlencode
from urllib.request import urlopen

import h5py
import numpy as np

from benchmarks.b1k2026.evaluation.spatial_runtime import observation_sha, raw_rgb
from benchmarks.b1k2026.evaluation.spatial_diagnostics import camera_attention
from workbench.artifacts.episode_diagnostics import read, image, SCHEMA

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/workbench/diagnostics-v112'
BASE = ROOT / 'Output/B1k2026/engineering/workbench-reliability'
HTTP = 'http://127.0.0.1:8765'
GROUPS = [('right_arm', 'link:right_arm_link7', '右臂'),
          ('left_arm', 'link:left_arm_link7', '左臂'), ('global', 'global', '全局')]
RGB_KEYS = ['robot_r1::robot_r1:zed_link:Camera:0::rgb',
            'robot_r1::robot_r1:left_realsense_link:Camera:0::rgb',
            'robot_r1::robot_r1:right_realsense_link:Camera:0::rgb']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def dump(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def get(route, params=None):
    url = HTTP + route + ('?' + urlencode(params) if params else '')
    with urlopen(url, timeout=40) as response:
        assert response.status == 200
        return json.load(response)


def verify_decision(source, frame, binding, rows, transfers, checkpoint):
    tick = frame['tick']
    receipt_path = ROOT / frame['receipt']
    receipt = json.loads(receipt_path.read_text())
    capture = receipt_path.with_suffix('.npz')
    raw = receipt_path.parent / f'tick{tick:04d}-raw.npz'
    assert sha(receipt_path) == frame['receipt_sha256']
    assert sha(capture) == frame['capture_sha256'] == receipt['capture_sha256']
    for path in (receipt_path, capture, raw):
        record = transfers[str(path.relative_to(ROOT))]
        assert sha(path) == record['sha256'] and path.stat().st_size == record['bytes']
    ident = receipt['identity']
    assert ident['checkpoint_sha256'] == checkpoint == rows[0]['checkpoint_sha256']
    assert ident['connection_id'] == binding['connection_id']
    assert ident['control_tick'] == tick and ident['lambda_value'] == 0
    assert ident['observation_sha256'] == frame['observation_sha256']
    assert receipt['trace_action_error'] == receipt['summary']['context_max_abs_error'] == 0
    actions = [r for r in rows if r['event'] == 'model_action' and r['control_tick'] == tick]
    steps = [r for r in rows if r['event'] == 'step' and r['control_tick'] == tick + 1]
    assert len(actions) == len(steps) == 1
    wire_action = np.asarray(receipt['physical_action'], dtype=np.float32).reshape(23)
    assert np.array_equal(wire_action, actions[0]['action'])
    assert np.array_equal(actions[0]['action'], steps[0]['action'])
    with np.load(raw, allow_pickle=False) as data:
        assert observation_sha(data) == ident['observation_sha256']
        rgb_sha = {k: hashlib.sha256(np.ascontiguousarray(data[k][0]).tobytes()).hexdigest()
                   for k in RGB_KEYS}
    with np.load(capture, allow_pickle=False) as data:
        meta = json.loads(str(data['metadata_json']))
        assert meta['identity'] == ident and not np.any(data['flow_effective_delta'])
        assert meta['context_max_abs_error'] == 0
        assert all(name in meta['node_names'] for _, name, _ in GROUPS)
    refresh = [r for r in rows if r['event'] == 'observation_refresh' and r['control_tick'] == tick]
    # All real archived traces currently only have this independent camera
    # identity event at restoration. Do not extrapolate it to later ticks.
    observation_bound = len(refresh) == 1 and refresh[0]['after_rgb_sha256'] == rgb_sha
    if tick == 0:
        assert observation_bound
        assert ident['observation_sha256'] == binding['observation_sha256']
    return dict(tick=tick, receipt=frame['receipt'], receipt_sha256=sha(receipt_path),
                capture=str(capture.relative_to(ROOT)), capture_sha256=sha(capture),
                raw=str(raw.relative_to(ROOT)), raw_sha256=sha(raw),
                full_observation_sha256=ident['observation_sha256'], rgb_sha256=rgb_sha,
                actual_float32_post_te_action_equal=True, effective_residual_zero=True,
                independent_simulator_rgb_bound=observation_bound,
                publishable=tick == 0 and observation_bound,
                reason=None if tick == 0 else
                'No independent simulator observation/request_id at this tick; server obs SHA and matching action/connection alone are insufficient')


def audit():
    summary = json.loads((BASE / 'spatial-lambda-sparse-tenstate-summary.json').read_text())
    bindings = json.loads((BASE / 'spatial-lambda-rollout-bindings.json').read_text())
    transfers = {}
    immutable = {}
    for tag in ('core-rollout-20261206', 'extra-rollout-20261207'):
        path = ROOT / f'outputs/resource_transfer_recipes/artifact-eng028-lambda-{tag}.manifest.json'
        immutable[str(path.relative_to(ROOT))] = sha(path)
        manifest = json.loads(path.read_text())
        for resource in manifest['resources']:
            for record in resource['files']:
                transfers['outputs/eng028-lambda-' + tag + '/' + record['path']] = record
    for name in ('spatial-lambda-sparse-tenstate-summary.json', 'spatial-lambda-rollout-bindings.json'):
        immutable[str((BASE / name).relative_to(ROOT))] = sha(BASE / name)
    jobs = {j['id']: j for j in get('/api/launch/jobs', {'benchmark': 'b1k2026'})['jobs']}
    results = []
    for source in summary['rows']:
        binding = next(b for b in bindings['rows'] if b['job_id'] == source['job_id'] and b['unit_id'] == source['unit_id'])
        job = jobs[source['job_id']]
        row = next(r for r in job['stage_records'] if r['unit_id'] == binding['unit_id'])
        assert job['state'] == 'complete' and row['valid'] is True
        assert row['source_episode_id'] == source['source'] == binding['source_episode_id']
        assert row['seed'] == binding['seed'] and row['attempt_index'] == binding['attempt']
        directory = Path(job['output'])
        trace = ROOT / source['trace']
        assert sha(trace) == source['trace_sha256']
        rows = [json.loads(s) for s in trace.read_text().splitlines()]
        assert rows[0]['unit_id'] == row['unit_id'] and rows[0]['seed'] == row['seed']
        assert rows[0]['attempt'] == row['attempt']
        target = dict(run='b1k2026/' + job['id'], episode_key='native:' + row['unit_id'])
        identity = get('/api/episode-diagnostics', target)['identity']
        assert identity == read(directory, row)['identity']
        assert identity['trace_sha256'] == sha(trace)
        native_root = trace.parent.parent
        spec_path = native_root / 'stage-native-spec.json'
        spec = json.loads(spec_path.read_text())
        scene = ROOT / 'benchmarks/b1k2026/simulation/stage_scene.py'
        assert spec['stage_plan']['source_episode_id'] == source['source']
        assert sha(scene) == spec['stage_plan']['source_sha256'][str(scene.relative_to(ROOT))]
        bundle_path = ROOT / 'outputs/benchmarks/web' / spec['stage_plan']['bundle_job'] / 'stage_bundle.json'
        raw_request = json.loads(bundle_path.read_text())['raw_request']
        assert raw_request['source_episode_id'] == source['source']
        assert sha(raw_request['raw_path']) == raw_request['raw_sha256']
        with h5py.File(raw_request['raw_path'], 'r') as f:
            config = json.loads(f['data'].attrs['config'])
        assert config['env']['action_frequency'] == config['env']['rendering_frequency'] == 30
        evidence = dict(raw_path=raw_request['raw_path'], raw_sha256=raw_request['raw_sha256'],
                        hdf5_attribute='data.attrs.config.env.action_frequency', value=30,
                        stage_spec=str(spec_path.relative_to(ROOT)), stage_spec_sha256=sha(spec_path),
                        execution_source=str(scene.relative_to(ROOT)), execution_source_sha256=sha(scene))
        for p in (directory / 'job.json', directory / 'stage_diagnostics.json', trace, spec_path, bundle_path):
            immutable[str(p.relative_to(ROOT))] = sha(p)
        decisions = [verify_decision(source, f, binding, rows, transfers, bindings['checkpoint_sha256'])
                     for f in source['frames']]
        result = dict(job_id=job['id'], source_episode_id=source['source'], unit_id=row['unit_id'],
                      attempt_index=row['attempt_index'], seed=row['seed'], steps=row['steps'],
                      directory=str(directory), native_root=str(native_root), row=row, target=target,
                      identity=identity, control_hz_evidence=evidence, decisions=decisions)
        results.append(result)
        print('verified', source['source'], 'first RGB/full obs/action +', len(decisions), 'archived decisions', flush=True)
    return results, immutable


def render(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    items = []
    for result in results:
        for decision in result['decisions']:
            if not decision['publishable']:
                continue
            with np.load(ROOT / decision['capture'], allow_pickle=False) as data:
                meta = json.loads(str(data['metadata_json']))
                semantic = data['semantic_weight'].mean(axis=1)[0]
                fused = data['fused_weight'].mean(axis=1)[0]
            with np.load(ROOT / decision['raw'], allow_pickle=False) as data:
                rgb = [raw_rgb(data[k]).copy() for k in RGB_KEYS]
            items.append((result, decision, meta, semantic, fused, rgb))
    indices = lambda meta: [meta['node_names'].index(name) for _, name, _ in GROUPS]
    vmax = max(float(max(s[indices(m)].max(), f[indices(m)].max())) for _, _, m, s, f, _ in items)
    dmax = max(float(np.abs(f[indices(m)] - s[indices(m)]).max()) for _, _, m, s, f, _ in items)
    assert vmax > 0 and dmax > 0
    norm, dnorm = Normalize(0, vmax), Normalize(-dmax, dmax)
    plot_dir = OUT / 'plots'
    plot_dir.mkdir(exist_ok=False)
    for result, decision, meta, s, f, rgb in items:
        decision['plots'] = []
        for group, node, chinese in GROUPS:
            ni = meta['node_names'].index(node)
            fig, axes = plt.subplots(4, 3, figsize=(11, 12))
            for i, view in enumerate(meta['layouts'][0]):
                assert view['name'] == ('head', 'left_wrist', 'right_wrist')[i]
                hs, visible, ss = camera_attention(s[ni], view)
                hf, vf, sf = camera_attention(f[ni], view)
                assert np.array_equal(visible, vf) and tuple(rgb[i].shape[:2]) == hs.shape
                axes[0, i].imshow(rgb[i]); axes[0, i].set_title(view['name'] + ' / actual RGB')
                for k, (heat, title, cmap, scale, mass) in enumerate([
                    (hs, 'semantic', 'inferno', norm, ss['camera_mass']),
                    (hf, 'semantic + geometry', 'inferno', norm, sf['camera_mass']),
                    (hf - hs, 'geometry-induced difference', 'coolwarm', dnorm, sf['camera_mass'] - ss['camera_mass'])], 1):
                    axes[k, i].imshow(rgb[i])
                    axes[k, i].imshow(np.ma.masked_where(~visible, heat), cmap=cmap, norm=scale,
                                      alpha=.5, interpolation='nearest')
                    axes[k, i].set_title(f'{title} / mass={mass:.5f}', fontsize=9)
            for ax in axes.flat: ax.axis('off')
            fig.suptitle(f"Actual lambda0 / source {result['source_episode_id']} / tick {decision['tick']} / Query {node}\n"
                         'Effective residual OFF; shared scales across 10 states / 3 Queries / cameras; not TCP or causal attribution', fontsize=9)
            fig.subplots_adjust(top=.93, right=.86, hspace=.15, wspace=.03)
            fig.colorbar(ScalarMappable(norm=norm, cmap='inferno'), cax=fig.add_axes([.89, .40, .018, .40]), label='attention/cell')
            fig.colorbar(ScalarMappable(norm=dnorm, cmap='coolwarm'), cax=fig.add_axes([.89, .10, .018, .20]), label='signed mass/cell')
            name = f"{result['source_episode_id']}-tick{decision['tick']:04d}-{group}-v112.png"
            path = plot_dir / name
            fig.savefig(path, dpi=110); plt.close(fig)
            assert path.stat().st_size < 8 * 1024 * 1024
            decision['plots'].append(dict(path=str(path), sha256=sha(path), query_node=node,
                frame=dict(id=f"lambda0-{group}-tick{decision['tick']}-v112", kind='attention',
                           control_tick=decision['tick'], label=f'λ0真实{chinese}Query（有效残差关闭；非TCP）',
                           file=name, sha256=sha(path))))
        print('rendered', result['source_episode_id'], '3 shared-scale PNGs', flush=True)
    return dict(attention_max=vmax, signed_difference_max=dmax, queries=GROUPS,
                shared_across_states=10, per_image_normalization=False)


def publish(result):
    row = result['row']
    stem = row['unit_id'] + (f"-retry{row['attempt_index']:03d}" if row['attempt_index'] > 1 else '')
    destination = Path(result['native_root']) / 'diagnostics' / stem
    destination.parent.mkdir(exist_ok=True)
    old = None
    old_path = destination / 'manifest.json'
    if destination.exists():
        old = json.loads(old_path.read_text())
        assert old['schema'] == SCHEMA and old['identity'] == result['identity']
        for frame in old['frames']:
            assert sha(destination / frame['file']) == frame['sha256']
        backup = OUT / 'backup' / result['job_id'] / stem
        shutil.copytree(destination, backup)
        assert sha(backup / 'manifest.json') == sha(old_path)
        result['preserved_manifest'] = dict(path=str(backup / 'manifest.json'), sha256=sha(old_path),
                                           frames=old['frames'])
    pending = Path(tempfile.mkdtemp(prefix='.v112-pending-', dir=destination.parent))
    frames = list(old['frames']) if old else []
    for decision in result['decisions']:
        for plot in decision.get('plots', []):
            frame = plot['frame']
            assert not any(f['id'] == frame['id'] or f['file'] == frame['file'] for f in frames)
            shutil.copy2(plot['path'], pending / frame['file'])
            assert sha(pending / frame['file']) == frame['sha256']
            frames.append(frame)
    manifest = dict(old) if old else dict(schema=SCHEMA, identity=result['identity'], control_hz=30,
                                         control_hz_evidence=result['control_hz_evidence'])
    manifest['frames'] = frames
    dump(pending / 'manifest.json', manifest)
    assert json.loads((pending / 'manifest.json').read_text())['identity'] == result['identity']
    if old:
        assert sha(old_path) == result['preserved_manifest']['sha256']
        for f in frames[len(old['frames']):]:
            # No clobber: each new immutable PNG becomes visible first; only
            # the final manifest replacement exposes the additional frames.
            os.link(pending / f['file'], destination / f['file'])
        os.replace(pending / 'manifest.json', old_path)
    else:
        os.rename(pending, destination)
    after = read(Path(result['directory']), row)
    assert after['identity'] == result['identity'] and len(after['frames']) == len(frames)
    for frame in frames:
        assert hashlib.sha256(image(Path(result['directory']), row, frame['id'])).hexdigest() == frame['sha256']
    online = get('/api/episode-diagnostics', result['target'])
    assert online['identity'] == result['identity'] and online['frames'] == after['frames']
    for frame in frames:
        with urlopen(HTTP + '/api/episode-diagnostics/image?' + urlencode(dict(result['target'], frame=frame['id'])), timeout=30) as response:
            assert response.status == 200 and hashlib.sha256(response.read()).hexdigest() == frame['sha256']
    result['published'] = dict(manifest=str(old_path), manifest_sha256=sha(old_path), total_pngs=len(frames),
                               added_pngs=len(frames) - len(old['frames'] if old else []), api_http=200, all_images_http=200)
    print('PUBLISHED', result['source_episode_id'], result['published'], flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'publisher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / 'publication.json').exists():
            raise FileExistsError('V112 already published: inspect receipt; do not repeat')
        results, immutable = audit()
        dump(OUT / 'audit.json', dict(rows=results, immutable=immutable))
        scales = render(results)
        for result in results:
            publish(result)
        assert all(sha(ROOT / path) == value for path, value in immutable.items())
        for result in results:
            if result.get('preserved_manifest'):
                for frame in result['preserved_manifest']['frames']:
                    assert sha(Path(result['published']['manifest']).parent / frame['file']) == frame['sha256']
        dump(OUT / 'publication.json', dict(rows=results, scales=scales, original_files_unchanged=immutable,
            added_pngs=sum(r['published']['added_pngs'] for r in results),
            total_pngs=sum(r['published']['total_pngs'] for r in results),
            published_decisions=sum(d['publishable'] for r in results for d in r['decisions']),
            unbound_decisions=sum(not d['publishable'] for r in results for d in r['decisions'])))


if __name__ == '__main__':
    main()
