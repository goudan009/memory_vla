"""Publish one independently verified archived lambda0 control-tick0 frame."""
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
from benchmarks.b1k2026.evaluation.spatial_runtime import observation_sha
from workbench.artifacts.episode_diagnostics import read, image, SCHEMA

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/workbench/diagnostics-v111'
BASE = ROOT / 'Output/B1k2026/engineering/workbench-reliability'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(4*1024*1024), b''): h.update(data)
    return h.hexdigest()


def main():
    summary=json.loads((BASE/'spatial-lambda-sparse-tenstate-summary.json').read_text())
    bindings=json.loads((BASE/'spatial-lambda-rollout-bindings.json').read_text())
    transfer=json.loads((ROOT/'outputs/resource_transfer_recipes/artifact-eng028-lambda-core-rollout-20261206.manifest.json').read_text())
    transfer_files={r['path']:r for r in transfer['resources'][0]['files']}
    # All sparse receipts/traces remain read-only. Check the selected first
    # observation independently, rather than trusting a summary's booleans.
    source=next(r for r in summary['rows'] if r['job_id']=='8da3174da770')
    frame=next(r for r in source['frames'] if r['tick']==0)
    binding=next(r for r in bindings['rows'] if r['job_id']==source['job_id'])
    trace=ROOT/source['trace']; assert sha(trace)==source['trace_sha256']
    receipt_path=ROOT/frame['receipt']; receipt=json.loads(receipt_path.read_text())
    assert sha(receipt_path)==frame['receipt_sha256']
    capture=receipt_path.with_suffix('.npz');raw=receipt_path.parent/'tick0000-raw.npz'
    for p in (receipt_path,capture,raw):
        record=transfer_files[p.parent.name+'/'+p.name]
        assert sha(p)==record['sha256'] and p.stat().st_size==record['bytes']
    assert sha(capture)==receipt['capture_sha256']==frame['capture_sha256']
    rows=[json.loads(x) for x in trace.read_text().splitlines()]
    header=rows[0]; refresh=next(r for r in rows if r['event']=='observation_refresh' and r['control_tick']==0)
    action=next(r for r in rows if r['event']=='model_action' and r['control_tick']==0)
    step=next(r for r in rows if r['event']=='step' and r['control_tick']==1)
    assert np.array_equal(np.asarray(receipt['physical_action'],dtype=np.float32).reshape(23),action['action'])
    assert np.array_equal(action['action'],step['action'])
    assert receipt['identity']['lambda_value']==0 and receipt['identity']['control_tick']==0
    assert header['checkpoint_sha256']==receipt['identity']['checkpoint_sha256']==bindings['checkpoint_sha256']
    assert header['unit_id']==binding['unit_id'] and header['seed']==binding['seed']
    assert receipt['identity']['connection_id']==binding['connection_id']
    with np.load(raw,allow_pickle=False) as data:
        assert observation_sha(data)==receipt['identity']['observation_sha256']==binding['observation_sha256']
        for key,value in refresh['after_rgb_sha256'].items():
            assert hashlib.sha256(np.ascontiguousarray(data[key][0]).tobytes()).hexdigest()==value
    with np.load(capture,allow_pickle=False) as data:
        meta=json.loads(str(data['metadata_json']))
        assert meta['identity']==receipt['identity']
        assert not np.any(data['flow_effective_delta'])
    with urlopen('http://127.0.0.1:8765/api/launch/jobs?benchmark=b1k2026',timeout=30) as r:
        job=next(j for j in json.load(r)['jobs'] if j['id']==source['job_id'])
    directory=Path(job['output']); row=next(r for r in job['stage_records'] if r['unit_id']==binding['unit_id'])
    assert job['state']=='complete' and row['valid'] is True and row['attempt_index']==binding['attempt']
    target=dict(run='b1k2026/'+job['id'],episode_key='native:'+row['unit_id'])
    with urlopen('http://127.0.0.1:8765/api/episode-diagnostics?'+urlencode(target)) as r:
        identity=json.load(r)['identity']
    assert identity==read(directory,row)['identity']
    assert identity['trace_sha256']==sha(trace)
    raw_source=json.loads((ROOT/'outputs/benchmarks/web/20261204-023859-73068e34/stage_bundle.json').read_text())['raw_request']
    with h5py.File(raw_source['raw_path'],'r') as f: config=json.loads(f['data'].attrs['config'])
    assert config['env']['action_frequency']==30
    raw_sha=sha(raw_source['raw_path']);assert raw_sha==raw_source['raw_sha256']
    spec=json.loads((directory/'stage-native-spec.json').read_text())
    scene=ROOT/'benchmarks/b1k2026/simulation/stage_scene.py'
    assert sha(scene)==spec['stage_plan']['source_sha256'][str(scene.relative_to(ROOT))]
    # Re-rendered by the existing plotting script from the verified archive,
    # not an unproven old PNG. No model or simulator was invoked.
    png=Path('/tmp/v111-bound-plots.n0emGw/plots/8187-tick0000-right_arm.png')
    assert png.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    destination=directory/'diagnostics'/row['unit_id']
    if destination.exists(): raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    pending=Path(tempfile.mkdtemp(prefix='.v111-pending-',dir=destination.parent))
    name='tick0000-lambda0-right-arm.png'; shutil.copy2(png,pending/name)
    assert sha(png)==sha(pending/name)
    evidence=dict(raw_path=raw_source['raw_path'],raw_sha256=raw_sha,
        hdf5_attribute='data.attrs.config.env.action_frequency',value=30,
        execution_source=str(scene.relative_to(ROOT)),execution_source_sha256=sha(scene),
        execution_check='load_raw_scene:40-41 verifies raw action/render frequency; no wall-clock inference')
    manifest=dict(schema=SCHEMA,identity=identity,control_hz=30,control_hz_evidence=evidence,
        frames=[dict(id='lambda0-right-arm-tick0',kind='attention',control_tick=0,
        label='λ0实际首观测·右臂attention（非TCP；未施加残差）',file=name,sha256=sha(png))])
    (pending/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    assert json.loads((pending/'manifest.json').read_text())['identity']==identity
    provenance=dict(job_id=job['id'],identity=identity,job_json_sha256=sha(directory/'job.json'),
        terminal_sha256=sha(directory/'stage_diagnostics.json'),trace_sha256=sha(trace),
        receipt=str(receipt_path.relative_to(ROOT)),receipt_sha256=sha(receipt_path),
        capture=str(capture.relative_to(ROOT)),capture_sha256=sha(capture),
        raw_observation_sha256=receipt['identity']['observation_sha256'],raw_archive_sha256=sha(raw),
        checks=['transfer SHA/size','all three actual tick0 RGBA SHA','full observation SHA',
        'checkpoint','registered terminal valid unit/attempt/seed','post-TE action == model_action == step1',
        'lambda0 effective residual zero','actual raw30Hz + frozen source SHA'],
        plot_script_sha256=sha(BASE/'spatial-lambda-rollout-plots.py'),
        png_sha256=sha(png),manifest_sha256=sha(pending/'manifest.json'),
        limits=['only one actual lambda0 first observation published',
        'not lambda1 or causal pixel attribution; no target mask; no video frame sync'])
    os.rename(pending,destination)
    assert read(directory,row)['frames'][0]['id']=='lambda0-right-arm-tick0'
    assert hashlib.sha256(image(directory,row,'lambda0-right-arm-tick0')).hexdigest()==sha(png)
    (OUT/'frame-publication.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(destination=str(destination),frames=1,png_sha256=sha(png)),ensure_ascii=False))


if __name__=='__main__': main()
