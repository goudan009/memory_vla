import json
import numpy as np
import pytest
from benchmarks.b1k2026.data.control_recording import audit, digest

JOB = '20261210-015710-aebecd92'

def write(path, value):
    path.write_text(json.dumps(value))
    return path

@pytest.fixture
def recording(tmp_path):
    d = tmp_path/'outputs/benchmarks/web'/JOB
    d.mkdir(parents=True)
    frames = d/'recorded-frames'
    frames.mkdir()
    candidate = write(tmp_path/'candidate.json', dict(source_episode_id=8000,kinematic_candidate=True))
    source = write(tmp_path/'source.json', {})
    spec = dict(mode='control_scope_replay',candidate=dict(path=str(candidate),sha256=digest(candidate),
        source_report=str(source),source_report_sha256=digest(source),control_steps=16))
    write(d/'control-scope-spec.json',spec)
    rows = []
    for i in range(16):
        a = np.zeros(23,dtype=np.float32)
        a[15] = i / 16
        image = np.zeros((3,4,3),dtype=np.uint8)
        np.savez_compressed(frames/f'{i:06d}.npz',**{'observation.state':np.zeros(61,dtype=np.float32),
            'action':a,'rgb.head':image,'rgb.left':image,'rgb.right':image})
        rows.append(dict(event='step',control_tick=i+1,action=a.tolist(),goal=i>=13))
    rows.append(dict(event='terminal',control_tick=16,valid=True,success=True))
    trace = d/'control-scope.jsonl'
    trace.write_text('\n'.join(map(json.dumps,rows)))
    video = d/'control-scope.mp4'
    video.write_bytes(b'synthetic fixture, not real video')
    report = dict(protocol='control_scope_replay',spec=spec,passed=True,valid=True,success=True,
        execution_verified=True,training_ready=False,errors=[],actual_control_actions=16,
        goal_hold=3,stop_reason='goal_hold3',initial_clearance_m=.25,max_frozen_joint_drift_rad=.01,
        max_base_drift_m=.01,max_base_rotation_rad=.01,trace_sha256=digest(trace),
        video_sha256=digest(video),recording=dict(frame_count=16,directory='recorded-frames'))
    write(d/'control-scope.json',report)
    return tmp_path,d,report

def test_certificate(recording):
    root,d,report=recording
    c=audit(root,JOB)
    assert c['recording_verified'] and c['execution_verified'] and not c['training_ready']
    assert c['frame_count']==16 and c['windows']==1 and len(c['frames'])==16
    assert c['frames'][0]['sha256']==digest(d/'recorded-frames/000000.npz')

def test_missing_frame(recording):
    root,d,_=recording
    (d/'recorded-frames/000010.npz').unlink()
    with pytest.raises(ValueError,match='sequence'): audit(root,JOB)

def test_wrong_action(recording):
    root,d,_=recording
    p=d/'recorded-frames/000010.npz'
    with np.load(p) as f: values={k:f[k] for k in f.files}
    values['action'][15]=.7
    np.savez_compressed(p,**values)
    with pytest.raises(ValueError,match='executed action'): audit(root,JOB)

@pytest.mark.parametrize('key,value', [('max_base_drift_m',.021),('initial_clearance_m',.01),
    ('max_frozen_joint_drift_rad',.04),('max_base_rotation_rad',.1)])
def test_physical_gates(recording,key,value):
    root,d,report=recording
    report[key]=value
    write(d/'control-scope.json',report)
    with pytest.raises(ValueError,match=key): audit(root,JOB)

def test_trace_digest(recording):
    root,d,_=recording
    with (d/'control-scope.jsonl').open('a') as f: f.write('\n')
    with pytest.raises(ValueError,match='identity'): audit(root,JOB)

def test_no_training_authorization(recording):
    root,d,report=recording
    report['training_ready']=True
    write(d/'control-scope.json',report)
    with pytest.raises(ValueError,match='authorization'): audit(root,JOB)

def test_path_escape(recording):
    root,_,_=recording
    with pytest.raises(ValueError,match='ID'): audit(root,'../bad')


def test_recording_catalog(recording):
    from workbench.resources.control_scans import recording_catalog, scan_catalog
    root,d,report=recording
    c=audit(root,JOB)
    write(d/'control-scope-recording-certificate.json',c)
    catalog=recording_catalog(root,40)
    assert catalog['certified']==1 and catalog['rejected']==0
    assert catalog['recordings'][0]['frame_count']==16
    assert catalog['recordings'][0]['training_ready'] is False
    assert scan_catalog(root)['recording_catalog']==catalog
    assert recording_catalog(root,41)['certified']==0
    report['initial_clearance_m']=.26
    write(d/'control-scope.json',report)
    catalog=recording_catalog(root,40)
    assert catalog['certified']==0 and catalog['rejected']==1
