import json
import hashlib
import pytest
from benchmarks.b1k2026.data.control_scope_sources import GRASP,batch_plan,source_row,registry_rows
from benchmarks.b1k2026.stages.registry import StageRegistry

@pytest.fixture
def registry(tmp_path):
    path=tmp_path/'outputs/b1k2026_stage_registry/task040.json'
    path.parent.mkdir(parents=True)
    raw=tmp_path/'raw.hdf5'
    raw.write_bytes(b'synthetic raw fixture')
    digest=hashlib.sha256(raw.read_bytes()).hexdigest()
    episodes=[]
    for eid in range(8000,8008):
        split='train' if eid<8005 else 'validation'
        episodes.append(dict(source_episode_id=eid,task_instance_id=eid,length=100,split=split,
            raw_hdf5=dict(path=str(raw),sha256=digest,group='demo_0'),
            occurrences=[dict(stage_id=GRASP,occurrence_id='skill_3',start=10,end=80)]))
    payload=dict(schema_version=1,task_id=40,dataset_revision='r',annotation_revision='a',
        task_prompt='grasp',stages=[dict(stage_id=GRASP,label='grasp')],episodes=episodes)
    path.write_text(json.dumps(payload))
    scan=tmp_path/'outputs/b1k2026_control_scope/task040-scan-v001.json'
    scan.parent.mkdir(parents=True)
    scan.write_text(json.dumps(dict(task_id=40,registry_sha256=StageRegistry(payload).sha256,
        manifest_sha256='a'*64,training_ready=False)))
    return tmp_path,payload

def test_batch_is_stable_and_keeps_original_splits(registry):
    root,payload=registry
    one=batch_plan(root,4,2)
    assert one==batch_plan(root,4,2)
    assert len(one['sources'])==6 and not one['training_ready']
    assert {r['episode'] for r in one['sources'] if r['split']=='train'}==set(range(8001,8005))
    assert all(r['episode']>=8005 for r in one['sources'] if r['split']=='validation')
    assert all('gpu' not in r['request'] for r in one['sources'])

def test_source_row_preserves_split_and_raw_identity(registry):
    root,_=registry
    assert source_row(root,8006,'validation')['split']=='validation'
    with pytest.raises(ValueError): source_row(root,8006,'train')
    (root/'raw.hdf5').write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'): source_row(root,8006,'validation')

def test_scene_leakage_rejected(registry):
    _,payload=registry
    payload['episodes'][-1]['task_instance_id']=8000
    with pytest.raises(ValueError,match='overlap'): registry_rows(payload)

def test_native_trace_export(tmp_path):
    from benchmarks.b1k2026.simulation.behavior_acceptance import write_scope_trace
    from benchmarks.b1k2026.data.control_retarget import native_trace
    output=tmp_path/'native-8006.json';output.write_text('{}')
    dest=tmp_path/'state.scene.json';dest.write_text('{}')
    readback=tmp_path/'source-readback.json';readback.write_text('{}')
    spec=dict(train=dict(episode=8006,split='validation'),seed=42)
    report=dict(errors=[])
    result=dict(restore_verified=True,verification=dict(replayed_actions=3,hold_steps=3))
    trace=[dict(event='restored',control_tick=0,physical_state={})]+[
        dict(event='step',control_tick=i,goal=True,physical_state={}) for i in range(1,4)]
    assert write_scope_trace(output,spec,report,trace,result,{},dest,readback)
    info,rows=native_trace(tmp_path/'source-trace.json')
    assert info['spec']['split']=='validation' and not info['training_ready'] and len(rows)==4
