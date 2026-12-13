"""Door counterfactual: protocol identity and fail-closed native readback."""
from copy import deepcopy
from types import SimpleNamespace
import pytest

from benchmarks.b1k2026.evaluation.isaac_stage_backend import apply_door_condition
from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState
from benchmarks.b1k2026.evaluation.auto_evaluation import matching_result
from workbench.jobs.auto_evaluation import validate_config

STAGE='task040_1967bff4ce71'
SELECTION=dict(stage_ids=[STAGE],registry_sha256='a'*64,language='task',execution='independent')
def config(**kwargs):
    return dict(steps=[10000],episodes=4,scope='stage',stage_selection=deepcopy(SELECTION),
                stage_budget_steps=4000,seed=42,require_dual_environment=True,**kwargs)

def test_queue_condition_identity():
    assert validate_config(config(door_condition='closed'))['door_condition']=='closed'
    assert validate_config(config(door_condition='open'))['door_condition']=='open'
    with pytest.raises(ValueError):
        validate_config(config(door_condition='ajar'))
    c=config(door_condition='closed')
    c['stage_selection']['stage_ids']=['other']
    with pytest.raises(ValueError):
        validate_config(c)

def test_no_reuse_between_conditions():
    result=dict(state='complete',checkpoint_sha256='w',task_id=40,seed=42,instance=0,
        stage_plan=dict(selection=SELECTION,registry_sha256='a'*64,stage_budget_steps=4000,door_condition='open'),
        stage_summary=dict(remaining_units=0,stages=[dict(stage_id=STAGE,valid=4)]))
    assert matching_result(result,'w',SELECTION,4,42,0,4000,'open')
    assert not matching_result(result,'w',SELECTION,4,42,0,4000,'closed')
    assert not matching_result(result,'w',SELECTION,4,42,0,3000,'open')

class Vector:
    def __init__(self,v): self.v=v
    def detach(self): return self
    def cpu(self): return self
    def tolist(self): return list(self.v)

def fixture(*, moved=False, failed=False):
    truth=dict(open=True,on_bar=True,held=False,inside=False,toggled_on=False,grasp_unknown=False)
    state={'door':1.,'robot':0.}
    def setter(value):
        if failed: return False
        truth['open']=value
        state['door']=0.
        if moved: state['robot']=0.1
        return True
    key=object()
    microwave=SimpleNamespace(states={key:SimpleNamespace(set_value=setter)},
        get_joint_positions=lambda:Vector([state['door']]))
    scene=SimpleNamespace(objects=[])
    robot=object()
    store=SimpleNamespace(env=SimpleNamespace(scene=scene),robot=robot,
        observe=lambda entry:dict(truth))
    predicates=SimpleNamespace(objects={'microwave':microwave},states=[key])
    entry={'source':{'stage_id':STAGE}}
    def inventory(scene,robot):
        return dict(objects={'robot':dict(position=[state['robot'],0,0],quaternion=[0,0,0,1])},robot_joints=[0])
    return store,predicates,entry,inventory

@pytest.mark.parametrize('condition',['open','closed'])
def test_readback(monkeypatch,condition):
    from benchmarks.b1k2026.simulation import official_replay
    store,predicates,entry,inventory=fixture()
    monkeypatch.setattr(official_replay,'pose_inventory',inventory)
    r=apply_door_condition(store,predicates,entry,condition)
    assert r['truth_after']['open']==(condition=='open')
    assert r['truth_after']['on_bar']
    assert r['pose_errors']['max_object_position_error']==0

@pytest.mark.parametrize('failure',['moved','failed'])
def test_fail_closed(monkeypatch,failure):
    from benchmarks.b1k2026.simulation import official_replay
    store,predicates,entry,inventory=fixture(**{failure:True})
    monkeypatch.setattr(official_replay,'pose_inventory',inventory)
    with pytest.raises(InvalidStageState):
        apply_door_condition(store,predicates,entry,'closed')
