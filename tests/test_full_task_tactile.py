"""Cloud-safe unit coverage of the native full-task tactile artifact contract."""
import sys
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from benchmarks.b1k2026.evaluation.full_task_tactile import FullTaskTactile
from workbench.artifacts.episode_diagnostics import _full_tactile_artifact

NAMES=tuple(f"{side}_gripper_finger_link{i}" for side in ("left","right") for i in (1,2))
def missing(reason):
    return dict(schema="b1k_flexitac_taxels_v1",available=False,shape=[4,12,32],reason=reason)
def frame(robot):
    return dict(schema="b1k_flexitac_taxels_v1",available=True,shape=[4,12,32],
                channels={name:dict(available=True,geometry={"support_mask_hex":"ff"*48},
                              values=[robot]+[0]*383,normalized_values=[99]*384) for name in NAMES})
def write(tmp_path, sensor=frame):
    with patch.dict(sys.modules,{"benchmarks.b1k2026.evaluation.flexitac":
                    SimpleNamespace(sample_robot=sensor,unavailable=missing)}):
        artifact=FullTaskTactile(tmp_path,303,1)
        for step in range(1,15):
            artifact.sample(step,step,terminal=step==14)
        return artifact.finish(14)

def test_round_trip_and_hash_bound_coverage(tmp_path):
    receipt=write(tmp_path)
    native=dict(instance_id=303,rollout_id=1,steps=14)
    assert _full_tactile_artifact(tmp_path,native,receipt,decode=False)
    data=_full_tactile_artifact(tmp_path,native,receipt)
    assert data["sample_stride"]==6
    assert [x["tick"] for x in data["frames"]]==[1,6,12,14]
    assert [x["pads"][0][:2] for x in data["frames"]]==["01","06","0c","0e"]
    assert b"normalized_values" not in (tmp_path/receipt["relative"]).read_bytes()
    with pytest.raises(ValueError,match="receipt"):
        _full_tactile_artifact(tmp_path,dict(native,instance_id=304),receipt)
    with (tmp_path/receipt["relative"]).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError,match="hash"):
        _full_tactile_artifact(tmp_path,native,receipt)

def test_missing_sensor_is_not_zero_force(tmp_path):
    receipt=write(tmp_path,lambda _:missing("simulated sensor missing"))
    native=dict(instance_id=303,rollout_id=1,steps=14)
    assert not _full_tactile_artifact(tmp_path,native,receipt,decode=False)
    data=_full_tactile_artifact(tmp_path,native,receipt)
    assert data["summary"]["available_frames"]==0
    assert all(row["pads"]==[None]*4 for row in data["frames"])

def test_interrupted_artifact_not_published(tmp_path):
    artifact=FullTaskTactile(tmp_path,303,1)
    assert artifact.finish(6) is None
    assert not artifact.path.exists() and not artifact.tmp.exists()

def test_metric_default_writes_same_tick_without_mutating_policy_io(tmp_path):
    from benchmarks.b1k2026.evaluation import progress
    seen=[]
    class Legacy:
        status=None
        current=None
        def __init__(self,accessor): pass
        def reset(self): pass
        def step(self): pass
        def snapshot(self): return {}
    def measure(robot):
        seen.append(robot.tick)
        return frame(robot.tick)
    robot=SimpleNamespace(tick=0,arm_names=(),
                          get_position_orientation=lambda:([0,0,0],[0,0,0,1]),
                          get_joint_positions=lambda:[1,2],get_joint_velocities=lambda:[0,0])
    accessor=SimpleNamespace(robot=robot,success=False,shared_env=SimpleNamespace(task=SimpleNamespace(
        activity_natural_language_goal_conditions=[],_termination_config={})))
    obs={"rgb":"unchanged"}
    action=[.2,.3]
    with patch.object(progress,"LegacyProgress",Legacy),patch.dict(sys.modules,{
            "benchmarks.b1k2026.evaluation.flexitac":SimpleNamespace(sample_robot=measure,unavailable=missing)}):
        metric=progress.TaskProgressMetric(accessor,SimpleNamespace(instance_id=303),tmp_path,
                                           lambda:1,100,capture_motion=True)
        metric.reset()
        for tick in range(1,9):
            robot.tick=tick
            metric.step(action=action,obs=obs)
        extra=metric.aggregate()["workbench"]
    assert action==[.2,.3] and obs=={"rgb":"unchanged"}
    assert seen==[1,6,8]
    assert extra["common_motion"]["steps"]==extra["full_task_tactile"]["steps"]==8
