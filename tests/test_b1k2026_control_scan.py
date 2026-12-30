import numpy as np
import pytest
from benchmarks.b1k2026.data.control_scope import ControlScope
from benchmarks.b1k2026.data.control_scan import measure,classify,DEFAULTS,validate_thresholds

@pytest.mark.parametrize("name,dim",[("right_only",8),("left_only",8),("dual_arm",16),("torso_dual",20),("whole_body",23)])
def test_scope(name,dim):
    scope=ControlScope.preset(name)
    assert sum(scope.action_mask)==dim
    assert scope.as_dict()["execution_verified"] is False
    if name=="right_only":
        assert scope.action_mask==(False,)*15+(True,)*8

def sample():
    a=np.zeros((32,23));s=np.zeros((32,61))
    s[:,3:10]=.2;a[:,7:14]=.2
    s[:,53:57]=.5;a[:,3:7]=.5
    s[:,24:26]=.04;a[:,14]=1.
    a[:,15]=np.linspace(0,.2,32);s[:,28]=a[:,15]
    return a,s

def test_right_only_requires_actual_state_and_command():
    a,s=sample()
    scope=ControlScope.preset("right_only")
    assert classify(measure(a,s),scope,DEFAULTS)==[]
    s[-1,3]+=.1
    a[15,3]+=.1
    a[5,0]=.1
    a[-1,14]=-1
    reasons=classify(measure(a,s),scope,DEFAULTS)
    assert set(reasons)=={"base.base_command","torso.joint_command_error",
                         "left.joint_state","left.gripper_command"}

def test_fixed_command_is_not_zero_absolute_joint():
    a,s=sample();a[:,7:14]=0
    assert "left.joint_command_error" in classify(measure(a,s),ControlScope.preset("right_only"),DEFAULTS)

def test_invalid():
    a,s=sample();s[0,0]=np.nan
    with pytest.raises(ValueError): measure(a,s)
    with pytest.raises(ValueError): validate_thresholds(dict(DEFAULTS,base_qvel=float("nan")))
    with pytest.raises(ValueError): ControlScope(("right","right"))

def test_gripper_timing_matches_eval_detector_and_neutral():
    from benchmarks.b1k2026.data.control_scan import gripper_timing
    a,s=sample()
    a[:,22]=1
    a[1,22]=-1
    a[4,22]=0
    a[5,22]=-1
    a[6,22]=1
    s[:8,49:51]=np.array([0,.01,0,.01,0,.01,0,.01])[:,None]/2
    right=gripper_timing(a,s)["right"]
    assert right["command"]["polarity_switches"]==3
    assert right["command"]["midpoint_ticks"]==1
    assert right["command"]["short_pulses"]["negative"]["1"]==1
    assert right["physical"]["physical_oscillation_events"]>0
    assert right["physical"]["max_opening_mm"]==10
    assert gripper_timing(a,s)["left"]["physical"]["physical_oscillation_events"]==0
    # Missing opportunities are unknown rather than a clean zero.
    short=gripper_timing(a[:1],s[:1])["right"]
    assert short["command"]["polarity_switches"] is None
    assert short["physical"]["physical_oscillation_events"] is None


def test_stage_scan_gripper_timing_boundaries_and_frame_identity(tmp_path, monkeypatch):
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from benchmarks.b1k2026.data import control_scan
    a,s=sample()
    a[:4,22]=1
    a[4:8,22]=-1
    a[8:,22]=1
    # Alternating state motions split across two stages must not bridge.
    s[:8,49:51]=np.array([0,0,0,.01,.01,0,0,0])[:,None]/2
    manifest_path=tmp_path/"manifest.json"
    manifest_path.write_text("{}")
    manifest={"views":{}}
    registry_path=tmp_path/"registry.json"
    payload=dict(schema_version=1,task_id=40,dataset_revision="r",annotation_revision="r",
        task_prompt="test",stages=[dict(stage_id=k,label=k) for k in ("open","release","missing")],
        episodes=[])
    for eid,split in enumerate(("train","validation")):
        directory=tmp_path/split
        (directory/"data").mkdir(parents=True)
        file=directory/"data"/"records.parquet"
        table=pa.table({"episode_index":[eid]*32,"task_index":[40]*32,
            "frame_index":list(range(32)),"timestamp":np.arange(32)/30,
            "observation.state":s.tolist(),"action":a.tolist()})
        pq.write_table(table,file)
        manifest["views"][split]=dict(tasks=[40],episodes=[eid],files={"data/records.parquet":"fixture"},path=str(directory))
        payload["episodes"].append(dict(source_episode_id=eid,split=split,length=32,
            occurrences=[dict(stage_id="open",occurrence_id="o",start=0,end=4),
                         dict(stage_id="release",occurrence_id="r",start=4,end=8)]))
    registry_path.write_text(json.dumps(payload))
    monkeypatch.setattr(control_scan,"verify_manifest",lambda _:manifest)
    report=control_scan.scan(manifest_path,registry_path)
    assert report["training_ready"] is report["execution_verified"] is False
    timing=report["gripper_timing"]
    assert timing["object_door_angle"]=="unknown_not_read_by_native_scan"
    assert timing["coverage"]["train"]==dict(episodes=1,total_frames=32,annotated_frames=8,unannotated_frames=24)
    assert len(report["records"])==4
    for row in report["records"]:
        assert row["gripper_timing"]["right"]["command"]["polarity_switches"]==0
        assert row["gripper_timing"]["right"]["physical"]["physical_oscillation_events"]==0
    for row in timing["summary"]:
        if row["stage_id"]=="missing":
            assert row["occurrences"]==0
            assert row["arms"]["right"]["polarity_switches"] is None
    # Remove a frame: existing frame/manifest certificate stays fail closed.
    pq.write_table(table.slice(1), file)
    with pytest.raises(ValueError,match="native frame identity mismatch"):
        control_scan.scan(manifest_path,registry_path)
