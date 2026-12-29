"""Synthetic schema regressions only; real artifacts are validated on host."""
import hashlib
import json
from pathlib import Path
import pytest
from workbench.artifacts.episode_diagnostics import read,image,SCHEMA

CHECKPOINT="a"*64


@pytest.mark.parametrize("with_rule_detail", [False, True])
def test_selected_episode_mux_receipts_reach_existing_timeline(tmp_path, with_rule_detail):
    row, trace = fixture(tmp_path)
    baseline = read(tmp_path, row)
    assert "action_mux" not in baseline
    source = dict.fromkeys(("base", "torso", "left_arm", "left_gripper", "right_arm", "right_gripper"), "MODEL")
    rows = []
    for tick in range(1, 4):
        sources = dict(source, torso="CODE" if tick == 2 else "MODEL")
        rows.append(dict(event="action_mux_applied", connection_id="connection-test",
                         tick=tick, applied_tick=tick, control_tick=tick,
                         source=sources, rule_reason="fixture", a_vla=[0.] * 23,
                         a_final=[0.] * 23, measured_q_actual=[0.] * 61,
                         client_monotonic_ns=tick * 1000,
                         left_gripper_opening=[0., 0.], right_gripper_opening=[0., 0.],
                         clear_te=tick == 3, clear_te_status="pending_successful_send"))
        if with_rule_detail:
            rows[-1]["rule_detail"] = dict(max_arm_err_deg=2.0, err_group="left_arm",
                stall_counter=0, unload_state=dict(left_arm="IDLE", right_arm="IDLE"),
                unload_ticks=0, cooldown_ticks=0,
                arms=dict(left_arm=dict(max_arm_err_deg=2.), right_arm=dict(max_arm_err_deg=1.)))
    path = trace.parent.parent / "action_mux_applied" / (trace.stem + ".jsonl")
    path.parent.mkdir()
    path.write_text("\n".join(map(json.dumps, rows)))
    data = read(tmp_path, row)
    assert data["action_mux"]["status"] == "client_applied_server_log_unavailable"
    assert data["curves"] == baseline["curves"]
    assert data["action_mux"]["markers"][-1]["kind"] == "Action Mux TE clear requested"
    assert any(m["tick"] == 2 and "torso CODE" in m["kind"]
               for m in data["failure_timeline"]["execution_milestones"])
    server = trace.parent.parent / "action_mux_server" / path.name
    server.parent.mkdir()
    server.write_text("\n".join(json.dumps(dict(r, clear_te_status="completed" if r["clear_te"] else "not_cleared")) for r in rows))
    aligned = read(tmp_path, row)
    assert aligned["action_mux"]["status"] == "exact_server_client_alignment"
    assert aligned["action_mux"]["markers"][-1]["kind"] == "Action Mux TE cleared"
    from workbench.artifacts.episode_diagnostics import read_failure
    timeline = read_failure(tmp_path, row)
    assert timeline["action_mux"]["status"] == "exact_server_client_alignment"
    assert timeline["timeline"]["execution_milestones"][-1]["kind"] == "Action Mux TE cleared"
    if with_rule_detail:
        assert aligned["action_mux"]["records"][0]["rule_detail"] == rows[0]["rule_detail"]
        assert aligned["action_mux"]["arm_tracking_curves"] == dict(control_tick=[1, 2, 3],
            left_arm_err_deg=[2., 2., 2.], right_arm_err_deg=[1., 1., 1.])
        mismatched = [dict(item) for item in rows]
        mismatched[0]["rule_detail"] = dict(rows[0]["rule_detail"], max_arm_err_deg=99.)
        server.write_text("\n".join(map(json.dumps, mismatched)))
        assert "rule_detail" in read(tmp_path, row)["action_mux_error"]
    server.unlink()
    path.write_text("\n".join(map(json.dumps, rows[::2])))
    broken = read(tmp_path, row)
    assert "missing or out-of-order" in broken["action_mux_error"]
    assert "action_mux" not in broken


def fixture(tmp_path,*,retry=1,env="env02"):
    row=dict(unit_id="unit-a",key="native:unit-a",seed=42,attempt=retry,
        attempt_index=retry,valid=True,steps=3,source_episode_id=8187,
        state_ref="certified-state")
    stem="unit-a"+(f"-retry{retry:03d}" if retry>1 else "")
    row["video_ref"]=f"{env}/videos/{stem}.mp4"
    (tmp_path/"job.json").write_text(json.dumps(dict(checkpoint_sha256=CHECKPOINT)))
    base=tmp_path/env
    progress=base/"progress";progress.mkdir(parents=True)
    trace=progress/(stem+".jsonl")
    def state(t):
        return dict(frame=t,joint_positions=[t*.01,0],joint_velocities=[.3,0],
            object_poses={"bag":{"position":[0,0,t*.01],"quaternion":[0,0,0,1]}},
            truth={"held":t==2,"grasp_unknown":False})
    records=[dict(event="unit_start",control_tick=0,unit_id="unit-a",
        seed=42,attempt=retry,checkpoint_sha256=CHECKPOINT),
        dict(event="restored",control_tick=0,physical_state=state(0))]
    for t in range(1,4):
        records.extend([dict(event="model_action",control_tick=t-1,action=[.1]*23),
            dict(event="step",control_tick=t,action=[.1]*23,physical_state=state(t))])
    records.append(dict(event="unit_stop",control_tick=3,paused=False))
    trace.write_text("\n".join(map(json.dumps,records)))
    return row,trace

def manifest(row,trace):
    directory=trace.parent.parent/"diagnostics"/trace.stem
    directory.mkdir(parents=True)
    identity=read(trace.parents[2],row)["identity"]
    data=dict(schema=SCHEMA,identity=identity,control_hz=30,
        control_hz_evidence="synthetic fixture, not runtime evidence",frames=[])
    path=directory/"manifest.json"
    path.write_text(json.dumps(data))
    return path,data

def test_trace_is_bound_to_real_env_and_attempt(tmp_path):
    row,trace=fixture(tmp_path,retry=2)
    d=read(tmp_path,row)
    assert d["available"] and d["summary"]["control_steps"]==3
    assert d["summary"]["bag_max_lift_m"]==pytest.approx(.03)
    assert d["identity"]["attempt_index"]==2
    assert d["summary"]["control_hz"] is None
    assert d["summary"]["physical_contact_rate"] is None
    assert d["held_events"]==[{"tick":0,"held":False},{"tick":2,"held":True},{"tick":3,"held":False}]
    assert d["video_sync"] is None
    curves=d["curves"]
    assert curves["control_tick"]==[0,1,2,3]
    assert curves["joint_positions"]==[[0,0],[.01,0],[.02,0],[.03,0]]
    assert curves["joint_velocities"]==[[.3,0]]*4
    assert curves["action_control_tick"]==[1,2,3]
    assert curves["applied_physical_action"]==[[.1]*23]*3
    assert "grasp_object_frame_error_m" not in curves
    assert "grasp_distance_m" not in curves

def test_unavailable_or_invalid(tmp_path):
    row,trace=fixture(tmp_path)
    assert read(tmp_path,dict(row,valid=False))["available"] is False
    assert read(tmp_path,dict(row,unit_id="other"))["available"] is False
    with pytest.raises(ValueError,match="identity"): read(tmp_path,dict(row,seed=43))
    with pytest.raises(ValueError,match="tick count"): read(tmp_path,dict(row,steps=4))
    with pytest.raises(ValueError): read(tmp_path,dict(row,unit_id="../secret"))

def test_bound_manifest_and_image(tmp_path):
    row,trace=fixture(tmp_path)
    p,data=manifest(row,trace)
    body=b"\x89PNG\r\n\x1a\n"+"fixture".encode()
    (p.parent/"right.png").write_bytes(body)
    data["frames"]=[dict(id="right0",kind="attention",control_tick=0,label="右臂",
        file="right.png",sha256=hashlib.sha256(body).hexdigest())]
    p.write_text(json.dumps(data))
    result=read(tmp_path,row)
    assert result["summary"]["control_hz"]==30
    assert result["frames"]==[dict(id="right0",kind="attention",control_tick=0,label="右臂")]
    assert image(tmp_path,row,"right0")==body
    with pytest.raises(ValueError): image(tmp_path,row,"../secret")
    (p.parent/"right.png").write_bytes(body+b"changed")
    with pytest.raises(ValueError,match="content mismatch"): image(tmp_path,row,"right0")
    data["identity"]["seed"]=43;p.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="manifest identity"): read(tmp_path,row)

def test_symlink_and_ambiguous_trace_rejected(tmp_path):
    row,trace=fixture(tmp_path)
    other=tmp_path/"env03"/"progress"/trace.name
    other.parent.mkdir(parents=True)
    other.write_bytes(trace.read_bytes())
    with pytest.raises(ValueError,match="ambiguous"): read(tmp_path,dict(row,video_ref=None))
    trace.unlink();trace.symlink_to(other)
    with pytest.raises(ValueError,match="symlink"): read(tmp_path,row)


def test_sparse_quick_video_trace_summary_and_frames_are_readable(tmp_path,monkeypatch):
    (tmp_path/"job.json").write_text(json.dumps(dict(checkpoint_sha256=CHECKPOINT)))
    row=dict(unit_id="unit-sparse",key="native:unit-sparse",seed=42,attempt=1,
        attempt_index=1,valid=True,steps=7,source_episode_id=8180,
        state_ref="certified-state",video_ref="env01/videos/unit-sparse.mp4")
    base=tmp_path/"env01"
    progress=base/"progress"
    progress.mkdir(parents=True)
    def state(i):
        return dict(frame=i,joint_positions=[i*.01,0],joint_velocities=[i*.1,0],
            object_poses={"bag":{"position":[0,0,i*.01],"quaternion":[0,0,0,1]}},
            truth={"held":i==2,"grasp_unknown":False})
    records=[dict(event="unit_start",control_tick=0,unit_id="unit-sparse",
        seed=42,attempt=1,checkpoint_sha256=CHECKPOINT,quick_video=True,
        trace_stride=3,video_stride=3),
        dict(event="restored",control_tick=0,physical_state=state(0)),
        dict(event="door_goal_readback",control_tick=0,angle_rad=0.0)]
    for t in range(1,8):
        action=[t*.01]*23
        step=dict(event="step",control_tick=t,action=action)
        if t==1 or t%3==0:
            step["physical_state"]=state(t)
        records.extend([dict(event="model_action",control_tick=t-1,action=action),
            dict(event="door_goal_readback",control_tick=t,angle_rad=t*.01),step])
    records.append(dict(event="unit_stop",control_tick=7,paused=False))
    trace=progress/"unit-sparse.jsonl"
    trace.write_text("\n".join(map(json.dumps,records)))
    data=read(tmp_path,row)
    assert data["available"] and data["summary"]["control_steps"]==7
    assert data["summary"]["physical_state_sampling"]==dict(mode="sparse",
        control_steps=7,sample_count=4,terminal_sampled=False,quick_video=True,
        trace_stride=3)
    assert data["curves"]["control_tick"]==[0,1,3,6]
    assert data["curves"]["joint_positions"]==[[0,0],[.01,0],[.03,0],[.06,0]]
    assert data["curves"]["action_control_tick"]==[1,2,3,4,5,6,7]
    assert data["curves"]["applied_physical_action"]==[[t*.01]*23 for t in range(1,8)]
    assert data["motion_variation"] is None and data["frames"]==[]
    assert "recorded_spatial_error" not in data
    assert data["recorded_spatial"]["ticks"]==[0,1,3,6]
    assert data["recorded_spatial"]["bag_world_m"]==[
        [0,0,0],[0,0,.01],[0,0,.03],[0,0,.06]]
    folder=base/"diagnostics"/"unit-sparse"
    folder.mkdir(parents=True)
    frame=dict(id="tick7",kind="attention",control_tick=7,label="terminal",
        file="tick7.png",sha256="b"*64)
    (folder/"manifest.json").write_text(json.dumps(dict(schema=SCHEMA,
        identity=data["identity"],control_hz=None,frames=[frame],presentation=[])))
    assert read(tmp_path,row)["frames"]==[{
        "id":"tick7","kind":"attention","control_tick":7,"label":"terminal"}]

    # Force independent display grids: evenly sampled actions would drop tick
    # 6, despite its raw command and physical pose both being present.
    from workbench.artifacts import episode_diagnostics
    monkeypatch.setattr(episode_diagnostics,"MAX_POINTS",4)
    sampled=read(tmp_path,row)["curves"]
    assert sampled["control_tick"]==[0,1,3,6]
    assert sampled["action_control_tick"]==[1,3,5,6,7]
    assert sampled["applied_physical_action"]==[[t*.01]*23 for t in [1,3,5,6,7]]


def test_full_task_native_conditions_and_env_binding(tmp_path):
    directory=tmp_path/"env02"
    (directory/"json").mkdir(parents=True)
    (directory/"progress").mkdir()
    def conditions(a,b):
        return [dict(id=0,label="door closed",satisfied=a,ever_satisfied=True),
                dict(id=1,label="switch on",satisfied=b,ever_satisfied=b)]
    native=dict(instance_id=301,rollout_id=0,steps=12,success=False,
                workbench=dict(task_conditions=conditions(False,False),
                               progress_timeline="progress/301_0.jsonl"))
    (directory/"json"/"301_0.json").write_text(json.dumps(native))
    path=directory/"progress"/"301_0.jsonl"
    path.write_text("\n".join(json.dumps(dict(action_steps=t,task_conditions=conditions(a,False)))
                             for t,a in [(2,True),(7,False),(12,False)]))
    row=dict(key="native:env02/json/301_0.json",instance_id=301,rollout_id=0,steps=12,success=False)
    d=read(tmp_path,row)
    assert d["scope"]=="full_task" and d["summary"]["control_steps"]==12
    assert [e["tick"] for e in d["condition_events"]]==[2,7]
    assert d["task_conditions"][0]["ever_satisfied"] and not d["task_conditions"][0]["satisfied"]
    assert d["curves"]=={} and d["video_sync"] is None
    # A sibling environment must never be chosen using the source instance.
    path.unlink()
    (tmp_path/"progress").mkdir()
    (tmp_path/"progress"/"301_0.jsonl").write_text(json.dumps(dict(action_steps=12,task_conditions=conditions(False,False))))
    assert read(tmp_path,row)["condition_events"]==[]
    with pytest.raises(ValueError,match="identity"):read(tmp_path,dict(row,instance_id=302))
    with pytest.raises(ValueError,match="identity"):read(tmp_path,dict(row,success=0))
    path.write_text(json.dumps(dict(action_steps=7,task_conditions=conditions(False,False))))
    assert read(tmp_path,row)["condition_events"]==[]
    # Reused or overwritten logs are not certified as a coherent time axis.
    path.write_text("\n".join(json.dumps(dict(action_steps=t,task_conditions=conditions(a,False)))
                             for t,a in [(7,True),(2,False),(12,False)]))
    assert read(tmp_path,row)["condition_events"]==[]


def test_motion_peaks_are_calculated_before_sampling_and_no_anomaly_labels():
    from workbench.artifacts.episode_diagnostics import motion_variation
    m=motion_variation([[0,0],[1,.2],[0,.4],[2,.4]],[0,1,2,3],30,max_bins=2)
    assert m["kind"]=="peak_abs_measured_acceleration"
    assert m["thresholds"] is None
    assert m["bins"][0]["values"]==pytest.approx([30,6])
    assert m["bins"][1]["values"]==pytest.approx([60,0])
    assert m["bins"][0]["peak_ticks"]==[1,1]
    assert m["bins"][1]["peak_ticks"]==[3,3]
    with pytest.raises(ValueError,match="consecutive"):
        motion_variation([[0],[1]],[0,2])

def test_native_common_motion_terminal_receipt(tmp_path):
    from benchmarks.b1k2026.evaluation.common_motion import MotionRecorder
    directory=tmp_path/"env01"
    (directory/"json").mkdir(parents=True)
    recorder=MotionRecorder(directory,301,0)
    for tick in (1,2,3):
        recorder.record(tick,[tick,.1],[tick*.1],[float(tick%2)])
    receipt=recorder.finish(3)
    assert receipt and recorder.finish(3)==receipt
    native=dict(instance_id=301,rollout_id=0,steps=3,success=False,
                workbench=dict(common_motion=receipt))
    target=directory/"json"/"301_0.json"
    target.write_text(json.dumps(native))
    row=dict(key="native:env01/json/301_0.json",instance_id=301,rollout_id=0,steps=3,success=False)
    d=read(tmp_path,row)
    assert d["scope"]=="full_task"
    assert d["curves"]["action_control_tick"]==[1,2,3]
    assert d["curves"]["control_tick"]==[1,2,3]
    assert d["curves"]["joint_positions"][1]==pytest.approx([.2])
    assert d["summary"]["physical_action_groups"]=={"native":{"indices":[0,1]}}
    assert d["motion_variation"]["thresholds"] is None
    assert d["motion_variation"]["bins"][0]["values"]==[1]
    assert "bag_lift_m" not in d["curves"]
    # Optional diagnostic corruption must not make the native result unusable.
    recorder.path.write_text(recorder.path.read_text()+"\n")
    broken=read(tmp_path,row)
    assert broken["available"] and broken["curves"]=={}
    assert any("身份未核验" in x for x in broken["notes"])

def test_motion_recorder_action_only_and_invalid_ticks(tmp_path):
    from benchmarks.b1k2026.evaluation.common_motion import MotionRecorder
    a=MotionRecorder(tmp_path,7,0)
    a.record(1,[1,2]);a.record(2,[2,3])
    assert a.finish(2)["joint_source"] is None
    b=MotionRecorder(tmp_path,7,0)
    b.record(2,[1,2])
    assert b.finish(2) is None and b.error
    assert a.path!=b.path


def test_full_task_identity_types_and_terminal_control_step(tmp_path):
    directory=tmp_path/"env02"
    (directory/"json").mkdir(parents=True)
    (directory/"progress").mkdir()
    conditions=[dict(id=0,label="switch on",satisfied=False,ever_satisfied=False)]
    native=dict(instance_id=301,rollout_id=0,steps=12,success=False,
                workbench=dict(action_steps=12,task_conditions=conditions,
                               progress_timeline="progress/301_0.jsonl"))
    result=directory/"json"/"301_0.json"
    result.write_text(json.dumps(native))
    trace=directory/"progress"/"301_0.jsonl"
    def log(ticks):
        trace.write_text("\n".join(json.dumps(dict(action_steps=t,task_conditions=conditions)) for t in ticks))
    log([1,12])
    row=dict(key="native:env02/json/301_0.json",instance_id=301,rollout_id=0,steps=12,success=False)
    assert read(tmp_path,row)["condition_events"]
    # Python considers False==0 and True==1; neither may substitute identity types.
    with pytest.raises(ValueError,match="identity"):
        read(tmp_path,dict(row,success=0))
    malformed=dict(native,success=0)
    result.write_text(json.dumps(malformed))
    with pytest.raises(ValueError,match="identity"):
        read(tmp_path,dict(row,success=0))
    result.write_text(json.dumps(native))
    # Matching predicate values alone do not certify a truncated log's terminal tick.
    log([1])
    assert read(tmp_path,row)["condition_events"]==[]
    log([1,12])
    native["workbench"]["action_steps"]=11
    result.write_text(json.dumps(native))
    with pytest.raises(ValueError,match="control"):
        read(tmp_path,row)


def test_partial_spatial_truth_does_not_discard_valid_eef(tmp_path):
    from benchmarks.b1k2026.evaluation.common_motion import MotionRecorder
    directory=tmp_path/"env02"
    (directory/"json").mkdir(parents=True)
    recorder=MotionRecorder(directory,301,0)
    recorder.record(1,[.1,.2],spatial_truth={"eef_poses":{"left":{"position":[1,2,3],"quaternion":[0,0,0,0]}}})
    recorder.record(2,[.2,.3],robot_pose=([1,0,0],[0,0,0,1]),spatial_truth={
        "eef_poses":{"left":{"position":[2,2,3],"quaternion":[0,0,0,1]}},
        "targets":{"bag":{"position":[3,2,3],"quaternion":[0,0,0,1],"reference":"object_origin"}}})
    receipt=recorder.finish(2)
    (directory/"json"/"301_0.json").write_text(json.dumps(dict(instance_id=301,rollout_id=0,steps=2,success=False,workbench=dict(common_motion=receipt))))
    row=dict(key="native:env02/json/301_0.json",instance_id=301,rollout_id=0,steps=2,success=False)
    d=read(tmp_path,row)
    p=d["recorded_spatial"]
    assert p["ticks"]==[1,2]
    assert p["base_world_m"]==[None,[1,0,0]]
    assert "initial_base_world_m" not in p
    assert p["arms"]["left"]["eef_world_m"]==[[1,2,3],[2,2,3]]
    assert p["arms"]["left"]["eef_quaternion_xyzw"]==[None,[0,0,0,1]]
    assert "right" not in p["arms"]
    assert p["candidate_targets"][1]["bag"]["reference"]=="object_origin"
    assert not d["curves"].get("joint_positions")


def test_optional_spatial_values_are_independent():
    from workbench.artifacts.recorded_spatial import target_poses, quaternion
    assert target_poses(None)=={}
    assert target_poses({"bad":None,"bag":{"position":[1,2,3],"quaternion":[0,0,0,0]}})=={"bag":{"position":[1,2,3],"quaternion":None}}
    assert quaternion([0,0,0,1])==[0,0,0,1]


def test_behavior_profile_defers_only_optional_network_evidence(tmp_path,monkeypatch):
    from workbench.artifacts import native_inference_diagnostics, l2_evidence, target_mask_publish
    row,trace=fixture(tmp_path)
    full=read(tmp_path,row)
    def unexpected(*args,**kwargs):
        raise AssertionError("behavior profile touched optional visual/network data")
    monkeypatch.setattr(native_inference_diagnostics,"attach",unexpected)
    monkeypatch.setattr(l2_evidence,"attach",unexpected)
    monkeypatch.setattr(target_mask_publish,"read_target",unexpected)
    behavior=read(tmp_path,row,profile="behavior")
    assert behavior["diagnostic_profile"]=="behavior"
    for key in ("available","identity","summary","curves","failure_timeline","recorded_spatial","r1pro_control","frames"):
        assert behavior.get(key)==full.get(key),key
    assert "native_capture_status" not in behavior and "l2_evidence" not in behavior
    with pytest.raises(ValueError,match="unknown diagnostic profile"):
        read(tmp_path,row,profile="arbitrary")
    with pytest.raises(ValueError,match="identity"):
        read(tmp_path,dict(row,seed=43),profile="behavior")


@pytest.mark.parametrize("profile",["behavior","full","failure"])
def test_stage_diagnostics_read_trace_once(tmp_path,monkeypatch,profile):
    from workbench.artifacts.episode_diagnostics import read_failure
    row,trace=fixture(tmp_path)
    # Optional evidence enabled, but no publication: even this path must not
    # re-read the original trace to establish the native-capture identity.
    (tmp_path/"job.json").write_text(json.dumps(dict(checkpoint_sha256=CHECKPOINT,
        native_diagnostics=dict(stride=1,max_samples=3))))
    count=0
    original=Path.open
    def counted(path,*args,**kwargs):
        nonlocal count
        if path==trace:count+=1
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,"open",counted)
    result=read_failure(tmp_path,row) if profile=="failure" else read(tmp_path,row,profile=profile)
    assert result["available"]
    assert count==1


def test_stage_snapshot_rejects_concurrent_trace_change(tmp_path,monkeypatch):
    from workbench.artifacts import recorded_spatial
    row,trace=fixture(tmp_path)
    original=recorded_spatial.attach_spatial
    def change(*args,**kwargs):
        result=original(*args,**kwargs)
        with trace.open("a") as handle:handle.write("\\n")
        return result
    monkeypatch.setattr(recorded_spatial,"attach_spatial",change)
    with pytest.raises(ValueError,match="changed during analysis"):
        read(tmp_path,row,profile="behavior")



def test_door_outcome_and_late_retry_reaches_existing_mcp_summary(tmp_path,monkeypatch):
    """Synthetic reproduction of the early miss, later intervention and Open, not a rollout."""
    import asyncio,math
    from unittest.mock import AsyncMock,patch
    from types import SimpleNamespace
    from workbench.artifacts.episode_diagnostics import read_failure
    from workbench.mcp.operations import Operations
    from workbench.mcp.workbench_client import WorkbenchClient
    from workbench.artifacts import episode_query_index
    stage="task040_8f4e844fcf43";n=640
    row=dict(unit_id="unit-a",seed=23,key="native:unit-a",attempt=1,attempt_index=1,valid=True,steps=n,
        source_episode_id=8180,state_ref="certified",sequence_success=False,
        stages=[dict(stage_id=stage,status="failed",reason="stage_timeout",steps=n)],
        stage_gripper_intervention=dict(mode="empty_retry",hold_ticks=12),stage_gripper_intervention_receipts=[])
    backend="benchmarks/b1k2026/evaluation/isaac_stage_backend.py"
    sha=hashlib.sha256((Path(__file__).resolve().parents[1]/backend).read_bytes()).hexdigest()
    completion=dict(protocol="demonstrated-door-angle-v1",source_episode_id=8180,start_rad=0.,
                    target_rad=math.radians(88.79),tolerance_rad=math.radians(1.72))
    plan=dict(units=[dict(unit_id="unit-a",seed=23,source_episode_id=8180,state_ref="certified",hold_steps=3)],
              door_completion=completion,source_sha256={backend:sha})
    (tmp_path/"job.json").write_text(json.dumps(dict(checkpoint_sha256=CHECKPOINT,stage_plan=plan)))
    (tmp_path/"progress").mkdir()
    path=tmp_path/"progress/unit-a.jsonl"
    def state(t):
        return dict(frame=t,joint_positions=[0.]*28,joint_velocities=[0.]*28,
            object_poses={"bag":{"position":[0,0,0],"quaternion":[0,0,0,1]}},
            truth=dict(open=t>=624,held=False,inside=False,on_bar=True,toggled_on=False,grasp_unknown=False,
                       microwave_held_by_arm={"right":False,"left":False}))
    records=[dict(event="unit_start",control_tick=0,unit_id="unit-a",seed=23,attempt=1,checkpoint_sha256=CHECKPOINT),
             dict(event="restored",control_tick=0,physical_state=state(0))]
    for t in range(1,n+1):
        action=[0.]*23;action[14]=1.;action[22]=1. if t<209 or 349<=t<=360 else -1.
        if 349<=t<=361:
            receipt=dict(mode="empty_retry",status="trigger" if t==349 else "return_model" if t==361 else "hold",
                         applied_tick=t,native_step_returned=True,actual_gripper=action[22])
            row["stage_gripper_intervention_receipts"].append(receipt)
            # Native intervention emits before the step clock increments.
            records.append(dict(event="stage_gripper_intervention",control_tick=t-1,**receipt))
        records.append(dict(event="model_action",control_tick=t-1,action=action))
        records.append(dict(event="step",control_tick=t,action=action,physical_state=state(t)))
        angle=25.76 if t==630 else 23.48 if t>=624 else 0.
        records.append(dict(event="door_goal_readback",control_tick=t,stage_id=stage,angle_rad=math.radians(angle),
                            reached=False,threshold_rad=math.radians(87.07),lower_rad=0.,upper_rad=math.pi/2,direction=1))
    records.append(dict(event="unit_stop",control_tick=n,paused=False))
    path.write_text("\n".join(map(json.dumps,records)))
    monkeypatch.setattr(episode_query_index,"request_lazy_build",lambda *a:False)
    timeline=read_failure(tmp_path,row)["timeline"]
    miss=next(e for e in timeline["events"] if e["kind"]=="grasp_attempt_failed" and e["start_tick"]==209)
    early=next(e for e in timeline["events"] if e["kind"]=="no_retry_observed" and e["evidence"]["attempt_tick"]==209)
    assert (early["start_tick"],early["end_tick"])==(239,299)
    assert miss["recovered"] is False
    later=miss["later_observation"]
    assert later["late_closing_command_ticks"]==[361] and later["late_goal_first_true_tick"]==624
    assert later["later_applied_reopen_ticks"]==list(range(349,361))
    assert timeline["gripper_intervention"]["return_model_tick"]==361
    goal=timeline["stage_outcomes"][0]["door_goal"]
    assert goal["formal_success"] is False and goal["termination_reason"]=="stage_timeout"
    assert goal["native_open_ever"] is True and goal["native_open_final"] is True
    assert goal["native_open_first_tick"]==624
    assert goal["maximum_angle_deg"]==pytest.approx(25.76) and goal["final_angle_deg"]==pytest.approx(23.48)
    assert goal["best_threshold_gap_deg"]==pytest.approx(61.31) and goal["final_threshold_gap_deg"]==pytest.approx(63.59)
    assert goal["required_hold_ticks"]==15 and goal["hold_observed"] is False
    assert goal["practical_opening_80"]["ever_at_least_80_deg"] is False
    assert goal["practical_opening_80"]["final_at_least_80_deg"] is False
    viewer=read(tmp_path,row)
    assert viewer["failure_timeline"]["stage_outcomes"][0]["door_goal"]==goal
    # The parallel parent's calibration may come from a different source.
    from workbench.artifacts.episode_diagnostics import _door_goal_contract
    other=dict(plan,units=[dict(plan["units"][0],unit_id="other")],
               door_completion=dict(completion,target_rad=2.0))
    parent=dict(other,units=other["units"]+plan["units"],
                environments=[dict(output="env01",plan=other),dict(output="env02",plan=plan)])
    (tmp_path/"job.json").write_text(json.dumps(dict(checkpoint_sha256=CHECKPOINT,stage_plan=parent)))
    matched=_door_goal_contract(tmp_path,dict(row,video_ref="env02/videos/unit-a.mp4"))
    assert matched["target_rad"]==completion["target_rad"]
    assert _door_goal_contract(tmp_path,dict(row,video_ref="env01/videos/unit-a.mp4")) is None
    (tmp_path/"job.json").write_text(json.dumps(dict(checkpoint_sha256=CHECKPOINT,stage_plan=plan)))
    job=dict(output=str(tmp_path),stage_protocol="diagnostic-stage-v1",task_id="make_microwave_popcorn",stage_records=[row])
    jobs=SimpleNamespace(_find=AsyncMock(return_value=job))
    with patch("workbench.mcp.operations._git_head",return_value="a"*40):
        ops=Operations(WorkbenchClient("http://127.0.0.1:8765"),jobs,tmp_path)
    result=asyncio.run(ops.diagnostics("123456789abc",section="failure_summary",field="episodes"))
    ep=result["items"][0]
    assert ep["stage_outcomes"][0]["door_goal"]==goal and ep["success"] is False
    assert ep["later_recovery_observations"][0]["late_goal_first_true_tick"]==624
    assert ep["gripper_intervention"]["trigger_tick"]==349
    # Cross-check that the optional receipt cannot be attributed to the wrong tick.
    row["stage_gripper_intervention_receipts"][0]["actual_gripper"]=-1.
    broken=read_failure(tmp_path,row)["timeline"]
    assert broken["gripper_intervention"]["status"]=="unknown"
    assert "later_applied_reopen_ticks" not in next(e["later_observation"] for e in broken["events"]
                         if e["kind"]=="grasp_attempt_failed" and e["start_tick"]==209)


def test_nav_failure_with_physical_opening_appears_in_existing_grouped_mcp(tmp_path,monkeypatch):
    """A recorded navigation gate miss does not erase the measured door angle."""
    import asyncio,math
    from unittest.mock import AsyncMock,patch
    from types import SimpleNamespace
    from workbench.mcp.operations import Operations
    from workbench.mcp.workbench_client import WorkbenchClient
    from workbench.artifacts import episode_query_index
    rows=[]
    nav="task040_a0a78df61be3";door="task040_8f4e844fcf43"
    for i,angle in enumerate((83.,89.),1):
        env=f"env0{i}";unit=f"nav-{i}";row,path=fixture(tmp_path,env=env)
        row.update(unit_id=unit,key=f"native:{unit}",video_ref=f"{env}/videos/{unit}.mp4",
                   sequence_success=False,termination_reason="stage_timeout",
                   stages=[dict(stage_id=nav,status="failed",reason="stage_timeout",steps=3),
                           dict(stage_id=door,status="not_reached",steps=0)])
        records=[json.loads(line) for line in path.read_text().splitlines()]
        records[0]["unit_id"]=unit
        for record in records:
            if record.get("physical_state"):
                t=record["control_tick"]
                record["physical_state"]["truth"].update(open=t>0,door_angle_rad=math.radians(angle if t else 0.))
        renamed=path.with_name(f"{unit}.jsonl")
        renamed.write_text("\n".join(map(json.dumps,records)))
        path.unlink()
        rows.append(row)
    monkeypatch.setattr(episode_query_index,"request_lazy_build",lambda *a:False)
    job=dict(output=str(tmp_path),stage_protocol="diagnostic-stage-v1",task_id="make_microwave_popcorn",stage_records=rows)
    jobs=SimpleNamespace(_find=AsyncMock(return_value=job))
    with patch("workbench.mcp.operations._git_head",return_value="a"*40):
        ops=Operations(WorkbenchClient("http://127.0.0.1:8765"),jobs,tmp_path)
    def get(field):
        return asyncio.run(ops.diagnostics("123456789abc",section="failure_summary",field=field))
    assert get("door_goal_occurrences")["value"]["stage_occurrences"]==0
    whole=get("whole_episode_door_observations")["value"]
    assert whole["final_raw_hinge_at_least_80_deg"]==dict(true_episodes=2,false_episodes=0,
                                                         unknown_episodes=0,known_episodes=2,rate=1.)
    assert whole["native_open_final"]["true_episodes"]==2
    assert whole["angle_statistics"]["maximum_raw_hinge_angle_deg"]["episodes"]==2
    assert whole["angle_statistics"]["final_raw_hinge_angle_deg"]["mean"]==pytest.approx(86.)
    episodes=get("episodes")["items"]
    assert all(ep["success"] is False for ep in episodes)
    assert [ep["whole_episode_door_observation"]["final_raw_hinge_angle_deg"] for ep in episodes]==pytest.approx([83.,89.])
    assert all([s["stage"] for s in ep["stage_outcomes"]]==[nav] for ep in episodes)
