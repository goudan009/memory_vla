import json
import numpy as np
import pytest
from benchmarks.b1k2026.evaluation.behavior_diagnostics import analyze, write_report, relative_pose

Q=[0,0,0,1]

def trace(tmp_path, *, measured=False, incomplete=False):
    p=tmp_path/"episode.jsonl"
    def state(i):
        s=dict(frame=i,joint_positions=[i*.01,0.],joint_velocities=[i*.1,0.],
            object_poses={"bag":dict(position=[0,0,i*.01],quaternion=Q)},
            truth={"held":i==2,"grasp_unknown":i==1})
        if measured:
            s["grasp_frames"]={"right":dict(frame_id="verified_tcp_v1",
                position=[.1-i*.04,0,i*.01],quaternion=Q)}
        return s
    rows=[dict(event="unit_start",control_tick=0,unit_id="u"),
          dict(event="restored",control_tick=0,physical_state=state(0))]
    for i in (1,2,3):
        action=[i*.01]*23
        rows.extend([dict(event="model_action",control_tick=i-1,action=action),
            dict(event="step",control_tick=i,action=action,physical_state=state(i))])
    if not incomplete: rows.append(dict(event="unit_stop",control_tick=3,paused=False))
    p.write_text("\n".join(map(json.dumps,rows)))
    return p

def quick_video_trace(tmp_path):
    p=tmp_path/"quick-video.jsonl"
    def state(i):
        return dict(frame=i,joint_positions=[i*.01,0.],joint_velocities=[i*.1,0.],
            object_poses={"bag":dict(position=[0,0,i*.01],quaternion=Q)},
            truth={"held":i==2,"grasp_unknown":False})
    rows=[dict(event="unit_start",control_tick=0,unit_id="u",seed=42,
               quick_video=True,trace_stride=3,video_stride=3),
          dict(event="restored",control_tick=0,physical_state=state(0)),
          dict(event="door_goal_readback",control_tick=0,angle_rad=0.0)]
    for i in range(1,8):
        action=[i*.01]*23
        step=dict(event="step",control_tick=i,action=action)
        if i==1 or i%3==0:
            step["physical_state"]=state(i)
        rows.extend([dict(event="model_action",control_tick=i-1,action=action),step])
    rows.append(dict(event="unit_stop",control_tick=7,paused=False))
    p.write_text("\n".join(map(json.dumps,rows)))
    return p

def test_native_state_and_action(tmp_path):
    result=analyze(trace(tmp_path),control_hz=30)
    s=result["summary"]
    assert s["control_steps"]==3 and s["websocket_action_aligned"]
    assert s["websocket_to_step_action_max_abs"]==0
    assert s["bag_max_lift_m"]==pytest.approx(.03)
    assert s["grasp_unknown_samples"]==1
    assert s["ever_held"] is True
    assert s["poststep_held_fraction"]==.5
    assert s["held_longest_confirmed_s"]==pytest.approx(1/30)
    assert s["min_grasp_distance_m"] is None
    assert s["physical_contact_rate"] is None
    assert s["chunk_boundary_jump"] is None
    assert s["joint_acceleration_rms_per_channel"][0]==pytest.approx(3.)
    assert s["joint_jerk_rms_per_channel"][0]==pytest.approx(0.,abs=1e-8)

def test_reference_object_frame(tmp_path):
    ref=dict(schema="task40-grasp-reference-v1",source="successful_train_demos",
        arm="right",frame_id="verified_tcp_v1",position_scale_m=.025,
        angle_scale_rad=.1,object_from_grasp=[dict(position=[0,0,0],quaternion=Q)])
    s=analyze(trace(tmp_path,measured=True),reference=ref)["summary"]
    assert s["first_reference_region_tick"]==2
    assert s["min_grasp_distance_m"]==pytest.approx(.02)
    assert s["ever_in_reference_region"] is True
    assert s["joint_jerk_rms_per_channel"] is None
    ref["frame_id"]="wrong"
    with pytest.raises(ValueError,match="frame identity"): analyze(tmp_path/"episode.jsonl",reference=ref)

def test_incomplete_rejected(tmp_path):
    with pytest.raises(ValueError,match="not finalized"): analyze(trace(tmp_path,incomplete=True))

def test_quick_video_sparse_states_keep_real_ticks_without_interpolation(tmp_path):
    result=analyze(quick_video_trace(tmp_path),control_hz=30)
    s=result["summary"]
    assert s["control_steps"]==7
    assert s["physical_state_sampling"]==dict(mode="sparse",control_steps=7,
        sample_count=4,terminal_sampled=False,quick_video=True,trace_stride=3)
    assert result["curves"]["control_tick"]==[0,1,3,6]
    assert result["curves"]["action_control_tick"]==[1,2,3,4,5,6,7]
    assert result["curves"]["joint_positions"]==[[0,0],[.01,0],[.03,0],[.06,0]]
    assert np.allclose(result["curves"]["joint_velocities"],[[0,0],[.1,0],[.3,0],[.6,0]])
    assert result["curves"]["bag_lift_m"]==pytest.approx([0,.01,.03,.06])
    assert result["curves"]["applied_physical_action"]==[[i*.01]*23 for i in range(1,8)]
    assert s["bag_max_lift_m"]==pytest.approx(.06)
    assert s["bag_final_lift_m"] is None
    assert s["joint_acceleration_rms_per_channel"]==pytest.approx([3,0])
    assert s["joint_jerk_rms_per_channel"] is None
    assert "unsampled physical_state ticks (not interpolated)" in s["missing_fields"]

def test_dense_trace_missing_physical_state_rejected(tmp_path):
    p=quick_video_trace(tmp_path)
    rows=[json.loads(x) for x in p.read_text().splitlines()]
    rows[0].pop("quick_video")
    p.write_text("\n".join(map(json.dumps,rows)))
    with pytest.raises(ValueError,match="missing physical_state"):
        analyze(p)

def test_report_no_overwrite(tmp_path):
    p=tmp_path/"report.json"
    write_report(p,{"value":None})
    with pytest.raises(FileExistsError): write_report(p,{"value":123})
    assert json.loads(p.read_text())=={"value":None}


def test_door_readback_uses_exact_measured_tick_and_rejects_ambiguous_samples(tmp_path):
    p=quick_video_trace(tmp_path)
    rows=[json.loads(x) for x in p.read_text().splitlines()]
    rows[2:-1]=[r for r in rows[2:-1] if r["event"]!="door_goal_readback"]
    for r in rows:
        if r["event"]=="restored" or r["event"]=="step" and "physical_state" in r:
            r["physical_state"]["robot_pose"]={"position":[r["control_tick"],0,0],"quaternion":Q}
    rows[-1:-1]=[dict(event="door_goal_readback",control_tick=t,angle_rad=a)
                  for t,a in [(1,.1),(2,.2),(3,.3),(3,.4),(6,.6),(7,.5)]]
    p.write_text("\n".join(map(json.dumps,rows)))
    result=analyze(p)
    door=result["door_readback"]
    assert door["control_tick"]==[1,2,6,7]
    assert door["angle_rad"]==[.1,.2,.6,.5]
    assert [p["control_tick"] for p in door["paired_states"]]==[1,6]
    assert door["paired_states"][-1]["robot_pose"]["position"]==[6,0,0]
    assert result["summary"]["door_readback"]["last_angle_rad"]==.5
    assert result["summary"]["door_readback"]["paired_state_count"]==2


def test_analyze_reads_one_snapshot(tmp_path,monkeypatch):
    from pathlib import Path
    import hashlib
    path=quick_video_trace(tmp_path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    original=Path.open
    reads=0
    def counted(p,*args,**kwargs):
        nonlocal reads
        if p==path:reads+=1
        return original(p,*args,**kwargs)
    monkeypatch.setattr(Path,"open",counted)
    report=analyze(path,control_hz=30)
    assert report["trace_sha256"]==digest
    assert reads==1
