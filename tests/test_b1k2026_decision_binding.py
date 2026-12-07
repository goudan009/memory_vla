"""Contract tests; synthetic arrays are never reported as real rollout evidence."""
import hashlib
import json

import numpy as np
import pytest

from benchmarks.b1k2026.evaluation.decision_binding import (
    TAG, make_tag, receive_tag, fingerprint, make_receipt,
    validate_execution, action_signature,
)

CHECKPOINT="a"*64


def observation():
    # Native single-environment wire shape, including RGBA and raw state.
    return {**{f"robot::{camera}::rgb":np.zeros((1,8,8,4),dtype=np.uint8)
               for camera in ("head","left","right")},
            "robot::proprio":np.zeros((1,61),dtype=np.float32),
            "robot::cam_rel_poses":np.zeros((1,21),dtype=np.float32)}


def identity(tick=1):
    return dict(job_id="job1",unit_id="unit1",attempt=2,attempt_index=2,
        seed=42,source_episode_id=8187,checkpoint_sha256=CHECKPOINT,
        control_tick=tick)


def test_round_trip_and_no_model_metadata():
    obs=observation()
    wire,req=make_tag(obs,identity())
    assert TAG not in obs and TAG in wire
    decoded,recovered=receive_tag({k:v.copy() for k,v in wire.items()},
                                  checkpoint_sha256=CHECKPOINT)
    assert recovered==req and set(decoded)==set(obs)
    assert all(np.array_equal(decoded[k],v) for k,v in obs.items())
    assert make_tag(dict(reversed(list(obs.items()))),identity())[1]==req
    assert make_tag(obs,identity(2))[1]["request_id"]!=req["request_id"]
    with pytest.raises(ValueError,match="different checkpoint"):
        receive_tag(wire,checkpoint_sha256="b"*64)


@pytest.mark.parametrize("key",["robot::head::rgb","robot::proprio","robot::cam_rel_poses"])
def test_any_actual_buffer_change_rejected(key):
    wire,_=make_tag(observation(),identity())
    wire[key]=wire[key].copy()
    wire[key].flat[0]=1
    with pytest.raises(ValueError,match="observation or request"):
        receive_tag(wire,checkpoint_sha256=CHECKPOINT)


def test_shape_dtype_and_missing_camera_rejected():
    obs=observation()
    first=fingerprint(obs)
    obs["robot::proprio"]=obs["robot::proprio"].astype(np.float64)
    assert fingerprint(obs)!=first
    obs["robot::proprio"]=obs["robot::proprio"].reshape(61)
    assert fingerprint(obs)!=first
    obs.pop("robot::left::rgb")
    with pytest.raises(ValueError,match="three-camera"):
        fingerprint(obs)


def fixture(tmp_path):
    _,req=make_tag(observation(),identity())
    action=np.linspace(-.4,.5,23,dtype=np.float64)
    client=action.astype(np.float32).tolist()
    cap=tmp_path/"capture.npz"
    np.savez_compressed(cap,metadata_json=np.asarray(json.dumps({
        "schema":"b1k2026-spatial-diagnostics-v1",
        "identity":{"checkpoint_sha256":CHECKPOINT,"unit_id":"unit1",
                    "decision_id":req["request_id"],
                    "observation_sha256":req["observation_sha256"]}})))
    receipt=make_receipt(req,action,hashlib.sha256(cap.read_bytes()).hexdigest(),
                         connection_id="conn1")
    terminal=dict(valid=True,unit_id="unit1",attempt=2,attempt_index=2,
        seed=42,source_episode_id=8187,steps=2)
    rows=[
        dict(event="unit_start",control_tick=0,unit_id="unit1",
             checkpoint_sha256=CHECKPOINT,seed=42,attempt=2),
        dict(event="restored",control_tick=0),
        dict(event="model_action",control_tick=0,action=client),
        dict(event="step",control_tick=1,action=client),
        dict(event="decision_observation",control_tick=1,request=req),
        dict(event="model_action",control_tick=1,action=client),
        dict(event="step",control_tick=2,action=client),
        dict(event="unit_stop",control_tick=2,paused=False)]
    trace=tmp_path/"trace.jsonl"
    def write():
        trace.write_text("\n".join(json.dumps(r) for r in rows)+"\n")
    write()
    def verify():
        return validate_execution(receipt,trace,terminal,job_id="job1",
            checkpoint_sha256=CHECKPOINT,capture_path=cap)
    return receipt,terminal,rows,cap,write,verify


def test_real_contract_needs_pre_observation_and_post_step(tmp_path):
    receipt,terminal,rows,cap,write,verify=fixture(tmp_path)
    assert verify()["request_id"]==receipt["request"]["request_id"]
    assert action_signature(np.asarray(rows[5]["action"],np.float32))==receipt["returned_action"]
    rows.pop(4);write()
    with pytest.raises(ValueError,match="independent decision_observation"):
        verify()


def test_wrong_attempt_or_action_rejected(tmp_path):
    receipt,terminal,rows,cap,write,verify=fixture(tmp_path)
    terminal["attempt_index"]=1
    with pytest.raises(ValueError,match="terminal attempt"):
        verify()
    terminal["attempt_index"]=2
    rows[6]["action"]=list(rows[6]["action"]);rows[6]["action"][0]=1.;write()
    with pytest.raises(ValueError,match="executed action"):
        verify()


def test_capture_internal_identity_checked(tmp_path):
    receipt,terminal,rows,cap,write,verify=fixture(tmp_path)
    np.savez_compressed(cap,metadata_json=np.asarray(json.dumps({
        "schema":"b1k2026-spatial-diagnostics-v1","identity":{"unit_id":"other"}})))
    with pytest.raises(ValueError,match="capture content mismatch"):
        verify()
    receipt["capture_sha256"]=hashlib.sha256(cap.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match="capture internal identity"):
        verify()


def test_paused_and_out_of_range_rejected(tmp_path):
    receipt,terminal,rows,cap,write,verify=fixture(tmp_path)
    rows[-1]["paused"]=True;write()
    with pytest.raises(ValueError,match="finalized attempt"):
        verify()
    rows[-1]["paused"]=False;write()
    terminal["steps"]=1
    with pytest.raises(ValueError,match="not executed"):
        verify()
