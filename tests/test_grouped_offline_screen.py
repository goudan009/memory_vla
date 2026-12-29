import numpy as np
import pytest

from workbench.artifacts.grouped_offline_screen import (
    decode_groups, dedupe, group_timeline, paired_execution_seed,
    validate_decoder_contract,
)


def timeline(events, coverage=None):
    return {"events": events, "coverage": coverage or {}, "first_observed_event_id": "E0001"}


def event(kind, confidence="observed", severity="error", start=5, end=8):
    return dict(event_id="E0001", kind=kind, category="motion", confidence=confidence,
                severity=severity, start_tick=start, end_tick=end, evidence={})


def test_groups_preserve_observed_candidate_and_anchor_indices():
    result = group_timeline(timeline([
        event("tracking_stall", start=5, end=8),
        event("tracking_lag", confidence="candidate", start=10, end=12),
    ], {"joint_limit": 1}), range(0, 20))
    assert [x["kind"] for x in result["observed"]] == ["tracking_stall"]
    assert result["observed"][0]["before_tick"] == 4
    assert result["observed"][0]["after_tick"] == 9
    assert result["candidate"][0]["confidence"] == "candidate"
    assert any(x["kind"] == "joint_command_limit" for x in result["unknown"])


def test_decode_groups_rejects_nan_but_allows_saturation():
    decoded = {name: np.zeros((16, width), dtype=np.float32) for name, width in {
        "left_arm": 7, "right_arm": 7, "torso": 4}.items()}
    decoded["left_arm"][0, 0] = 1.0
    result = decode_groups(decoded)
    assert result["left_arm"]["saturated_channels"] is None
    assert result["left_arm"]["risk_hints"] == ["saturation_not_measured_from_physical_decode"]
    decoded["torso"][0, 0] = np.nan
    with pytest.raises(ValueError, match="invalid decoded action interface"):
        decode_groups(decoded)


def test_dedupe_is_by_job_and_episode_not_instance_or_seed():
    a = {"dedupe_key": ["job", "native:env01/json/a.json"], "value": 1}
    b = {"dedupe_key": ["job", "native:env01/json/a.json"], "value": 2}
    c = {"dedupe_key": ["job", "native:env02/json/a.json"], "value": 3}
    assert dedupe([a, b, c]) == [a, c]


def test_native_decoder_contract_is_fail_closed_on_identity_or_processor_gap():
    contract = {
        "schema": "gr00t-n1.7-r1pro-native-v1",
        "checkpoint_sha256": "a" * 64,
        "process_input_verified": True,
        "processor_verified": True,
        "state_delta_indices": [0],
        "action_delta_indices": list(range(16)),
        "language_key_count": 1,
        "model_identity_verified": True,
        "action_shape": [1, 16, 23],
        "action_decode": "official_processor_decode_action",
        "relative_reference": "last_observed_state_frame",
    }
    assert validate_decoder_contract(contract, checkpoint_sha256="a" * 64)["schema"].startswith("gr00t")
    with pytest.raises(ValueError, match="checkpoint identity"):
        validate_decoder_contract(contract, checkpoint_sha256="b" * 64)
    with pytest.raises(ValueError, match="processor contract"):
        validate_decoder_contract({**contract, "processor_verified": False}, checkpoint_sha256="a" * 64)


def test_paired_execution_seed_is_stable_and_anchor_specific():
    first = paired_execution_seed("job", "native:episode-a", 10, 0)
    assert first == paired_execution_seed("job", "native:episode-a", 10, 0)
    assert first != paired_execution_seed("job", "native:episode-a", 11, 0)
    assert first != paired_execution_seed("job", "native:episode-b", 10, 0)


# Real wire-journal/NPZ identities, synthetic observations and tiny trajectories;
# no registered live data, model, GPU, browser, or service needed.
def _full_anchor_fixture(tmp_path, *, duplicate_tick=False, duplicate_returned=True):
    import json,csv
    from benchmarks.b1k2026.evaluation import native_diagnostics as nd
    from benchmarks.b1k2026.evaluation.native_diagnostic_client import Journal,_save_replay
    from benchmarks.b1k2026.evaluation.decision_binding import action_signature
    from benchmarks.b1k2026.evaluation.common_motion import MotionRecorder
    from benchmarks.b1k2026.evaluation.progress import native_episode_metrics
    root=tmp_path;output=root/"Output/B1k2026/v0/v02/train001/step020000/eval/task040/eval035"
    output.mkdir(parents=True)
    job_id="0f40fd634783";checkpoint="a"*64;configuration=dict(stride=1,max_samples=2)
    index=root/"Output/research_data";index.mkdir(parents=True)
    with (index/"evaluations.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["job_id","output_rel"]);writer.writeheader();writer.writerow(dict(job_id=job_id,output_rel=str(output.relative_to(root))))
    policy=dict(protocol="b1k2026_websocket",checkpoint_sha256=checkpoint,
        version="V_0_2",method_family="V0",method="self_trained",control_mode="temporal_ensemble",rtc=False,
        language={"text_prompt":"open the door"},checkpoint=dict(physical_action_dim=23,valid_action_steps=16),
        training_identity=dict(run_id="b1k2026__v0__v02__train001",optimizer_step=20000),
        source={"verified_files":{"processor.py":"b"*40}})
    job=dict(job_id=job_id,output=str(output),checkpoint_sha256=checkpoint,
        protocol="b1k2026_websocket",task_id="make_microwave_popcorn",native_diagnostics=configuration,
        policy_identity=dict(policy,port=5000),parallel_environments=[])
    keys=[];metrics=[];requests=[];natives=[]
    for slot in (1,2):
        env=output/f"env0{slot}";(env/"json").mkdir(parents=True)
        job["parallel_environments"].append(dict(output=str(env),serve_spec=dict(policy,port=5000+slot)))
        motion=MotionRecorder(env,301,0);action=np.zeros(23,dtype=np.float32)
        for t in (1,2):motion.record(t,action,np.zeros(28),np.zeros(28))
        motion_receipt=motion.finish(2)
        journal=Journal(env,job_id,"full-i301-r0",1,checkpoint,configuration)
        obs={**{f"cam{i}::rgb":np.full((4,4,3),slot,dtype=np.uint8) for i in range(3)},
             "r::proprio":np.full(61,slot,dtype=np.float32),"r::cam_rel_poses":np.zeros(21,dtype=np.float32)}
        _,request=nd.make_request(obs,dict(journal.identity,tick=0))
        raw=_save_replay(env,request,obs,1024*1024)
        journal._write(dict(event="request",request=request,raw_observation=raw))
        journal._write(dict(event="returned",request_id=request["request_id"],action=action_signature(action)))
        if duplicate_tick and slot==1:
            other=dict(obs);other["r::proprio"]=np.full(61,99,dtype=np.float32)
            _,second=nd.make_request(other,dict(journal.identity,tick=0))
            assert second["request_id"]!=request["request_id"]
            journal._write(dict(event="request",request=second,raw_observation=_save_replay(env,second,other,1024*1024)))
            if duplicate_returned:
                journal._write(dict(event="returned",request_id=second["request_id"],action=action_signature(action)))
        receipt=journal.finish()
        native=dict(instance_id=301,rollout_id=0,steps=2,success=False,
            workbench=dict(valid=True,termination_reason="timeout",common_motion=motion_receipt,native_capture_journal=receipt))
        path=env/"json"/"make_microwave_popcorn_301_0.json";path.write_text(json.dumps(native))
        keys.append(str(path.relative_to(output)));metrics.append(native_episode_metrics(native));requests.append(request);natives.append(native)
    (output/"job.json").write_text(json.dumps(job))
    # Real Workbench terminal archive uses metrics, launch job has neither keys nor rows.
    evaluation=dict(schema="b1k2026-evaluation-v1",benchmark="b1k2026",workbench_job_id=job_id,
        checkpoint_sha256=checkpoint,protocol="b1k2026_websocket",task="make_microwave_popcorn",task_id=40,
        state="complete",native_episode_keys=keys,metrics=metrics)
    (output/"evaluation.json").write_text(json.dumps(evaluation))
    return dict(root=root,output=output,job=job,evaluation=evaluation,keys=keys,requests=requests,natives=natives)


def test_grouped_full_multi_environment_terminal_registry_and_exact_remote_freeze(tmp_path,monkeypatch):
    import json,hashlib
    from workbench.artifacts.grouped_offline_screen import registered_anchor
    from workbench.artifacts.episode_diagnostics import read_grouped_offline
    from workbench.artifacts import episode_query_index
    from benchmarks.b1k2026.grouped_offline_remote import freeze_inputs,verify_remote_inputs
    f=_full_anchor_fixture(tmp_path);request=f["requests"][1];key="native:"+f["keys"][1]
    anchor=registered_anchor(f["root"],f["job"]["job_id"],key,0,request["request_id"])
    assert anchor["row"]["instance_id"]==301 and anchor["replay_root"].name=="env02"
    assert anchor["job"]["policy_identity"]["port"]==5002
    assert anchor["request"]["request_id"]==request["request_id"]
    assert np.all(anchor["replay_fields"]["cam0::rgb"]==2)
    assert anchor["replay_receipt"]["status"]=="exact_wire_observation_only"
    monkeypatch.setattr(episode_query_index,"request_lazy_build",lambda *a:False)
    screen=read_grouped_offline(f["output"],anchor["row"],job_id=f["job"]["job_id"])
    assert screen["available"] and len(screen["exact_observation_receipts"])==1
    assert screen["exact_observation_receipts"][0]["request_id"]==request["request_id"]
    snapshot=tmp_path/"deployments/b1k2026_grouped_inputs/snapshot"
    native=dict(evaluation_job_id=f["job"]["job_id"],episode_key=key,observation_tick=0,
                observation_request_sha256=request["request_id"],repeats=2)
    manifest=freeze_inputs(f["root"],native,snapshot)
    assert manifest["historical_observation"]["request_id"]==request["request_id"]
    assert len(manifest["anchors"])==1 and manifest["repeats"]==2
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.iterdir() if p.is_file()}
    (snapshot/"web_source_manifest.json").write_text(json.dumps({"files":files}))
    class Training:experiment_root=tmp_path
    _,verified=verify_remote_inputs(Training(),dict(native,grouped_input_snapshot=str(snapshot),
        grouped_input_manifest_sha256=manifest["manifest_sha256"]))
    assert verified["anchors"][0]["request_id"]==request["request_id"] and verified["repeats"]==2

    # The frozen source package lives elsewhere than actual experiment data.
    # Prepare must forward the adapter's registered artifact root, not code root.
    from benchmarks.b1k2026.grouped_offline_remote import prepare
    from benchmarks.b1k2026.offline_policy_diagnostic import run_grouped_remote_payload
    from workbench.jobs import benchmarks
    from types import SimpleNamespace
    checkpoint=tmp_path/"checkpoint";checkpoint.mkdir()
    (checkpoint/"checkpoint_manifest.json").write_text("{}")
    monkeypatch.setattr(benchmarks,"local_gpus",lambda:[dict(index=1,free_mb=78000,total_mb=80000)])
    request_remote=dict(native,source_job_id=native["evaluation_job_id"],gpu=1,notes="CPU contract",
        run_id="b1k2026__v0__v02__train001",step=20000,checkpoint_sha256="a"*64,
        checkpoint=str(checkpoint),grouped_input_snapshot=str(snapshot),
        grouped_input_manifest_sha256=manifest["manifest_sha256"])
    manager=SimpleNamespace(root=tmp_path/"code_snapshot",training_adapter=Training())
    plan=prepare(manager,request_remote)
    spec=plan["stages"][0]["spec"]
    assert spec["repository_root"]==str(tmp_path) and spec["repository_root"]!=str(manager.root)
    # Real input manifest verification succeeds; deliberately wrong checkpoint
    # metadata stops before upstream access, torch import or model/GPU loading.
    with pytest.raises(ValueError,match="registered A100 checkpoint identity changed"):
        run_grouped_remote_payload(spec,tmp_path/"unused.json")
    with pytest.raises(ValueError,match="grouped source evaluation identity mismatch"):
        run_grouped_remote_payload(dict(spec,evaluation_job_id="b"*12),tmp_path/"unused.json")


@pytest.mark.parametrize("duplicate_returned",[True,False])
def test_grouped_full_rejects_duplicate_control_tick_even_with_distinct_observations(tmp_path,duplicate_returned):
    from workbench.artifacts.grouped_offline_screen import registered_anchor
    f=_full_anchor_fixture(tmp_path,duplicate_tick=True,duplicate_returned=duplicate_returned)
    req=f["requests"][0]
    with pytest.raises(ValueError,match="ambiguous request control tick"):
        registered_anchor(f["root"],f["job"]["job_id"],"native:"+f["keys"][0],0,req["request_id"])


def test_grouped_full_rejects_sibling_path_checkpoint_and_registry_tampering(tmp_path):
    import json,copy,shutil
    from workbench.artifacts.grouped_offline_screen import registered_anchor
    f=_full_anchor_fixture(tmp_path);req=f["requests"][0];key="native:"+f["keys"][0];job_id=f["job"]["job_id"]
    resolve=lambda:registered_anchor(f["root"],job_id,key,0,req["request_id"])
    with pytest.raises(ValueError,match="request receipt not found"):
        registered_anchor(f["root"],job_id,"native:"+f["keys"][1],0,req["request_id"])
    eval_path=f["output"]/"evaluation.json"
    for bad in (dict(f["evaluation"],workbench_job_id="b"*12),dict(f["evaluation"],checkpoint_sha256="c"*64),
                dict(f["evaluation"],state="running"),dict(f["evaluation"],native_episode_keys=[f["keys"][0]]*2)):
        eval_path.write_text(json.dumps(bad))
        with pytest.raises(ValueError,match="terminal evaluation identity|terminal episode registry"):resolve()
    eval_path.write_text(json.dumps(f["evaluation"]))
    result_path=f["output"]/f["keys"][0]
    result_path.write_text(json.dumps(dict(f["natives"][0],steps=5)))
    with pytest.raises(ValueError,match="full-task result identity"):resolve()
    result_path.write_text(json.dumps(f["natives"][0]))
    copied=copy.deepcopy(f["natives"][0]);receipt=f["natives"][1]["workbench"]["native_capture_journal"]
    copied["workbench"]["native_capture_journal"]=receipt
    # Even if a sibling journal is physically copied to the exact filename,
    # its signed native scope still differs and must not be accepted.
    sibling=f["output"]/"env02"/receipt["relative"];wrong=f["output"]/"env01"/receipt["relative"]
    shutil.copyfile(sibling,wrong);result_path.write_text(json.dumps(copied))
    with pytest.raises(ValueError,match="journal identity mismatch"):resolve()
    result_path.write_text(json.dumps(f["natives"][0]))
    # A valid result cannot be replaced by an unrelated path/symlink.
    result_path.unlink();result_path.symlink_to(f["output"]/f["keys"][1])
    with pytest.raises(ValueError,match="symlink"):resolve()


def test_grouped_full_rejects_missing_npz_and_inconsistent_actual_action(tmp_path):
    import json
    from workbench.artifacts.grouped_offline_screen import registered_anchor
    from benchmarks.b1k2026.evaluation.common_motion import MotionRecorder
    f=_full_anchor_fixture(tmp_path);req=f["requests"][0];key="native:"+f["keys"][0];job_id=f["job"]["job_id"]
    resolve=lambda:registered_anchor(f["root"],job_id,key,0,req["request_id"])
    good=resolve();env=good["replay_root"];npz=env/good["replay_receipt"]["relative"]
    original=npz.read_bytes();npz.write_bytes(original+b"tamper")
    with pytest.raises(ValueError,match="exact raw observation NPZ unavailable"):resolve()
    npz.write_bytes(original)
    motion=MotionRecorder(env,301,0)
    motion.record(1,np.ones(23,dtype=np.float32),np.zeros(28),np.zeros(28))
    motion.record(2,np.zeros(23,dtype=np.float32),np.zeros(28),np.zeros(28))
    native=f["natives"][0];native["workbench"]["common_motion"]=motion.finish(2)
    (f["output"]/f["keys"][0]).write_text(json.dumps(native))
    with pytest.raises(ValueError,match="exact observation tick/request receipt not found"):resolve()


def test_grouped_legacy_full_validity_requires_real_initial_scene_receipt(tmp_path):
    import json
    from workbench.artifacts.grouped_offline_screen import registered_anchor
    f=_full_anchor_fixture(tmp_path);req=f["requests"][0];key="native:"+f["keys"][0];job_id=f["job"]["job_id"]
    result=f["natives"][0];result["workbench"].pop("valid")
    path=f["output"]/f["keys"][0];path.write_text(json.dumps(result))
    check=path.parent.parent/"initial-scene-checks.jsonl"
    check.write_text("\n".join(map(json.dumps,[dict(event="rollout",rollout_id=0,instance_ids=[301]),
        dict(event="initial_scene",rollout_id=0,checks=[dict(instance_id=301,passed=True)])])))
    assert registered_anchor(f["root"],job_id,key,0,req["request_id"])["row"]["valid"] is True
    check.unlink()
    with pytest.raises(ValueError,match="missing or oversized diagnostic file"):
        registered_anchor(f["root"],job_id,key,0,req["request_id"])


def test_grouped_stage_preserves_frozen_terminal_and_exact_replay_identity(tmp_path):
    import json,csv
    from benchmarks.b1k2026.evaluation import native_diagnostics as nd
    from benchmarks.b1k2026.evaluation.native_diagnostic_client import Journal,_save_replay
    from benchmarks.b1k2026.evaluation.decision_binding import action_signature
    from benchmarks.b1k2026.evaluation.stage_artifacts import write_stage_artifact
    from workbench.artifacts.grouped_offline_screen import registered_anchor
    root=tmp_path;output=root/"Output/B1k2026/v0/v02/train001/step020000/eval/task040/eval001";output.mkdir(parents=True)
    job_id="0123456789ab";checkpoint="b"*64;configuration=dict(stride=1,max_samples=2)
    index=root/"Output/research_data";index.mkdir(parents=True)
    with (index/"evaluations.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["job_id","output_rel"]);writer.writeheader();writer.writerow(dict(job_id=job_id,output_rel=str(output.relative_to(root))))
    unit=dict(unit_id="unit",source_episode_id=8180,state_ref="s",execution="independent",seed=42,attempt=1,
              stages=[dict(stage_id="door",occurrence_id="door",goal_ref="goal",prompt="task")])
    plan=dict(protocol="diagnostic-stage-v1",units=[unit])
    result=dict(unit,valid=True,steps=2,attempt_index=1,sequence_success=False,
                stages=[dict(stage_id="door",occurrence_id="door",status="failed",steps=2)])
    write_stage_artifact(output,plan,[result])
    job=dict(job_id=job_id,output=str(output),checkpoint_sha256=checkpoint,stage_protocol="diagnostic-stage-v1",
        stage_plan=plan,protocol="b1k2026_websocket",task_id="make_microwave_popcorn",native_diagnostics=configuration,
        policy_identity=dict(checkpoint_sha256=checkpoint,language=dict(text_prompt="door"),source={"verified_files":{"a":"c"*40}}))
    (output/"job.json").write_text(json.dumps(job))
    journal=Journal(output,job_id,"unit",1,checkpoint,configuration)
    obs={**{f"cam{i}::rgb":np.zeros((4,4,3),dtype=np.uint8) for i in range(3)},
         "r::proprio":np.zeros(61,dtype=np.float32),"r::cam_rel_poses":np.zeros(21,dtype=np.float32)}
    _,req=nd.make_request(obs,dict(journal.identity,tick=0));raw=_save_replay(output,req,obs,1024*1024)
    journal._write(dict(event="request",request=req,raw_observation=raw));action=np.zeros(23,dtype=np.float32)
    journal._write(dict(event="returned",request_id=req["request_id"],action=action_signature(action)))
    receipt=journal.finish();progress=output/"progress";progress.mkdir()
    rows=[dict(event="unit_start",control_tick=0,unit_id="unit",seed=42,attempt=1,checkpoint_sha256=checkpoint)]
    for t in (1,2):rows.extend([dict(event="model_action",control_tick=t-1,action=action.tolist()),
                               dict(event="step",control_tick=t,action=action.tolist())])
    rows.append(dict(event="unit_stop",control_tick=2,paused=False,native_capture_journal=receipt))
    (progress/"unit.jsonl").write_text("\n".join(map(json.dumps,rows)))
    anchor=registered_anchor(root,job_id,"native:unit",0,req["request_id"])
    assert anchor["row"]["valid"] and anchor["replay_root"]==output
    # A planned unit is not a finalized/valid unit without its terminal sidecar.
    (output/"stage_diagnostics.json").unlink()
    with pytest.raises(ValueError,match="terminal stage results unavailable"):
        registered_anchor(root,job_id,"native:unit",0,req["request_id"])
