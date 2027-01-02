"""CPU only: real Task40 CLI, workbench planner, MCP preview/start and per-step ACK code."""
import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmarks.b1k2026.task40_controls import GRIPPER, K16, cli_flags, controls, validate_request

T = "make_microwave_popcorn"


@pytest.fixture
def route(tmp_path, monkeypatch):
    from test_v12_workbench_route import LaunchManager, _training_checkpoint, c
    from benchmarks.b1k2026.inference.workbench import NativeInferenceManager
    manager = LaunchManager(tmp_path, log_root=tmp_path/"logs")
    upstream, behavior, official = (tmp_path / s for s in ("upstream", "behavior", "official"))
    for path in (upstream, behavior, official):
        path.mkdir()
    python = tmp_path / "python"
    python.touch()
    checkpoint = tmp_path / "Output/B1k2026/v0/v00/train001/step000004/checkpoint"
    checkpoint.mkdir(parents=True)
    identity = _training_checkpoint(checkpoint)
    (checkpoint.parent.parent/"job.json").write_text(json.dumps(dict(
        run_id=identity["run_id"], data_manifest_sha256=identity["data_manifest_sha256"], request={})))
    monkeypatch.setattr(c, "inspect_upstream", lambda root: dict(root=str(root), revision=c.FORK_REVISION))
    monkeypatch.setattr(manager, "_v12_config", lambda: dict(
        python=python, upstream=upstream, behavior_python=python, behavior_root=behavior,
        checkpoint=official, checkpoint_sha256=identity["checkpoint_sha256"]))
    monkeypatch.setattr(manager, "_stage_gpu_preflight", lambda *a: dict(free_mb=35000))
    inf = NativeInferenceManager(manager)
    monkeypatch.setattr(inf, "_gpus", lambda: [dict(index=1)])
    ireq = dict(task=T, checkpoint=str(checkpoint), source_dir=str(upstream),
                python_path=str(python), gpu_index=1, port=8044, lifecycle="temporary")
    req = dict(task=T, version="V_0_0", benchmark="b1k2026", protocol=c.B1K2026,
               model_role="self_trained", checkpoint=str(checkpoint), checkpoint_sha256=identity["checkpoint_sha256"],
               instance=0, rollouts=1, seed=41, attempt=1, gpu_index=1, engineering_only=True,
               policy_host="127.0.0.1", policy_port=8044, use_existing_policy=True, native_diagnostics=False,
               notes="CPU contract fixture", record_video=True)
    return manager, inf, ireq, req


@pytest.mark.parametrize("opts", [{}, {GRIPPER:0,K16:False}, {GRIPPER:2}, {GRIPPER:3},
                                 {K16:True}, {GRIPPER:2,K16:True}, {GRIPPER:3,K16:True}])
def test_preview_matrix_and_default_argv(route, opts):
    from benchmarks.b1k2026.evaluation.runner import evaluator_command
    from benchmarks.b1k2026.evaluation.evaluator import parse_wrapper_args
    from workbench.mcp.job_control import _request_config, _preview_digest
    manager, inf, ireq, req = route
    expected = controls(opts)
    ip = inf.prepare(dict(ireq, **opts), check_port=False)
    spec = ip["serve_spec"]
    assert controls(spec) == expected
    assert _preview_digest("inference", _request_config("inference", dict(ireq, **opts)), ip)
    manager.policy_resolver = lambda *a: dict(spec,pid=42,start_ticks="123",state="ready",serve_spec=spec)
    plan = manager.prepare(dict(req, **opts))["plan"]
    assert _preview_digest("evaluation", _request_config("evaluation",dict(req,**opts)), dict(plan=plan))
    assert plan.get("task40_controls") == expected
    assert controls(plan["policy_identity"]) == controls(plan["evaluator"]) == expected
    selected, upstream = parse_wrapper_args(evaluator_command(plan["evaluator"])[2:])
    assert controls(vars(selected)) == expected
    assert "--task-name" in upstream
    for flag in ("--task40-gripper-open-confirm-ticks","--task40-k16-ack"):
        assert (flag in ip["argv"]) == (flag in cli_flags(expected))
    k16 = opts.get(K16, False)
    assert spec["control_mode"] == ("receeding_horizon" if k16 else "temporal_ensemble")
    assert spec.get("execution_steps") == (16 if k16 else None)
    if expected:
        assert plan["engineering_only"] is True and plan["research_denominator_eligible"] is False
        assert "--native-diagnostic-output" not in ip["argv"]
    else:
        assert ip == inf.prepare(ireq, check_port=False)
        assert all(k not in spec and k not in plan["evaluator"] for k in (GRIPPER, K16))
        assert "task40_controls" not in plan


@pytest.mark.parametrize("wb_mode",["off","v1"])
def test_combined_mcp_submission_and_archived_receipt(route, tmp_path, monkeypatch, wb_mode):
    import subprocess
    from test_mcp_job_control import Fake
    manager, inf, ireq, req = route
    selected = {GRIPPER:3, K16:True}
    spec = inf.prepare(dict(ireq, **selected), check_port=False)["serve_spec"]
    if wb_mode == "v1":
        selected = dict(selected, task40_wb_avoidance=wb_mode)
    service = dict(spec,pid=42,start_ticks="123",state="ready",serve_spec=spec)
    manager.policy_resolver = lambda *a:service
    fake = Fake()
    fake.rows["inference"] = [dict(service, host=req["policy_host"], port=req["policy_port"])]
    def post(kind, action, payload, **_):
        payload = {k:v for k,v in payload.items() if k != "device"}
        return manager.prepare(payload) if action == "preview" else manager.start(payload)
    fake._post = AsyncMock(side_effect=post)
    monkeypatch.setattr("benchmarks.b1k2026.evaluation.auto_evaluation.local_gpus",
                        lambda:[dict(index=1,used_mb=1000,total_mb=48000)])
    monkeypatch.setattr(manager,"_process_start", lambda pid:"1")
    original_popen = subprocess.Popen
    def cpu_stub(argv, *args, **kwargs):
        if kwargs.get("start_new_session") is True:
            assert "--eval-spec" in argv and "--serve-spec" in argv
            return SimpleNamespace(pid=424242424, poll=lambda:None)
        if Path(str(argv[0])).name=="nvidia-smi":
            raise FileNotFoundError("CPU fixture")
        assert Path(str(argv[0])).name=="git"
        return original_popen(argv,*args,**kwargs)
    monkeypatch.setattr(subprocess,"Popen",cpu_stub)
    async def submit():
        r = dict(req, **selected)
        preview = await fake.preview("evaluation", r)
        return await fake.start("evaluation",r,preview["preview_sha256"],submission_request_id="full-controls")
    result = asyncio.run(submit())
    assert result["status"] == "submitted" and result["native_receipt"]["task40_controls"] == selected
    [artifact] = list(tmp_path.rglob("evaluation.json"))
    assert json.loads(artifact.read_text())["task40_controls"] == selected
    assert manager._native_status_isolated(manager.jobs[-1],catalog=True)["task40_controls"] == selected
    with pytest.raises(ValueError, match="mismatch"):
        manager.prepare(req)
    with pytest.raises(ValueError, match="one-shot"):
        monkeypatch.setattr(manager, "native_run",lambda *a:(tmp_path,dict(task40_controls=selected)))
        manager._native_resume(dict(resume_from="fixture"))


@pytest.mark.parametrize("overrides", [{GRIPPER:1},{GRIPPER:True},{GRIPPER:2.0},{GRIPPER:"2"},{GRIPPER:4},
                                      {K16:1},{K16:"false"},{K16:None}])
def test_both_public_mcp_apis_reject_invalid_types(overrides):
    from workbench.mcp.job_control import _request_config
    from workbench.mcp.workbench_client import WorkbenchError
    for kind in ("inference","evaluation"):
        with pytest.raises(WorkbenchError):
            _request_config(kind, dict(task=T, **overrides))


@pytest.mark.parametrize("bad", [dict(task="turning_on_radio"),dict(engineering_only=False),
    dict(use_existing_policy=False),dict(model_role="official"),dict(behavior_seed=42),dict(action_mux={}),
    dict(execution_steps=16),dict(stage_selection={}),dict(native_diagnostics=True),dict(language_mode="skill")])
def test_reject_mixed_or_ineligible_eval(bad):
    r=dict(task=T,protocol="b1k2026_websocket",model_role="self_trained",engineering_only=True,
           use_existing_policy=True,task40_k16_ack=True)
    with pytest.raises(ValueError):
        validate_request("evaluation",r|bad)


@pytest.mark.parametrize("cmd", ["infer","eval"])
def test_workbench_cli_forwards_flags_and_rejects_duplicates(tmp_path,monkeypatch,cmd):
    path = Path(__file__).resolve().parents[1]/"workbench-cli/memory_workbench.py"
    loader = importlib.util.spec_from_file_location("task40_cli",path)
    mod = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(mod)
    f=tmp_path/"req.json"
    f.write_text("{}")
    args=mod.parser_for_cli().parse_args([cmd,"preview","-f",str(f),"--task40-k16-ack",
                                         "--task40-gripper-open-confirm-ticks","3"])
    monkeypatch.setattr(mod,"request_json",lambda base,route,t,payload:payload)
    assert controls(mod.task_request(args,"http://unused")) == {GRIPPER:3,K16:True}
    f.write_text(json.dumps({GRIPPER:2}))
    with pytest.raises(ValueError,match="CLI"):
        mod.task_request(args,"http://unused")


@pytest.mark.parametrize("n,k16,fault", [(2,False,None),(3,False,None),(0,True,None),
    (2,True,None),(3,True,None),(3,True,"apply"),(3,True,"ack"),(3,True,"reply")])
def test_applied_action_sequence_through_full_ack_client(tmp_path, monkeypatch, n, k16, fault):
    _applied_sequence(tmp_path, monkeypatch,n,k16,fault)


def test_ten_independent_grasp_k16_receipts(tmp_path, monkeypatch):
    _applied_sequence(tmp_path,monkeypatch,0,True,None,independent=True)


@pytest.mark.parametrize("fault",[None,"apply","ack","reply"])
def test_client_changed_actions_are_journaled_and_never_replayed(tmp_path,monkeypatch,fault):
    _applied_sequence(tmp_path,monkeypatch,0,True,fault,changed=True)


def _applied_sequence(tmp_path, monkeypatch, n, k16, fault, *, independent=False, changed=False):
    """Actual #118/#143 on opposite ends of a CPU-only in-memory transport."""
    import sys
    import msgpack
    import numpy as np
    import torch
    from benchmarks.b1k2026.inference.action_chunk import install_action_chunk
    from benchmarks.b1k2026.inference.action_safety import install_action_safety_gate
    from benchmarks.b1k2026.inference.stage_chunk_ack import (
        StageChunkAck, install_stage_chunk_ack_client, install_full_task_filter, capture_final)
    selected = {GRIPPER:n,K16:k16}
    steps = 16 if k16 else 1
    ack = StageChunkAck(steps, full_controls=selected)
    calls = {"plans":0,"native_te":0,"applied":0}
    def raw(t):
        a = np.zeros(23, dtype=np.float64)
        a[0] = (t+1)/7  # native float64 -> evaluator's float32
        a[7] = 99       # require the actual post-safety action, not pre-clamp model output
        a[14] = 1 if t in (1,3,4,5,15,16,17) else -1  # crosses K16 boundary
        a[22] = 1 if t in (1,5,6,7,14,15,16) else -1
        return a
    def native_act(obs):
        t = calls["native_te"]
        calls["native_te"] += 1
        return torch.from_numpy(raw(t))
    def get_action(obs):
        start = calls["plans"]*16
        calls["plans"] += 1
        return {"action":np.stack([raw(t) for t in range(start,start+16)])[None,...]},None
    wrapper=SimpleNamespace(act=native_act,reset=lambda:None,process_input=lambda obs:(obs,1),
                            policy=SimpleNamespace(get_action=get_action),robot_obs={"name":"r"},
                            robot={"action":SimpleNamespace(modality_keys=["action"])})
    if k16:
        install_action_chunk(wrapper,steps,ack)
    install_full_task_filter(wrapper,ack,k16=k16)
    install_action_safety_gate(wrapper)
    capture_final(wrapper,ack)
    class Socket:
        def __init__(self):
            self.queue = []
        def recv(self):
            return self.queue.pop(0)
        def send(self,payload):
            receipt=msgpack.unpackb(payload,raw=False)["stage_chunk_applied"]
            assert calls["applied"] == receipt["tick"] # ACK only after native apply
            if fault == "ack" and receipt["tick"] == 16:
                raise ConnectionError("injected missing ACK")
            committed = ack.commit(receipt)
            if fault == "reply" and receipt["tick"] == 16:
                raise ConnectionError("injected lost commit reply")
            self.queue.append(msgpack.packb(dict(stage_chunk_committed=committed)))
    class Client:
        def __init__(self):
            self._server_metadata=dict(stage_chunk_ack_required=True,execution_steps=steps,task40_controls=selected)
            self._ws=Socket()
            self._packer=SimpleNamespace(pack=msgpack.packb)
        def act(self,obs):
            final=wrapper.act(obs)
            wire=dict(ack.pending)
            self._ws.socket.queue.append(msgpack.packb(dict(action=wire["a_final"],stage_chunk=wire)))
            ack.sent=True
            self._ws.recv()
            return final.float()
    monkeypatch.setattr(sys.modules[__name__],"unpackb",lambda b:msgpack.unpackb(b,raw=False),raising=False)
    policy=SimpleNamespace(policy=Client(),reset=wrapper.reset)
    sent=[]
    def physical_apply(actions,indices):
        if fault == "apply" and calls["applied"] == 15:
            raise RuntimeError("injected apply failure")
        sent.append(actions[0].clone())
        calls["applied"] += 1
    env=SimpleNamespace(policy=policy,_apply_actions=physical_apply)
    unit={"unit_id":"8180_r0"}
    control_tick=[0]
    def client_transform(actions):
        physical = actions.clone()
        physical[0,1] += .125
        return physical
    terminal=install_stage_chunk_ack_client(env,tmp_path,lambda:unit,lambda:control_tick[0],steps,
        full_controls=selected,independent=independent,client_transform=client_transform if changed else None)
    obs={"r::proprio":np.zeros(61)}
    if independent:
        for repeat in range(10):
            policy.reset()
            control_tick[0] = 0
            unit["unit_id"] = "task040_1967bff4ce71-r%03d" % (repeat+1)
            for tick in range(18):
                env._apply_actions(policy.forward(obs).unsqueeze(0),[0])
                control_tick[0] += 1
            receipt = terminal(unit)
            assert receipt["complete"] and receipt["ack_count"] == receipt["native_applied_count"] == 18
            assert receipt["cache_epochs"] == [repeat+1]
            assert (tmp_path/"stage_chunk_applied"/(unit["unit_id"]+".jsonl")).is_file()
        assert calls["applied"] == 180 and len(list((tmp_path/"stage_chunk_applied").glob("*.jsonl"))) == 10
        return
    for t in range(18):
        a=policy.forward(obs)
        with pytest.raises(RuntimeError,match="registered"):
            policy.forward(obs)
        assert a[7] < 2 and abs(a[0].item()-(t+1)/7) < 1e-5
        if fault and t == 15:
            # First left-open request; guard + authoritative gate precede ACK.
            if n:
                assert a[14] < 0 and ack.gripper._open_streak.get("left_gripper",0) == 0
            with pytest.raises((RuntimeError,ConnectionError),match="injected"):
                env._apply_actions(a.unsqueeze(0),[0])
            with pytest.raises(RuntimeError,match="replay"):
                env._apply_actions(a.unsqueeze(0),[0])
            with pytest.raises(RuntimeError,match="registered"):
                policy.forward(obs)
            with pytest.raises(RuntimeError,match="unacknowledged"):
                policy.reset()
            # If the server already accepted the ACK but its reply was lost,
            # it advances once; the evaluator must still fail, not count/replay.
            assert ack.tick == (16 if fault == "reply" else 15)
            if n:
                assert ack.gripper._open_streak.get("left_gripper",0) == int(fault == "reply")
            report = terminal(unit)
            assert report["native_applied_count"] == calls["applied"] == (15 if fault == "apply" else 16)
            assert report["ack_count"] == 15 and report["complete"] is False
            return
        env._apply_actions(a.unsqueeze(0),[0])
        control_tick[0]+=1
    assert (calls["plans"],calls["native_te"]) == ((2,0) if k16 else (0,18))
    assert [i for i,a in enumerate(sent) if a[14]>0] == ({0:[1,3,4,5,15,16,17],2:[4,5,16,17],3:[5,17]}[n])
    assert [i for i,a in enumerate(sent) if a[22]>0] == ({0:[1,5,6,7,14,15,16],2:[6,7,15,16],3:[7,16]}[n])
    report=terminal(unit)
    assert report["complete"] and report["native_applied_count"]==report["ack_count"]==18
    assert report["cache_epochs"]==[0]
    journal=tmp_path/"task40_control_applied/8180_r0.jsonl"
    rows=[json.loads(line) for line in journal.read_text().splitlines()]
    assert [r["chunk_index"] for r in rows]==[t%steps for t in range(18)]
    if changed:
        assert all(row["a_applied"]==a.tolist() and a[1]==row["a_final"][1]+.125
                   for row,a in zip(rows,sent))
    rows[5]["a_applied"][1]=1.
    journal.write_text("".join(json.dumps(r)+"\n" for r in rows))
    assert not terminal(unit)["complete"]
    policy.reset()
    assert ack.epoch==1 and ack.pending is None
    policy.policy._server_metadata["task40_controls"]={GRIPPER:0,K16:False}
    with pytest.raises(RuntimeError,match="capability"):
        policy.forward(obs)


@pytest.mark.parametrize("selected", [{GRIPPER:2},{K16:True},{GRIPPER:3,K16:True}])
def test_aa_negative_control_stays_disjoint(selected):
    from test_task40_aa_prefix import service_spec
    from benchmarks.b1k2026.evaluation.runner import policy_command
    aa = service_spec()
    assert policy_command(aa | {GRIPPER:0,K16:False}) == policy_command(aa)
    with pytest.raises(ValueError,match="incompatible"):
        policy_command(aa | selected)


@pytest.mark.parametrize("wb",[False,True])
def test_paired_public_ten_scene_allocation_and_settings_in_all_children(route,wb):
    from workbench.mcp.job_control import _preview_digest, _request_config
    from workbench.mcp.workbench_client import WorkbenchError
    manager, inf, ireq, req = route
    opts={K16:True,GRIPPER:2}
    spec=inf.prepare(ireq|opts,check_port=False)["serve_spec"]
    service=dict(spec,host=req["policy_host"],port=req["policy_port"],pid=42,start_ticks="123",
                 state="ready",serve_spec=spec)
    manager.policy_resolver=lambda *args:service
    endpoint=dict(host=req["policy_host"],port=req["policy_port"])
    if wb:
        opts = dict(opts,task40_wb_avoidance="v1")
    req.update(instances=[0,1,2,3], environment_rollouts=[3,3,2,2],environment_gpus=[1,1,0,0],
               rollouts=3,policy_endpoints=[endpoint]*4,paired_instance_seeds={str(i):i+100 for i in range(301,311)},**opts)
    plan=manager.prepare(req)["plan"]
    assert _preview_digest("evaluation",_request_config("evaluation",req),dict(plan=plan))
    assert plan["rollouts"]==10 and plan["research_denominator_eligible"] is False
    assert [c["eval_spec"]["num_rollouts"] for c in plan["parallel_environments"]]==[3,3,2,2]
    assert all(controls(c["serve_spec"])=={K16:True,GRIPPER:2}
               and controls(c["eval_spec"])==opts for c in plan["parallel_environments"])
    if wb:
        plan["parallel_environments"][1]["eval_spec"].pop("task40_wb_avoidance")
        with pytest.raises(WorkbenchError,match="worker"):
            _preview_digest("evaluation",_request_config("evaluation",req),dict(plan=plan))
    with pytest.raises(WorkbenchError):
        _request_config("evaluation",dict(req,environment_rollouts=[3,3,3,1]))
