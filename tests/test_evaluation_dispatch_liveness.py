"""Regression coverage for evaluation queue liveness and resource ownership."""
from types import SimpleNamespace
import pytest
from benchmarks.b1k2026.evaluation import auto_evaluation as adapter
from benchmarks.b1k2026.inference.sessions import check_capacity
from workbench.jobs.auto_evaluation import reserve_pipeline_resources
from workbench.jobs.evaluation_pipeline import EvaluationPipeline


def policy(pid=11, port=5580):
    return dict(host="a100", port=port, pid=pid, start_ticks=100,
                session_isolation="connection-v1")


def test_paused_and_recycled_ports_do_not_consume_sessions():
    current = policy()
    records = [
        dict(state="paused", policy_identities=[current] * 4),
        dict(state="running", policy_identities=[policy(pid=9)] * 4),
    ]
    check_capacity([current] * 4, records)
    records.append(dict(state="running", policy_identity=current))
    with pytest.raises(ValueError):
        check_capacity([current] * 4, records)


def test_interrupted_pipeline_does_not_reserve_sim_gpu():
    catalog = dict(startup_sim_gpus=set(), startup_inference_gpus=set(), startup_ports=set())
    pipeline = dict(state="submitted", evaluation_id="old", request=dict(
        device="local", evaluation=dict(gpu_index=0)))
    reserve_pipeline_resources(catalog, [pipeline], [dict(id="old", state="interrupted")])
    assert catalog["startup_sim_gpus"] == set()
    reserve_pipeline_resources(catalog, [pipeline], [dict(id="old", state="running")])
    assert catalog["startup_sim_gpus"] == set()


def test_reaper_only_protects_exact_paused_service():
    current = policy()
    assert EvaluationPipeline._evaluation_blocks_service(
        dict(state="paused", policy_identity=current), current)
    assert not EvaluationPipeline._evaluation_blocks_service(
        dict(state="paused", policy_identity=policy(pid=9)), current)
    assert not EvaluationPipeline._evaluation_blocks_service(
        dict(state="paused", kind="b1k2026_websocket"), current)
    assert EvaluationPipeline._evaluation_blocks_service(
        dict(state="running", kind="b1k2026_websocket"), current)


def setup_adapter(monkeypatch, tmp_path):
    monkeypatch.setattr(adapter, "local_gpus", lambda: [
        dict(index=0, total_mb=49140, used_mb=936)])
    service = dict(policy(), state="ready", gpu_index=1, checkpoint="/weight",
                   checkpoint_sha256="sha", task_name="make_microwave_popcorn",
                   language=dict(mode="task_description"), argv=["/python"],
                   serve_spec=dict(source=dict(root="/source"),
                                   session_isolation="connection-v1"))
    inference = SimpleNamespace(snapshot=lambda: [service])
    a = adapter.B1K2026AutoAdapter(tmp_path, None, inference, None)
    plan = dict(run="r", config=dict(scope="full", episodes=10, seed=42,
                                    diagnostic_mode="video", inference_gpus=[1, 2]))
    job = dict(id="r", version="V_0_0")
    ckpt = dict(tasks=[40], training_scope=dict(kind="full"), path="/weight",
                checkpoint_sha256="sha", language_mode="task_description", optimizer_step=20000)
    catalog = dict(host="a100", source_dir="/source", python_path="/python",
                   training_jobs=[], gpus=[dict(index=1,total_mb=81920,used_mb=20000),
                                           dict(index=2,total_mb=81920,used_mb=0)])
    return a, plan, job, ckpt, catalog, service


def test_idle_sim_and_paused_history_reuse_ready_policy(monkeypatch, tmp_path):
    a, plan, job, ckpt, catalog, service = setup_adapter(monkeypatch, tmp_path)
    request = a.request(plan, job, ckpt, catalog, [
        dict(state="paused", gpus=[0], policy_identities=[service] * 4)])
    assert request["inference"] is None
    assert request["evaluation"]["gpu_index"] == 0
    assert request["evaluation"]["policy_port"] == 5580


def test_busy_policy_does_not_block_free_inference_gpu(monkeypatch, tmp_path):
    a, plan, job, ckpt, catalog, service = setup_adapter(monkeypatch, tmp_path)
    request = a.request(plan, job, ckpt, catalog, [
        dict(state="running", gpus=[1], policy_identities=[service] * 3)])
    assert request["inference"]["gpu_index"] == 2
    assert request["inference"]["port"] != 5580


def test_other_host_gpu_zero_does_not_reserve_local_gpu(monkeypatch, tmp_path):
    a, plan, job, ckpt, catalog, service = setup_adapter(monkeypatch, tmp_path)
    request = a.request(plan, job, ckpt, catalog, [
        dict(state="running", device="a6000", gpus=[0])])
    assert request["evaluation"]["gpu_index"] == 0


def test_no_sim_reports_specific_wait(monkeypatch, tmp_path):
    a, plan, job, ckpt, catalog, _ = setup_adapter(monkeypatch, tmp_path)
    monkeypatch.setattr(adapter, "local_gpus", lambda: [dict(index=0, total_mb=49140, used_mb=46*1024)])
    assert a.request(plan, job, ckpt, catalog, [dict(state="running", gpus=[0])]) is None
    assert "仿真 GPU" in catalog["dispatch_wait_reason"]
