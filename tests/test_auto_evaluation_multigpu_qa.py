"""Independent CPU acceptance for automatic Task40 multi-GPU dispatch."""
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.b1k2026.evaluation.auto_evaluation import (
    B1K2026AutoAdapter,
    choose_simulation_layout,
    matching_result,
)


@pytest.fixture
def native(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation/scripts"))
    from groot_web_launch import LaunchManager
    import benchmarks.b1k2026.contracts as contracts
    from test_v12_workbench_route import _fixture_checkpoint, c

    manager = LaunchManager(tmp_path, log_root=tmp_path / "logs")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    _fixture_checkpoint(checkpoint)
    upstream = tmp_path / "upstream"; upstream.mkdir()
    behavior = tmp_path / "behavior"; behavior.mkdir()
    python = tmp_path / "python"; python.touch()
    config = dict(python=python, upstream=upstream, behavior_python=python,
                  behavior_root=behavior, checkpoint=checkpoint,
                  checkpoint_sha256=c.checkpoint_digest(checkpoint))
    monkeypatch.setattr(contracts, "inspect_upstream",
                        lambda root: dict(root=str(root), revision=contracts.FORK_REVISION))
    monkeypatch.setattr(manager, "_v12_config", lambda: config)
    return manager, dict(version="V_0_0", benchmark="b1k2026", protocol=c.B1K2026,
        task="turning_on_radio", instance=3, seed=42, notes="QA fixture",
        record_video=True, video_steps_per_render=48, rollouts=3)


def gpu(index, used_gib=1, total_gib=48):
    return dict(index=index, total_mb=total_gib * 1024, used_mb=used_gib * 1024)


def test_default_layout_and_each_resource_degradation():
    assert choose_simulation_layout([gpu(0), gpu(1)], set(), 10) == [0, 0, 1, 1]
    assert choose_simulation_layout([gpu(0), gpu(1)], {0}, 10) == [1, 1]
    assert choose_simulation_layout([gpu(0, 22), gpu(1, 22)], set(), 10) == [0, 1]
    assert choose_simulation_layout([gpu(0, 22), gpu(1, 36)], set(), 10) == [0]
    assert choose_simulation_layout([gpu(0), gpu(1)], {0, 1}, 10) is None


def test_pinned_three_and_recovery_remain_single_card():
    devices = [gpu(0), gpu(1)]
    assert choose_simulation_layout(devices, set(), 10, single_card=True) == [0, 0]
    assert choose_simulation_layout([devices[0]], set(), 10, single_card=True) == [0, 0]
    assert choose_simulation_layout(devices, set(), 10, single_card=True,
                                    environment_count=3) == [0, 0, 0]
    assert choose_simulation_layout([gpu(0, 8), gpu(1, 8)], set(), 10,
                                    single_card=True, environment_count=3) is None


def _adapter_request(episodes=10, *, reservations=None, monkeypatch=None):
    run = "b1k2026__v0__v00__train011"
    sha = "a" * 64
    output = "/test/Output/B1k2026/v0/v00/train011"
    job = dict(id=run, output=output, version="V_0_0", state="complete",
               worker_alive=False, training_scope={"kind": "full", "task_ids": [40]})
    checkpoint = dict(path=f"{output}/step020000/checkpoint", model_role="self_trained",
                      checkpoint_sha256=sha, tasks=[40], language_mode="task_description",
                      version="V_0_0", run_id=run, optimizer_step=20000,
                      training_scope={"kind": "full", "task_ids": [40]})
    plan = dict(run=run, config=dict(steps=[20000], episodes=episodes, scope="full",
                                    seed=42, diagnostic_mode="vision"),
                items={"20000": {}})
    catalog = dict(host="127.0.0.1", source_dir="/source", python_path="/python",
                   gpus=[gpu(2, 1), gpu(3, 1)], training_jobs=[job],
                   startup_sim_gpus=set(), startup_inference_gpus=set(), startup_ports=set())
    if reservations:
        catalog.update(reservations)
    adapter = B1K2026AutoAdapter(Path("/tmp"), SimpleNamespace(),
        SimpleNamespace(snapshot=lambda: []), SimpleNamespace())
    if monkeypatch is not None:
        monkeypatch.setattr("benchmarks.b1k2026.evaluation.auto_evaluation.local_gpus",
                            lambda: [gpu(0), gpu(1)])
    return adapter, plan, job, checkpoint, catalog


def test_ten_episode_request_carries_four_workers_and_exact_paired_map(monkeypatch):
    from benchmarks.b1k2026.evaluation.full_scene_protocol import (
        paired_rollout_seed, rollout_instances,
    )

    adapter, plan, job, checkpoint, catalog = _adapter_request(monkeypatch=monkeypatch)
    seeds = {str(instance): 1000 + instance for instance in range(301, 311)}
    plan["config"]["paired_instance_seeds"] = seeds
    request = adapter.request(plan, job, checkpoint, catalog, [])
    evaluation = request["evaluation"]
    assert evaluation["environment_gpus"] == [0, 0, 1, 1]
    assert evaluation["instances"] == [0, 1, 2, 3]
    assert evaluation["environment_rollouts"] == [3, 3, 2, 2]
    assert evaluation["rollouts"] == 3
    assert evaluation["paired_instance_seeds"] == seeds
    allocated = []
    for worker, quota in enumerate(evaluation["environment_rollouts"]):
        for rollout in range(quota):
            instance = rollout_instances(tuple(range(301, 311)), [301 + worker],
                                         rollout, 4, distinct=True)
            allocated.extend((value, paired_rollout_seed(instance, seeds)) for value in instance)
    assert sorted(instance for instance, _ in allocated) == list(range(301, 311))
    assert len({instance for instance, _ in allocated}) == 10
    assert all(seed == seeds[str(instance)] for instance, seed in allocated)


def test_four_environment_result_requires_exact_instances_and_quotas():
    result = dict(state="complete", checkpoint_sha256="a" * 64, task_id=40, seed=42,
                  instance=0, rollouts=10, native_metrics=[{}] * 10,
                  parallel_environments=[
                      {"instance": i, "eval_spec": {"num_rollouts": n}}
                      for i, n in enumerate((3, 3, 2, 2))])
    assert matching_result(result, "a" * 64, None, 10, 42, 0)
    result["parallel_environments"].pop()
    assert not matching_result(result, "a" * 64, None, 10, 42, 0)
    result["parallel_environments"] = [
        {"instance": i, "eval_spec": {"num_rollouts": n}}
        for i, n in enumerate((3, 2, 3, 2))]
    assert not matching_result(result, "a" * 64, None, 10, 42, 0)


def test_two_independent_starts_reserve_sim_gpu_inference_gpu_and_port(monkeypatch, tmp_path):
    from contextlib import nullcontext
    import workbench.jobs.auto_evaluation as auto_module
    from workbench.jobs.auto_evaluation import AutoEvaluation

    monkeypatch.setattr(auto_module, "maintenance_guard", lambda *args: nullcontext())
    monkeypatch.setattr("benchmarks.b1k2026.evaluation.auto_evaluation.local_gpus",
                        lambda: [gpu(0), gpu(1)])
    run = "b1k2026__v0__v00__train011"
    adapter = B1K2026AutoAdapter(Path(tmp_path), SimpleNamespace(),
        SimpleNamespace(snapshot=lambda: []), SimpleNamespace())
    jobs, checkpoints, plans = [], [], []
    for number in (10000, 20000):
        output = f"/test/train011/{number}"
        job = dict(id=run, output="/test/train011", version="V_0_0", state="complete",
                   worker_alive=False, training_scope={"kind": "full", "task_ids": [40]})
        checkpoint = dict(job_id=run, path=f"{output}/checkpoint", model_role="self_trained",
            checkpoint_sha256=f"{number:064x}", tasks=[40], language_mode="task_description",
            version="V_0_0", run_id=run, optimizer_step=number,
            training_scope={"kind": "full", "task_ids": [40]}, published=True)
        jobs.append(job); checkpoints.append(checkpoint)
        plans.append(dict(id=f"plan-{number}", run=run,
            config=dict(steps=[number], episodes=1, scope="full", seed=42,
                        diagnostic_mode="vision"),
            items={str(number): dict(step=number, state="waiting_checkpoint")}))

    class Pipeline:
        def __init__(self): self.receipts = []
        def snapshot(self, benchmark):
            assert benchmark == "b1k2026"
            return list(self.receipts)
        def submit(self, request):
            # EvaluationPipeline.submit persists this exact state before
            # inference/evaluation workers become visible in native snapshots.
            self.receipts.append(dict(id=request["id"], state="submitted", request=request))
            return {"id": request["id"]}

    class ScopedAdapter:
        scoped_dispatch = True
        def __init__(self):
            self.native = adapter
            self.catalog = dict(host="127.0.0.1", source_dir="/source", python_path="/python",
                checkpoints=checkpoints, gpus=[gpu(2), gpu(3)], training_jobs=jobs,
                startup_sim_gpus=set(), startup_inference_gpus=set(), startup_ports=set())
        def request(self, plan, job, checkpoint, catalog, evaluations):
            return self.native.request(plan, job, checkpoint, catalog, evaluations)

    pipeline, scoped = Pipeline(), ScopedAdapter()
    auto = AutoEvaluation(Path(tmp_path), pipeline, scoped, threading.RLock())
    for plan in plans: auto.plans[plan["id"]] = plan
    auto._tick(plans, {}, [], jobs, scoped.catalog)
    assert len(pipeline.receipts) == 2
    first, second = [receipt["request"] for receipt in pipeline.receipts]
    assert first["evaluation"]["gpu_index"] == 0
    assert second["evaluation"]["gpu_index"] == 1
    assert first["inference"]["gpu_index"] == 2
    assert second["inference"]["gpu_index"] == 3, "submitted A100 reservation was reused"
    assert first["evaluation"]["policy_port"] == 5580
    assert second["evaluation"]["policy_port"] == 5581, "submitted policy port was reused"


def test_four_worker_workbench_contract_accepts_uneven_quota(native):
    """The public prepare entry point must accept the adapter's 4-worker shape."""
    import json
    from test_v12_workbench_route import _training_checkpoint

    manager, request = native
    checkpoint = manager.root / "Output/B1k2026/v0/v00/train001/step000004/checkpoint"
    checkpoint.mkdir(parents=True)
    identity = _training_checkpoint(checkpoint)
    (checkpoint.parent.parent / "job.json").write_text(json.dumps(dict(
        run_id=identity["run_id"], data_manifest_sha256=identity["data_manifest_sha256"], request={})))
    request.update(task="make_microwave_popcorn", model_role="self_trained", engineering_only=True,
        checkpoint=str(checkpoint), checkpoint_sha256=identity["checkpoint_sha256"],
        instance=0, rollouts=3, gpu_index=0, policy_port=8040)
    spec = manager._v12_prepare(request, policy_only=True)
    service = dict(spec, pid=0, start_ticks="fixture", state="ready", serve_spec=spec)
    manager.policy_resolver = lambda *args: service
    endpoints = [dict(host=spec["host"], port=spec["port"])] * 4
    request.update(use_existing_policy=True, native_diagnostics=False,
        policy_endpoints=endpoints, instances=[0, 1, 2, 3],
        environment_gpus=[0, 0, 1, 1], environment_rollouts=[3, 3, 2, 2], rollouts=3)
    prepared = manager.prepare(request)["plan"]
    assert prepared["rollouts"] == 10
    assert [row["eval_spec"]["num_rollouts"] for row in prepared["parallel_environments"]] == [3, 3, 2, 2]
