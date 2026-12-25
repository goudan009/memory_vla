import threading
from pathlib import Path

from workbench.jobs.auto_evaluation import AutoEvaluation


def test_scoped_tick_refreshes_reservations_between_submissions(tmp_path, monkeypatch):
    from contextlib import nullcontext
    import workbench.jobs.auto_evaluation as auto_module

    monkeypatch.setattr(auto_module, "maintenance_guard", lambda *args: nullcontext())

    run = "b1k2026__v0__v00__train011"
    output = "/test/train011"
    job = dict(id=run, run=run, output=output, state="complete", worker_alive=False)
    checkpoints = [
        dict(job_id=run, optimizer_step=step, published=True, checkpoint_sha256=str(step))
        for step in (10000, 20000)
    ]

    class Pipeline:
        def __init__(self):
            self.receipts = []
            self.submitted = []

        def snapshot(self, benchmark):
            assert benchmark == "b1k2026"
            return list(self.receipts)

        def submit(self, request):
            self.submitted.append(request)
            self.receipts.append(dict(id=request["id"], state="queued", request=request))
            return {"id": request["id"]}

    class Adapter:
        scoped_dispatch = True

        def request(self, plan, job, checkpoint, catalog, evaluations):
            step = checkpoint["optimizer_step"]
            if step == 10000:
                assert catalog["startup_sim_gpus"] == set()
                return dict(
                    id="first",
                    device="local",
                    inference_device="a100",
                    inference=dict(gpu_index=2),
                    evaluation=dict(gpu_index=0, environment_gpus=[0, 0], policy_port=5580),
                )
            assert catalog["startup_sim_gpus"] == {0}
            assert catalog["startup_inference_gpus"] == {2}
            assert catalog["startup_ports"] == {5580}
            return dict(
                id="second",
                device="local",
                inference_device="a100",
                inference=dict(gpu_index=3),
                evaluation=dict(gpu_index=1, environment_gpus=[1, 1], policy_port=5581),
            )

        def recovery_identity(self, job):
            return None

    pipeline = Pipeline()
    adapter = Adapter()
    auto = AutoEvaluation(Path(tmp_path), pipeline, adapter, threading.RLock())
    plan = dict(
        id="plan",
        run=run,
        config=dict(steps=[10000, 20000]),
        items={
            "10000": dict(step=10000, state="waiting_checkpoint"),
            "20000": dict(step=20000, state="waiting_checkpoint"),
        },
    )
    auto.plans["plan"] = plan

    auto._tick([plan], {}, [], [job], {"checkpoints": checkpoints})

    assert [row["id"] for row in pipeline.submitted] == ["first", "second"]
    assert auto.plans["plan"]["items"]["10000"]["pipeline_id"] == "first"
    assert auto.plans["plan"]["items"]["20000"]["pipeline_id"] == "second"


def test_scoped_tick_stops_after_resource_exhaustion(tmp_path, monkeypatch):
    from contextlib import nullcontext
    import workbench.jobs.auto_evaluation as auto_module

    monkeypatch.setattr(auto_module, "maintenance_guard", lambda *args: nullcontext())
    run = "b1k2026__v0__v00__train011"
    job = dict(id=run, run=run, output="/test/train011", state="complete", worker_alive=False)
    checkpoints = [
        dict(job_id=run, optimizer_step=step, published=True, checkpoint_sha256=str(step))
        for step in (10000, 20000)
    ]

    class Pipeline:
        def __init__(self):
            self.submitted = []

        def snapshot(self, benchmark):
            return []

        def submit(self, request):
            self.submitted.append(request)
            return {"id": request["id"]}

    class Adapter:
        scoped_dispatch = True

        def request(self, plan, job, checkpoint, catalog, evaluations):
            if checkpoint["optimizer_step"] == 10000:
                catalog["dispatch_wait_reason"] = "GPU/端口资源耗尽"
                return None
            raise AssertionError("must stop this tick once resources are exhausted")

        def recovery_identity(self, job):
            return None

    pipeline = Pipeline()
    auto = AutoEvaluation(Path(tmp_path), pipeline, Adapter(), threading.RLock())
    plan = dict(
        id="plan",
        run=run,
        config=dict(steps=[10000, 20000]),
        items={
            "10000": dict(step=10000, state="waiting_checkpoint"),
            "20000": dict(step=20000, state="waiting_checkpoint"),
        },
    )
    auto.plans["plan"] = plan

    auto._tick([plan], {}, [], [job], {"checkpoints": checkpoints})

    assert pipeline.submitted == []
    assert auto.plans["plan"]["items"]["10000"]["state"] == "waiting_resources"
    assert auto.plans["plan"]["items"]["20000"]["state"] == "waiting_checkpoint"
