"""CPU contracts for multi-item auto-evaluation dispatch reservation handling."""
import threading
from contextlib import nullcontext

import workbench.jobs.auto_evaluation as auto_module
from workbench.jobs.auto_evaluation import AutoEvaluation
from workbench.maintenance import MaintenanceBusy


RUNS = ("b1k2026__v0__v00__train011", "b1k2026__v0__v00__train012")


def _plans():
    return [
        dict(id=f"plan{index}", run=run, created_at=index,
             config={"steps": [20000]},
             items={"20000": {"step": 20000, "state": "waiting_resources"}})
        for index, run in enumerate(RUNS)
    ]


def _catalog():
    return {
        "checkpoints": [
            dict(job_id=run, optimizer_step=20000, published=True,
                 checkpoint_sha256=str(index) * 64)
            for index, run in enumerate(RUNS, start=1)
        ],
        "gpus": [],
    }


def _request(run, sim_gpu, inference_gpu, port):
    return dict(
        id=f"pipeline-{sim_gpu}-{inference_gpu}-{port}",
        device="local", inference_device="a100",
        inference={"gpu_index": inference_gpu, "port": port},
        evaluation={"gpu_index": sim_gpu, "environment_gpus": [sim_gpu, sim_gpu],
                    "policy_port": port},
    )


class DynamicPipeline:
    def __init__(self, *, fail_submit=False):
        self.rows = []
        self.events = []
        self.fail_submit = fail_submit

    def snapshot(self, benchmark):
        self.events.append(("snapshot", len(self.rows)))
        return list(self.rows)

    def submit(self, request):
        self.events.append(("submit", request["id"]))
        if self.fail_submit:
            raise MaintenanceBusy("maintenance busy")
        self.rows.append(dict(id=request["id"], state="loading", request=request))
        return {"id": request["id"]}


class ReservingAdapter:
    scoped_dispatch = True

    def __init__(self, pipeline, *, unavailable_first=False):
        self.pipeline = pipeline
        self.unavailable_first = unavailable_first
        self.seen = []

    def request(self, plan, job, checkpoint, catalog, evaluations):
        index = len(self.seen)
        self.seen.append((plan["run"], dict(
            sim=set(catalog.get("startup_sim_gpus", set())),
            inference=set(catalog.get("startup_inference_gpus", set())),
            ports=set(catalog.get("startup_ports", set())),
        )))
        self.pipeline.events.append(("request", index))
        if index == 0 and self.unavailable_first:
            catalog["dispatch_wait_reason"] = "no capacity"
            return None
        if index == 0:
            return _request(plan["run"], 0, 2, 5581)
        return _request(plan["run"], 1, 3, 5582)


def _controller(tmp_path, pipeline, adapter, plans=None):
    auto = AutoEvaluation(tmp_path, pipeline, adapter, threading.RLock())
    auto.plans = {plan["id"]: plan for plan in (plans or _plans())}
    auto._save = lambda _plan: None
    return auto


def test_scoped_tick_resnapshots_each_successful_start_and_reserves_all_resources(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(auto_module, "maintenance_guard", lambda *args: nullcontext())
    pipeline = DynamicPipeline()
    adapter = ReservingAdapter(pipeline)
    auto = _controller(tmp_path, pipeline, adapter)

    auto._tick(_plans(), {}, [], [dict(id=run, state="complete", worker_alive=False)
                                  for run in RUNS], _catalog())

    assert len(pipeline.rows) == 2
    assert adapter.seen == [
        (RUNS[0], {"sim": set(), "inference": set(), "ports": set()}),
        (RUNS[1], {"sim": {0}, "inference": {2}, "ports": {5581}}),
    ]
    assert pipeline.events.index(("submit", "pipeline-0-2-5581")) < pipeline.events.index(("snapshot", 1))
    assert pipeline.events.index(("snapshot", 1)) < pipeline.events.index(("request", 1))
    assert pipeline.rows[1]["request"]["evaluation"]["environment_gpus"] == [1, 1]
    assert pipeline.rows[1]["request"]["inference"]["gpu_index"] == 3
    assert pipeline.rows[1]["request"]["evaluation"]["policy_port"] == 5582


def test_resource_exhaustion_stops_this_tick_before_next_item(tmp_path, monkeypatch):
    monkeypatch.setattr(auto_module, "maintenance_guard", lambda *args: nullcontext())
    pipeline = DynamicPipeline()
    adapter = ReservingAdapter(pipeline, unavailable_first=True)
    auto = _controller(tmp_path, pipeline, adapter)

    auto._tick(_plans(), {}, [], [dict(id=run, state="complete", worker_alive=False)
                                  for run in RUNS], _catalog())

    assert adapter.seen == [(RUNS[0], {"sim": set(), "inference": set(), "ports": set()})]
    assert pipeline.rows == []


def test_maintenance_busy_stops_before_second_scoped_item(tmp_path, monkeypatch):
    pipeline = DynamicPipeline(fail_submit=True)
    adapter = ReservingAdapter(pipeline)
    auto = _controller(tmp_path, pipeline, adapter)

    auto._tick(_plans(), {}, [], [dict(id=run, state="complete", worker_alive=False)
                                  for run in RUNS], _catalog())

    assert len(adapter.seen) == 1
    assert pipeline.events[-1][0] == "submit"


def test_legacy_adapter_keeps_one_start_per_tick(tmp_path, monkeypatch):
    monkeypatch.setattr(auto_module, "maintenance_guard", lambda *args: nullcontext())
    pipeline = DynamicPipeline()

    class LegacyAdapter(ReservingAdapter):
        scoped_dispatch = False

        def training_jobs(self):
            return []

    adapter = LegacyAdapter(pipeline)
    auto = _controller(tmp_path, pipeline, adapter)

    auto._tick(_plans(), {}, [], [dict(id=run, state="complete", worker_alive=False)
                                  for run in RUNS], _catalog())

    assert len(pipeline.rows) == 1
    assert len(adapter.seen) == 1
