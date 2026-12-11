"""Fast-path regression checks for real native catalog shape and independent starts."""
import threading
from pathlib import Path
from types import SimpleNamespace

from benchmarks.b1k2026.evaluation.auto_evaluation import B1K2026AutoAdapter
from workbench.jobs.auto_evaluation import AutoEvaluation, validate_config


RUN = "b1k2026__v0__v00__train011"
SHA = "a" * 64
OUTPUT = "/test/Output/B1k2026/v0/v00/train011"
JOB = dict(id=RUN, output=OUTPUT, version="V_0_0", training_scope={"kind":"full","task_ids":[40]})
ROW = dict(path=OUTPUT+"/step020000/checkpoint", model_role="self_trained",
           checkpoint_sha256=SHA, tasks=[40], language_mode="task_description",
           version="V_0_0", run_id=RUN, optimizer_step=20000)


def test_published_catalog_uses_no_training_detail(tmp_path):
    def unexpected(*args, **kwargs):
        raise AssertionError("published weights must not require another training query")
    training = SimpleNamespace(snapshot=unexpected, detail=unexpected)
    adapter = B1K2026AutoAdapter(tmp_path, training,
        SimpleNamespace(options=lambda: dict(checkpoints=[ROW])), None)
    rows = adapter.catalog(run_ids={RUN:{20000}}, jobs=[JOB])["checkpoints"]
    assert len(rows) == 1
    assert rows[0]["published"] is True
    assert rows[0]["job_id"] == RUN
    assert rows[0]["training_scope"] == JOB["training_scope"]


def test_only_missing_requested_run_uses_detail(tmp_path):
    calls = []
    def detail(request):
        calls.append(request["run"])
        return {"checkpoints":[dict(ROW, path=OUTPUT+"/step010000/checkpoint",
                                    optimizer_step=10000)]}
    adapter = B1K2026AutoAdapter(tmp_path, SimpleNamespace(detail=detail),
        SimpleNamespace(options=lambda: dict(checkpoints=[ROW])), None)
    rows = adapter.catalog(run_ids={RUN:{10000,20000}}, jobs=[JOB,dict(JOB,id="unrelated",output="/other")])["checkpoints"]
    assert calls == [RUN]
    assert {r["optimizer_step"] for r in rows} == {10000,20000}


def test_reject_mismatched_checkpoint_path_or_hash(tmp_path):
    adapter = B1K2026AutoAdapter(tmp_path, SimpleNamespace(),
        SimpleNamespace(options=lambda: dict(checkpoints=[dict(ROW,run_id="other"),dict(ROW,checkpoint_sha256="wrong")])), None)
    assert adapter.catalog(run_ids={RUN:{20000}}, jobs=[JOB])["checkpoints"] == []


def test_conflicting_published_hash_never_selects_one(tmp_path):
    adapter = B1K2026AutoAdapter(tmp_path, SimpleNamespace(),
        SimpleNamespace(options=lambda: dict(checkpoints=[ROW,dict(ROW,checkpoint_sha256="b"*64)])), None)
    result = adapter.catalog(run_ids={RUN:{20000}}, jobs=[JOB])
    assert result["checkpoints"] == []
    assert result["checkpoint_conflicts"] == [(RUN,20000)]


def test_explicit_save_points_match_auto_eval_schedule():
    config = dict(benchmark="b1k2026", finetune={"max_steps":20000,"save_steps":2000},
                  checkpoint_steps=[2000,5000,10000,15000,20000])
    assert validate_config(dict(steps=[5000,15000,20000]),config)["steps"] == [5000,15000,20000]


def test_other_gpu_can_start_while_first_pipeline_loads(tmp_path,monkeypatch):
    from contextlib import nullcontext
    import workbench.jobs.auto_evaluation as auto_module
    monkeypatch.setattr(auto_module, "maintenance_guard", lambda *args: nullcontext())
    class Pipeline:
        def snapshot(self, benchmark):
            return [dict(id="first",state="loading",request=dict(device="local",inference_device="a100",
                     inference=dict(gpu_index=2,port=5581),
                     evaluation=dict(gpu_index=0,environment_gpus=[0,0],policy_port=5581)))]
        def submit(self, request):
            self.submitted = request
            return {"id":request["id"]}
    class Adapter:
        scoped_dispatch = True
        def training_jobs(self):
            return [dict(JOB, state="complete",worker_alive=False)]
        def evaluations(self, *, run_ids, jobs):
            return []
        def catalog(self, *, run_ids, jobs):
            assert run_ids == {RUN:{20000}}
            return {"checkpoints":[dict(ROW,job_id=RUN,published=True)]}
        def request(self, plan, job, checkpoint, catalog, evaluations):
            assert catalog["startup_sim_gpus"] == {0}
            assert catalog["startup_inference_gpus"] == {2}
            assert catalog["startup_ports"] == {5581}
            return {"id":"second"}
    pipeline = Pipeline()
    auto = AutoEvaluation(Path(tmp_path),pipeline,Adapter(),threading.RLock())
    auto.plans["plan"] = dict(id="plan",run=RUN,config=dict(steps=[20000]),
                             items={"20000":dict(step=20000,state="waiting_checkpoint")})
    auto.tick()
    assert pipeline.submitted["id"] == "second"
    assert auto.plans["plan"]["items"]["20000"]["pipeline_id"] == "second"
