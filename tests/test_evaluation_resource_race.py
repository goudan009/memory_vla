from workbench.jobs.auto_evaluation import reserve_pipeline_resources, transient_sim_gpu_failure
from workbench.jobs.evaluation_pipeline import _safe_sim_rejection

def test_submitted_pipeline_reserves_gpu_even_before_catalog_sees_job():
    p=dict(state="submitted",evaluation_id="new",request=dict(device="local",evaluation=dict(gpu_index=0)))
    def reserve(rows):
        cat=dict(startup_sim_gpus=set(),startup_inference_gpus=set(),startup_ports=set())
        reserve_pipeline_resources(cat,[p],rows)
        return cat["startup_sim_gpus"]
    assert reserve([])=={0}
    assert reserve([dict(id="new",state="running")])=={0}
    assert reserve([dict(id="new",state="paused")])==set()
    assert reserve([dict(id="new",state="complete")])==set()

def test_only_pre_spawn_gpu_rejection_is_safe():
    p=dict(state="failed",error_phase="evaluation_start",error_type="ValueError",
           message="该 GPU 已有工作台评估，请选择另一张 GPU 或等待结束")
    assert transient_sim_gpu_failure(p) and _safe_sim_rejection(p)
    for wrong in (dict(evaluation_id="exists"),dict(error_phase="evaluation_receipt"),
                  dict(message="unknown failure")):
        assert not transient_sim_gpu_failure(dict(p,**wrong))
        assert not _safe_sim_rejection(dict(p,**wrong))


def test_old_missing_receipt_does_not_permanently_reserve_gpu():
    cat=dict(startup_sim_gpus=set(),startup_inference_gpus=set(),startup_ports=set())
    p=dict(state="submitted",evaluation_id="historical",updated_at="2000-01-01 00:00:00",
           request=dict(device="local",evaluation=dict(gpu_index=1)))
    reserve_pipeline_resources(cat,[p],[])
    assert not cat["startup_sim_gpus"]
    reserve_pipeline_resources(cat,[p],[dict(id="historical",state="running")])
    assert cat["startup_sim_gpus"]=={1}

def test_video_stride_does_not_drop_physics_ticks(monkeypatch):
    import sys
    from types import SimpleNamespace
    from benchmarks.b1k2026.evaluation.isaac_stage_backend import IsaacStageBackend
    monkeypatch.setitem(sys.modules,"torch",SimpleNamespace(isfinite=lambda a:SimpleNamespace(all=lambda:True)))
    class Action:
        shape=(23,)
        def unsqueeze(self,d): return self
        def detach(self): return self
        def cpu(self): return self
        def tolist(self): return [0]*23
    ticks=[];frames=[]
    evaluator=SimpleNamespace(num_envs=1,instance_eval_states=[SimpleNamespace(video_writer=object())],
        _apply_actions=lambda *args:(ticks.append(1) or [False],[False],None),
        _write_video=lambda state:frames.append(len(ticks)))
    import benchmarks.b1k2026.inference.action_safety as action_safety
    monkeypatch.setattr(action_safety, "clamp_position_targets", lambda action: (action, 0))
    backend=IsaacStageBackend(evaluator,None,None,None,task_prompt="test",render=lambda:None,video_stride=6)
    for _ in range(12):
        assert backend.step(Action()) is False
    assert len(ticks)==12
    assert frames==[1,6,12]
    assert backend.timing["step"][0]==12


def test_startup_reservation_released_only_after_all_workers_step(tmp_path):
    root = tmp_path / "eval"
    for i in (1, 2):
        (root / f"env{i:02d}").mkdir(parents=True)
    p = dict(state="submitted", evaluation_id="job",
             request=dict(device="local", evaluation=dict(gpu_index=0)))
    row = dict(id="job", state="running", output=str(root), environment_count=2)
    def reserved():
        cat = dict(startup_sim_gpus=set(), startup_inference_gpus=set(), startup_ports=set())
        reserve_pipeline_resources(cat, [p], [row])
        return cat["startup_sim_gpus"]
    assert reserved() == {0}
    (root / "env01" / "evaluator.log").write_text("first_native_step_completed")
    assert reserved() == {0}
    (root / "env02" / "evaluator.log").write_text("first_native_step_completed")
    assert reserved() == set()
