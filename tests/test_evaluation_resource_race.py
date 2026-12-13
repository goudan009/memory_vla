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
