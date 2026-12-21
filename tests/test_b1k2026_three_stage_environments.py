import pytest
from benchmarks.b1k2026.evaluation.auto_evaluation import choose_sim, stage_environment_quotas

def gpu(index, free_gib):
    return dict(index=index, total_mb=48*1024, used_mb=(48-free_gib)*1024)

def test_three_stage_environments_only_when_requested_and_memory_fits():
    assert choose_sim([gpu(0,46),gpu(1,24)],set(),10,True,allow_three=True)==(0,3)
    assert choose_sim([gpu(0,44),gpu(1,24)],set(),10,True,allow_three=True)==(0,3)
    assert choose_sim([gpu(0,46),gpu(1,24)],set(),10,True)==(0,2)
    assert choose_sim([gpu(0,46),gpu(1,24)],{0},10,False,allow_three=True)==(1,1)
    assert choose_sim([gpu(0,46),gpu(1,24)],{0},10,True,allow_three=True) is None

def test_exact_stage_budget_and_unique_seed_set():
    quotas=stage_environment_quotas(10,3)
    assert quotas==[4,3,3]
    seeds=[42+i+3*j for i,n in enumerate(quotas) for j in range(n)]
    assert sorted(seeds)==list(range(42,52))
    assert stage_environment_quotas(10,2)==[5,5]
    with pytest.raises(ValueError):
        stage_environment_quotas(2,3)


def test_explicit_three_never_downgrades():
    assert choose_sim([gpu(0,2),gpu(1,1)],set(),10,False,allow_three=True,require_three=True) is None
    assert choose_sim([gpu(0,46),gpu(1,24)],set(),10,False,allow_three=True,require_three=True)==(0,3)

def test_explicit_queue_config():
    from workbench.jobs.auto_evaluation import validate_config
    cfg=dict(steps=[10000],episodes=10,scope="stage",diagnostic_mode="video",stage_selection={"execution":"independent"},inference_gpus=[1],environment_count=3,restart_plan_id="a"*24)
    assert validate_config(cfg)["environment_count"]==3
    with pytest.raises(ValueError):
        validate_config(dict(cfg,environment_count=2))
