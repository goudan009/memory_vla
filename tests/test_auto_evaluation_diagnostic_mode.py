import pytest
from workbench.jobs.auto_evaluation import validate_config, validate_configs
from benchmarks.b1k2026.evaluation.auto_evaluation import matching_result

def test_video_default_and_vision_opt_in():
    assert validate_config({'steps':[10000]})['diagnostic_mode']=='video'
    assert validate_config({'steps':[10000], 'diagnostic_mode':'vision'})['diagnostic_mode']=='vision'
    with pytest.raises(ValueError):
        validate_config({'steps':[10000], 'diagnostic_mode':'everything'})
    configs=validate_configs([{'steps':[10000], 'diagnostic_mode':'video'},
                              {'steps':[10000], 'diagnostic_mode':'vision'}])
    assert len(configs)==2

def test_result_reuse_keeps_diagnostic_protocol_separate():
    row=dict(state='complete',checkpoint_sha256='abc',task_id=40,seed=42,instance=0,rollouts=2,native_metrics=[{},{}])
    assert matching_result(row,'abc',None,2,42,0,diagnostic_mode='video')
    assert not matching_result(row,'abc',None,2,42,0,diagnostic_mode='vision')
    row['native_diagnostics']={'stride':120,'max_samples':32}
    assert matching_result(row,'abc',None,2,42,0,diagnostic_mode='vision')
    assert not matching_result(row,'abc',None,2,42,0,diagnostic_mode='video')


def test_episode_count_is_independent_of_diagnostics_and_scope():
    for mode in ("video","vision"):
        assert validate_config(dict(steps=[10000],scope="full",diagnostic_mode=mode))["episodes"]==4
        for count in (4,10,20):
            cfg=validate_config(dict(steps=[10000],scope="full",episodes=count,diagnostic_mode=mode))
            assert cfg["episodes"]==count and cfg["diagnostic_mode"]==mode
