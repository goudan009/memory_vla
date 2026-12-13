import signal
import pytest
from benchmarks.b1k2026.evaluation.runner import stage_retry_decision
from benchmarks.b1k2026.evaluation.auto_evaluation import matching_result
from workbench.jobs.auto_evaluation import validate_config

CAPTURE='20261201-001920-c8eb0e81'
SELECTION=dict(stage_ids=['task040_1967bff4ce71'],registry_sha256='a'*64,language='task',execution='independent')

def test_retry_bounded_and_only_native_stage():
    assert stage_retry_decision(-signal.SIGSEGV,{},3,0,False)=='stop'
    assert stage_retry_decision(-signal.SIGSEGV,{'units':[1]},3,0,False)=='retry'
    assert stage_retry_decision(-signal.SIGSEGV,{'units':[1]},3,1,False)=='retry'
    assert stage_retry_decision(-signal.SIGSEGV,{'units':[1]},3,2,False)=='stop'
    assert stage_retry_decision(-signal.SIGSEGV,{'units':[1]},0,2,False)=='complete'
    assert stage_retry_decision(-signal.SIGSEGV,{'units':[1]},3,0,True)=='stop'
    assert stage_retry_decision(1,{'units':[1]},3,0,False)=='stop'

def test_capture_config_and_matching():
    config=dict(steps=[10000],episodes=4,scope='stage',stage_selection=SELECTION,
                capture_job_id=CAPTURE,stage_budget_steps=4000)
    assert validate_config(config)['capture_job_id']==CAPTURE
    with pytest.raises(ValueError):validate_config(dict(config,capture_job_id='/tmp/a'))
    result=dict(state='complete',checkpoint_sha256='w',task_id=40,seed=42,instance=0,
        stage_plan=dict(selection=SELECTION,registry_sha256='a'*64,stage_budget_steps=4000,bundle_job=CAPTURE),
        stage_summary=dict(remaining_units=0,stages=[dict(stage_id=SELECTION['stage_ids'][0],valid=4)]))
    assert matching_result(result,'w',SELECTION,4,42,0,4000,None,CAPTURE)
    assert not matching_result(result,'w',SELECTION,4,42,0,4000,None,'20261213-113522-67277e7a')
