from pathlib import Path
from unittest.mock import patch
import pytest
from workbench.jobs.benchmarks import BenchmarkManager
from benchmarks.b1k2026.simulation import behavior_acceptance as module


def test_fixed_behavior_host_dispatch(tmp_path):
    request=dict(kind='b1k2026_stage_restore',mode='behavior_train_readback',gpu=0,episode=8000)
    with patch.object(module,'prepare',return_value={'sentinel':'behavior'}) as call:
        assert BenchmarkManager(tmp_path).prepare(request)=={'sentinel':'behavior'}
        assert call.call_args.args[1]==request


@pytest.mark.parametrize('changes',[{'gpu':1},{'gpu':False},{'episode':8187},{'episode':True},{'command':'x'}])
def test_behavior_scope_guard(tmp_path,changes):
    request=dict(kind='b1k2026_stage_restore',mode='behavior_train_readback',gpu=0)
    request.update(changes)
    with pytest.raises(ValueError,match='fixed isolated'):
        module.prepare(BenchmarkManager(tmp_path),request)


def test_observe_refreshes_derived_mirrors_before_candidate_save(tmp_path):
    calls=[]
    def observe(env,frame):
        calls.append(('observe',frame));return {'truth':{'open':True}}
    def save(**kwargs):
        assert calls==[('observe',1740)]
        calls.append(('save',kwargs['json_paths']))
    truth=module.save_observed_candidate(None,None,1740,tmp_path/'candidate.json',save,observe)
    assert truth=={'open':True}
    assert len(calls)==2
