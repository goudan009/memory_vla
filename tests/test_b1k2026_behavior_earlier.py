from pathlib import Path
from unittest.mock import patch
import pytest
from benchmarks.b1k2026.simulation import behavior_earlier as m
from workbench.jobs.benchmarks import BenchmarkManager


def request():
    return dict(kind='b1k2026_stage_restore',mode=m.MODE,gpu=0,seed=42,max_steps=295)


@pytest.mark.parametrize('change',[{'gpu':1},{'gpu':False},{'seed':43},{'max_steps':296},
    {'max_steps':406},{'max_steps':True},{'episode':8001},{'start':2012},{'model':'train02120k'}])
def test_reject_scope_before_access(change):
    with patch.object(m,'certificate',side_effect=AssertionError('scope must reject first')):
        with pytest.raises(ValueError,match='fixed earlier'):m.prepare(BenchmarkManager(Path('/tmp')),dict(request(),**change))


def test_fixed_real_earlier_certificate():
    c=m.certificate();e=c['entry']
    assert e['source']['start_action_index']==1740
    assert e['state_sha256']==m.SNAP_SHA
    assert e['verification']['replayed_actions']==295
    assert e['verification']['remainder_success'] is True


def test_workbench_dispatch(tmp_path):
    with patch.object(m,'prepare',return_value={'earlier':'positive'}) as call:
        assert BenchmarkManager(tmp_path).prepare(request())=={'earlier':'positive'}
        assert call.call_args.args[1]==request()
