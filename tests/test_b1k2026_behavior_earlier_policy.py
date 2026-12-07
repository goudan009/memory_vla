from pathlib import Path
from unittest.mock import patch
import pytest
from benchmarks.b1k2026.simulation import behavior_earlier_policy as m
from workbench.jobs.benchmarks import BenchmarkManager


def request():
    return dict(kind='b1k2026_stage_restore',mode=m.MODE,gpu=0,seed=42,max_steps=60,port=5586,model='train02120k')


@pytest.mark.parametrize('change',[{'gpu':1},{'max_steps':295},{'seed':43},{'model':'train00812k'},{'port':5585},{'start':2012}])
def test_scope_before_service(change):
    with patch.object(m,'positive_receipt',side_effect=AssertionError('scope first')):
        with pytest.raises(ValueError,match='fixed earlier'):m.prepare(BenchmarkManager(Path('/tmp')),dict(request(),**change))


def test_unpassed_original_blocks_any_inference(tmp_path):
    with patch.object(m,'seeded_service',side_effect=AssertionError('positive first')):
        with pytest.raises(ValueError,match='successful earlier295'):m.prepare(BenchmarkManager(tmp_path),request())


def test_simulation_seed_cannot_replace_real_inference_seed():
    with patch.object(m,'service',return_value={'serve_spec':{}}):
        with pytest.raises(ValueError,match='noise seed42'):m.seeded_service('train02120k')


def test_workbench_dispatch(tmp_path):
    with patch.object(m,'prepare',return_value={'earlier':'policy'}) as call:
        assert BenchmarkManager(tmp_path).prepare(request())=={'earlier':'policy'}
        assert call.call_args.args[1]==request()
