import copy
import numpy as np
import pytest

from benchmarks.b1k2026.training.metrics import sampling_epochs
from benchmarks.b1k2026.training.validation import anchors, sample_seed, ErrorTotals


def test_epochs_use_global_consumed_samples_not_trainer_budget_or_prefetch():
    rows = [dict(step=1, samples=64, loss=3, dataset_cursor={'epoch':0,'shard':90}),
            dict(step=2, samples=128, loss=1), dict(step=3, samples=192, loss=2)]
    original = copy.deepcopy(rows)
    result = sampling_epochs(rows, 128)
    assert result['progress'] == 1.5
    assert result['epochs'][0]['loss'] == 2
    assert result['epochs'][0]['complete'] is True
    assert result['epochs'][1]['complete'] is False
    assert result['epochs'][1]['loss'] == 2
    assert rows == original
    assert sampling_epochs(rows, None)['epochs'] == []


def test_validation_anchors_are_valid_for_whole_modality_window_and_repeatable():
    assert anchors(100, [-2,0,31]) == [2,18,35,51,68]
    assert anchors(33, [0,31]) == [0,1]
    with pytest.raises(ValueError): anchors(31,[0,31])
    assert sample_seed(42, 900, 20) == sample_seed(42, 900, 20)
    assert sample_seed(42, 900, 20) != sample_seed(42, 901, 20)


def test_group_errors_are_element_weighted_and_ignore_padded_dimensions():
    totals = ErrorTotals()
    totals.add('base', np.array([1.,3.,999.]), np.array([1.,1.,0.]))
    totals.add('base', np.array([4.]), np.array([1.]))
    result = totals.result()['base']
    assert result['mae'] == pytest.approx(8/3)
    assert result['mse'] == pytest.approx(26/3)
    assert result['count'] == 3
    with pytest.raises(ValueError): totals.add('base',np.array([np.nan]),np.ones(1))


def test_shared_worker_persists_validation_result_and_is_read_by_training_adapter(tmp_path):
    import json
    from pathlib import Path
    import sys
    import time
    from types import SimpleNamespace
    from unittest.mock import Mock
    from workbench.jobs.benchmarks import BenchmarkManager
    from benchmarks.b1k2026.training.validation_workbench import records, SOURCES
    root=Path(__file__).resolve().parents[1]
    manager=BenchmarkManager(root); manager.runs=tmp_path/'outputs/benchmarks/web'
    run='b1k2026__v0__v00__train002'
    report={'passed':True,'step':2000,'validation_loss':.2,'training_run':run}
    script='import json,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(json.dumps('+repr(report)+'))'
    plan=dict(config=dict(kind='n17_validation',gpu=0,training_run=run,checkpoint='/checkpoint',step=2000),
        title='fixture',ready=True,required_free_mb=20000,source_files=SOURCES,
        stages=[dict(name='CPU validation fixture',argv=[sys.executable,'-c',script,'{run}/validation.json'],report='validation.json')])
    manager.prepare=Mock(return_value=plan)
    detail=manager.start({})
    deadline=time.monotonic()+10
    while detail['job']['status'] in ('starting','running') and time.monotonic()<deadline:
        time.sleep(.05);detail=manager.detail({'run':detail['job']['id']})
    assert detail['job']['status']=='complete',detail
    training=SimpleNamespace(root=root,experiment_root=tmp_path)
    actual=records(training,run)
    assert actual['results'][0]['validation_loss']==.2
    assert actual['results'][0]['job_id']==detail['job']['id']
    assert records(training,'other')['results']==[]
