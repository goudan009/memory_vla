"""Training detail is a display payload, not the full per-rank evidence log."""
import copy
import io
import json
import zipfile
from unittest.mock import Mock

from benchmarks.b1k2026.training.workbench import V12TrainingManager


def test_detail_keeps_every_curve_point_but_not_per_rank_debug_payload(tmp_path):
    manager = V12TrainingManager(tmp_path)
    run = 'b1k2026__v0__v00__train004'
    plan = dict(run_id=run, request=dict(gpus=[0, 1], finetune=dict(num_shards_per_epoch=100)))
    manager._job = Mock(return_value=(tmp_path, plan))
    manager.snapshot = Mock(return_value=dict(jobs=[dict(run=run, state='complete')]))
    manager._checkpoints = Mock(return_value=[])
    rows = []
    for step, shards in enumerate(([1, 1], [2, 1], [3, 2]), 1):
        rows.append(dict(step=step, samples=step*64, lr_used=1e-5, lr=1e-5,
            elapsed_seconds=step*2., step_seconds=2., samples_per_second=32.,
            cuda_peak_bytes=1234, global_gradient_norm=.25, data_wait_seconds=.1,
            flow_loss={'base':.2, 'left_arm':.3}, dataset_cursor=dict(epoch=0, shard=shards[0]),
            gradient_norms={'parameter.'*1000:1.}, parameter_delta={'parameter.'*1000:.1},
            module_update_samples={'arm':dict(parameter='parameter.'*1000)}, flow_statistics=[[1, 2]],
            rank_metrics=[dict(rank=r, module_update_samples={'parameter.'*1000:1.},
                dataset_cursor=dict(epoch=0, shard=s, offset=0)) for r, s in enumerate(shards)]))
    original = copy.deepcopy(rows)
    raw = '\n'.join(map(json.dumps, rows))+'\n'
    (tmp_path/'metrics.jsonl').write_text(raw)
    (tmp_path/'loss.jsonl').write_text('\n'.join(json.dumps(dict(step=s, loss=.1*s)) for s in (1, 2, 3)))
    (tmp_path/'train.log').write_text('Generated 5 shards for dataset /train\nTotal steps: 101, average shard length: 20.2')

    detail = manager.detail(dict(run=run))

    assert len(detail['metrics']) == 3
    for expected, actual in zip(rows, detail['metrics']):
        for key in ('step','samples','lr_used','lr','elapsed_seconds','step_seconds',
                    'samples_per_second','cuda_peak_bytes','global_gradient_norm','data_wait_seconds',
                    'flow_loss','dataset_cursor'):
            assert actual[key] == expected[key]
        assert actual['loss'] == .1*expected['step']
        assert not {'rank_metrics','gradient_norms','parameter_delta','module_update_samples','flow_statistics'} & actual.keys()
    # Actual Epoch still uses ALL rank cursors before display projection.
    assert detail['epoch_progress']['completed'] == 1
    assert detail['epoch_progress']['current'] == 2
    assert len(json.dumps(detail['metrics'])) < len(raw)/20
    assert rows == original
    assert (tmp_path/'metrics.jsonl').read_text() == raw
    # Trimming the display must not trim the downloadable evidence.
    name, evidence = manager.evidence(dict(run=run))
    assert name == run+'-evidence.zip'
    with zipfile.ZipFile(io.BytesIO(evidence)) as archive:
        assert archive.read('metrics.jsonl').decode() == raw
