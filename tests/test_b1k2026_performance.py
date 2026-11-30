import ast
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from benchmarks.b1k2026.training.performance import validate_performance, wait_for_pair, GPUMonitor


def request():
    return dict(performance_only=True, engineering_only=True, preflight_only=True,
                gpus=[2], stop_after_steps=120)


def test_explicit_120_step_no_checkpoint_mode_and_compatible_default():
    assert validate_performance(request())
    assert not validate_performance({})


@pytest.mark.parametrize('change', [dict(performance_only=1), dict(engineering_only=False),
    dict(preflight_only=False), dict(gpus=[2, 3]), dict(stop_after_steps=121),
    dict(pause_after_steps=50), dict(enqueue=True), dict(auto_resume_preflight=True),
    dict(stage_selection={})])
def test_performance_cannot_be_formal_queued_resumable_or_unbounded(change):
    with pytest.raises(ValueError):
        validate_performance(dict(request(), **change))


def test_paired_warmup_barrier(tmp_path):
    root = tmp_path / 'v00'
    peers = [root / train / 'preflight001' for train in ('train007', 'train008')]
    for peer in peers:
        peer.mkdir(parents=True)
        (peer / 'job.json').write_text(json.dumps(dict(request=dict(gpu_sharing_group='pair'))))
    (peers[1] / 'performance_ready.json').write_text('{}')
    wait_for_pair(peers[0], 'pair', timeout=1)
    assert (peers[0] / 'performance_ready.json').is_file()
    (peers[1] / 'status.json').write_text('{"state":"failed"}')
    with pytest.raises(RuntimeError, match='worker failed'):
        wait_for_pair(peers[0], 'pair', timeout=1)


def test_gpu_sampling_records_actual_board_memory_and_utilization(tmp_path):
    monitor = GPUMonitor(tmp_path, 2)
    def sample(*args, **kwargs):
        monitor.closed.set()
        return '65536, 95\n'
    with patch('benchmarks.b1k2026.training.performance.subprocess.check_output', side_effect=sample):
        monitor._run()
    row = json.loads((tmp_path / 'gpu_samples.jsonl').read_text())
    assert row['memory_used_mib'] == 65536 and row['utilization_gpu'] == 95


def test_performance_trainer_suppresses_both_checkpoint_and_final_model_saves():
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / 'benchmarks/b1k2026/training/worker.py').read_text())
    trainer = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'CursorTrainer')
    for name in ('save_model', '_save_checkpoint'):
        method = next(n for n in trainer.body if isinstance(n, ast.FunctionDef) and n.name == name)
        assert ast.unparse(method.body[0].test) == 'not performance'
