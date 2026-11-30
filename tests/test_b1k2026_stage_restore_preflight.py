"""The raw restore probe shares the existing manager and freezes its input."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.b1k2026.simulation import restore_workbench as module
from benchmarks.b1k2026.simulation import restore_probe
from workbench.jobs.benchmarks import BenchmarkManager


def check_restore_route(tmp_path):
    manager = BenchmarkManager(tmp_path)
    catalog = tmp_path/'outputs/b1k2026_stage_registry'
    catalog.mkdir(parents=True)
    (catalog/'task040.json').write_text('{}')
    raw = {'registry_sha256': 'r'*64, 'requests': [
        {'raw_path': '/audited/raw.hdf5', 'raw_sha256': 'a'*64}]}
    native = dict(behavior_root=tmp_path, behavior_python=Path('/usr/bin/python3'))
    with patch.object(module, 'requests', return_value=raw), \
         patch.object(module, 'digest', side_effect=lambda p: 'a'*64), \
         patch.object(module.B1K2026EvaluationMixin, '_v12_config', return_value=native), \
         patch.object(module.subprocess, 'check_output', return_value=module.B1K2026_BEHAVIOR_REVISION), \
         patch('workbench.jobs.benchmarks.local_gpus', return_value=[{'index': 0, 'free_mb': 20000}]):
        plan = manager.prepare(dict(kind=module.KIND, episode=8180, gpu=0,
                                    max_actions=1, notes='held-out restore engineering check'))
    spec = plan['stages'][0]['spec']
    assert plan['ready'] and spec['requests'] == raw and spec['max_actions'] == 1
    assert spec['source_sha256'] == {name: 'a'*64 for name in module.SOURCES}
    assert plan['config']['category'] == 'engineering_test'
    assert 'restore_probe' in plan['commands'][0]


class RestorePreflightTest(unittest.TestCase):
    def test_restore_route_freezes_heldout_input_and_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            check_restore_route(Path(folder))

    def test_rejects_unbounded_or_training_data(self):
        cases = [dict(episode=8000), dict(max_actions=0), dict(max_actions=3323),
                 dict(max_actions=True), dict(gpu=True), dict(command='arbitrary')]
        with tempfile.TemporaryDirectory() as folder:
            for changes in cases:
                with self.subTest(changes=changes):
                    request = dict(kind=module.KIND, episode=8180, gpu=0,
                                   max_actions=1, notes='check')
                    request.update(changes)
                    with self.assertRaises(ValueError):
                        BenchmarkManager(folder).prepare(request)
