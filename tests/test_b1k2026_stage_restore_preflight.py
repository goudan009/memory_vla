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
    def test_additional_source_requires_certification_and_full_budget(self):
        from benchmarks.b1k2026.simulation.stage_certify import validate_settings
        settings = dict(seed=42, propagation_steps=4, roundtrip_atol=.002,
                        stability_atol=.003, position_tolerance_m=.03,
                        yaw_tolerance_rad=.03, hold_steps=3)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            catalog = root/'outputs/b1k2026_stage_registry'
            catalog.mkdir(parents=True)
            (catalog/'task040.json').write_text('{}')
            raw = dict(registry_sha256='r'*64, requests=[dict(
                source_episode_id=8184, source_action_length=3495,
                raw_path='/audited/8184.hdf5', raw_sha256='a'*64)])
            request = dict(kind=module.KIND, episode=8184, gpu=1,
                           max_actions=3495, mode=module.CERTIFY_MODE,
                           certification=validate_settings(settings), notes='new held-out source')
            with patch.object(module, 'requests', return_value=raw) as select, \
                 patch.object(module, 'digest', return_value='a'*64), \
                 patch.object(module.B1K2026EvaluationMixin, '_v12_config', return_value=dict(
                     behavior_root=root, behavior_python=Path('/usr/bin/python3'))), \
                 patch.object(module.subprocess, 'check_output', return_value=module.B1K2026_BEHAVIOR_REVISION), \
                 patch('workbench.jobs.benchmarks.local_gpus', return_value=[dict(index=1, free_mb=42000)]):
                plan = BenchmarkManager(root).prepare(request)
                self.assertEqual(plan['config']['episode'], 8184)
                self.assertEqual(select.call_args.args[1], [8184])
                self.assertEqual(plan['stages'][0]['spec']['requests'], raw)
                with self.assertRaisesRegex(ValueError, 'full recorded action budget'):
                    BenchmarkManager(root).prepare(dict(request, max_actions=3494))
                with self.assertRaisesRegex(ValueError, 'require native stage certification'):
                    BenchmarkManager(root).prepare(dict(request, mode='both'))
                select.side_effect = ValueError('not a held-out validation episode: 8000')
                with self.assertRaisesRegex(ValueError, 'not a held-out'):
                    BenchmarkManager(root).prepare(dict(request, episode=8000))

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
