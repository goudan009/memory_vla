import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evaluation/scripts'))
from groot_web_launch import LaunchManager


class CatalogTests(unittest.TestCase):
    def test_catalog_preserves_registered_train_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = LaunchManager.__new__(LaunchManager)
            manager.root = Path(tmp)
            manager.lock = threading.RLock()
            output = manager.root / 'Output/B1k2026/v0/v00/train010/step006000/eval/task040/eval001'
            output.mkdir(parents=True)
            identity = {'checkpoint': {'path': str(output.parents[2] / 'checkpoint')},
                        'training_identity': {'run_id': 'b1k2026__v0__v00__train010',
                                              'complete': True, 'optimizer_step': 6000}}
            plan = {'kind': 'b1k2026_websocket', 'version': 'V_0_0', 'output': str(output),
                    'policy_identity': identity, 'task_id': 'make_microwave_popcorn',
                    'policy_port': 5591, 'stage_protocol': 'diagnostic-stage-v1',
                    'stage_plan': {}}
            job = {'id': 'test010', 'plan': plan, 'process': Mock(), 'gpus': {0},
                   'started_at': '2026-12-09 18:07:54'}
            job['process'].poll.return_value = 0
            manager.jobs = [job]
            summary = {'protocol': 'diagnostic-stage-v1', 'recorded_units': 10, 'planned_units': 10,
                       'remaining_units': 0}
            with patch('benchmarks.b1k2026.evaluation.workbench.stage_job_summary', return_value=summary), \
                    patch.object(manager, '_status', side_effect=ValueError('historical artifact malformed')):
                catalog = manager.snapshot_native(catalog=True)
                full = manager.snapshot_native()
            self.assertEqual(len(catalog), 1)
            self.assertEqual(catalog[0]['folder'], output.relative_to(manager.root).as_posix())
            self.assertEqual(catalog[0]['policy_identity']['training_identity']['optimizer_step'], 6000)
            self.assertEqual(catalog[0]['stage_summary']['recorded_units'], 10)
            self.assertEqual(full[0]['id'], 'test010')
            self.assertIn('detail_error', full[0])
            self.assertEqual(full[0]['management'], {})

    def test_legacy_filter_does_not_read_native_artifacts(self):
        manager = LaunchManager.__new__(LaunchManager)
        manager.lock = threading.RLock()
        manager.jobs = [{'plan': {'kind': 'b1k2026_websocket'}}, {'plan': {'kind': 'legacy'}}]
        with patch.object(manager, '_status', return_value={'id': 'legacy'}) as status:
            self.assertEqual(manager.snapshot_legacy(), [{'id': 'legacy'}])
            status.assert_called_once_with(manager.jobs[1])


if __name__ == '__main__':
    unittest.main()
