import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks.b1k2026.stages import StageRegistry
from benchmarks.b1k2026.training.stage_submission import (
    normalize_training_stage_request, require_native_validation_plan)


class StageSubmissionTest(unittest.TestCase):
    def setUp(self):
        self.registry = StageRegistry(dict(schema_version=1, task_id=40,
            dataset_revision='fixture', annotation_revision='fixture', task_prompt='task',
            stages=[dict(stage_id=s, label=s) for s in ('a', 'b')],
            episodes=[dict(source_episode_id=1, length=20, occurrences=[])]))
        self.manifest = dict(views=dict(train=dict(tasks=[40]), validation=dict(tasks=[40])))
        self.request = dict(run_id='original', stage_selection=dict(stage_ids=['a', 'b'],
            execution='continuous', language='task', registry_sha256=self.registry.sha256))

    def normalize(self, request=None):
        with patch('benchmarks.b1k2026.training.stage_submission._load',
                   return_value=(Path('.'), self.registry)):
            return normalize_training_stage_request('.', self.request if request is None else request,
                                                    self.manifest, device='a100')

    def test_full_and_legacy_keep_the_native_recipe(self):
        self.assertEqual(self.normalize(), dict(run_id='original'))
        self.assertIn('stage_selection', self.request)
        original = dict(run_id='original')
        self.assertIs(self.normalize(original), original)

    def test_partial_skill_stale_and_mixed_task_fail_closed(self):
        for key, value in [('stage_ids', ['a']), ('language', 'skill'),
                           ('registry_sha256', 'stale')]:
            request = copy.deepcopy(self.request)
            request['stage_selection'][key] = value
            with self.assertRaises(ValueError):
                self.normalize(request)
        self.manifest['views']['validation']['tasks'] = [0]
        with self.assertRaisesRegex(ValueError, 'matching'):
            self.normalize()

    def test_missing_target_catalog_does_not_reuse_other_device(self):
        with patch('benchmarks.b1k2026.training.stage_submission._load', return_value=(Path('.'), None)):
            with self.assertRaisesRegex(ValueError, 'unavailable'):
                normalize_training_stage_request('.', self.request, self.manifest, device='a100')

    def test_validation_rejects_unaccepted_stage_training_without_gpu_query(self):
        from benchmarks.b1k2026.training.validation_workbench import prepare
        for plan in (dict(stage_binding={'digest': 'unaccepted'}),
                     dict(stage_selection=self.request['stage_selection']),
                     dict(request=dict(stage_selection=self.request['stage_selection']))):
            training = SimpleNamespace(_job=lambda request: (Path('.'), plan))
            with patch('workbench.jobs.benchmarks.local_gpus') as gpus:
                with self.assertRaisesRegex(ValueError, 'stage-specific validation'):
                    prepare(SimpleNamespace(training_adapter=training), dict(run='original'))
                gpus.assert_not_called()
        require_native_validation_plan(dict(request={}))

    def test_direct_validation_worker_rejects_stage_spec_before_model_import(self):
        from benchmarks.b1k2026.training.validation import run
        with self.assertRaisesRegex(ValueError, 'stage-specific validation'):
            run(dict(stage_selection=self.request['stage_selection']), Path('/unused'))


if __name__ == '__main__':
    unittest.main()
