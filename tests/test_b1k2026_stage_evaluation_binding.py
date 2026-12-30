import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
from benchmarks.b1k2026.stages import StageRegistry


class EvaluationStageBoundaryTests(unittest.TestCase):
    def test_base_pose_requires_new_stage_before_allocation(self):
        manager=B1K2026EvaluationMixin()
        with self.assertRaisesRegex(ValueError,'stage_base_pose requires'):
            manager._v12_prepare(dict(task='make_microwave_popcorn',
                stage_base_pose=dict(forward_m=.1,left_m=0,yaw_deg=0)))

    def test_diagnostic_continuation_cannot_become_full_task(self):
        manager = B1K2026EvaluationMixin()
        manager.native_run = lambda _: (Path('/unused'), dict(stage_protocol='diagnostic-stage-v1'))
        with self.assertRaisesRegex(ValueError, 'refusing full-task fallback'):
            manager._native_resume(dict(resume_from='fixture'))

    def test_partial_and_stale_requests_rejected_before_policy_or_allocation(self):
        payload = dict(schema_version=1, task_id=40, dataset_revision='fixture',
            annotation_revision='fixture', task_prompt='task',
            stages=[dict(stage_id=x, label=x) for x in ('a', 'b')],
            episodes=[dict(source_episode_id=8180, length=20, occurrences=[
                dict(stage_id=x, occurrence_id=x, start=i*10, end=(i+1)*10)
                for i, x in enumerate(('a', 'b'))])])
        registry = StageRegistry(payload)
        request = dict(task='make_microwave_popcorn', sentinel='stop_before_native_prepare',
            stage_selection=dict(stage_ids=['a'], execution='independent', language='task',
                                 registry_sha256=registry.sha256))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'task040.json').write_text(json.dumps(payload))
            manager = B1K2026EvaluationMixin()
            manager.root = root
            with patch.dict(os.environ, B1K2026_STAGE_REGISTRY_ROOT=directory):
                with self.assertRaisesRegex(ValueError, 'sentinel'):
                    manager._v12_prepare(request)
                request['stage_selection']['registry_sha256'] = '0'*64
                with self.assertRaisesRegex(ValueError, 'registry changed'):
                    manager._v12_prepare(request)
                request['stage_selection'].update(stage_ids=['a', 'b'], execution='continuous',
                                                 registry_sha256=registry.sha256)
                # Both verified partial and full selections reject unknown launch
                # parameters before model or resource allocation.
                with self.assertRaisesRegex(ValueError, 'sentinel'):
                    manager._v12_prepare(request)
                self.assertEqual(sorted(p.name for p in root.iterdir()), ['task040.json'])

    def test_gripper_intervention_requires_independent_open_door_before_allocation(self):
        manager=B1K2026EvaluationMixin()
        request=dict(task="make_microwave_popcorn",stage_gripper_intervention=dict(mode="empty_retry",hold_ticks=12),
            engineering_only=True,native_diagnostics=False,capture_job_id="fixture",use_existing_policy=True)
        with self.assertRaisesRegex(ValueError,"stage gripper intervention requires"):
            manager._v12_prepare(request)
