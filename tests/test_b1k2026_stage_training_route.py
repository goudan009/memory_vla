import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks.b1k2026.stages.registry import StageRegistry
from benchmarks.b1k2026.training.stage_binding import freeze_stage_binding
from benchmarks.b1k2026.training.stage_submission import (
    STAGE_SOURCE_FILES, STAGE_TRAINING_PROTOCOL, prepare_stage_preflight,
    validate_stage_training_plan)
from benchmarks.b1k2026.training.stage_validation import stage_anchors


class StageRouteFixture:
    def setUp(self):
        self.payload = dict(schema_version=1, task_id=40, dataset_revision='fixture',
            annotation_revision='fixture', task_prompt='original task',
            stages=[dict(stage_id=s, label=s) for s in ('a', 'b')], episodes=[
                dict(source_episode_id=eid, length=60, split=split, occurrences=[
                    dict(stage_id='a', occurrence_id='a', start=4, end=30),
                    dict(stage_id='b', occurrence_id='b', start=35, end=60)])
                for eid, split in ((8000, 'train'), (8180, 'validation'))])
        self.registry = StageRegistry(self.payload)
        self.manifest = dict(language_mode='task_description', views={name:dict(
            tasks=[40], episodes=[eid], task_prompts={'40':'original task'})
            for name, eid in (('train', 8000), ('validation', 8180))})
        self.sha = 'a'*64
        self.request = dict(engineering_only=True, preflight_only=True,
            stop_after_steps=4, pause_after_steps=2,
            stage_selection=dict(stage_ids=['a'], execution='continuous', language='task',
                                 registry_sha256=self.registry.sha256))
        self.audit = dict(available=True, data_manifest_sha256=self.sha,
                          splits={name:dict(effective_anchors=11) for name in ('train', 'validation')})

    def plan(self):
        return dict(training_protocol=STAGE_TRAINING_PROTOCOL, request=self.request,
            stage_binding=freeze_stage_binding(self.request, self.payload, self.manifest, self.sha),
            data_manifest_sha256=self.sha, source_revision='fixture',
            adapter_source_sha256={name:'b'*64 for name in STAGE_SOURCE_FILES})

    def prepare(self, **changed):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'task040.json').write_text(json.dumps(self.payload))
            with patch('benchmarks.b1k2026.training.stage_submission._load', return_value=(root, self.registry)), \
                 patch('benchmarks.b1k2026.training.stage_submission.sampling_preview', return_value=self.audit):
                return prepare_stage_preflight(root, dict(self.request, **changed), self.manifest,
                                               self.sha, device='a100')

class StageEngineeringRouteTest(StageRouteFixture, unittest.TestCase):
    def test_stage_budget_reaches_two_rank_recipe_without_relaxing_native(self):
        from benchmarks.b1k2026.training.config import validate_two_gpu, validate_four_gpu
        root = Path(__file__).resolve().parents[1]
        recipe = json.loads((root/'configs/b1k2026_task40_two_gpu.example.json').read_text())
        recipe.update(self.request)
        validate_two_gpu(recipe, stage_preflight=True)
        with self.assertRaisesRegex(ValueError, '50-step pause'):
            validate_two_gpu(recipe)
        recipe['microbatch'] = 4
        validate_four_gpu(recipe, stage_preflight=True)
        with self.assertRaisesRegex(ValueError, '50-step pause'):
            validate_four_gpu(recipe)
        for pause in (True, 0, 4):
            with self.assertRaisesRegex(ValueError, 'interior pause'):
                validate_four_gpu(dict(recipe, pause_after_steps=pause), stage_preflight=True)

    def test_only_audited_bounded_pause_resume_engineering_is_allowed(self):
        self.assertEqual(self.prepare()['registry_sha256'], self.registry.sha256)
        for fields in (dict(engineering_only=False), dict(preflight_only=False),
                       dict(stop_after_steps=101), dict(pause_after_steps=0)):
            with self.assertRaisesRegex(ValueError, 'bounded engineering'):
                self.prepare(**fields)
        self.audit['data_manifest_sha256'] = 'c'*64
        with self.assertRaisesRegex(ValueError, 'target-device'):
            self.prepare()
        self.audit['data_manifest_sha256'] = self.sha
        self.manifest['views']['validation']['task_prompts']['40'] = 'skill or foreign task'
        with self.assertRaisesRegex(ValueError, 'original task language'):
            self.prepare()

    def test_plan_cannot_fall_back_to_native_or_drop_stage_source(self):
        plan = self.plan()
        validate_stage_training_plan(plan, self.manifest)
        for changed in (dict(training_protocol='native'), dict(adapter_source_sha256={}),
                        dict(stage_binding=None)):
            with self.assertRaises(ValueError):
                validate_stage_training_plan(dict(plan, **changed), self.manifest)
        plan['request'] = dict(self.request, engineering_only=False)
        with self.assertRaisesRegex(ValueError, 'production'):
            validate_stage_training_plan(plan, self.manifest)

    def test_manager_dispatches_only_bound_stage_plan_to_dedicated_worker(self):
        from benchmarks.b1k2026.training.workbench import V12TrainingManager
        manager = V12TrainingManager.__new__(V12TrainingManager)
        manager.root, manager.python, manager.upstream = Path('/frozen'), Path('/native/python'), Path('/upstream')
        manager.device, manager.processes = {}, {}
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            manifest = job/'manifest.json'
            manifest.write_text(json.dumps(self.manifest))
            plan = self.plan()
            plan.update(run_id='fixture')
            plan['request'] = dict(self.request, run_id='fixture', data_manifest=str(manifest),
                                   gpus=[0,1], notes='stage preflight')
            with patch('benchmarks.b1k2026.training.workbench.subprocess.Popen',
                       return_value=SimpleNamespace(pid=123)) as spawn, \
                 patch('benchmarks.b1k2026.training.workbench.process_token', return_value='token'):
                manager._spawn(job,plan)
                self.assertIn('/frozen/benchmarks/b1k2026/training/stage_worker.py', spawn.call_args.args[0])
                spawn.reset_mock()
                with self.assertRaisesRegex(ValueError,'stage-specific'):
                    manager._spawn(job,dict(plan, adapter_source_sha256={}))
                spawn.assert_not_called()
                native = dict(plan, request={k:v for k,v in plan['request'].items() if k!='stage_selection'})
                native.pop('stage_binding'); native.pop('training_protocol')
                manager._spawn(job,native)
                self.assertIn('/frozen/benchmarks/b1k2026/training/worker.py', spawn.call_args.args[0])

    def test_heldout_anchors_keep_whole_horizon_within_selected_stage_and_stride(self):
        plan = self.plan()
        self.assertEqual(stage_anchors(plan, 8180, 60, list(range(16)), list(range(16))),
                         [4, 6, 9, 11, 14])
        plan['request'] = dict(self.request, observation_stride=4)
        self.assertEqual(stage_anchors(plan, 8180, 60, list(range(16)), list(range(16))), [4, 8, 12])
        # A stage missing in an episode must contribute no whole-task fallback.
        plan = self.plan()
        plan['stage_binding']['registry_payload']['episodes'][1]['occurrences'] = []
        self.assertEqual(stage_anchors(plan, 8180, 60, list(range(16)), list(range(16))), [])
        with self.assertRaisesRegex(ValueError, 'length changed'):
            stage_anchors(plan, 8180, 59, list(range(16)), list(range(16)))

    def test_stage_fingerprint_binds_registry_while_full_fingerprint_stays_exact(self):
        from benchmarks.b1k2026.training.config import fingerprint
        plan = dict(request=dict(run_id='ignored', seed=42), data_manifest_sha256=self.sha,
                    source_revision='revision', adapter_source_sha256={'worker':'source'})
        old = dict(request=dict(seed=42), data_manifest_sha256=self.sha,
                   source_revision='revision', adapter_source_sha256={'worker':'source'})
        self.assertEqual(fingerprint(plan), hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest())
        stage = dict(plan, stage_binding=dict(binding_sha256='b'*64), training_protocol=STAGE_TRAINING_PROTOCOL)
        self.assertNotEqual(fingerprint(stage), fingerprint(plan))
        self.assertNotEqual(fingerprint(stage), fingerprint(dict(stage,stage_binding=dict(binding_sha256='c'*64))))

    def test_archived_stage_receipt_rejects_changed_stage_code_without_legacy_fallback(self):
        from benchmarks.b1k2026.training.acceptance import accepted_preflight, receipt_path
        from benchmarks.b1k2026.training.config import fingerprint
        plan = self.plan()
        run = 'b1k2026__v0__v00__train007__preflight001'
        plan['request'] = dict(plan['request'], accept_preflight=run, gpus=[0,1])
        identity = dict(run_id=run, optimizer_step=4, complete=True, parameter_update_verified=True,
            world_size=2, rank_update_verified=[0,1], training_protocol=STAGE_TRAINING_PROTOCOL,
            stage_binding_sha256=plan['stage_binding']['binding_sha256'])
        evidence = dict(run_id=run, optimizer_step=4, accepted=True, identity=identity,
            source_sha256=copy.deepcopy(plan['adapter_source_sha256']), fingerprint=fingerprint(plan),
            resume_events=[dict(rank=rank, step=2, optimizer_max_step=2) for rank in (0,1)])
        with tempfile.TemporaryDirectory() as directory:
            training = Path(directory)/'training'
            target = receipt_path(training,run)
            target.parent.mkdir(parents=True)
            target.write_text(json.dumps(evidence))
            self.assertTrue(accepted_preflight(plan,training)['archived'])
            plan['adapter_source_sha256'][STAGE_SOURCE_FILES[0]] = 'c'*64
            with self.assertRaisesRegex(ValueError,'stage preflight'):
                accepted_preflight(plan,training)


class StageWorkerFactoryTest(StageRouteFixture, unittest.TestCase):
    def test_isolated_factories_and_checkpoint_identity_restore_without_touching_full_worker(self):
        try:
            from benchmarks.b1k2026.training import sampling, resume, worker
        except ImportError:
            self.skipTest('pinned native environment required')
        from benchmarks.b1k2026.training.stage_worker import stage_training_factories
        from benchmarks.b1k2026.training.stage_sampling import StageFilteredDataset
        original = sampling.ObservationStrideDataset, resume.resumable_type, worker.write_json
        plan = self.plan()
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/'b1k2026_training.json'
            with stage_training_factories(plan, self.manifest):
                self.assertIs(sampling.ObservationStrideDataset.func, StageFilteredDataset)
                self.assertIsNot(resume.resumable_type, original[1])
                worker.write_json(target, {'complete':True})
            self.assertEqual((sampling.ObservationStrideDataset, resume.resumable_type, worker.write_json), original)
            self.assertEqual(json.loads(target.read_text())['stage_binding_sha256'],
                             plan['stage_binding']['binding_sha256'])
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            with stage_training_factories(plan, self.manifest):
                raise RuntimeError('fixture')
        self.assertEqual((sampling.ObservationStrideDataset, resume.resumable_type, worker.write_json), original)


if __name__ == '__main__':
    unittest.main()
