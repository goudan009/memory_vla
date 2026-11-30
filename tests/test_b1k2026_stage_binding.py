import copy
import unittest

try:
    from benchmarks.b1k2026.training.sampling import ObservationStrideDataset
    from benchmarks.b1k2026.training.stage_binding import (
        binding_digest, freeze_stage_binding, stage_dataset_factory)
except ImportError:
    stage_dataset_factory = None

from benchmarks.b1k2026.stages import StageRegistry


@unittest.skipIf(stage_dataset_factory is None, 'pinned native GR00T environment required')
class FrozenStageBindingTest(unittest.TestCase):
    def setUp(self):
        self.payload = dict(schema_version=1, task_id=40, dataset_revision='fixture',
            annotation_revision='fixture', task_prompt='fixture',
            stages=[dict(stage_id=x, label=x) for x in ('a', 'b')], episodes=[
                dict(source_episode_id=eid, length=30, split=split, occurrences=[
                    dict(stage_id='a', occurrence_id='a', start=0, end=15),
                    dict(stage_id='b', occurrence_id='b', start=15, end=30)])
                for eid, split in ((8000, 'train'), (8180, 'validation'))])
        self.registry = StageRegistry(self.payload)
        self.request = dict(stage_selection=dict(stage_ids=['a'], execution='continuous',
            language='task', registry_sha256=self.registry.sha256))
        self.manifest = dict(views=dict(train=dict(tasks=[40], episodes=[8000]),
            validation=dict(tasks=[40], episodes=[8180])))
        self.sha = 'a' * 64

    def freeze(self):
        return freeze_stage_binding(self.request, self.payload, self.manifest, self.sha)

    def factory(self, binding, request=None, manifest=None, verified=False):
        return stage_dataset_factory(request or self.request, manifest or self.manifest,
            self.sha, binding=binding, execution_verified=verified)

    def test_binding_never_grants_partial_execution(self):
        frozen = self.freeze()
        self.assertEqual(frozen['binding_sha256'], binding_digest(frozen))
        with self.assertRaisesRegex(ValueError, 'not verified'):
            self.factory(frozen)
        from benchmarks.b1k2026.training.stage_sampling import StageFilteredDataset
        self.assertIs(self.factory(frozen, verified=True).func, StageFilteredDataset)
        self.payload['task_prompt'] = 'mutated source'
        self.assertEqual(frozen['registry_payload']['task_prompt'], 'fixture')

    def test_request_selection_and_stride_are_frozen(self):
        frozen = self.freeze()
        changed = copy.deepcopy(self.request)
        changed['stage_selection']['stage_ids'] = ['b']
        with self.assertRaisesRegex(ValueError, 'selection changed'):
            self.factory(frozen, request=changed, verified=True)
        changed = dict(self.request, observation_stride=2)
        with self.assertRaisesRegex(ValueError, 'sampling changed'):
            self.factory(frozen, request=changed, verified=True)
        frozen['registry_payload']['task_prompt'] = 'tampered'
        with self.assertRaisesRegex(ValueError, 'binding digest mismatch'):
            self.factory(frozen, verified=True)
        frozen = self.freeze()
        del frozen['binding_sha256']
        with self.assertRaisesRegex(ValueError, 'binding digest mismatch'):
            self.factory(frozen, verified=True)

    def test_duplicate_or_reassigned_split_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed['views']['train']['episodes'] = [8000, 8000]
        with self.assertRaisesRegex(ValueError, 'split mismatch'):
            self.factory(self.freeze(), manifest=changed, verified=True)
        changed = copy.deepcopy(self.manifest)
        changed['views']['train']['episodes'] = [8180]
        changed['views']['validation']['episodes'] = [8000]
        with self.assertRaisesRegex(ValueError, 'split changed'):
            self.factory(self.freeze(), manifest=changed, verified=True)

    def test_full_selection_uses_original_factory_without_capability(self):
        from benchmarks.b1k2026.training.sampling import ObservationStrideDataset
        self.request['stage_selection']['stage_ids'] = ['b', 'a']
        self.assertIs(self.factory(self.freeze()).func, ObservationStrideDataset)
        self.assertIs(stage_dataset_factory({}, self.manifest, self.sha).func,
                      ObservationStrideDataset)


if __name__ == '__main__':
    unittest.main()
