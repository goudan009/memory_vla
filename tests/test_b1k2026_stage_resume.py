import copy
import unittest

try:
    import numpy as np
    from benchmarks.b1k2026.training.stage_resume import stage_resumable_type
except ImportError:
    stage_resumable_type = None


@unittest.skipIf(stage_resumable_type is None, 'numpy required')
class StageResumeIdentityTest(unittest.TestCase):
    def test_changed_selection_registry_or_anchors_rejected_before_cursor_mutation(self):
        class Native:
            def __init__(self, datasets):
                self.datasets = datasets
                self.seed, self.rank, self.world_size = 42, 0, 2
                self.epoch = 0
        class Dataset:
            def __init__(self):
                self.summary = dict(stage_selection=dict(stage_ids=['a'],registry_sha256='a'*64),
                    stage_anchor_sha256='b'*64, action_delta_indices=[0,1],
                    effective_anchors=4, shard_lengths=[2,2])
            def sampling_summary(self):
                return copy.deepcopy(self.summary)
        dataset = Dataset()
        mixture = stage_resumable_type(Native)([dataset])
        saved = mixture.state_dict()
        mixture.load_state_dict(saved)
        self.assertEqual(mixture.state_dict(), saved)
        for key, value in [('stage_anchor_sha256', 'c'*64),
                           ('stage_selection',dict(stage_ids=['b'],registry_sha256='a'*64)),
                           ('action_delta_indices',[0,1,2])]:
            previous = copy.deepcopy(dataset.summary)
            dataset.summary[key] = value
            cursor = copy.deepcopy(mixture.cursor)
            with self.assertRaisesRegex(ValueError,'identity changed'):
                mixture.load_state_dict(saved)
            self.assertEqual(mixture.cursor,cursor)
            dataset.summary = previous
        missing = copy.deepcopy(saved)
        del missing['stage_sampling']
        with self.assertRaises(ValueError):
            mixture.load_state_dict(missing)
