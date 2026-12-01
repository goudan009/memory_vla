import unittest
from benchmarks.b1k2026.training.global_sampling import global_anchor_shards


def stream(lengths, rank, epoch):
    shards, sizes, restore = global_anchor_shards(lengths, 1, 4, 42, rank=rank, world=2, epoch=epoch)
    return [(int(e), int(t)) for shard, order in zip(shards, restore)
            for e,t in [[(e,t) for e, ts in shard for t in ts][int(i)] for i in order]]


class GlobalSamplingTest(unittest.TestCase):
    def test_disjoint_reproducible_reshuffle(self):
        lengths = [7, 9, 5]
        a, b = stream(lengths, 0, 0), stream(lengths, 1, 0)
        self.assertEqual(len(a), 10)
        self.assertEqual(len(b), 10)
        self.assertEqual(len(set(a+b)), 20)
        self.assertEqual(a, stream(lengths, 0, 0))
        self.assertNotEqual(a, stream(lengths, 0, 1))
        self.assertTrue(all(0 <= t < lengths[e] for e,t in a+b))
