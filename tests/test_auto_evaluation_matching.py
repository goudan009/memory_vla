import unittest
from benchmarks.b1k2026.evaluation.auto_evaluation import matching_result


class MatchingTest(unittest.TestCase):
    def test_scope_and_budget(self):
        row = dict(state='complete', checkpoint_sha256='abc', task_id=40, seed=42, instance=0,
                   rollouts=10, native_metrics=[{}]*10)
        self.assertTrue(matching_result(row,'abc',None,10,42,0))
        self.assertFalse(matching_result(dict(row,stage_protocol='diagnostic-stage-v1'),'abc',None,10,42,0))
        self.assertFalse(matching_result(row,'abc',None,10,43,0))
        self.assertFalse(matching_result(row,'abc',None,20,42,0))
