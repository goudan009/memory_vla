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

    def test_paired_public_seed_protocol_is_part_of_reuse_identity(self):
        mapping = {str(instance): instance * 17 for instance in range(301, 311)}
        row = dict(state='complete', checkpoint_sha256='abc', task_id=40, seed=42,
                   instance=0, rollouts=10, native_metrics=[{}] * 10,
                   evaluation_request=dict(paired_instance_seeds=mapping))
        self.assertTrue(matching_result(row, 'abc', None, 10, 42, 0,
                                        paired_instance_seeds=mapping))
        other = dict(mapping, **{'301': 100})
        self.assertFalse(matching_result(row, 'abc', None, 10, 42, 0,
                                         paired_instance_seeds=other))

    def test_a6000_complete_three_environment_allocation(self):
        row = dict(
            state='complete',
            checkpoint_sha256='abc',
            task_id=40,
            seed=42,
            instance=0,
            execution_device='a6000',
            rollouts=10,
            native_metrics=[{}] * 10,
            parallel_environments=[
                dict(instance=index, eval_spec=dict(num_rollouts=quota))
                for index, quota in enumerate((4, 3, 3))
            ],
        )
        self.assertTrue(matching_result(row, 'abc', None, 10, 42, 0))
        self.assertFalse(
            matching_result(
                dict(row, execution_device='local'),
                'abc',
                None,
                10,
                42,
                0,
            )
        )
