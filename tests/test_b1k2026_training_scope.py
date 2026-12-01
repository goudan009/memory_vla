import unittest
from benchmarks.b1k2026.training_scope import enforce_scope, plan_scope


class TrainingScopeTest(unittest.TestCase):
    def test_full_and_unknown(self):
        enforce_scope(plan_scope({'request': {}}), None, 40)
        with self.assertRaises(ValueError):
            enforce_scope(plan_scope({'request': {'stage_selection': {'stage_ids': ['a']}}}), None, 40)

    def test_stage_cannot_be_evaluated_as_full_or_other_stage(self):
        scope = dict(kind='stage', label='开门', task_id=40, stage_ids=['a'],
                     registry_sha256='sha', language='task')
        selection = dict(stage_ids=['a'], registry_sha256='sha', language='task')
        enforce_scope(scope, selection, 40)
        for value in (None, dict(selection, stage_ids=['b']), dict(selection, registry_sha256='bad')):
            with self.assertRaises(ValueError):
                enforce_scope(scope, value, 40)
        with self.assertRaises(ValueError):
            enforce_scope(scope, selection, 0)


if __name__ == '__main__':
    unittest.main()
