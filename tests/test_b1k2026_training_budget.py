import unittest
from benchmarks.b1k2026.training.budget import execution_budget

class TrainingBudgetTest(unittest.TestCase):
    def test_execution_budget(self):
        for budget in (120, 5000):
            plan = dict(optimizer_steps=20000, request=dict(stop_after_steps=budget))
            self.assertEqual(execution_budget(plan), dict(max_steps=budget, planned_stop_steps=budget, scheduler_max_steps=20000))
            self.assertEqual(execution_budget(plan, 100)['max_steps'], 100)
            self.assertEqual(execution_budget(plan, 19000)['max_steps'], budget)
        self.assertEqual(execution_budget(dict(optimizer_steps=20000, request={})), dict(max_steps=20000, planned_stop_steps=20000, scheduler_max_steps=20000))
