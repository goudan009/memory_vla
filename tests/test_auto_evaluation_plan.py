import unittest
from workbench.jobs.auto_evaluation import validate_config
from benchmarks.b1k2026.evaluation.auto_evaluation import choose_sim


class AutoEvaluationTests(unittest.TestCase):
    def test_steps_and_preflight(self):
        request = dict(benchmark="b1k2026", finetune=dict(max_steps=20000, save_steps=5000))
        self.assertEqual(validate_config(dict(steps=[10000, 5000]), request)["steps"], [5000, 10000])
        with self.assertRaises(ValueError):
            validate_config(dict(steps=[7500]), request)
        with self.assertRaises(ValueError):
            validate_config(dict(steps=[5000]), dict(request, preflight_only=True))

    def test_resource_order(self):
        g = [dict(index=0, total_mb=49152, used_mb=20000), dict(index=1, total_mb=49152, used_mb=1000)]
        self.assertEqual(choose_sim(g, set(), 10), (0, 1))
        self.assertEqual(choose_sim(g, {0}, 10), (1, 2))
        self.assertIsNone(choose_sim(g, {0, 1}, 10))
