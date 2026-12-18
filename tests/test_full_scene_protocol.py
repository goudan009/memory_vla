import unittest
from types import SimpleNamespace
from unittest.mock import patch
from benchmarks.b1k2026.evaluation import full_scene_protocol as protocol


class FullSceneProtocolTest(unittest.TestCase):
    def test_two_workers_cover_ten_distinct_instances(self):
        ids = tuple(range(301, 321))
        allocated = [protocol.rollout_instances(ids, [ids[slot]], rollout, 2)[0]
                     for slot in range(2) for rollout in range(5)]
        self.assertEqual(set(allocated), set(ids[:10]))
        self.assertEqual(len(set(allocated)), 10)

    def test_single_worker_covers_ten_distinct_instances(self):
        ids = tuple(range(301, 321))
        self.assertEqual([protocol.rollout_instances(ids, [301], i, 1)[0]
                          for i in range(10)], list(ids[:10]))

    def test_position_error(self):
        self.assertAlmostEqual(protocol.position_error([1, 2, 3], [1.9, 2, 3]), 0.9)
        with self.assertRaises(ValueError):
            protocol.position_error([1, 2, 3], [float("nan"), 2, 3])

    def test_explicit_public_instance_seed_map_is_exact_uint32_mapping(self):
        ids = tuple(range(301, 311))
        mapping = {str(instance): instance * 17 for instance in ids}
        self.assertEqual(protocol.validate_paired_instance_seeds(ids, mapping), mapping)
        self.assertEqual(protocol.paired_rollout_seed([305], mapping), 305 * 17)
        with self.assertRaises(ValueError):
            protocol.validate_paired_instance_seeds(ids, {**mapping, '311': 5})
        with self.assertRaises(ValueError):
            protocol.validate_paired_instance_seeds(ids, {**mapping, '301': True})
        with self.assertRaises(ValueError):
            protocol.paired_rollout_seed([301, 302], mapping)

    def test_reset_retry_before_policy(self):
        class Evaluator:
            def __init__(self):
                self.env = SimpleNamespace(reset=lambda: "obs")
                self.instance_eval_states = [object()]
                self._workbench_rollout = 0
                self.loads = 0
                self.settles = 0
            def load_batch(self, instances):
                return self.env.reset()
            def _load_instance_state(self, instance, state):
                self.loads += 1
            def _settle_and_finalize(self, indices):
                self.settles += 1
        protocol.install_scene_guard(Evaluator, None)
        evaluator = Evaluator()
        with patch.object(protocol, "inspect_initial_scene", side_effect=[{"passed":False},{"passed":True}]):
            self.assertEqual(evaluator.load_batch({0:301}), "obs")
        self.assertEqual((evaluator.loads,evaluator.settles),(1,1))
        self.assertEqual(evaluator.env.reset(), "obs")
        with patch.object(protocol, "inspect_initial_scene", return_value={"passed":False}):
            with self.assertRaises(RuntimeError):
                evaluator.load_batch({0:301})
        self.assertEqual((evaluator.loads,evaluator.settles),(3,3))


    def test_forwarding_wrapper_reset_is_not_installed_on_inner_env(self):
        class Wrapper:
            def __init__(self):
                object.__setattr__(self, "env", SimpleNamespace(reset=lambda: "obs"))
            def __setattr__(self, key, value):
                setattr(self.env, key, value)
            def reset(self):
                return self.env.reset()
        class Evaluator:
            def __init__(self):
                self.env = Wrapper()
                self._workbench_rollout = 0
            def load_batch(self, instances):
                return self.env.reset()
        protocol.install_scene_guard(Evaluator, None)
        protocol.install_scene_guard(Evaluator, None)
        evaluator = Evaluator()
        original_inner = evaluator.env.env.reset
        with patch.object(protocol, "inspect_initial_scene", return_value={"passed": True}) as inspect:
            self.assertEqual(evaluator.load_batch({0: 301}), "obs")
            inspect.assert_called_once()
        self.assertIs(evaluator.env.env.reset, original_inner)
        self.assertNotIn("reset", vars(evaluator.env))
        self.assertEqual(evaluator.env.reset(), "obs")

if __name__ == "__main__":
    unittest.main()
