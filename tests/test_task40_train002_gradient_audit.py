"""Pure-stdlib coverage for the Train002 gradient entry (no checkpoint/torch)."""
import importlib.util
from pathlib import Path
import unittest

path=Path(__file__).parent/"engineering"/"task40_train002_gradient_audit.py"
spec=importlib.util.spec_from_file_location("task40_train002_gradient_audit",path)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class GradientEntryTests(unittest.TestCase):
    def test_deterministic_anchors_interleave_distinct_episodes(self):
        valid={(e,i) for e in (8180,8181) for i in range(24)}
        self.assertEqual(module.pick_windows(valid,{8181:24,8180:24},2),
                         [(8180,3),(8181,3)])
    def test_no_cross_episode_or_partial_lookahead(self):
        valid={(8180,i) for i in range(10)}|{(8181,i) for i in range(10,26)}
        with self.assertRaisesRegex(ValueError,"only 0/1"):
            module.pick_windows(valid,{8180:26,8181:26},1)
    def test_raw_state_hash_uses_full_finite_physical_state(self):
        self.assertNotEqual(module.state_hash([0.]*61),module.state_hash([0.]*60+[1.]))
        with self.assertRaises(ValueError):module.state_hash([0.]*60)
        with self.assertRaises(ValueError):module.state_hash([0.]*60+[float("nan")])
