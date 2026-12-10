"""Pure CPU tests for the opt-in relative quantile adapter."""
import copy
import unittest
import numpy as np
from benchmarks.b1k2026.relative_quantile import (
    GROUPS, effective_statistics, verify_effective, bounds_digest,
)


class RelativeQuantileTests(unittest.TestCase):
    def stats(self):
        groups = {}
        for name, dim in GROUPS.items():
            shape = (16, dim)
            groups[name] = {k: np.full(shape, v).tolist() for k, v in
                            (("min", -.5), ("max", .6), ("q01", -.012),
                             ("q99", .008), ("mean", 0.), ("std", .01))}
        return {"new_embodiment": {"relative_action": groups,
                "state": {"keep": 42}, "action": {"keep": 43}},
                "other": {"keep": 44}}

    def test_opt_in_copy_and_native_reload(self):
        raw = self.stats()
        original = copy.deepcopy(raw)
        eff = effective_statistics(raw)
        self.assertEqual(raw, original)
        self.assertEqual(eff["other"], raw["other"])
        for k in ("state", "action"):
            self.assertEqual(eff["new_embodiment"][k], raw["new_embodiment"][k])
        for k in GROUPS:
            g = eff["new_embodiment"]["relative_action"][k]
            lo, hi = np.array(g["min"]), np.array(g["max"])
            np.testing.assert_array_equal(lo, g["q01"])
            np.testing.assert_array_equal(hi, g["q99"])
            for x in (lo, hi, np.zeros_like(lo), (lo+hi)/2):
                n = 2*(x-lo)/(hi-lo)-1
                np.testing.assert_allclose((np.clip(n,-1,1)+1)*.5*(hi-lo)+lo, x, atol=1e-12)
        self.assertEqual(effective_statistics(eff), eff)
        self.assertEqual(verify_effective(eff, raw), bounds_digest(eff))

    def test_degenerate_and_invalid(self):
        raw = self.stats()
        g = raw["new_embodiment"]["relative_action"]["left_arm"]
        g["q01"][0][0] = g["q99"][0][0] = 0.
        eff = effective_statistics(raw)["new_embodiment"]["relative_action"]["left_arm"]
        self.assertLess(eff["min"][0][0], 0.)
        self.assertGreater(eff["max"][0][0], 0.)
        self.assertFalse(np.isclose(eff["min"][0][0], eff["max"][0][0]))
        g["q01"][0][0] = float("nan")
        with self.assertRaises(ValueError):
            effective_statistics(raw)
