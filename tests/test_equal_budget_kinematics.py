"""CPU-only tests on the SHA-verified R1Pro URDF (not physical validation)."""
import copy
import json
import math
import unittest
from unittest.mock import Mock

import numpy as np

from benchmarks.b1k2026.inference.equal_budget_kinematics import (
    ACT, ACTION_IDS, RAW_IDS, DRIFT_MODE, FUTURE_MODE, EqualBudgetGuide,
    validate_guide_thresholds,
)


class EqualBudgetKinematicTests(unittest.TestCase):
    # The production default deadline is 33.3ms. Longer CPU test budget
    # verifies the optimizer, not the real-time gate; a separate test forces
    # the timeout fallback. No measured real-time claim is made here.
    def guide(self, mode, horizon=2, **kw):
        settings = dict(solver_time_budget_ms=5000, solver_max_iterations=100)
        if mode == FUTURE_MODE:
            settings['H_plan'] = horizon
        return EqualBudgetGuide(mode, settings | kw)

    def setUp(self):
        self.q = np.zeros(61)
        self.a = np.zeros(23)
        self.a[[14, 22]] = [-0.35, 0.71]
        self.a[3], self.a[7], self.a[0] = 0.02, 0.025, 0.02
        self.chunk = np.repeat(self.a[None, :], 16, axis=0)
        self.chunk[1:, 3], self.chunk[1:, 7] = 0.03, 0.035

    def assert_verified(self, guide, out, info, *, previous=None):
        self.assertIsNotNone(out, info)
        self.assertTrue(info['solved'], info)
        ok, detail = guide.validate_candidate(self.a, self.q, previous, out)
        self.assertTrue(ok, detail)
        np.testing.assert_array_equal(out[[14, 22]], self.a[[14, 22]])
        self.assertLessEqual(detail['first_position_residual_max_mm'], 0.5)
        self.assertLessEqual(detail['first_orientation_residual_max_deg'], 0.2)
        json.dumps(info, allow_nan=False)
        # No proposal may mutate the cumulative committed budget.
        self.assertEqual(guide._joint_used, 0.)
        self.assertEqual(guide._base_used, 0.)

    def test_configuration_equal_and_strict(self):
        drift = validate_guide_thresholds(DRIFT_MODE)
        future = validate_guide_thresholds(FUTURE_MODE)
        self.assertEqual(future.pop('H_plan'), 16)
        self.assertEqual(drift, future)
        for bad in ({'H_plan': True}, {'H_plan': 17}, {'unknown': 1},
                    {'position_tolerance_m': 0.2}, {'orientation_tolerance_rad': np.nan},
                    {'solver_time_budget_ms': -1}, {'solver_max_iterations': 1.5}):
            with self.assertRaises(ValueError):
                validate_guide_thresholds(FUTURE_MODE, bad)
        with self.assertRaises(ValueError):
            validate_guide_thresholds(DRIFT_MODE, {'H_plan': 1})
        with self.assertRaises(ValueError):
            self.guide(DRIFT_MODE, unknown=1)
        with self.assertRaises(ValueError):
            self.guide(FUTURE_MODE, base_step_limit=0.051)

    def test_drift_does_not_read_future_and_respects_budgets(self):
        class Poison:
            def __array__(self, *args, **kwargs):
                raise AssertionError('drift mode must never convert chunk')
        g = self.guide(DRIFT_MODE)
        out, info = g.propose(self.a, self.q, None, Poison())
        self.assert_verified(g, out, info)
        self.assertFalse(info['future_chunk_read'])
        self.assertTrue(info['applied'])
        # Real URDF nontrivial correction, not simply MODEL passing through.
        self.assertGreater(np.linalg.norm(out[3:7]-self.a[3:7]), 1e-4)
        self.assertLess(np.linalg.norm(out[3:7]), np.linalg.norm(self.a[3:7]))
        self.assertLessEqual(np.max(np.abs(out[ACT])), math.radians(2)+1e-10)
        self.assertLessEqual(np.max(np.abs(out[:3])), 0.05+1e-10)
        pending = copy.deepcopy(g)
        pending.commit(self.a, out)
        self.assertAlmostEqual(pending._joint_used, np.abs(out[ACT]-self.a[ACT]).sum())
        self.assertAlmostEqual(pending._base_used, np.abs(out[:3]-self.a[:3]).sum())
        self.assertEqual(g._joint_used, 0.)
        pending.reset()
        self.assertIsNone(pending._torso_anchor)
        self.assertEqual(pending._base_used, 0.)

    def test_future_lexicographic_solve_and_dual_wrist_hold(self):
        g = self.guide(FUTURE_MODE)
        out, info = g.propose(self.a, self.q, None, self.chunk)
        self.assert_verified(g, out, info)
        self.assertTrue(info['future_chunk_read'])
        self.assertEqual(info['horizon'], 2)
        self.assertTrue(info['applied'])
        self.assertLessEqual(info['future_max_normalized'], info['primary_max_normalized']+1e-6)
        self.assertGreater(np.linalg.norm(out[3:7]-self.a[3:7]), 1e-4)
        # H>1 genuinely selects a different command than the no-future solve.
        baseline, _ = self.guide(DRIFT_MODE).propose(self.a, self.q, None)
        self.assertGreater(np.linalg.norm(out-baseline), 1e-5)

    def test_h1_is_identical_and_uses_original_te_not_raw_chunk0(self):
        chunk = self.chunk.copy()
        chunk[0, [0, 3, 7]] = [-0.7, 0.5, -0.4]
        d = self.guide(DRIFT_MODE)
        f = self.guide(FUTURE_MODE, horizon=1)
        a, di = d.propose(self.a, self.q, None)
        b, fi = f.propose(self.a, self.q, None, chunk)
        self.assert_verified(d, a, di)
        self.assert_verified(f, b, fi)
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=0.)

    def test_actual_previous_final_and_urdf_checked_after_cast(self):
        g = self.guide(DRIFT_MODE)
        ok, detail = g.validate_candidate(self.a, self.q, None, self.a.astype(np.float32))
        # Gripper values are expected to come from actual dispatch dtype;
        # canonical model and final must be compared in the same dtype.
        self.assertFalse(ok)
        self.assertFalse(detail['gripper_ok'])
        nominal = self.a.astype(np.float32)
        ok, _ = g.validate_candidate(nominal, self.q, None, nominal)
        self.assertTrue(ok)
        bad = nominal.copy(); bad[3] = 9.
        ok, _ = g.validate_candidate(nominal, self.q, None, bad)
        self.assertFalse(ok)
        previous = nominal.copy(); previous[0] = -.1
        ok, detail = g.validate_candidate(nominal, self.q, previous, nominal)
        self.assertFalse(ok); self.assertFalse(detail['slew_ok'])
        prev = nominal.copy(); prev[3] = 1.2
        candidate, info = g.propose(nominal, self.q, prev)
        self.assertIsNone(candidate); self.assertEqual(info['reason'], 'incompatible_first_step_bounds')

    def test_failure_closed_timeout_missing_chunk_and_solver_exception(self):
        g = self.guide(FUTURE_MODE)
        for missing in (None, np.zeros((8, 23)), np.full((16, 23), np.nan)):
            a, info = g.propose(self.a, self.q, None, missing)
            self.assertIsNone(a); self.assertEqual(info['reason'], 'missing_or_invalid_native_chunk')
        g._minimize = Mock(side_effect=RuntimeError('test failure'))
        a, info = g.propose(self.a, self.q, None, self.chunk)
        self.assertIsNone(a); self.assertEqual(info['reason'], 'kinematics_or_solver_error')
        timed = self.guide(FUTURE_MODE, solver_time_budget_ms=1e-8)
        a, info = timed.propose(self.a, self.q, None, self.chunk)
        self.assertIsNone(a); self.assertEqual(info['reason'], 'solver_time_budget_exceeded')
        self.assertFalse(info['applied'])
        json.dumps(info, allow_nan=False)

    def test_cumulative_limit_check(self):
        g = self.guide(DRIFT_MODE)
        bad = self.a.copy(); bad[3:14] += .05
        ok, detail = g.validate_candidate(self.a, self.q, None, bad)
        self.assertFalse(ok); self.assertFalse(detail['budget_ok'])
        with self.assertRaises(ValueError):
            g.commit(self.a, bad)
        self.assertEqual(g._joint_used, 0.)
        g._base_used = g.config['base_cumulative_limit']
        a, info = g.propose(self.a, self.q, None)
        self.assertIsNone(a); self.assertTrue(info['budget_limit_reached'])

    def test_analytic_pose_jacobian_matches_nonlinear_difference(self):
        g = self.guide(FUTURE_MODE)
        u = self.chunk[:2, ACTION_IDS].copy()
        u[:, :3] = [[.1, -.12, .2], [.15, .02, -.18]]
        joints = self.q[RAW_IDS]
        reference, _ = g._rollout(u+0.005, joints)
        errors, J = g._pose_error(u, joints, reference, jacobian=True)
        eps = 1e-7
        for col in (0, 1, 2, 3, 8, 16, 21, 22, 23, 24, 38):
            d = np.zeros(42); d[col] = eps
            plus = g._pose_error(u+d.reshape(2, 21), joints, reference)[0]
            minus = g._pose_error(u-d.reshape(2, 21), joints, reference)[0]
            np.testing.assert_allclose((plus-minus)/(2*eps), J[:, :, col], atol=3e-5, rtol=3e-5)

    def test_full_horizon_static_global_optimum(self):
        g = self.guide(FUTURE_MODE, horizon=16)
        model = self.a.copy(); model[ACTION_IDS] = 0.
        out, detail = g.propose(model, self.q, None, np.repeat(model[None], 16, axis=0))
        self.assertIsNotNone(out, detail)
        self.assertTrue(detail['solved'])
        self.assertEqual(detail['horizon'], 16)
        np.testing.assert_array_equal(out, model)
        self.assertEqual(detail['reason'], 'zero_motion_optimum')


if __name__ == '__main__':
    unittest.main()
