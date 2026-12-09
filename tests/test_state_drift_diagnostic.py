"""CPU tests for the bounded state-only diagnostic, no model or GPU."""
import unittest
import numpy as np
from benchmarks.b1k2026.diagnostics.state_drift import (
    AXES, PROBE_AXES, conditions, _distribution, _bounds, MAX_FORWARDS, TICKS
)


class TestStateDrift(unittest.TestCase):
    def test_state_only_and_budget(self):
        obs={"robot::proprio":np.zeros((1,61),np.float32),
             "robot::cam_rel_poses":np.zeros((1,21),np.float32),
             "camera::rgb":np.zeros((1,2,2,4),np.uint8)}
        rows=list(conditions(obs))
        self.assertEqual(len(rows)*len(TICKS),MAX_FORWARDS)
        for key,name,offset,changed in rows:
            if name:
                i=AXES[name][2]
                self.assertEqual(np.flatnonzero(changed["robot::proprio"].reshape(61)).tolist(),[i])
                self.assertAlmostEqual(float(changed["robot::proprio"][0,i]),np.deg2rad(offset),places=7)
            self.assertTrue(np.array_equal(changed["camera::rgb"],obs["camera::rgb"]))
            self.assertTrue(np.array_equal(changed["robot::cam_rel_poses"],obs["robot::cam_rel_poses"]))
        self.assertFalse(obs["robot::proprio"].any())

    def test_limits(self):
        obs={"robot::proprio":np.zeros((1,61),np.float32)}
        obs["robot::proprio"][0,AXES["left_arm_joint6"][2]]=1.04
        with self.assertRaises(ValueError):
            list(conditions(obs))

    def test_signed_distribution(self):
        self.assertEqual(_distribution([]),{"n":0})
        a=_distribution([-1.,-2.,3.])
        self.assertAlmostEqual(a["mean"],0.)
        self.assertAlmostEqual(a["negative_fraction"],2/3)
        self.assertEqual(a["median"],-1.)

    def test_per_horizon_bounds(self):
        class Proc:
            norm_params={"new_embodiment":{"action":{"left_arm":{
                "min":np.full((16,7),-.2),"max":np.full((16,7),.4)}}}}
        lo,hi=_bounds(Proc(),"new_embodiment","left_arm",5)
        self.assertEqual(lo.shape,(16,))
        self.assertAlmostEqual(float(2*(-lo[0])/(hi[0]-lo[0])-1),-1/3)
