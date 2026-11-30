import unittest
from types import SimpleNamespace
from benchmarks.b1k2026.simulation.legacy_initial import named_joint_state,joint_target


class LegacyInitialTests(unittest.TestCase):
    def robot(self):
        return SimpleNamespace(joints={"b":SimpleNamespace(n_dof=1,dof_indices=[2]),
            "a":SimpleNamespace(n_dof=2,dof_indices=[0,1])},
            get_joint_positions=lambda normalized=False:[1.,2.,3.],
            get_joint_velocities=lambda normalized=False:[4.,5.,6.])

    def test_named_mapping_not_dict_order(self):
        r=self.robot()
        source=named_joint_state(r)
        self.assertEqual(source["b"]["position"],[3.])
        self.assertEqual(joint_target(r,source),([1.,2.,3.],[4.,5.,6.]))
        source["a"]["position"]=[10.,20.]
        self.assertEqual(joint_target(r,source)[0],[10.,20.,3.])

    def test_fail_closed(self):
        r=self.robot()
        source=named_joint_state(r)
        with self.assertRaises(ValueError):
            joint_target(r,{"b":source["b"]})
        source["a"]["position"]=[float("nan"),2.]
        with self.assertRaises(ValueError):
            joint_target(r,source)
        r.joints["b"].dof_indices=[1]
        with self.assertRaises(ValueError):
            named_joint_state(r)
