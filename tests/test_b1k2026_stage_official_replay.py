import unittest
from benchmarks.b1k2026.simulation.official_replay import callback_boundary,pose_errors
from benchmarks.b1k2026.simulation.official_raw import make_manifest,FILE


class OfficialReplayTests(unittest.TestCase):
    def test_pinned_callback_contract(self):
        self.assertEqual(callback_boundary(0,0),(0,"initial_load"))
        self.assertEqual(callback_boundary(1,0),(0,"initial_propagated"))
        self.assertEqual(callback_boundary(2,0),(0,"before_action"))
        self.assertEqual(callback_boundary(3,0),(0,"after_action"))
        self.assertEqual(callback_boundary(4,1),(1,"before_action"))
        self.assertEqual(callback_boundary(2+2*780,780),(780,"before_action"))
        with self.assertRaises(ValueError):
            callback_boundary(4,0)

    def test_single_file(self):
        self.assertEqual(make_manifest("a"*40,FILE,123,"b"*64)["resources"][0]["files"][0]["bytes"],123)
        for args in (("main",FILE,123,"b"*64),("a"*40,"../bad",123,"b"*64),
                     ("a"*40,FILE,0,"b"*64),("a"*40,FILE,123,"unknown")):
            with self.assertRaises(ValueError):
                make_manifest(*args)

    def test_quaternion_sign_and_topology(self):
        a=dict(objects={"robot":dict(position=[1.,2.,3.],quaternion=[0.,0.,0.,1.])},robot_joints=[1.,2.])
        b=dict(objects={"robot":dict(position=[1.,2.,3.],quaternion=[0.,0.,0.,-1.])},robot_joints=[1.,2.])
        self.assertEqual(pose_errors(a,b),dict(max_object_position_error=0.,max_object_quaternion_error=0.,max_robot_joint_error=0.))
        with self.assertRaises(ValueError):
            pose_errors(a,dict(objects={},robot_joints=[1.,2.]))
