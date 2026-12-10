import unittest
from benchmarks.b1k2026.evaluation.spatial_truth import pose,robot_spatial,stage_target,task40_targets
from types import SimpleNamespace,ModuleType
from unittest.mock import patch
from benchmarks.b1k2026.evaluation.task40_predicates import STAGE_IDS

class Robot:
    arm_names=("left","right")
    def get_position_orientation(self):return [1,2,3],[0,0,0,1]
    def get_eef_pose(self,arm):
        return ([4,5,6] if arm=="left" else [7,8,9]),[0,0,0,1]

class SpatialTruthTest(unittest.TestCase):
    def test_world_poses(self):
        value=robot_spatial(Robot())
        self.assertEqual(value["robot_pose"]["position"],[1,2,3])
        self.assertEqual(value["eef_poses"]["right"]["position"],[7,8,9])
    def test_invalid_quaternion(self):
        with self.assertRaises(ValueError):pose(([1,2,3],[0,0,0,0]))
    def test_no_fabricated_handle(self):
        origin=dict(position=[1,2,3],quaternion=[0,0,0,1],reference="object_origin")
        targets={"microwave":origin}
        v=stage_target(STAGE_IDS[1],targets)
        self.assertIsNone(v["operation_pose"])
        self.assertEqual(v["operation_pose_status"],"unregistered")
        self.assertEqual(v["object_origin"],origin)
    def test_runtime_toggle_marker_interface(self):
        import sys
        class Toggle:pass
        marker=SimpleNamespace(get_position_orientation=lambda:([1,2,3],[0,0,0,1]))
        microwave=SimpleNamespace(name="microwave_hjjxmi_0",
            get_position_orientation=lambda:([0,0,0],[0,0,0,1]),
            states={Toggle:SimpleNamespace(marker=marker)})
        scene=SimpleNamespace(object_registry=lambda key,name:microwave if name==microwave.name else None)
        module=ModuleType("omnigibson.object_states")
        module.ToggledOn=Toggle
        with patch.dict(sys.modules,{"omnigibson.object_states":module}):
            actual=task40_targets(scene)
        self.assertEqual(actual["toggle_marker"]["position"],[1,2,3])
        self.assertEqual(actual["toggle_marker"]["reference"],"simulator_toggle_marker")
    def test_toggle_marker(self):
        marker=dict(position=[1,2,3],quaternion=[0,0,0,1],reference="simulator_toggle_marker")
        v=stage_target(STAGE_IDS[7],{"toggle_marker":marker})
        self.assertEqual(v["operation_pose"],marker)
        self.assertIsNone(stage_target(None,{}))

if __name__=="__main__":unittest.main()
