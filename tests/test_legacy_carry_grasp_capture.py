"""CPU contract tests for legacy assisted-grasp snapshot reconstruction."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from benchmarks.b1k2026.simulation import official_replay, semantic_trace
from benchmarks.b1k2026.evaluation.task40_predicates import OBJECTS


class ClosingControl:
    def __lt__(self, other):
        return self

    def any(self):
        return True


class LegacyCarryCaptureTest(unittest.TestCase):
    def setUp(self):
        self.truth = dict(open=True, inside=False, held=False, on_bar=False,
                          toggled_on=False, grasp_unknown=False)
        self.bag = object()
        self.held = False
        self.robot = MagicMock()
        self.robot.grasping_mode = "assisted"
        self.robot.arm_names = ["right"]
        self.robot.controllers = {"gripper_right": ("group", 0)}
        self.robot._grasping_direction = "lower"
        self.robot.joint_upper_limits = [1]
        self.robot.is_grasping.side_effect = lambda arm, candidate_obj=None: 1 if self.held else -1
        self.robot._calculate_in_hand_object.return_value = (self.bag, "link")
        self.robot._maybe_establish_grasp.side_effect = self.establish
        scene = MagicMock()
        scene.objects = []
        scene.object_registry.side_effect = lambda key, name: self.bag if name == OBJECTS["bag"] else None
        self.env = SimpleNamespace(robots=[[self.robot]], scene=scene)
        self.sim = MagicMock()
        self.sim.dump_state.return_value = {"raw": True}
        controllers = SimpleNamespace(
            ControllerView=SimpleNamespace(get_control=lambda *a: ClosingControl(),
                get_dof_idx=lambda *a: 0, get_control_type=lambda *a: "position"),
            ControlType=SimpleNamespace(POSITION="position"),
            IsGraspingState=SimpleNamespace(FALSE=-1, TRUE=1))
        self.modules = {"omnigibson": SimpleNamespace(sim=self.sim),
                        "omnigibson.controllers": controllers}

    def establish(self, **kwargs):
        self.assertIs(kwargs["target_obj"], self.bag)
        self.held = True

    def reconstruct(self, error=0.001):
        with patch.dict(sys.modules, self.modules), \
             patch.object(official_replay, "pose_inventory", return_value={}), \
             patch.object(official_replay, "pose_errors", return_value={"error": error}), \
             patch.object(semantic_trace, "physical_observation",
                          side_effect=lambda *a: {"truth": dict(self.truth, held=self.held)}):
            return official_replay.restore_legacy_carry_grasp(self.env, 2190, self.truth)

    def test_native_contact_recovers_grasp_without_teleport(self):
        truth, evidence = self.reconstruct()
        self.assertTrue(truth["held"])
        self.assertTrue(evidence["accepted"])
        self.assertFalse(evidence["source_truth"]["held"])
        self.robot._maybe_establish_grasp.assert_called_once()
        self.sim.load_state.assert_not_called()

    def test_missing_contact_does_not_invent_grasp(self):
        self.robot._calculate_in_hand_object.return_value = None
        truth, evidence = self.reconstruct()
        self.assertFalse(truth["held"])
        self.assertFalse(evidence["accepted"])
        self.robot._maybe_establish_grasp.assert_not_called()
        self.sim.load_state.assert_called_once_with({"raw": True}, serialized=False)

    def test_excess_pose_drift_rejects_derived_capture(self):
        truth, evidence = self.reconstruct(error=0.01)
        self.assertFalse(truth["held"])
        self.assertFalse(evidence["accepted"])
        self.sim.load_state.assert_called_once()

    def test_bag_on_counter_is_not_reconstructed(self):
        self.truth["on_bar"] = True
        truth, evidence = self.reconstruct()
        self.assertFalse(truth["held"])
        self.assertFalse(evidence["accepted"])
        self.robot._maybe_establish_grasp.assert_not_called()
        self.sim.step_physics.assert_not_called()


if __name__ == "__main__":
    unittest.main()
