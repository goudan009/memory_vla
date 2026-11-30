import math
import unittest
from benchmarks.b1k2026.evaluation.task40_predicates import (
    STAGE_IDS, stage_goal, stage_precondition, navigation_reached)
from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState


class Task40PhysicalPredicateTest(unittest.TestCase):
    def truth(self, **updates):
        return dict(open=False, inside=False, held=False, on_bar=True,
                    toggled_on=False, at_navigation_target=False, **updates)

    def test_eight_physical_events(self):
        truth = self.truth()
        events = [dict(at_navigation_target=True), dict(open=True),
                  dict(at_navigation_target=True), dict(held=True, on_bar=False),
                  dict(at_navigation_target=True), dict(inside=True, held=False),
                  dict(open=False), dict(toggled_on=True)]
        for stage_id, event in zip(STAGE_IDS, events):
            truth['at_navigation_target'] = False
            self.assertTrue(stage_precondition(stage_id, truth))
            self.assertFalse(stage_goal(stage_id, truth))
            truth.update(event)
            self.assertTrue(stage_goal(stage_id, truth))

    def test_wrong_object_context_does_not_succeed(self):
        truth = self.truth()
        truth.update(toggled_on=True)
        self.assertFalse(stage_goal(STAGE_IDS[-1], truth))
        truth.update(held=True, on_bar=False, inside=True)
        self.assertFalse(stage_goal(STAGE_IDS[3], truth))
        self.assertFalse(stage_goal(STAGE_IDS[5], truth))
        truth.update(at_navigation_target=True, open=False)
        self.assertFalse(stage_goal(STAGE_IDS[4], truth))

    def test_navigation_requires_calibrated_pose_and_wrapped_heading(self):
        target = dict(calibration_verified=True, xy=[1, 2], yaw=math.pi-.01,
                      position_tolerance_m=.1, yaw_tolerance_rad=.05)
        yaw = -math.pi+.01
        orientation = [0, 0, math.sin(yaw/2), math.cos(yaw/2)]
        self.assertTrue(navigation_reached([1, 2, 0], orientation, target))
        self.assertFalse(navigation_reached([1.2, 2, 0], orientation, target))
        self.assertFalse(navigation_reached([1, 2, 0], [0, 0, 0, 1], target))
        target['calibration_verified'] = False
        with self.assertRaises(InvalidStageState):
            navigation_reached([1, 2, 0], orientation, target)
