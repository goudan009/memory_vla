"""Contract checks for the shared native object-state adapter."""
from enum import IntEnum
from types import SimpleNamespace
import unittest

from benchmarks.b1k2026.evaluation.task40_predicates import (
    STAGE_IDS, Task40Predicates, read_candidate_grasps, read_object_truth,
)
from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState


class Grasp(IntEnum):
    FALSE = -1
    UNKNOWN = 0
    TRUE = 1


class State:
    def __init__(self, value, *expected):
        self.value, self.expected = value, expected
        self.calls = 0

    def get_value(self, *args):
        if args != self.expected:
            raise AssertionError("native predicate called with wrong object")
        self.calls += 1
        return self.value


class NativeObjectTruthTest(unittest.TestCase):
    def setup_objects(self):
        microwave, bag, bar = [SimpleNamespace(states={}) for _ in range(3)]
        microwave.states.update(open=State(True), toggle=State(False))
        bag.states.update(inside=State(False, microwave), on=State(True, bar))
        return dict(microwave=microwave, bag=bag, bar=bar)

    def robot(self, objects, left, right):
        calls = []
        def is_grasping(arm, *, candidate_obj):
            self.assertIs(candidate_obj, objects["bag"])
            calls.append(arm)
            return {"left":left,"right":right}[arm]
        return SimpleNamespace(arm_names=["left","right"],is_grasping=is_grasping), calls

    def test_native_false_is_not_truthy_hold(self):
        objects = self.setup_objects()
        robot, calls = self.robot(objects, Grasp.FALSE, Grasp.FALSE)
        grasps = read_candidate_grasps(robot, objects["bag"])
        self.assertEqual(calls, ["left","right"])
        truth = read_object_truth(objects, grasps, ("open","inside","on","toggle"), Grasp)
        self.assertEqual(truth, dict(open=True,inside=False,on_bar=True,
                                    toggled_on=False,held=False,grasp_unknown=False))
        self.assertTrue(all(s.calls==1 for o in objects.values() for s in o.states.values()))

    def test_trace_preserves_unknown_but_stage_rejects_it(self):
        objects = self.setup_objects()
        robot, _ = self.robot(objects, Grasp.UNKNOWN, Grasp.TRUE)
        states = ("open","inside","on","toggle")
        truth = read_object_truth(objects, read_candidate_grasps(robot,objects["bag"]), states, Grasp)
        self.assertTrue(truth["held"])
        self.assertTrue(truth["grasp_unknown"])
        predicate = Task40Predicates.__new__(Task40Predicates)
        predicate.objects, predicate.robot = objects, robot
        predicate.states, predicate.grasp_state = states, Grasp
        predicate.goals = {"goal":{"stage_id":STAGE_IDS[3]}}
        with self.assertRaises(InvalidStageState):
            predicate.truth("goal")

    def test_stage_retains_original_output_contract(self):
        objects = self.setup_objects()
        robot, _ = self.robot(objects, Grasp.FALSE, Grasp.TRUE)
        predicate = Task40Predicates.__new__(Task40Predicates)
        predicate.objects, predicate.robot = objects, robot
        predicate.states, predicate.grasp_state = ("open","inside","on","toggle"), Grasp
        predicate.goals = {"goal":{"stage_id":STAGE_IDS[3]}}
        self.assertEqual(predicate.truth("goal"),
            dict(open=True,inside=False,on_bar=True,toggled_on=False,
                 held=True,at_navigation_target=False))


if __name__ == "__main__":
    unittest.main()
