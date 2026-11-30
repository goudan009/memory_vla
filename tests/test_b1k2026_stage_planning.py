import unittest
from benchmarks.b1k2026.stages import StageRegistry, evaluation_plan, training_anchors


def registry():
    return StageRegistry(dict(schema_version=1, task_id=40, dataset_revision="fixture",
        annotation_revision="fixture", task_prompt="make popcorn",
        stages=[dict(stage_id=s, label=s) for s in ("a", "b", "c", "d")],
        episodes=[dict(source_episode_id=200, length=44, occurrences=[
            dict(stage_id=s, occurrence_id=s, start=i*10, end=(i+1)*10,
                 state_ref="state/"+s, goal_ref="goal/"+s, skill_prompt=s)
            for i, s in enumerate(("a", "b", "c", "d"))])]))


class StagePlanningTests(unittest.TestCase):
    def setUp(self):
        self.r = registry()

    def anchors(self, ids, language="task", stride=1):
        return list(training_anchors(self.r, self.r.select(ids, language=language), 200,
                    valid_length=40, action_offsets=(0, 1, 2), stride=stride))

    def test_full_preserves_native_domain(self):
        self.assertEqual(self.anchors(["a", "b", "c", "d"], stride=4), list(range(0, 40, 4)))
        self.assertEqual(evaluation_plan(self.r, self.r.select(list(self.r.ids)))["route"],
                         "official_full")

    def test_contiguous_train_windows(self):
        self.assertEqual(self.anchors(["b", "c"]), list(range(10, 28)))
        self.assertEqual(self.anchors(["b", "c"], language="skill"),
                         list(range(10, 18))+list(range(20, 28)))

    def test_disjoint_train_stride(self):
        self.assertEqual(self.anchors(["b", "d"], stride=4), [12, 16, 32, 36])

    def test_eval_selection(self):
        p = evaluation_plan(self.r, self.r.select(["c", "b"]), 200)
        self.assertEqual(len(p["units"]), 1)
        self.assertEqual(p["units"][0]["start_frame"], 10)
        self.assertFalse(p["execution_verified"])
        with self.assertRaises(ValueError):
            evaluation_plan(self.r, self.r.select(["a", "c"]), 200)
        p = evaluation_plan(self.r, self.r.select(["a", "c"], execution="independent"), 200)
        self.assertEqual(len(p["units"]), 2)

    def test_invalid(self):
        for ids in ([], ["a", "a"], ["z"]):
            with self.assertRaises(ValueError):
                self.r.select(ids)
        with self.assertRaises(ValueError):
            evaluation_plan(self.r, self.r.select(["b"]), 0)


if __name__ == "__main__":
    unittest.main()
