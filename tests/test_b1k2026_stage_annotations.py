"""Annotation coordinates and contextual identity, without real dataset files."""
from copy import deepcopy
import unittest

from benchmarks.b1k2026.stages.annotations import align_skills, learn_template, parse_annotation


def skill(idx, name, obj, lo, hi):
    return dict(skill_idx=idx, skill_id=[name], skill_description=[name], object_id=[[obj]],
                manipulating_object_id=[], skill_type=["test"], frame_duration=[lo, hi])


def annotation():
    return dict(meta_data=dict(valid_duration=[30, 100], task_duration=70), skill_annotation=[
        skill(9, "move", "microwave", 30, 40), skill(2, "open", "microwave", 40, 50),
        skill(20, "pick", "bag", 55, 65), skill(0, "move", "microwave", 65, 80),
        skill(7, "place", "bag", 85, 100)])


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.parsed = parse_annotation(annotation())
        self.stages = learn_template([self.parsed])

    def test_raw_origin_and_gaps(self):
        self.assertEqual(self.parsed["skills"][0]["frame_duration"], [30, 40])
        self.assertEqual(self.parsed["gaps"], [[50, 55], [80, 85]])

    def test_repeated_category_has_distinct_context(self):
        occurrences, unmatched = align_skills(self.parsed, self.stages)
        self.assertFalse(unmatched)
        self.assertNotEqual(occurrences[0]["stage_id"], occurrences[3]["stage_id"])
        self.assertNotIn("skill_prompt", occurrences[0])

    def test_ordinals_do_not_define_stage(self):
        changed = deepcopy(self.parsed)
        for i, s in enumerate(changed["skills"]):
            s["skill_idx"] = 100-i
        self.assertEqual([o["stage_id"] for o in align_skills(changed, self.stages)[0]],
                         [o["stage_id"] for o in align_skills(self.parsed, self.stages)[0]])

    def test_unknown_objects_are_not_coerced(self):
        changed = deepcopy(self.parsed)
        changed["skills"][2]["object_id"] = [["another bag"]]
        occurrences, unmatched = align_skills(changed, self.stages)
        self.assertEqual(len(unmatched), 1)
        self.assertEqual(unmatched[0]["skill_idx"], 20)
        self.assertEqual(len(occurrences), 4)  # Return navigation still anchored by place.

    def test_missing_and_reordered_skills_remain_visible(self):
        changed = deepcopy(self.parsed)
        del changed["skills"][1]
        occurrences, _ = align_skills(changed, self.stages)
        self.assertEqual(len(occurrences), 4)
        changed = deepcopy(self.parsed)
        changed["skills"][1], changed["skills"][2] = changed["skills"][2], changed["skills"][1]
        occurrences, _ = align_skills(changed, self.stages)
        order = [self.stages.index(next(s for s in self.stages if s["stage_id"] == o["stage_id"]))
                 for o in occurrences]
        self.assertNotEqual(order, sorted(order))

    def test_duplicate_instances_not_merged(self):
        changed = deepcopy(self.parsed)
        extra = deepcopy(changed["skills"][1])
        extra["skill_idx"] = 99
        changed["skills"].insert(2, extra)
        occurrences, _ = align_skills(changed, self.stages)
        opens = [o for o in occurrences if o["raw_annotation"]["skill_description"] == ["open"]]
        self.assertEqual(len(opens), 2)
        self.assertNotEqual(opens[0]["occurrence_id"], opens[1]["occurrence_id"])

    def test_same_object_at_wrong_semantic_position_not_coerced(self):
        changed = deepcopy(self.parsed)
        extra = deepcopy(changed["skills"][2])
        extra["skill_idx"] = 99
        changed["skills"].append(extra)  # Same pick category/object, but after place.
        occurrences, unmatched = align_skills(changed, self.stages)
        self.assertEqual(len(unmatched), 1)
        self.assertEqual(unmatched[0]["skill_idx"], 99)
        self.assertEqual(len(occurrences), 5)

    def test_overlap_zero_length_and_duplicate_rejected(self):
        for edit in (lambda a: a["skill_annotation"][1].update(frame_duration=[39, 50]),
                     lambda a: a["skill_annotation"][1].update(frame_duration=[40, 40]),
                     lambda a: a["skill_annotation"][1].update(skill_idx=9)):
            payload = annotation()
            edit(payload)
            with self.assertRaises(ValueError):
                parse_annotation(payload)

    def test_template_tie_rejected(self):
        changed = deepcopy(self.parsed)
        changed["skills"][1]["object_id"] = [["other"]]
        with self.assertRaises(ValueError):
            learn_template([self.parsed, changed])


if __name__ == "__main__":
    unittest.main()
