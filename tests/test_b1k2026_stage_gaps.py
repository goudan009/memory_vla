import unittest
from benchmarks.b1k2026.stages import StageRegistry,evaluation_plan,training_anchors


def registry(gaps, third=False):
    stages=[dict(stage_id=s,label=s) for s in ("a","b","c")]
    occurrences=[dict(stage_id="a",occurrence_id="a",start=0,end=10),
                 dict(stage_id="b",occurrence_id="b",start=13,end=23)]
    if third:
        occurrences.insert(1,dict(stage_id="c",occurrence_id="c",start=10,end=13))
    raw=[dict(frame_duration=[o["start"],o["end"]]) for o in occurrences]
    return StageRegistry(dict(schema_version=1,task_id=40,dataset_revision="fixture",
        annotation_revision="fixture",task_prompt="task",stages=stages,
        episodes=[dict(source_episode_id=1,length=30,occurrences=occurrences,
            annotation_gaps=gaps,raw_annotation=dict(skill_annotation=raw))]))


class StageGapTests(unittest.TestCase):
    def test_audited_gap(self):
        r=registry([[10,13]])
        p=evaluation_plan(r,r.select(["a","b"]),1)
        self.assertEqual(p["units"][0]["transition_gaps"],[[10,13]])
        anchors=training_anchors(r,r.select(["a","b"]),1,valid_length=28,action_offsets=[0,1,2])
        self.assertEqual(list(anchors),list(range(0,8))+list(range(13,21)))

    def test_unknown_gap_or_unselected(self):
        for r in (registry([]),registry([[10,13]],third=True)):
            with self.assertRaises(ValueError):
                evaluation_plan(r,r.select(["a","b"]),1)
