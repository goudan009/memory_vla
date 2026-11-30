import unittest
from benchmarks.b1k2026.stages import StageRegistry
from benchmarks.b1k2026.stages.catalog import preview_from_audit


class CatalogTest(unittest.TestCase):
    def setUp(self):
        self.r=StageRegistry(dict(schema_version=1,task_id=40,dataset_revision="fixture",
            annotation_revision="fixture",task_prompt="task",
            stages=[dict(stage_id=s,label=s) for s in ("a","b")],
            episodes=[dict(source_episode_id=i,length=20,occurrences=[
                dict(stage_id="a",occurrence_id="a",start=0,end=10),
                dict(stage_id="b",occurrence_id="b",start=10,end=20)]) for i in (1,2)]))
        self.a=dict(schema_version=1,registry_sha256=self.r.sha256,device="a100",task_id=40,
            data_manifest_sha256="a"*64,action_offsets=[0,1,2],
            splits={name:[dict(source_episode_id=i,length=20,valid_length=18)]
                    for name,i in (("train",1),("validation",2))})

    def test_counts(self):
        p=preview_from_audit(self.r,["b"],self.a,"a100",2)
        self.assertEqual(p["splits"]["train"]["effective_anchors"],4)
        self.assertEqual(p["splits"]["train"]["native_anchors"],9)
        self.assertFalse(p["execution_verified"])

    def test_overlap(self):
        self.a["splits"]["validation"]=self.a["splits"]["train"]
        with self.assertRaises(ValueError):
            preview_from_audit(self.r,["b"],self.a,"a100",2)
