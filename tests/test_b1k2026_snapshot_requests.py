import unittest
from benchmarks.b1k2026.evaluation.snapshot_requests import requests


class SnapshotRequestsTest(unittest.TestCase):
    def test_heldout_only(self):
        payload=dict(schema_version=1,task_id=40,dataset_revision="fixture",annotation_revision="fixture",
            task_prompt="task",stages=[dict(stage_id="a",label="a")],
            episodes=[dict(source_episode_id=i,split=s,length=20,raw_episode_id=i+100,
                task_instance_id=i,raw_hdf5=dict(path="raw",sha256="fixture",group="demo_0"),
                occurrences=[dict(stage_id="a",occurrence_id="s",start=3,end=12)])
                for i,s in [(1,"train"),(2,"validation")]])
        p=requests(payload,[2])
        self.assertEqual(p["requests"][0]["start_action_index"],3)
        self.assertFalse(p["requests"][0]["restore_verified"])
        with self.assertRaises(ValueError):
            requests(payload,[1])
