import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.b1k2026.data.manifest import digest
from benchmarks.b1k2026.evaluation.stage_bundle import load_capture, load_plan_source, selected_capture
from benchmarks.b1k2026.evaluation.isaac_stage_backend import IsaacStageBackend
from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState
from benchmarks.b1k2026.evaluation.task40_predicates import STAGE_IDS


class DirectCaptureTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.job_id="20261201-001920-c8eb0e81"
        self.job=self.root/"outputs/benchmarks/web"/self.job_id
        self.job.mkdir(parents=True)
        registry_root=self.root/"outputs/b1k2026_stage_registry"
        registry_root.mkdir(parents=True)
        (registry_root/"task040.json").write_text("{}")
        raw=self.root/"raw.hdf5"
        raw.write_bytes(b"raw demonstration")
        self.registry=SimpleNamespace(sha256="a"*64)
        self.req=dict(occurrence_id="skill_3",stage_id=STAGE_IDS[3],source_episode_id=8180,
                      raw_path=str(raw),raw_sha256=digest(raw),start_action_index=10,
                      end_action_index_exclusive=20)
        self.frozen=dict(split="validation",registry_sha256=self.registry.sha256,requests=[self.req])
        self.spec=dict(requests=self.frozen,registry_sha256=self.registry.sha256,
                       behavior_revision="b"*40,source_sha256={"old.py":"old digest"},
                       official_source=dict(same_as_audited_raw=True))
        self.put("plan.json",dict(id=self.job_id,
            config=dict(kind="b1k2026_stage_restore",mode="official_state_capture",episode=8180),
            stages=[dict(spec=self.spec)]))
        self.put("state.json",dict(status="complete"))
        self.put("restore-spec.json",self.spec)
        self.snapshot=self.job/"candidate-skill_3.scene.json"
        self.snapshot.write_text("{}")
        self.report=dict(mode="official_state_capture",passed=True,include_contacts=True,
                         include_robot_control=True,registry_sha256=self.registry.sha256,
                         official_source=self.spec["official_source"],source_sha256=self.spec["source_sha256"],
                         frames={"10":{}},snapshots={"skill_3":dict(request=self.req,
                         path=self.snapshot.name,sha256=digest(self.snapshot),bindings={},
                         pose_inventory={},truth={},restore_verified=False)})
        self.put("restore.official_state_capture.json",self.report)
        self.mock=patch("benchmarks.b1k2026.evaluation.snapshot_requests.requests",
                        return_value=self.frozen)
        self.mock.start()
        self.addCleanup(self.mock.stop)

    def put(self,name,data):
        (self.job/name).write_text(json.dumps(data))

    def test_direct_capture_without_certification_or_current_source_hash(self):
        result=selected_capture(self.root,self.registry,stage_ids=[STAGE_IDS[3]])
        self.assertEqual(result["job_id"],self.job_id)
        self.assertIn("skill_3",result["available"])
        self.assertFalse(result["bundle"]["entries"]["skill_3"]["restore_verified"])
        self.assertFalse((self.job/"stage_bundle.json").exists())
        self.assertEqual(load_plan_source(self.root,self.registry,dict(snapshot_source="direct_capture",
            bundle_job=self.job_id,bundle_sha256=result["sha256"]))["sha256"],result["sha256"])

    def test_incomplete_or_corrupt_snapshot_rejected(self):
        self.put("state.json",dict(status="running"))
        with self.assertRaises(ValueError):
            load_capture(self.root,self.registry,self.job_id)
        self.put("state.json",dict(status="complete"))
        self.snapshot.write_text("changed")
        with self.assertRaisesRegex(ValueError,"snapshot identity"):
            load_capture(self.root,self.registry,self.job_id)

    def test_different_audited_boundary_rejected(self):
        self.mock.stop()
        with patch("benchmarks.b1k2026.evaluation.snapshot_requests.requests",
                   return_value=dict(requests=[dict(self.req,start_action_index=11)])):
            with self.assertRaisesRegex(ValueError,"boundaries changed"):
                load_capture(self.root,self.registry,self.job_id)


class BackendGateTests(unittest.TestCase):
    def test_direct_path_reaches_native_restore_without_expert_flag(self):
        from unittest.mock import Mock
        evaluator=SimpleNamespace(num_envs=1,env=Mock())
        store=Mock()
        store.restore.side_effect=InvalidStageState("actual restore failure")
        entry=dict(state_ref="native-state:test",restore_verified=False)
        strict=IsaacStageBackend(evaluator,store,{entry["state_ref"]:entry},None,
                                 task_prompt="task",render=lambda:None)
        with self.assertRaisesRegex(InvalidStageState,"unverified"):
            strict.restore(entry["state_ref"])
        store.restore.assert_not_called()
        direct=IsaacStageBackend(evaluator,store,{entry["state_ref"]:entry},None,
                                 task_prompt="task",render=lambda:None,require_certified=False)
        with self.assertRaisesRegex(InvalidStageState,"actual restore failure"):
            direct.restore(entry["state_ref"])
        store.restore.assert_called_once_with(entry)
