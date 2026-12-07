"""CPU-only tests of immutable deployment, artifact registration and cleanup."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from benchmarks.b1k2026.training.source_sync import REMOTE, file_manifest
from workbench.jobs.evaluation_pipeline import EvaluationPipeline
from workbench.resources.transfers import TransferService


def remote(root, manifest, action, stage=None):
    values=dict(ROOT=str(root),MANIFEST=manifest,ACTION=action,STAGE=stage)
    code="\n".join(k+"="+repr(v) for k,v in values.items())+"\n"+REMOTE
    result=subprocess.run([sys.executable,"-"],input=code,text=True,capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr)
    return json.loads(result.stdout)


class SourceSnapshotTests(unittest.TestCase):
    def test_publish_new_snapshot_without_changing_old_or_live(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            local=root/"local"
            local.mkdir()
            src=local/"worker.py"
            src.write_text("x=1\n")
            live=root/"b1k2026_live"
            live.mkdir()
            (live/"worker.py").write_text("old\n")
            store=root/"b1k2026_snapshots"
            first=file_manifest(local,[src])
            prepared=remote(store,first,"prepare")
            stage=Path(prepared["path"])
            (stage/src.name).write_bytes(src.read_bytes())
            first_path=Path(remote(store,first,"publish",str(stage))["path"])
            self.assertEqual(remote(store,first,"prepare")["path"],str(first_path))
            src.write_text("x=2\n")
            second=file_manifest(local,[src])
            prepared=remote(store,second,"prepare")
            stage=Path(prepared["path"])
            (stage/src.name).write_bytes(src.read_bytes())
            second_path=Path(remote(store,second,"publish",str(stage))["path"])
            self.assertNotEqual(first_path,second_path)
            self.assertEqual((first_path/src.name).read_text(),"x=1\n")
            self.assertEqual((second_path/src.name).read_text(),"x=2\n")
            self.assertEqual((live/src.name).read_text(),"old\n")

    def test_checksum_failure_never_publishes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            src=root/"source.py"
            src.write_text("good")
            manifest=file_manifest(root,[src])
            store=root/"snapshots"
            stage=Path(remote(store,manifest,"prepare")["path"])
            (stage/src.name).write_text("changed")
            with self.assertRaisesRegex(ValueError,"snapshot file mismatch"):
                remote(store,manifest,"publish",str(stage))
            self.assertFalse((store/manifest["digest"]).exists())
            remote(store,manifest,"discard",str(stage))

    def test_metadata_digest_independent_from_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            src=root/"worker.py"
            src.write_text("x=1")
            plan=root/"plan-v001.json"
            plan.write_text('{"steps": 20000}')
            code=file_manifest(root,[src])
            metadata=file_manifest(root,[plan])
            plan.write_text('{"steps": 40000}')
            self.assertEqual(file_manifest(root,[src])["digest"],code["digest"])
            self.assertNotEqual(file_manifest(root,[plan])["digest"],metadata["digest"])


class ArtifactRegistrationTests(unittest.TestCase):
    def test_registered_artifacts_reuse_existing_transfer_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()/"project"
            source=root/"outputs"/"geometry"
            source.mkdir(parents=True)
            data=source/"observation.npz"
            data.write_bytes(b"fixture for transport only")
            service=TransferService(root,{"a100":{"host":"test-host",
                "b1k2026":{"project":str(root/"remote")}}})
            result=service.register_artifact(source,["observation.npz"])
            repeat=service.register_artifact(source,["observation.npz"])
            self.assertEqual(result,repeat)
            recipe=service.recipes()[result["recipe_id"]]
            self.assertEqual(recipe["kind"],"artifact")
            self.assertEqual(recipe["files"][0]["bytes"],len(data.read_bytes()))
            self.assertEqual(recipe["target"],str(root/"remote"/"outputs"/result["recipe_id"]))
            data.write_bytes(b"new transport fixture")
            self.assertNotEqual(service.register_artifact(source,["observation.npz"])["recipe_id"],result["recipe_id"])
            with self.assertRaises(ValueError):
                service.register_artifact(source,["../private"])
            link=source/"link"
            link.symlink_to(data)
            with self.assertRaises(ValueError):
                service.register_artifact(source,["link"])


class FakePolicy:
    bind_host="a100"
    def __init__(self):
        self.row=dict(host="a100",port=5584,pid=123,start_ticks=456,
                      checkpoint="/weights",evaluation_owned=True,state="ready")
        self.stops=[]
    def snapshot(self):
        return {"jobs":[dict(self.row)]}
    def stop(self, identity):
        self.stops.append(identity)
        self.row["state"]="stopping"
        return self.row


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.policy=FakePolicy()
        self.pipeline=EvaluationPipeline(Path(self.tmp.name),threading.RLock(),
            lambda device,benchmark:self.policy,lambda device:None,lambda:None)
        self.owner=dict(id="owner",benchmark="b1k2026",state="submitted",
            request=dict(inference_device="a100",evaluation=dict(policy_host="a100",policy_port=5584)),
            evaluation_id="eval1",service=dict(host="a100",port=5584,pid=123,start_ticks=456,
                                             checkpoint="/weights",owned=True))
        self.pipeline.records["owner"]=self.owner
        self.evaluation=dict(id="eval1",kind="b1k2026_websocket",state="complete",
                             policy_identity=dict(host="a100",port=5584))
    def tearDown(self):
        self.pipeline.close()
        self.tmp.cleanup()
    def reap(self,*extra):
        self.pipeline.reap_native_services(lambda:[self.evaluation,*extra])
    def test_release_only_after_last_actual_consumer(self):
        self.evaluation["state"]="running"
        self.reap()
        self.assertFalse(self.policy.stops)
        self.evaluation["state"]="complete"
        self.reap(dict(id="eval2",state="running",policy_identities=[{"host":"a100","port":5584}]))
        self.assertFalse(self.policy.stops)
        self.reap()
        self.assertEqual(len(self.policy.stops),1)
        self.reap()
        self.assertEqual(len(self.policy.stops),1)
        self.policy.row["state"]="stopped"
        self.reap()
        self.assertTrue(self.owner["service_released"])
    def test_pending_or_unknown_consumer_is_preserved(self):
        self.pipeline.records["waiting"]=dict(id="waiting",benchmark="b1k2026",state="queued",
            request=dict(evaluation=dict(policy_host="a100",policy_port=5584)))
        self.reap()
        self.assertFalse(self.policy.stops)
        del self.pipeline.records["waiting"]
        self.reap(dict(id="unknown",kind="b1k2026_websocket",state="running"))
        self.assertFalse(self.policy.stops)
        self.pipeline.reap_native_services(lambda:[])
        self.assertFalse(self.policy.stops)
    def test_manual_reused_and_changed_process_are_preserved(self):
        self.owner["service"]["owned"]=False
        self.reap()
        self.assertFalse(self.policy.stops)
        self.owner["service"]["owned"]=True
        self.policy.row["start_ticks"]=789
        self.reap()
        self.assertFalse(self.policy.stops)
    def test_paused_consumer_is_preserved(self):
        self.evaluation["state"]="paused"
        self.reap()
        self.assertFalse(self.policy.stops)


if __name__=="__main__":
    unittest.main()
