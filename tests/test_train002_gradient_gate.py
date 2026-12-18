"""Train002 A100 mount grants stay separate from general isolated scripts."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

def load(name):
    path=Path(__file__).resolve().parents[1]/"workbench"/"mcp"/(name+".py")
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

gate=load("train002_gradient_gate")
COMMIT="a"*40
DIGEST="b"*64
BASE=dict(branch="main",commit=COMMIT,tests=None,profile="a100_repo_cpu",
          script=gate.ENTRY,args=["--windows","1"],artifacts=[gate.ARTIFACT],
          timeout=300,background=True,split="validation",gpu_index=None)


class Train002MountTest(unittest.TestCase):
    def setUp(self):
        f=patch.object(gate,"Path").start()
        self.addCleanup(patch.stopall)
        policy=f.return_value
        policy.resolve.return_value=policy
        policy.lstat.return_value=SimpleNamespace(st_uid=0,st_mode=0o100644,st_size=256)
        policy.read_bytes.return_value=json.dumps(dict(branch='main',commit=COMMIT,bindings_sha256=DIGEST)).encode()
        self.policy=policy

    def test_approved_plan_binds_data_and_weight(self):
        got=gate.plan_identity(**BASE)
        self.assertEqual(got["manifest_sha256"],gate.DATA_SHA256)
        self.assertEqual(got["checkpoint_sha256"],gate.CHECKPOINT_SHA256)
        self.assertEqual(got["bindings_sha256"],DIGEST)
        self.assertEqual(gate.plan_identity(**(BASE | dict(args=["--windows","24"]))),got)

    def test_cannot_request_other_code_gpu_or_inputs(self):
        for k,v in dict(branch="branch",commit="c"*40,tests=["other.py"],
                profile="a100_repo_gpu",script="tests/engineering/other.py",
                args=["--windows","2"],artifacts=["leak.txt"],timeout=301,
                background=False,split="train",gpu_index=0).items():
            with self.subTest(parameter=k), self.assertRaises(ValueError):
                gate.plan_identity(**(BASE | {k:v}))

    def test_missing_or_writable_policy_fails(self):
        self.policy.lstat.return_value.st_mode=0o100666
        with self.assertRaisesRegex(ValueError,"operator-owned"):
            gate.plan_identity(**BASE)
        self.policy.lstat.side_effect=FileNotFoundError
        with self.assertRaisesRegex(ValueError,"not provisioned"):
            gate.plan_identity(**BASE)

    def test_weights_list_excludes_training_state(self):
        self.assertEqual(len([x for x in gate.CHECKPOINT_FILES if x.endswith(".safetensors")]),3)
        self.assertFalse(any(x.endswith((".pt",".pth",".bin")) for x in gate.CHECKPOINT_FILES))

class CosmosMountTest(unittest.TestCase):
    def test_pinned_cache_does_not_bind_parent_or_other_files(self):
        with TemporaryDirectory() as scratch:
            root=Path(scratch)
            cache=root/"models--nvidia--Cosmos-Reason2-2B"
            model=root/"Cosmos-Reason2-2B"
            model.mkdir()
            (cache/"refs").mkdir(parents=True)
            (cache/"snapshots").mkdir()
            (cache/"refs/main").write_text(gate.COSMOS_REVISION+"\n")
            link=cache/"snapshots"/gate.COSMOS_REVISION
            link.symlink_to(model,target_is_directory=True)
            for name in gate.COSMOS_FILES:
                (model/name).write_bytes(b"fixture")
            (model/"do-not-include.txt").write_text("fixture")
            with patch.object(gate,"COSMOS_CACHE",str(cache)), patch.object(gate,"COSMOS_MODEL",str(model)):
                mounts=gate.cosmos_bindings(cache)
                self.assertEqual(len(mounts),1+2*len(gate.COSMOS_FILES))
                self.assertNotIn(model,[p for p,_,_ in mounts])
                self.assertTrue(all(not is_dir for _,_,is_dir in mounts))
                self.assertFalse(any("do-not-include" in dst for _,dst,_ in mounts))
                self.assertTrue(any(dst.endswith("/"+gate.COSMOS_REVISION+"/model.safetensors") for _,dst,_ in mounts))
                link.unlink()
                link.symlink_to(root,target_is_directory=True)
                with self.assertRaisesRegex(ValueError,"snapshot changed"):
                    gate.cosmos_bindings(cache)


class ValidationVideoMountTest(unittest.TestCase):
    def test_pinned_qnext_video_inventory_and_canonical_binds(self):
        with TemporaryDirectory() as scratch:
            root=Path(scratch)
            qnext=root/"qnext"
            source=root/"original"
            manifest={"views":{"validation":{"videos":{
                rel:str(source/rel) for rel in gate.VALIDATION_VIDEOS}}}}
            for rel in gate.VALIDATION_VIDEOS:
                target=source/rel
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(b"fixture")
                link=qnext/"validation"/rel
                link.parent.mkdir(parents=True,exist_ok=True)
                link.symlink_to(target)
            with patch.object(gate,"VALIDATION_VIDEO_SOURCE",str(source)):
                mounts=gate.validation_video_bindings(qnext,manifest)
                self.assertEqual(mounts,[(source/rel,str(source/rel),False)
                                         for rel in gate.VALIDATION_VIDEOS])
                changed=qnext/"validation"/gate.VALIDATION_VIDEOS[0]
                extra=changed.with_name("file-099.mp4")
                extra.symlink_to(source/gate.VALIDATION_VIDEOS[1])
                with self.assertRaisesRegex(ValueError,"inventory changed"):
                    gate.validation_video_bindings(qnext,manifest)
                extra.unlink()
                changed.unlink()
                changed.symlink_to(source/gate.VALIDATION_VIDEOS[1])
                with self.assertRaisesRegex(ValueError,"missing or redirected"):
                    gate.validation_video_bindings(qnext,manifest)
                manifest["views"]["validation"]["videos"].pop(gate.VALIDATION_VIDEOS[0])
                with self.assertRaisesRegex(ValueError,"manifest changed"):
                    gate.validation_video_bindings(qnext,manifest)


class DecodeEnvTest(unittest.TestCase):
    def test_find_only_verified_system_math_libraries(self):
        self.assertEqual(gate.train002_decode_env(),[
            "--setenv","LD_LIBRARY_PATH",
            "/usr/lib/x86_64-linux-gnu/blas:/usr/lib/x86_64-linux-gnu/lapack"])
        self.assertNotIn("--ro-bind",gate.train002_decode_env())


if __name__=="__main__":
    unittest.main()
