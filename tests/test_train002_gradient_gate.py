"""Train002 A100 mount grants stay separate from general isolated scripts."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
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

if __name__=="__main__":
    unittest.main()
