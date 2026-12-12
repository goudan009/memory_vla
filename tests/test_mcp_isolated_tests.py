import json
import os
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from workbench.mcp import isolated_tests as runner


class IsolatedTests(unittest.TestCase):
    def setUp(self):
        self.branch="refactor/demo"
        self.commit="a"*40
        self.files=["tests/test_grasp.py"]

    def test_preview_binds_exact_plan(self):
        a=runner.preview(self.branch,self.commit,self.files)
        b=runner.preview(self.branch,"b"*40,self.files)
        self.assertNotEqual(a["preview_sha256"],b["preview_sha256"])
        self.assertEqual(a["plan"]["test_files"],self.files)
        self.assertEqual(a["plan"]["timeout_seconds"],60)
        self.assertEqual(a["plan"]["fetch_timeout_seconds"],180)
        self.assertEqual(a["plan"]["checkout_timeout_seconds"],120)

    def test_rejects_unsafe_arguments(self):
        for name in ("../main","--main","a//b","a/.b","a.lock","a..b"):
            with self.subTest(name=name),self.assertRaises(ValueError):
                runner.validate(name,self.commit,self.files)
        for name in ("../test_x.py","tests/../test_x.py","tests/test_x.py::test","tests/test_*.py","-k"):
            with self.subTest(name=name),self.assertRaises(ValueError):
                runner.validate(self.branch,self.commit,[name])
        with self.assertRaises(ValueError):
            runner.validate(self.branch,"abc",self.files)
        with self.assertRaises(ValueError):
            runner.validate(self.branch,self.commit,self.files*2)

    def test_counts_include_skips_failures_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"junit.xml"
            path.write_text("<testsuites><testsuite><testcase/><testcase><failure/></testcase>"
                            "<testcase><error/></testcase><testcase><skipped/></testcase>"
                            "</testsuite></testsuites>")
            self.assertEqual(runner.counts(path),
                dict(tests=4,passed=1,failed=1,errors=1,skipped=1))

    def test_no_sandbox_no_execution_and_durable_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(runner.shutil,"which",return_value=None),patch.object(runner,"checkout") as checkout:
                p=runner.preview(self.branch,self.commit,self.files)
                r=runner.execute(tmp,"request-test-01",self.branch,self.commit,self.files,p["preview_sha256"])
                self.assertFalse(r["ok"])
                self.assertEqual(r["status"],"execution_error")
                self.assertIn("no unsafe fallback",r["error"])
                checkout.assert_not_called()
                self.assertEqual(runner.read_receipt(tmp,"request-test-01"),r)
                self.assertEqual(runner.execute(tmp,"request-test-01",self.branch,self.commit,self.files,p["preview_sha256"]),r)

    def test_refuses_changed_remote_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            scratch=Path(tmp)
            with patch.object(runner,"git",side_effect=[
                "https://github.com/goudan009/memory_vla.git","http://127.0.0.1:7897","","","b"*40]) as git, \
                    patch.object(runner,"seed_objects",return_value="a"*40) as seed:
                with self.assertRaisesRegex(ValueError,"remote branch HEAD"):
                    runner.checkout(scratch,scratch,runner.validate(self.branch,self.commit,self.files))
                self.assertEqual(git.call_count,5)
                seed.assert_called_once_with(scratch,scratch/"repo.git")
                origin="https://github.com/goudan009/memory_vla.git"
                git.assert_any_call(scratch,"config","--get-urlmatch","http.proxy",origin,missing_ok=True)
                git.assert_any_call(scratch/"repo.git","fetch","--no-tags","--no-auto-maintenance",
                                    "--no-recurse-submodules","--negotiation-tip=refs/heads/seed-main",origin,
                                    "refs/heads/"+self.branch,fetch_proxy="http://127.0.0.1:7897",fetch_origin=origin)

    def test_seed_only_trusted_cached_main_objects(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"main"
            objects=root/".git"/"objects"
            objects.mkdir(parents=True)
            bare=Path(tmp)/"scratch.git"
            bare.mkdir()
            with patch.object(runner,"git",side_effect=[str(objects),"a"*40,""]) as git:
                self.assertEqual(runner.seed_objects(root,bare),"a"*40)
                git.assert_any_call(root,"rev-parse","--verify","refs/remotes/origin/main^{commit}")
                git.assert_any_call(bare,"update-ref","refs/heads/seed-main","a"*40)
            self.assertEqual((bare/"objects"/"info"/"alternates").read_text(),str(objects)+"\n")
            self.assertFalse((root/".git"/"objects"/"info"/"alternates").exists())
            with patch.object(runner,"git",return_value=str(Path(tmp)/"other")), self.assertRaises(ValueError):
                runner.seed_objects(root,bare)

    def test_proxy_environment_is_scoped_to_registered_fetch(self):
        origin="https://github.com/goudan009/memory_vla.git"
        proxy="http://example.invalid:7897"
        with patch.dict(os.environ,{"GIT_CONFIG_COUNT":"1","GIT_CONFIG_KEY_0":"http.sslVerify",
                                   "GIT_CONFIG_VALUE_0":"false"}), \
                patch.object(runner.subprocess,"run",return_value=SimpleNamespace(returncode=0,stdout="")) as run:
            runner.git("/tmp","fetch",origin,fetch_proxy=proxy,fetch_origin=origin)
            argv=run.call_args.args[0]
            env=run.call_args.kwargs["env"]
            self.assertEqual(run.call_args.kwargs["timeout"],180)
            self.assertEqual(env["GIT_CONFIG_COUNT"],"1")
            self.assertEqual(env["GIT_CONFIG_KEY_0"],f"http.{origin}.proxy")
            self.assertEqual(env["GIT_CONFIG_VALUE_0"],proxy)
            self.assertNotIn(proxy,argv)
            runner.git("/tmp","rev-parse","HEAD")
            self.assertNotIn("GIT_CONFIG_COUNT",run.call_args.kwargs["env"])
            self.assertEqual(run.call_args.kwargs["timeout"],45)
            runner.git("/tmp","worktree","add","--detach","/tmp/source","a"*40)
            self.assertEqual(run.call_args.kwargs["timeout"],120)
            with self.assertRaises(ValueError):
                runner.git("/tmp","fetch","https://example.invalid/repo",fetch_proxy=proxy,
                           fetch_origin="https://example.invalid/repo")
            with self.assertRaises(ValueError):
                runner.git("/tmp","init",fetch_proxy=proxy,fetch_origin=origin)

    def test_proxy_missing_differs_from_explicit_empty(self):
        with patch.object(runner.subprocess,"run",return_value=SimpleNamespace(returncode=1,stdout="")):
            self.assertIsNone(runner.git("/tmp","config","--get-urlmatch","http.proxy",
                "https://github.com/goudan009/memory_vla.git",missing_ok=True))
        with patch.object(runner.subprocess,"run",return_value=SimpleNamespace(returncode=0,stdout="\n")):
            self.assertEqual(runner.git("/tmp","config","--get-urlmatch","http.proxy",
                "https://github.com/goudan009/memory_vla.git",missing_ok=True),"")

    def test_sandbox_mounts_only_readonly_service_dependencies(self):
        with patch.object(runner.shutil,"which",return_value="/usr/bin/bwrap"), \
                patch.object(runner,"trusted_python_dependencies",
                             return_value=("/usr/bin/python3.10",[Path("/trusted/venv/lib/python3.10/site-packages")])), \
                patch.object(runner,"runtime_mounts",return_value=[]):
            argv=runner.sandbox_command(Path("/tmp/source"),Path("/tmp/result"),self.files)
        i=argv.index("/trusted/venv/lib/python3.10/site-packages")
        self.assertEqual(argv[i-1],"--ro-bind")
        self.assertEqual(argv[i+1],"/opt/mcp-test-deps/0")
        self.assertIn("/usr/bin/python3.10",argv)
        self.assertIn("PYTHONNOUSERSITE",argv)
        self.assertNotIn("/trusted/venv",argv)
        self.assertIn("--unshare-all",argv)

    def test_runtime_profile_bound_to_preview(self):
        files=["tests/test_b1k2026_action_chunk.py"]
        a=runner.preview(self.branch,self.commit,files)
        b=runner.preview(self.branch,self.commit,files,"service")
        self.assertEqual(a["plan"]["runtime_profile"],"b1k_cpu")
        self.assertEqual(b["plan"]["runtime_profile"],"service")
        self.assertNotEqual(a["preview_sha256"],b["preview_sha256"])
        with self.assertRaises(ValueError):
            runner.validate(self.branch,self.commit,files,"/tmp/python")

    def test_b1k_runtime_stays_offline_and_cpu_only(self):
        exe="/nvme3/envs/b1k2026-sim/bin/python"
        lib="/nvme3/envs/b1k2026-sim/lib"
        with patch.object(runner.shutil,"which",return_value="/usr/bin/bwrap"), \
                patch.object(runner,"registered_b1k_runtime",
                             return_value=(exe,["--ro-bind",exe,exe,"--ro-bind",lib,lib])), \
                patch.object(runner,"pytest_bootstrap_mounts",return_value=["--ro-bind","/trusted/pytest","/opt/mcp-pytest-bootstrap/pytest"]), \
                patch.object(runner,"runtime_mounts",return_value=[]):
            argv=runner.sandbox_command(Path("/tmp/source"),Path("/tmp/result"),self.files,"b1k_cpu")
        self.assertIn("--unshare-all",argv)
        self.assertIn("--clearenv",argv)
        self.assertEqual(argv[argv.index("CUDA_VISIBLE_DEVICES")+1],"")
        self.assertNotIn("/nvme3",argv)
        self.assertNotIn("/home",argv)
        self.assertEqual(argv[argv.index("--chdir")+2],exe)
        self.assertIn("/opt/mcp-pytest-bootstrap/pytest",argv)
        self.assertIn("sys.path.append",argv[argv.index("-c")+1])
        self.assertNotIn("/trusted",argv)

    def test_sandbox_does_not_mount_live_data(self):
        with patch.object(runner.shutil,"which",return_value="/usr/bin/bwrap"):
            argv=runner.sandbox_command(Path("/tmp/source"),Path("/tmp/result"),self.files)
        self.assertIn("--unshare-all",argv)
        self.assertIn("--clearenv",argv)
        self.assertIn("--die-with-parent",argv)
        self.assertNotIn("/nvme3",argv)
        self.assertNotIn("/home",argv)
        self.assertEqual(argv[-1],self.files[0])


if __name__=="__main__":
    unittest.main()
