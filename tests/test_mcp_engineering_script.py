import json
import base64
import struct
import zlib
import tempfile
import subprocess
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch
from workbench.mcp import isolated_tests as runner


class EngineeringScriptTests(unittest.TestCase):
    def plan(self, **kw):
        args = dict(branch="feature/runner", commit="a"*40, tests=None,
                    script="tests/engineering/probe.py", args=["--count", "5"],
                    artifacts=["metrics.json"])
        args.update(kw)
        return runner.execution_plan(**args)

    def test_plan_and_preview(self):
        p = self.plan()
        self.assertEqual(p["mode"], "script")
        self.assertEqual(p["args"], ["--count", "5"])
        a = runner.preview("feature/runner", "a"*40, None,
                           script=p["test_files"][0], args=p["args"], artifacts=p["artifacts"])
        b = runner.preview("feature/runner", "a"*40, None,
                           script=p["test_files"][0], args=["--count", "6"], artifacts=p["artifacts"])
        self.assertNotEqual(a["preview_sha256"], b["preview_sha256"])

    def test_rejects_unsafe_paths_and_options(self):
        for kw in (dict(script="../probe.py"), dict(script="tests/engineering/../probe.py"),
                   dict(artifacts=["../metrics.json"]), dict(artifacts=["a.json"]*2),
                   dict(args=["x"*513]), dict(tests=["tests/test_a.py"])):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.plan(**kw)

    def test_artifacts_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"metrics.json").write_text('{"ok":true}')
            (p/"big.txt").write_bytes(b"x"*(runner.MAX_ARTIFACT+1))
            (p/"link.txt").symlink_to("/etc/passwd")
            a = runner.collect_artifacts(p, ["metrics.json", "big.txt", "link.txt", "missing.csv"])
            self.assertEqual(a["metrics.json"]["content"], '{"ok":true}')
            self.assertEqual(a["big.txt"]["status"], "rejected")
            self.assertEqual(a["link.txt"]["status"], "rejected")
            self.assertEqual(a["missing.csv"]["status"], "missing")

    def test_persisted_large_artifact_pages_and_integrity(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            result=p/"result"
            result.mkdir()
            rid="engineering-artifact-01"
            store=runner.receipt_path(p,rid).with_suffix(".artifacts")
            store.parent.mkdir(parents=True)
            raw=("中文工程产物\n"*9000).encode()
            (result/"large.txt").write_bytes(raw)
            (result/"small.txt").write_text("legacy")
            (result/"oversize.txt").write_bytes(b"x"*(runner.MAX_STORED_ARTIFACT+1))
            names=["large.txt","small.txt","oversize.txt"]
            out=runner.collect_artifacts(result,names,store)
            self.assertEqual(out["large.txt"]["storage"],"paged")
            self.assertNotIn("content",out["large.txt"])
            self.assertEqual(out["oversize.txt"]["status"],"rejected")
            runner.write_receipt(p,dict(request_id=rid,status="passed",plan={"artifacts":names},artifacts=out))
            offset=0
            pages=[]
            while offset is not None:
                page=runner.read_artifact_page(p,rid,"large.txt",offset,16384)
                pages.append(base64.b64decode(page["content"]))
                offset=page["next_offset"]
            self.assertEqual(b"".join(pages),raw)
            self.assertEqual(page["sha256"],hashlib.sha256(raw).hexdigest())
            self.assertEqual(base64.b64decode(runner.read_artifact_page(p,rid,"small.txt")["content"]),b"legacy")
            self.assertFalse(runner.read_artifact_page(p,rid,"oversize.txt")["ok"])
            for name in ("../large.txt","unregistered.txt"):
                with self.assertRaises(ValueError):
                    runner.read_artifact_page(p,rid,name)
            (store/"large.txt").write_bytes(b"x"*len(raw))
            with self.assertRaisesRegex(ValueError,"integrity"):
                runner.read_artifact_page(p,rid,"large.txt")

    def test_script_command_is_offline_and_literal(self):
        with patch.object(runner.shutil, "which", return_value="/usr/bin/bwrap"):
            argv = runner.sandbox_command(Path("/tmp/source"), Path("/tmp/result"),
                 ["tests/engineering/probe.py"], "service", ["--count", "5; echo nope"])
        self.assertEqual(argv[-3:], ["tests/engineering/probe.py", "--count", "5; echo nope"])
        self.assertIn("--unshare-all", argv)
        self.assertIn("MEMORY_VLA_RESULT_DIR", argv)
        self.assertEqual(argv[argv.index("CUDA_VISIBLE_DEVICES")+1], "")

    def test_remote_cpu_plan_explicit_and_bound(self):
        with patch("workbench.mcp.remote_execution.identity",return_value="a"*64):
            p=self.plan(runtime_profile="a100_cpu",background=True)
            self.assertEqual(p["remote_identity"],"a"*64)
            self.assertEqual(p["runtime_profile"],"a100_cpu")
            with self.assertRaises(ValueError):
                self.plan(runtime_profile="a100_cpu")
            with self.assertRaises(ValueError):
                self.plan(runtime_profile="a100_cpu",background=True,gpu_index=0)

    def test_remote_gpu_plan_binds_device(self):
        gpu={"index":1,"uuid":"GPU-12345678-1234-1234-1234-123456789abc","minor":3}
        with patch("workbench.mcp.remote_execution.identity",return_value="a"*64),patch("workbench.mcp.remote_execution.remote_gpu_identity",return_value=gpu):
            p=self.plan(runtime_profile="a100_gpu",background=True,gpu_index=1)
            self.assertEqual(p["gpu_input"],gpu)
            self.assertEqual(p["remote_identity"],"a"*64)
        with patch("workbench.mcp.remote_execution.remote_gpu_identity",side_effect=ValueError("busy")):
            with self.assertRaises(ValueError):
                self.plan(runtime_profile="a100_gpu",background=True,gpu_index=1)

    def test_timeout_is_bounded_and_bound_to_plan(self):
        p = self.plan(timeout_seconds=120)
        self.assertEqual(p["timeout_seconds"],120)
        for value in (0,301,True):
            with self.assertRaises(ValueError):
                self.plan(timeout_seconds=value)

    def test_history_and_log_pagination_and_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = "engineering-test-01"
            runner.write_receipt(tmp, dict(request_id=request,status="running",plan=self.plan()))
            p = runner.receipt_path(tmp,request)
            p.with_suffix(".log").write_text("abcdef")
            self.assertEqual(runner.history(tmp)["jobs"][0]["request_id"],request)
            page=runner.read_log(tmp,request,2,2)
            self.assertEqual(page["text"],"cd")
            self.assertEqual(page["next_offset"],4)
            self.assertFalse(page["eof"])
            self.assertEqual(runner.request_cancel(tmp,request)["status"],"cancel_requested")
            self.assertTrue(p.with_suffix(".cancel").exists())
            runner.write_receipt(tmp, dict(request_id=request,status="passed"))
            self.assertFalse(runner.request_cancel(tmp,request)["ok"])
            with self.assertRaises(ValueError):
                runner.read_log(tmp,"unknown-request")

    def test_wait_process_cancel_is_scoped_to_owned_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker=Path(tmp)/"cancel"
            marker.touch()
            proc=SimpleNamespace(pid=123, poll=lambda:None, wait=lambda timeout:-9)
            with patch.object(runner.os,"killpg") as kill:
                self.assertEqual(runner.wait_process(proc,30,marker),(-9,False,True))
                kill.assert_called_once_with(123,runner.signal.SIGKILL)

    def test_background_preview_and_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            request="engineering-bg-01"
            args=dict(root=tmp,request_id=request,branch="feature/runner",commit="a"*40,tests=None,
                      script="tests/engineering/probe.py",args=["--count","5"],artifacts=["metrics.json"])
            p=runner.preview(args["branch"],args["commit"],None,script=args["script"],args=args["args"],artifacts=args["artifacts"],background=True)
            q=runner.preview(args["branch"],args["commit"],None,script=args["script"],args=args["args"],artifacts=args["artifacts"])
            self.assertNotEqual(p["preview_sha256"],q["preview_sha256"])
            with patch.object(runner.subprocess,"run") as run:
                row=runner.submit(**args,preview_sha256=p["preview_sha256"])
                self.assertEqual(row["status"],"scheduled")
                self.assertTrue(row["plan"]["background"])
                self.assertIn("workbench.mcp.engineering_worker",run.call_args.args[0])
                self.assertEqual(runner.submit(**args,preview_sha256=p["preview_sha256"])["status"],"scheduled")
                self.assertEqual(run.call_count,1)
                self.assertEqual(runner.request_cancel(tmp,request)["status"],"cancel_requested")
                result=runner.execute(tmp,request,args["branch"],args["commit"],None,p["preview_sha256"],
                     script=args["script"],args=args["args"],artifacts=args["artifacts"],background=True)
                self.assertEqual(result["status"],"cancelled")

    def test_registered_dataset_manifest_and_mount(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            (root/"validation").mkdir()
            m=root/"data_manifest.json"
            m.write_text(json.dumps({"schema":"native-v3-split-v1","benchmark":"b1k2026",
                  "views":{"validation":{"path":str(root/"validation")}}}))
            with patch.object(runner,"DATA_INPUTS",{"task40_native":root}):
                identity=runner.dataset_identity("task40_native","validation")
                mounts=runner.dataset_mounts(identity)
                self.assertIn("--ro-bind",mounts)
                self.assertIn("/inputs/validation",mounts)
                self.assertNotIn("--bind",mounts)
                self.assertNotIn(str(root),mounts)
                m.write_text(m.read_text()+"\n")
                with self.assertRaises(ValueError):
                    runner.dataset_mounts(identity)
                with self.assertRaises(ValueError):
                    runner.dataset_identity("/etc","validation")

    def test_gr00t_runtime_uses_only_registered_cpu_mounts(self):
        self.assertEqual(runner.select_runtime(["tests/test_x.py"],"gr00t_cpu"),"gr00t_cpu")
        with patch.object(runner.shutil,"which",return_value="/usr/bin/bwrap"), \
             patch.object(runner,"registered_gr00t_runtime",return_value=("/registered/bin/python",["--ro-bind","/registered/lib","/registered/lib"])):
            argv=runner.sandbox_command(Path("/tmp/source"),Path("/tmp/result"),["tests/engineering/probe.py"],"gr00t_cpu",[])
            self.assertIn("--unshare-all",argv)
            self.assertEqual(argv[argv.index("CUDA_VISIBLE_DEVICES")+1],"")
            self.assertIn("/registered/lib",argv)
            with self.assertRaises(ValueError):
                runner.sandbox_command(Path("/tmp/source"),Path("/tmp/result"),["tests/test_x.py"],"gr00t_cpu")

    def test_png_artifact_bounded_and_binary(self):
        def chunk(kind,body):
            return struct.pack(">I",len(body))+kind+body+struct.pack(">I",zlib.crc32(kind+body)&0xffffffff)
        raw=b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",1,1,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(b"\x00\xff\x00\x00"))+chunk(b"IEND",b"")
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/"frame.png").write_bytes(raw)
            (p/"fake.png").write_text("<svg/>")
            (p/"large.png").write_bytes(b"x"*(runner.MAX_IMAGE_ARTIFACT+1))
            a=runner.collect_artifacts(p,["frame.png","fake.png","large.png"])
            self.assertEqual(a["frame.png"]["media_type"],"image/png")
            self.assertEqual(base64.b64decode(a["frame.png"]["content"]),raw)
            self.assertEqual(a["frame.png"]["width"],1)
            self.assertEqual(a["fake.png"]["status"],"rejected")
            self.assertEqual(a["large.png"]["status"],"rejected")


    def test_explicit_gpu_profile_and_identity_bound(self):
        identity=dict(index=1,uuid="GPU-12345678-1234-1234-1234-123456789abc",minor=1)
        with patch.object(runner,"gpu_identity",return_value=identity):
            plan=self.plan(runtime_profile="gr00t_gpu",gpu_index=1)
            self.assertEqual(plan["gpu_input"],identity)
            with self.assertRaises(ValueError):
                self.plan(runtime_profile="gr00t_cpu",gpu_index=1)
            with self.assertRaises(ValueError):
                self.plan(runtime_profile="gr00t_gpu")
        with patch.object(runner.shutil,"which",return_value="/usr/bin/bwrap"), \
             patch.object(runner,"registered_gr00t_runtime",return_value=("/registered/bin/python",[])), \
             patch.object(runner,"gpu_mounts",return_value=["--dev-bind","/dev/nvidia1","/dev/nvidia1",
                 "--setenv","CUDA_VISIBLE_DEVICES",identity["uuid"]]):
            argv=runner.sandbox_command(Path("/tmp/source"),Path("/tmp/result"),["tests/engineering/probe.py"],
                "gr00t_gpu",[],gpu_input=identity)
            self.assertIn("/dev/nvidia1",argv)
            self.assertNotIn("/dev/nvidia0",argv)
            self.assertIn(identity["uuid"],argv)
            self.assertIn("--unshare-all",argv)


    def test_driver_minor_identity_is_not_gpu_index(self):
        identity="GPU-12345678-1234-1234-1234-123456789abc"
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"information"
            p.write_text("GPU UUID: "+identity+"\nDevice Minor: 4\n")
            with patch.object(runner.subprocess,"run",return_value=SimpleNamespace(stdout="1, "+identity+"\n")), \
                 patch.object(runner.Path,"glob",return_value=[p]):
                self.assertEqual(runner.gpu_identity(1),dict(index=1,uuid=identity,minor=4))
                with self.assertRaises(ValueError):
                    runner.gpu_identity(2)


    def test_remote_cancel_requires_terminal_ack(self):
        from workbench.mcp.remote_execution import confirmed_result
        cancelled={"exit_code":-9,"timed_out":False,"cancelled":True}
        self.assertEqual(confirmed_result(cancelled,"cancel"),(-9,False,True))
        self.assertEqual(confirmed_result(cancelled,"timeout"),(-9,True,False))
        with self.assertRaisesRegex(RuntimeError,"unexpectedly"):
            confirmed_result(cancelled,None)
        with self.assertRaisesRegex(RuntimeError,"not confirmed"):
            confirmed_result({"exit_code":-9,"timed_out":False},"cancel")
        # A normal completion racing the request remains a completion.
        self.assertEqual(confirmed_result({"exit_code":0,"timed_out":False,"cancelled":False},"cancel"),(0,False,False))

    def test_remote_wait_sends_eof_and_requires_exit(self):
        from workbench.mcp.remote_execution import wait_remote
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp:
            marker=Path(tmp)/"cancel"
            marker.touch()
            proc=Mock()
            proc.poll.return_value=None
            proc.wait.return_value=0
            self.assertEqual(wait_remote(proc,30,marker),(0,"cancel"))
            proc.stdin.close.assert_called_once()
            proc.wait.assert_called_once_with(timeout=10)
            proc.kill.assert_not_called()
            proc.wait.side_effect=subprocess.TimeoutExpired("ssh",10)
            with self.assertRaisesRegex(RuntimeError,"not confirmed"):
                wait_remote(proc,30,marker)
