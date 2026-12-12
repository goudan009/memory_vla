import tempfile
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

    def test_script_command_is_offline_and_literal(self):
        with patch.object(runner.shutil, "which", return_value="/usr/bin/bwrap"):
            argv = runner.sandbox_command(Path("/tmp/source"), Path("/tmp/result"),
                 ["tests/engineering/probe.py"], "service", ["--count", "5; echo nope"])
        self.assertEqual(argv[-3:], ["tests/engineering/probe.py", "--count", "5; echo nope"])
        self.assertIn("--unshare-all", argv)
        self.assertIn("MEMORY_VLA_RESULT_DIR", argv)
        self.assertEqual(argv[argv.index("CUDA_VISIBLE_DEVICES")+1], "")
