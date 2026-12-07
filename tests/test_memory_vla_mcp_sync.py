import unittest
from pathlib import Path
from unittest.mock import patch
from subprocess import CompletedProcess
from workbench.mcp import git_sync as mod


class GitSyncTests(unittest.TestCase):
    sha = "a" * 40
    root = Path("/fixed/project")

    def run_case(self, snapshots, receipt=None, returncode=0):
        with patch.object(mod, "_root", return_value=self.root), \
             patch.object(mod, "_snapshot", side_effect=snapshots), \
             patch.object(mod, "_receipt", return_value=receipt), \
             patch.object(mod.subprocess, "run", return_value=CompletedProcess([], returncode)) as run, \
             patch.object(mod.time, "monotonic", side_effect=[0, 13]):
            result = mod.sync_git(self.root, self.sha)
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0], [
                "/usr/bin/systemctl", "--user", "start", "--no-block", mod.UNIT])
            return result

    def snapshot(self, included):
        return dict(head="b"*40, expected_commit=self.sha,
                    expected_commit_in_head=included)

    def test_confirmed_commit(self):
        r = self.run_case([self.snapshot(False), self.snapshot(True)])
        self.assertTrue(r["ok"])
        self.assertEqual(r["status"], "commit_in_head")

    def test_deferred_is_not_success(self):
        r = self.run_case([self.snapshot(False)]*2,
                          {"status":"deferred","reason":"local_uncommitted_changes"})
        self.assertFalse(r["ok"])
        self.assertEqual(r["status"], "deferred")
        self.assertTrue(r["submitted"])

    def test_pending_is_not_success(self):
        r = self.run_case([self.snapshot(False)]*2)
        self.assertFalse(r["ok"])
        self.assertEqual(r["status"], "pending")

    def test_trigger_failure(self):
        r = self.run_case([self.snapshot(False)], returncode=1)
        self.assertFalse(r["submitted"])
        self.assertEqual(r["status"], "trigger_failed")

    def test_invalid_sha_rejected_before_trigger(self):
        for invalid in ("main","--help","a"*39,"a"*40+";"):
            with self.assertRaises(ValueError):
                mod.sync_git(self.root, invalid)


if __name__ == "__main__":
    unittest.main()
