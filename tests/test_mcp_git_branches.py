"""Local bare-remote regression: no GitHub or production refs touched."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from workbench.mcp import git_branches as gb


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL, text=True).strip()


class GitBranchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "checkout"
        self.remote = Path(self.tmp.name) / "origin.git"
        self.root.mkdir()
        self.remote.mkdir()
        git(self.remote, "init", "--bare", "--initial-branch=main")
        git(self.root, "init", "--initial-branch=main")
        git(self.root, "config", "user.email", "test@example.invalid")
        git(self.root, "config", "user.name", "Test")
        git(self.root, "commit", "--allow-empty", "-m", "base")
        git(self.root, "branch", "merged")
        git(self.root, "checkout", "-b", "unique")
        git(self.root, "commit", "--allow-empty", "-m", "unique")
        git(self.root, "checkout", "main")
        git(self.root, "commit", "--allow-empty", "-m", "main advance")
        git(self.root, "remote", "add", "origin", str(self.remote))
        git(self.root, "push", "origin", "--all")
        self.mock = patch.object(gb, "_remote", return_value=(str(self.remote), str(self.remote)))
        self.mock.start()
        self.addCleanup(self.mock.stop)

    def test_list_and_default_cleanup(self):
        inventory = gb.prepare(self.root, {"op": "list"})
        rows = {r["branch"]: r for r in inventory["branches"]}
        self.assertTrue(rows["main"]["protected"])
        self.assertTrue(rows["merged"]["merged_into_main"])
        self.assertFalse(rows["unique"]["merged_into_main"])
        req = {"op": "cleanup"}
        preview = gb.prepare(self.root, req)
        self.assertEqual([r["branch"] for r in preview["plan"]["selected"]], ["merged"])
        result = gb.execute(self.root, req, preview["preview_sha256"])
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["deleted"], ["merged"])
        self.assertEqual(result["remaining"], ["main", "unique"])
        self.assertEqual(result["main_before"], result["main_after"])
        self.assertEqual(git(Path(result["archive"]), "rev-parse", "refs/heads/merged"), rows["merged"]["sha"])
        self.assertEqual(git(self.root, "rev-parse", "refs/heads/merged"), rows["merged"]["sha"])

    def test_protected_and_explicit_unmerged(self):
        for req in ({"op":"delete","branches":["main"],"include_unmerged":True},
                    {"op":"delete","branches":["unique"]},
                    {"op":"delete","branches":["--all"],"include_unmerged":True}):
            with self.assertRaises(ValueError):
                gb.prepare(self.root, req)
        req = {"op":"cleanup","include_unmerged":True}
        p = gb.prepare(self.root, req)
        result = gb.execute(self.root, req, p["preview_sha256"])
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["remaining"], ["main"])
        self.assertEqual(result["count"], 2)

    def test_changed_preview_rejected(self):
        req = {"op":"delete","branches":["merged"]}
        p = gb.prepare(self.root, req)
        git(self.root, "push", "origin", "main:refs/heads/merged")
        result = gb.execute(self.root, req, p["preview_sha256"])
        self.assertEqual(result["status"], "preview_changed")
        self.assertIn("refs/heads/merged", git(self.remote, "show-ref"))

    def test_fetch_only_missing_remote_tip(self):
        # Create a commit on the remote without putting it in the checkout.
        other = Path(self.tmp.name) / "other"
        git(self.root, "clone", str(self.remote), str(other))
        git(other, "config", "user.name", "Test")
        git(other, "config", "user.email", "test@example.invalid")
        git(other, "checkout", "-b", "remote-only")
        git(other, "commit", "--allow-empty", "-m", "remote only")
        git(other, "push", "origin", "remote-only")
        req = {"op":"cleanup","include_unmerged":True}
        p = gb.prepare(self.root, req)
        original = gb._run
        calls = []
        def observe(root, *args, **kwargs):
            if args[0] == "fetch":
                calls.append(args)
            return original(root, *args, **kwargs)
        with patch.object(gb, "_run", side_effect=observe):
            result = gb.execute(self.root, req, p["preview_sha256"])
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][-1], "+refs/heads/remote-only:refs/heads/remote-only")
        self.assertEqual(result["remaining"], ["main"])
        archive = Path(result["archive"])
        self.assertFalse((archive / "objects/info/alternates").exists())
        self.assertEqual(git(archive, "rev-parse", "refs/heads/remote-only"),
                         git(other, "rev-parse", "HEAD"))

    def test_archive_failure_does_not_push(self):
        req = {"op":"cleanup","include_unmerged":True}
        p = gb.prepare(self.root, req)
        original = gb._run
        def fail_clone(root, *args, **kwargs):
            if args[0] == "clone":
                raise RuntimeError("backup failure")
            return original(root, *args, **kwargs)
        with patch.object(gb, "_run", side_effect=fail_clone):
            with self.assertRaises(RuntimeError):
                gb.execute(self.root, req, p["preview_sha256"])
        self.assertIn("refs/heads/unique", git(self.remote, "show-ref"))
        self.assertIn("refs/heads/merged", git(self.remote, "show-ref"))


if __name__ == "__main__":
    unittest.main()
