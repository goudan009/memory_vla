"""Committed deployment ignores dirty tracked and untracked source files."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from benchmarks.b1k2026.training.source_sync import committed_source


class CommittedSourceTests(unittest.TestCase):
    def test_dirty_checkout_never_enters_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            def git(*args):
                return subprocess.check_output(["git","-C",d,*args]).decode().strip()
            git("init","-q")
            git("config","user.email","test@example.invalid")
            git("config","user.name","test")
            names = ["benchmarks/__init__.py","workbench/__init__.py",
                     "workbench/jobs/__init__.py","train/run_identity.py",
                     "workbench/jobs/training_queue.py","workbench/jobs/benchmarks.py",
                     "workbench/jobs/benchmark_worker.py",
                     "benchmarks/b1k2026/training/worker.py"]
            for name in names:
                p = root/name
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text("original\n")
            git("add",".")
            git("commit","-qm","baseline")
            commit=git("rev-parse","HEAD")
            worker=root/names[-1]
            worker.write_text("dirty\n")
            extra=worker.with_name("untracked.py")
            extra.write_text("untracked\n")
            with committed_source(root,commit) as m:
                self.assertEqual(m["source_commit"],commit)
                self.assertEqual(set(m["files"]),set(names))
                self.assertEqual((Path(m["local_source"])/names[-1]).read_text(),"original\n")
                self.assertNotEqual(Path(m["local_source"]),root)
            self.assertEqual(worker.read_text(),"dirty\n")
            self.assertTrue(extra.exists())
            self.assertEqual(git("rev-parse","HEAD"),commit)
