"""Committed deployment ignores dirty tracked and untracked source files."""
from pathlib import Path
import subprocess
import sys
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


    def test_native_snapshot_keeps_one_legacy_package_and_canonical_adapters(self):
        project=Path(__file__).resolve().parents[1]
        fixed=("benchmarks/__init__.py","workbench/__init__.py","workbench/jobs/__init__.py",
               "train/run_identity.py","workbench/jobs/training_queue.py","workbench/jobs/benchmarks.py",
               "workbench/jobs/benchmark_worker.py")
        canonical=("__init__.py","contracts.py","capabilities.py","version_registry.py",
                   "data/__init__.py","data/audit.py","data/manifest.py","data/legacy_2025.py",
                   "training/__init__.py","training/resume.py","training/legacy_2025.py",
                   "inference/__init__.py","inference/legacy_2025.py")
        alias="src/v1_2_groot_baseline/__init__.py"
        names=(*fixed,*(f"benchmarks/b1k2026/{name}" for name in canonical),alias)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def git(*args):
                return subprocess.check_output(["git","-C",directory,*args],text=True).strip()
            git("init","-q")
            for name in names:
                p=root/name
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes((project/name).read_bytes())
            git("add",".")
            git("-c","user.name=test","-c","user.email=test@example.invalid","commit","-qm","committed package")
            (root/"benchmarks/b1k2026/data/legacy_2025.py").write_text("broken dirty copy")
            with committed_source(root,git("rev-parse","HEAD")) as m:
                self.assertEqual(set(m["files"]),set(names))
                stage=m["local_source"]
                subprocess.run([sys.executable,"-I","-c",r"""
from importlib import import_module
from pathlib import Path
import sys
root = Path(sys.argv[1])
sys.path[:0] = [str(root), str(root / "src")]
old = import_module("v1_2_groot_baseline")
targets = {
    "b1k2026_capabilities": "capabilities", "b1k2026_data": "data.audit",
    "b1k2026_resume": "training.resume", "b1k2026_training_data": "data.manifest",
    "contracts": "contracts", "data_contract": "data.legacy_2025",
    "policy": "inference.legacy_2025", "training_contract": "training.legacy_2025",
}
for alias, canonical in targets.items():
    module = import_module("v1_2_groot_baseline." + alias)
    assert module is getattr(old, alias)
    assert module is import_module("benchmarks.b1k2026." + canonical)
    assert Path(module.__file__).resolve().is_relative_to(root)
assert old.VERSION == "V_1_2" and "gr00t" not in sys.modules and "torch" not in sys.modules
""",stage],cwd=stage,check=True,timeout=15)
