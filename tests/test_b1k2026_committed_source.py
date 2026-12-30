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
                     "workbench/experiments/__init__.py","workbench/experiments/catalog.py",
                     "workbench/experiments/submissions.py",
                     "workbench/artifacts/__init__.py","workbench/artifacts/annotations.py",
                     "workbench/artifacts/checkpoint_notes.py","workbench/artifacts/evidence_store.py",
                     "workbench/artifacts/grouped_offline_screen.py","workbench/artifacts/failure_timeline.py",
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
               "workbench/jobs/benchmark_worker.py",
               "workbench/experiments/__init__.py","workbench/experiments/catalog.py",
               "workbench/experiments/submissions.py",
               "workbench/artifacts/__init__.py","workbench/artifacts/annotations.py",
               "workbench/artifacts/checkpoint_notes.py","workbench/artifacts/evidence_store.py",
               "workbench/artifacts/grouped_offline_screen.py","workbench/artifacts/failure_timeline.py")
        canonical=("__init__.py","contracts.py","capabilities.py","version_registry.py",
                   "data/__init__.py","data/audit.py","data/manifest.py","data/legacy_2025.py",
                   "training/__init__.py","training/resume.py","training/legacy_2025.py",
                   "inference/__init__.py","inference/legacy_2025.py","grouped_offline_remote.py",
                   "offline_policy_diagnostic.py","evaluation/__init__.py","evaluation/decision_binding.py")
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
                subprocess.run([sys.executable,"-I","-B","-c",r"""
import sys
from pathlib import Path
from types import SimpleNamespace
project, fixture = map(Path,sys.argv[1:])
sys.path[:0]=[str(project),str(project/"train")]
from benchmarks.b1k2026.training.remote_workbench import V12RemoteTrainingManager
files=V12RemoteTrainingManager.manifest(SimpleNamespace(root=fixture))["files"]
assert all(f"workbench/experiments/{name}.py" in files for name in ("__init__","catalog","submissions"))
assert all(f"workbench/artifacts/{name}.py" in files for name in ("__init__","annotations","checkpoint_notes","evidence_store","grouped_offline_screen","failure_timeline"))
""",str(project),str(root)],cwd=stage,check=True,timeout=15)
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
# An unbound start cannot reach any launch or GPU. It must get past imports
# to the self.lock boundary, proving the immutable package closure itself.
from workbench.jobs.benchmarks import BenchmarkManager
from workbench.experiments.submissions import PreDispatchResourceWait, SubmissionRejected
assert issubclass(PreDispatchResourceWait, SubmissionRejected)
try:
    BenchmarkManager.start(None,{})
except AttributeError as exc:
    assert "lock" in str(exc)
else:
    raise AssertionError("unbound benchmark start did not stop before launch")
# The real remote payload must import all contracts before looking at data;
# intentionally nonexistent input proves this exact pure-CPU boundary.
from benchmarks.b1k2026.offline_policy_diagnostic import run_grouped_remote_payload
from workbench.artifacts.grouped_offline_screen import r1pro_action_contract
assert r1pro_action_contract({"processor.py":"a"*40})["action_shape"]==[1,16,23]
try:
    run_grouped_remote_payload({"repository_root":str(root),"evaluation_job_id":"0f40fd634783",
        "grouped_input_snapshot":str(root/"missing"),"grouped_input_manifest_sha256":"a"*64},root/"report.json")
except FileNotFoundError:
    pass
else:
    raise AssertionError("missing input must fail before any GPU/model")
# Simulated terminal JSON only, no worker/model process. Use the real worker
# finalizer and real manager.detail (including an archived missing-file read).
import io,json
from workbench.jobs.benchmark_worker import _finalized_report
manager=BenchmarkManager(root)
run_id="20261229-200000-abcd1234"
directory=manager.runs/run_id
directory.mkdir(parents=True)
stage={"name":"fake CPU report","report":"offline.json"}
plan={"id":run_id,"title":"fake CPU report","config":{"kind":"b1k2026_grouped_remote"},"created_at":"2026-12-29 20:00:00","stages":[stage]}
(directory/"plan.json").write_text(json.dumps(plan))
(directory/"state.json").write_text(json.dumps({"status":"complete","completed":1,"total":1}))
path=directory/stage["report"]
report={"passed":True,"repeat_count":2}
path.write_text(json.dumps(report))
log=io.StringIO()
assert _finalized_report(root,directory,plan,stage,0,log)==report
assert manager.detail({"run":run_id})["reports"][0]["data"]==report
path.unlink()
assert manager.detail({"run":run_id})["reports"][0]["data"]==report
""",stage],cwd=stage,check=True,timeout=15)
