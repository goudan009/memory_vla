"""Future generated copies stay out of Git; reviewed records stay stageable."""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTICS = "Output/test_01/experiment_13/diagnostics/"


def generated(path):
    if path.startswith("outputs/"):
        return True
    if path.startswith(DIAGNOSTICS):
        if not path.startswith(DIAGNOSTICS + "step016000/"):
            return True
        return Path(path).name != "LICENSE" and Path(path).suffix not in {
            ".md", ".json", ".jsonl", ".csv", ".log", ".py", ".sh", ".toml", ".lock", ".yaml", ".yml",
        }
    if path.startswith("reports/training/runs/"):
        return "/events/" in path and "/source/" in path.split("/events/", 1)[1]
    if path.startswith("reports/workbench/"):
        folders = set(path.split("/")[2:-1])
        return bool(folders & {"backup", "candidate", "isolated-source", "playwright-report", "test-results"})
    return False


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def new_generated(repo, base):
    if not re.fullmatch(r"[0-9a-f]{40}", base):
        raise ValueError("expected a Git base commit")
    paths = git(repo, "diff", "--no-renames", "--diff-filter=A", "--name-only",
                "-z", base, "HEAD", "--").split(b"\0")
    return sorted(os.fsdecode(path) for path in paths if path and generated(os.fsdecode(path)))


class RepositoryTrackingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        git(self.repo, "init", "-q")
        (self.repo / ".gitignore").write_bytes((ROOT / ".gitignore").read_bytes())

    def create(self, relative):
        path = self.repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")

    def commit(self):
        git(self.repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
            "commit", "-qm", "fixture")
        return git(self.repo, "rev-parse", "HEAD").decode().strip()

    def test_native_experiment_records_can_be_staged(self):
        for path in (
            "Output/B1k2026/v0/v00/progress.md", "Output/B1k2026/v0/v00/task.md",
            "Output/B1k2026/v0/v00/README.md", "Output/B1k2026/v0/v00/report.md",
            "Output/B1k2026/v0/v00/workflow/plan-v029.json",
            "Output/B1k2026/v0/v00/workflow/formal-train001-request.json",
            "Output/B1k2026/v1/v10/progress.md", "reports/workbench/reviewed-summary.md",
            DIAGNOSTICS + "step016000/source/web_source_manifest.json",
        ):
            with self.subTest(path=path):
                self.create(path)
                git(self.repo, "add", "--", path)

    def test_runtime_artifacts_remain_ignored(self):
        for path in (
            "Output/B1k2026/v0/v00/train001/step002000/checkpoint/model.safetensors",
            "Output/B1k2026/v0/v00/train001/step002000/eval/video.mp4",
            "Output/B1k2026/v0/v00/train001/worker.log",
            "Output/B1k2026/v0/v00/runtime/state.json",
            "Output/B1k2026/v0/v00/workflow/archive.tar.gz",
            "Output/B1k2026/v0/v00/workflow/nested/private.json",
            "Output/B1k2026/v0/v00/workflow/train003-queue-receipt.json",
            DIAGNOSTICS + "step020000/source/training.py",
            DIAGNOSTICS + "step020000/training/raw_metrics/run.jsonl",
            DIAGNOSTICS + "step016000/model.safetensors",
            "outputs/shared/training_archive/evidence/runs/results.json",
        ):
            with self.subTest(path=path):
                git(self.repo, "check-ignore", "--", path)

    def test_force_add_does_not_bypass_reviewed_tracking_boundary(self):
        old = "reports/training/runs/a100/run/arm/events/old/source/existing.py"
        git(self.repo, "add", ".gitignore")
        self.create(old)
        git(self.repo, "add", "-f", "--", old)
        base = self.commit()
        payloads = (
            "reports/training/runs/a100/run/arm/events/new/source/workbench/native.py",
            "reports/workbench/qa/backup/workbench/viewer.html",
            "reports/workbench/qa/candidate/source/policy.py",
            "outputs/shared/training_archive/evidence/export.log",
            DIAGNOSTICS + "step020000/worker.log",
            DIAGNOSTICS + "step016000/model.safetensors",
        )
        reviewed = (
            "reports/workbench/qa/final-receipt.json", "reports/workbench/qa/summary.md",
            "reports/training/runs/a100/run/arm/events/new/MANIFEST.json",
            "Output/B1k2026/v0/v00/workflow/train003-queue-receipt.json",
            DIAGNOSTICS + "step016000/MANIFEST.json",
        )
        for path in (*payloads, *reviewed):
            self.create(path)
            git(self.repo, "add", "-f", "--", path)
        self.commit()
        self.assertEqual(new_generated(self.repo, base), sorted(payloads))

    def test_ci_diff_if_requested(self):
        base = os.environ.get("REPOSITORY_POLICY_BASE")
        if base:
            self.assertEqual(new_generated(ROOT, base), [],
                             "Generated copies belong outside Git; commit the reviewed evidence instead.")
