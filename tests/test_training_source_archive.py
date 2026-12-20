"""Historical source migration: preserve package contents and fail closed."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import shutil
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import training_archive
from workbench.artifacts.training_source_archive import CACHE, INDEX, REPORT, TrainingSourceArchive, release_cache_status
from workbench.jobs.training import TrainingManager

RUN, ARM, DEVICE, EVENT = "run1", "baseline", "a100", "1a2b-c3d4"
KEY = f"runs/{DEVICE}/{RUN}/{ARM}/events/{EVENT}"
SOURCE = "source/worker.py"
SOURCE_METADATA = "source/web_source_manifest.json"


def sha(value):
    return hashlib.sha256(value).hexdigest()


class TestTrainingSourceArchive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.event = self.root / REPORT / KEY
        self.lane = self.event.parents[1]
        self.write(self.event / SOURCE, b"original source\n")
        self.write(self.event / SOURCE_METADATA, {"files": {"worker.py": sha(b"original source\n")}})
        self.write(self.event / "workbench.json", {"example": True})
        identity = dict(run=RUN, arm=ARM, device=DEVICE, event=EVENT)
        names = [SOURCE, SOURCE_METADATA, "workbench.json"]
        files = {n: dict(sha256=sha((self.event / n).read_bytes()), bytes=(self.event / n).stat().st_size)
                 for n in names}
        self.write(self.event / "MANIFEST.json", {**identity, "files": files,
                   "metrics": {"parts": [], "sha256": sha(b""), "bytes": 0, "origin": None}})
        self.write(self.lane / "latest.json", identity)
        self.write(self.lane / "training_report.md", b"existing report\n")
        self.write(self.lane / "evaluations/job/results.json", b'{"completed":1}\n')
        self.write(self.lane / "evaluations/job/episodes.jsonl", b'{"episode":1}\n')
        self.write(self.lane / "evaluations/job/origin.json", {
            "results_sha256": sha(b'{"completed":1}\n'),
            "episodes_sha256": sha(b'{"episode":1}\n'),
        })
        self.git("init", "-q")
        self.git("add", "--", str(REPORT))
        self.git("-c", "user.name=Archive Test", "-c", "user.email=archive-test@example.com",
                 "commit", "-qm", "verified input")
        pinned = self.git("rev-parse", "HEAD").strip().decode()
        self.write(self.root / INDEX, {"schema": 1, "commit": pinned,
                   "events": {KEY: sha((self.event / "MANIFEST.json").read_bytes())}})

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.root), *args])

    @staticmethod
    def write(path, body):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(body if isinstance(body, bytes) else json.dumps(body).encode())

    def export(self):
        manager = TrainingManager(self.root)
        with patch.object(manager, "_remote", return_value={"run": RUN, "arm": ARM}):
            filename, content = manager.evidence({"run": RUN, "arm": ARM})
        with zipfile.ZipFile(io.BytesIO(content)) as bundle:
            return filename, [(name, bundle.read(name)) for name in bundle.namelist()]

    def test_seed_once_then_verify_and_export_without_git(self):
        before = self.export()
        archive = TrainingSourceArchive(self.root)
        self.assertEqual(archive.prepare_cache(),
                         {"verified_source_paths": 1, "cached_unique_objects_added": 1})
        self.assertEqual(archive.prepare_cache(),
                         {"verified_source_paths": 1, "cached_unique_objects_added": 0})
        (self.event / SOURCE).unlink()
        with patch("workbench.artifacts.training_source_archive.subprocess.check_output",
                   side_effect=AssertionError("the reader must not invoke Git")):
            self.assertEqual(self.export(), before)
            training_archive.verify(self.root)
        self.assertTrue((self.event / SOURCE_METADATA).is_file())
        self.assertEqual(json.loads((self.lane / "latest.json").read_text())["event"], EVENT)

    def test_missing_corrupt_cache_and_manifest_are_not_silently_accepted(self):
        (self.event / SOURCE).unlink()
        with self.assertRaisesRegex(ValueError, "源码缓存未准备"):
            self.export()
        archive = TrainingSourceArchive(self.root)
        archive.prepare_cache()
        digest = sha(b"original source\n")
        path = self.root / CACHE / digest[:2] / digest
        path.write_bytes(b"not the original")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.export()
        (self.event / "MANIFEST.json").write_bytes((self.event / "MANIFEST.json").read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "identity changed"):
            self.export()

    def test_archive_is_not_a_fallback_for_metrics_or_source_metadata(self):
        archive = TrainingSourceArchive(self.root)
        for name in ("workbench.json", SOURCE_METADATA, "source/../workbench.json"):
            with self.assertRaises(FileNotFoundError):
                archive.read_missing(self.event / name, sha(b"original source\n"))

    def test_timer_verifies_two_archives_without_moving_any_source(self):
        second_run = "run2"
        second = self.lane.parent.parent / second_run / ARM
        shutil.copytree(self.lane, second)
        second_event = second / "events" / EVENT
        identity = dict(run=second_run, arm=ARM, device=DEVICE, event=EVENT)
        manifest = json.loads((second_event / "MANIFEST.json").read_bytes())
        self.write(second_event / "MANIFEST.json", {**manifest, **identity})
        self.write(second / "latest.json", identity)
        self.git("add", "--", str(REPORT))
        self.git("-c", "user.name=Archive Test", "-c", "user.email=archive-test@example.com",
                 "commit", "-qm", "two historical witness archives")
        second_key = KEY.replace("/run1/", "/run2/")
        index = json.loads((self.root/INDEX).read_bytes())
        index["commit"] = self.git("rev-parse", "HEAD").strip().decode()
        index["events"][second_key] = sha((second_event / "MANIFEST.json").read_bytes())
        index["verification_examples"] = [
            dict(key=key, zip_members=9, evaluations=1) for key in (KEY, second_key)]
        self.write(self.root/INDEX, index)
        args = SimpleNamespace(root=self.root, devices=[], publish=False, verify_only=False,
                               workbench="not-used", backfill=[], refresh_run=[])
        with patch.object(training_archive, "api", return_value={"jobs": []}):
            training_archive.run_local_cli(args)
        receipt = json.loads((self.root/training_archive.STATE).read_bytes())["historical_source_cache"]
        self.assertEqual(receipt["status"], "verified")
        self.assertEqual(receipt["index_sha256"], sha((self.root/INDEX).read_bytes()))
        self.assertEqual(receipt["verified_source_paths"], 2)
        self.assertEqual(receipt["cached_unique_objects_added"], 1)
        self.assertEqual([row["zip_members"] for row in receipt["bundles"]], [9, 9])
        for event in (self.event, second_event):
            self.assertEqual((event / SOURCE).read_bytes(), b"original source\n")
        with patch.object(TrainingSourceArchive, "prepare_cache", side_effect=AssertionError("verified receipt is reused")), \
             patch.object(training_archive, "api", return_value={"jobs": []}):
            training_archive.run_local_cli(args)
        final = json.loads((self.root/training_archive.STATE).read_bytes())["historical_source_cache"]
        self.assertEqual(final, receipt)
        public = release_cache_status(self.root)
        self.assertEqual(public["status"], "verified")
        self.assertEqual([b["zip_members"] for b in public["bundles"]], [9, 9])
        self.assertFalse(any("key" in b for b in public["bundles"]))
        self.assertNotIn("jobs", public)
        state_path = self.root / training_archive.STATE
        state = json.loads(state_path.read_bytes())
        state["historical_source_cache"]["index_sha256"] = "f"*64
        self.write(state_path, state)
        self.assertEqual(release_cache_status(self.root), {"status":"unavailable"})
        (second_event / SOURCE).unlink()
        with self.assertRaisesRegex(ValueError, "requires original sources"):
            TrainingSourceArchive(self.root).verify_release_cache()
