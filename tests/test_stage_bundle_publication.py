import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock

from benchmarks.b1k2026.evaluation.stage_bundle import publication
from workbench.mcp.job_control import JobControl


class PublicationTests(unittest.TestCase):
    old_id = "20261201-020825-0ea0060c"
    new_id = "20261213-120000-abcdef12"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pointer = self.root / "task040.native.json"
        self.prior = dict(job_id=self.old_id, bundle_sha256="a"*64)
        self.pointer.write_text(json.dumps(self.prior))
        self.registry = SimpleNamespace(sha256="b"*64)
        self.bundle = dict(sha256="c"*64, bundle=dict(source_episode_id=8180),
                           certified={"skill_3": dict(stage_id="grasp")})
        self.valid_old = False
        self.valid_new = True
        self.addCleanup(patch.stopall)
        patch("benchmarks.b1k2026.evaluation.stage_bundle.catalog_root",
              return_value=self.root).start()
        patch("benchmarks.b1k2026.evaluation.stage_bundle.StageRegistry.load",
              return_value=self.registry).start()
        patch("benchmarks.b1k2026.evaluation.stage_bundle.load_bundle",
              side_effect=self.load).start()

    def load(self, project, registry, job, **kwargs):
        self.assertTrue(kwargs["verify_files"])
        if job == self.old_id and not self.valid_old:
            raise ValueError("physical certification source changed")
        if job == self.new_id and self.valid_new:
            return self.bundle
        if job == self.old_id and self.valid_old:
            return self.bundle
        raise ValueError("completed physical stage certification required")

    def test_preview_and_cas_replacement_preserve_history(self):
        plan = publication(self.root, self.new_id)
        self.assertEqual(json.loads(self.pointer.read_text()), self.prior)
        self.assertEqual(plan["certified_stage_ids"], ["grasp"])
        self.assertIn("source changed", plan["stale_reason"])
        with self.assertRaisesRegex(ValueError, "fresh preview"):
            publication(self.root, self.new_id, preview=False, expected_revision="bad")
        self.assertEqual(json.loads(self.pointer.read_text()), self.prior)
        out = publication(self.root, self.new_id, preview=False,
                          expected_revision=plan["expected_revision"])
        self.assertEqual(out["state"], "published")
        self.assertEqual(json.loads(self.pointer.read_text())["job_id"], self.new_id)
        backups = list(self.root.glob("*.previous-*.json"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(json.loads(backups[0].read_text()), self.prior)
        again = publication(self.root, self.new_id)
        self.assertTrue(again["already_published"])
        publication(self.root, self.new_id, preview=False,
                    expected_revision=again["expected_revision"])
        self.assertEqual(len(list(self.root.glob("*.previous-*.json"))), 1)

    def test_valid_old_and_invalid_new_rejected(self):
        self.valid_old = True
        with self.assertRaisesRegex(ValueError, "remains valid"):
            publication(self.root, self.new_id)
        self.valid_old = False
        self.valid_new = False
        with self.assertRaisesRegex(ValueError, "completed physical"):
            publication(self.root, self.new_id)
        self.assertEqual(json.loads(self.pointer.read_text()), self.prior)

    def test_pointer_changes_after_preview_rejected(self):
        plan = publication(self.root, self.new_id)
        self.pointer.write_text(json.dumps(dict(job_id=self.old_id, bundle_sha256="d"*64)))
        with self.assertRaisesRegex(ValueError, "fresh preview"):
            publication(self.root, self.new_id, preview=False,
                        expected_revision=plan["expected_revision"])


class MCPPublicationTests(unittest.IsolatedAsyncioTestCase):
    async def test_preview_then_submit_exact_job(self):
        job = PublicationTests.new_id
        ctl = JobControl(SimpleNamespace())
        ctl._post = AsyncMock(side_effect=[
            dict(job_id=job, expected_revision="token", state="preview"),
            dict(job_id=job, expected_revision="token", state="preview"),
            dict(job_id=job, state="published"),
        ])
        request = dict(operation="publish_stage_bundle", job_id=job)
        preview = await ctl.preview("benchmark", request)
        self.assertEqual(preview["status"], "preview")
        result = await ctl.start("benchmark", request, preview["preview_sha256"])
        self.assertEqual(result["status"], "published")
        ctl._post.assert_awaited_with("benchmark", "publish-stage-bundle",
            dict(job_id=job, preview=False, expected_revision="token"))
