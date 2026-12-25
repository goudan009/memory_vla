from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from workbench.paper_traceability import SCHEMA, UnknownDraft, stage_pairing, traceability
from workbench.api import server as api

HEAD = Path(__file__).resolve().parents[1]
SHA = "0" * 64
OTHER = "1" * 64
DRAFT = "# 稿件正文\n"


def eval_spec(job="eval_a", run="run_a", sha=SHA):
    return dict(type="evaluation", label="抓袋", method_version="V0.2", eval_id=job, run_id=run, checkpoint_sha256=sha)


def fixture(job="eval_a", run="run_a", sha=SHA):
    return dict(id=job, checkpoint_sha256=sha, state="complete", requested_episodes=2,
                stage_protocol="diagnostic-stage-v1", rtc=False,
                policy_identity=dict(control_mode="TE", training_identity=dict(run_id=run)),
                stage_metric_records=[dict(valid=True, sequence_success=True),
                                      dict(valid=True, sequence_success=False),
                                      dict(valid=False, sequence_success=False)])


def condition(budget=2000, *, seed=42, valid=True):
    plan = dict(protocol="diagnostic-stage-v1", scene_protocol="native", registry_sha256=SHA,
                bundle_sha256=SHA, source_episode_id=10, source_sha256={"predicates.py": SHA},
                task_prompt="Make popcorn", selection={"stage_ids": ["stage01"]}, units=[
                    dict(unit_id="first", seed=seed, state_ref="state-42", budgets={"s1": budget},
                         hold_steps=5, stages=[{"stage_id": "stage01", "goal_ref": "goal-01"}],
                         execution="independent")
                ])
    return stage_pairing(plan, [dict(unit_id="first", seed=seed, valid=valid)], fixture())


class PaperTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "paper/traceability").mkdir(parents=True)
        (self.root / "paper/drafts").mkdir()
        (self.root / "paper/drafts/paper_3.md").write_text(DRAFT)
        self.paper = dict(paper_id="paper3", title="Paper 3", paper_revision="1" * 40,
                          manuscript="paper/drafts/paper_3.md",
                          manuscript_sha256=hashlib.sha256(DRAFT.encode()).hexdigest())
        self.paper["experiments"] = [dict(paper_experiment_id="E0", claim_id="E0-c1", question="问题",
            scientific_status="待验证", review_status="待复核", limits="单场景", next="配对", evidence=[eval_spec()])]
        self.lookup = Mock(return_value=fixture())
        self.receipts = Mock(return_value=None)
        self.write()

    def write(self, papers=None):
        (self.root / "paper/traceability/manifest.json").write_text(
            json.dumps(dict(schema=SCHEMA, papers=[self.paper] if papers is None else papers), ensure_ascii=False))

    def read(self):
        return traceability(self.root, self.lookup, self.receipts)["papers"][0]["experiments"][0]

    def item(self):
        return self.read()["evidence"][0]

    def mock_route(self, query=""):
        handler = object.__new__(api.Handler)
        handler.path = "/api/paper-traceability" + query
        handler._json = Mock()
        handler.launch_manager = Mock()
        handler.launch_manager.snapshot_for.return_value = fixture()
        with patch.object(api, "PROJECT_ROOT", self.root):
            handler.do_GET()
        return handler

    def test_existing_GET_calls_exact_nonmutating_catalog_path(self):
        job_before = (self.root / "paper/traceability/manifest.json").read_bytes()
        handler = self.mock_route()
        body = handler._json.call_args.args[0]
        self.assertEqual(body["schema"], SCHEMA)
        self.assertEqual(body["papers"][0]["experiments"][0]["evidence"][0]["measurement"]["successes"], 1)
        handler.launch_manager.snapshot_for.assert_called_once_with(
            "eval_a", kind="b1k2026_websocket", paper_evidence=True)
        self.assertEqual((self.root / "paper/traceability/manifest.json").read_bytes(), job_before)
        handler.launch_manager.start.assert_not_called()

    def test_verified_draft_only(self):
        handler = self.mock_route("?draft=paper3")
        manuscript = handler._json.call_args.args[0]["manuscript"]
        self.assertEqual(manuscript["text"], DRAFT)
        self.assertEqual(manuscript["state"], "verified_snapshot")
        self.assertTrue(manuscript["url"].endswith("/paper/drafts/paper_3.md"))
        handler.launch_manager.snapshot_for.assert_not_called()

    def test_no_unregistered_draft_or_unfrozen_text(self):
        self.assertEqual(self.mock_route("?draft=unknown")._json.call_args.args[1], 404)
        (self.root / "paper/drafts/paper_3.md").write_text("unfrozen text")
        result = self.mock_route("?draft=paper3")._json.call_args.args[0]["manuscript"]
        self.assertEqual(result["state"], "snapshot_unavailable")
        self.assertNotIn("text", result)

    def test_bad_or_unbounded_manifest(self):
        path = self.root / "paper/traceability/manifest.json"
        too_many = json.dumps(dict(schema=SCHEMA, papers=[{**self.paper, "paper_id": f"p{i}"} for i in range(9)]))
        for value in ("{}", "null", "?", '{"schema":"other","papers":[]}', too_many, "x" * 524289):
            with self.subTest(value=value[:40]):
                path.write_text(value)
                self.assertEqual(self.mock_route()._json.call_args.args[1], 503)

    def test_empty_manifest_returns_200_empty_catalog_and_404_for_missing_draft(self):
        self.write([])
        (self.root / "paper/drafts/paper_3.md").unlink()
        for query in ("", "?view=reader"):
            with self.subTest(query=query):
                handler = self.mock_route(query)
                self.assertEqual(len(handler._json.call_args.args), 1)
                self.assertEqual(handler._json.call_args.args[0], dict(schema=SCHEMA, papers=[]))
                handler.launch_manager.snapshot_for.assert_not_called()
        for query in ("?draft=paper3", "?view=compare&paper=paper3&from=a&to=b",
                      "?view=evidence&paper=paper3&claim=E0-c1&revision=current&paper_commit=" + "1" * 40):
            with self.subTest(query=query):
                handler = self.mock_route(query)
                self.assertEqual(handler._json.call_args.args[1], 404)
                handler.launch_manager.snapshot_for.assert_not_called()

    def test_document_symlink_not_served(self):
        doc = self.root / "paper/drafts/paper_3.md"
        doc.unlink()
        outside = self.root / "other.md"
        outside.write_text(DRAFT)
        doc.symlink_to(outside)
        self.assertEqual(self.mock_route("?draft=paper3")._json.call_args.args[0]["manuscript"]["state"],
                         "snapshot_unavailable")

    def test_eval_measurement_excludes_invalid_without_promoting_claim(self):
        result = self.read()
        self.assertEqual(result["evidence"][0]["measurement"],
                         dict(successes=1, effective_n=2, planned_n=2, invalid_rows=1))
        self.assertEqual(result["scientific_status"], "待验证")
        self.assertEqual(result["review_status"], "待复核")

    def test_unknown_failed_incomplete_stays_out_of_denominator(self):
        for updates, status in ((dict(state="running"), "not_complete"),
                                (dict(state="failed"), "terminal_no_result"),
                                (dict(state="cancelled"), "terminal_no_result"),
                                (dict(state="interrupted"), "terminal_no_result"),
                                (dict(engineering_smoke=True), "not_research_record"),
                                (dict(research_denominator_eligible=False), "not_research_record"),
                                (dict(policy_identities=[{"checkpoint_sha256": OTHER}]), "mismatch"),
                                (dict(policy_identity={}), "identity_unknown"),
                                (dict(stage_metric_records=[dict(valid=False)]), "no_valid_result"),
                                (dict(stage_metric_records=[dict(valid=None)]), "no_valid_result"),
                                (dict(stage_metric_records=[dict(valid=True)]), "no_valid_result"),
                                (dict(checkpoint_sha256=OTHER), "mismatch")):
            with self.subTest(updates=updates):
                self.lookup.return_value = {**fixture(), **updates}
                self.assertEqual(self.item()["verification"], status)
                self.assertNotIn("measurement", self.item())

    def test_bad_saved_claim_numbers_do_not_become_result(self):
        self.paper["experiments"][0]["evidence"][0]["successes"] = 0
        self.write()
        self.assertEqual(self.item()["verification"], "mismatch")
        self.assertNotIn("measurement", self.item())

    def test_pair_requires_conditions_and_matching_seed(self):
        self.paper["experiments"][0]["evidence"] = [dict(type="paired_comparison", a=eval_spec(),
            b=eval_spec("eval_b", "run_b", OTHER))]
        self.write()
        a, b = fixture(), fixture("eval_b", "run_b", OTHER)
        self.lookup.side_effect = {"eval_a":a, "eval_b":b}.get
        a["paper_pairing"] = condition()
        for fact, expected in ((None, "pairing_unknown"), (condition(budget=3000), "different_conditions"),
                               (condition(seed=43), "different_conditions"), (condition(), "matched_conditions")):
            b["paper_pairing"] = fact
            self.assertEqual(self.item()["verification"], expected)
        self.assertEqual(self.item()["paired_n"], 1)
        b["paper_pairing"]["config"]["recovery_mode"] = "enabled"
        self.assertEqual(self.item()["verification"], "different_conditions")

    def test_duplicate_planned_seed_cannot_pass(self):
        stage = dict(unit_id="first", seed=42, state_ref="state", budgets={"s": 2000}, hold_steps=5,
                     stages=[{"stage_id": "s"}], execution="independent")
        plan = dict(protocol="v1", scene_protocol="p", registry_sha256=SHA, bundle_sha256=SHA, source_episode_id=10,
                    source_sha256={"pred.py":SHA}, task_prompt="task", selection={"stage_ids":["s"]},
                    units=[stage,{**stage, "unit_id":"second"}])
        records = [dict(unit_id=unit["unit_id"], seed=42, valid=True) for unit in plan["units"]]
        self.assertIsNone(stage_pairing(plan, records, fixture()))

    def test_multiple_papers_shared_facts_read_once(self):
        second = deepcopy(self.paper)
        second["paper_id"] = "paper4"
        self.write([self.paper, second])
        rows = traceability(self.root, self.lookup, self.receipts)["papers"]
        self.assertEqual([r["paper_id"] for r in rows], ["paper3", "paper4"])
        self.lookup.assert_called_once_with("eval_a")

    def test_diagnostic_checks_receipt_without_evaluation(self):
        self.paper["experiments"][0]["evidence"] = [dict(type="diagnostic_receipt", receipt_id="real_receipt",
            checkpoint_sha256=SHA, artifact="a.json", artifact_sha256=OTHER)]
        self.write()
        self.receipts.return_value = dict(request_id="real_receipt", status="passed",
            plan={"data_input":{"checkpoint_sha256": SHA}}, artifacts={"a.json":{"status":"ok","sha256":OTHER}})
        self.assertEqual(self.item()["verification"], "receipt_verified")
        self.lookup.assert_not_called()

    def test_reader_catalog_does_not_resolve_evidence(self):
        item = self.paper["experiments"][0]
        item["anchors"] = [dict(revision_id="current", heading="摘要", quote="稿件正文")]
        self.write()
        result = self.mock_route("?view=reader")
        paper = result._json.call_args.args[0]["papers"][0]
        result.launch_manager.snapshot_for.assert_not_called()
        self.assertNotIn("text", paper["manuscript"])
        self.assertEqual(paper["revisions"][0]["id"], "current")
        self.assertEqual(paper["experiments"][0]["evidence"], [])
        self.assertEqual(paper["experiments"][0]["evidence_count"], 1)
        self.assertEqual(paper["experiments"][0]["anchors"], item["anchors"])

    def test_selected_claim_only_resolves_its_own_evidence(self):
        other = deepcopy(self.paper["experiments"][0])
        other["claim_id"] = "different"
        other["evidence"][0]["eval_id"] = "must_not_fetch"
        self.paper["experiments"].append(other)
        self.write()
        result = self.mock_route(
            "?view=evidence&paper=paper3&claim=E0-c1&revision=current&paper_commit=" + "1" * 40
        )
        result.launch_manager.snapshot_for.assert_called_once_with(
            "eval_a", kind="b1k2026_websocket", paper_evidence=True)
        self.assertEqual(result._json.call_args.args[0]["experiment"]["evidence"][0]["verification"], "observed")
        self.assertEqual(result._json.call_args.args[0]["paper_revision"],
                         {"revision_id": "current", "commit": "1" * 40})

    def test_reader_rejects_unregistered_or_ambiguous_queries_without_fetch(self):
        pinned = "&revision=current&paper_commit=" + "1" * 40
        pairs = [("?view=evidence&paper=paper3&claim=unknown" + pinned, 404),
                 ("?view=evidence&paper=paper3&claim=E0-c1", 400),
                 ("?view=evidence&paper=paper3&claim=E0-c1&revision=old&paper_commit=" + "a" * 40, 409),
                 ("?view=evidence&paper=paper3&claim=E0-c1&revision=current&paper_commit=" + "a" * 40, 409),
                 ("?view=evidence&paper=paper3", 400),
                 ("?draft=paper3&revision=unknown", 404),
                 ("?draft=paper3&revision=../.env", 400),
                 ("?view=reader&view=evidence", 400)]
        for query, expected_status in pairs:
            with self.subTest(query=query):
                result = self.mock_route(query)
                self.assertEqual(result._json.call_args.args[1], expected_status)
                result.launch_manager.snapshot_for.assert_not_called()

    def test_old_revision_is_exact_or_explicitly_unavailable(self):
        old = DRAFT.replace("正文", "历史")
        self.paper["historical_revisions"] = [dict(id="old", label="历史版本", revision="a" * 40,
            summary="旧版内容说明", sha256=hashlib.sha256(old.encode()).hexdigest())]
        self.write()
        query = "?draft=paper3&revision=old"
        with patch("workbench.paper_traceability._local_git_blob", return_value=old.encode()) as read:
            result = self.mock_route(query)
            read.assert_called_once_with(self.root, "a" * 40, "paper/drafts/paper_3.md")
            doc = result._json.call_args.args[0]["manuscript"]
            self.assertEqual(doc["text"], old)
            self.assertEqual(doc["state"], "verified_snapshot")
            self.assertFalse(doc["current"])
        for invalid in (DRAFT.encode(), b""):
            with patch("workbench.paper_traceability._local_git_blob", return_value=invalid):
                doc = self.mock_route(query)._json.call_args.args[0]["manuscript"]
                self.assertEqual(doc["state"], "snapshot_unavailable")
                self.assertNotIn("text", doc)
                self.assertIn("/blob/" + "a" * 40 + "/", doc["url"])

    def test_many_edits_share_version_and_keep_exact_evidence(self):
        self.paper["version_id"] = "paper1-ref001"
        self.paper["historical_revisions"] = [
            dict(id=f"edit-{i}", label=f"引言 {i}", revision=f"{i:040x}", sha256=SHA)
            for i in range(24)]
        self.paper["historical_revisions"][-1]["version_id"] = "paper1-ref000"
        self.paper["experiments"][0]["anchors"] = [
            dict(revision_id=f"edit-{i}", heading="引言") for i in range(24)]
        self.write()
        paper = traceability(self.root, self.lookup, self.receipts, view="reader")["papers"][0]
        self.assertEqual(len(paper["revisions"]), 25)
        self.assertEqual(len(paper["experiments"][0]["anchors"]), 24)
        self.assertEqual([r["version_id"] for r in paper["revisions"]],
                         ["paper1-ref001"] * 24 + ["paper1-ref000"])
        self.paper["experiments"][0]["anchors"] = [dict(revision_id="current", heading="摘要")] * 9
        self.write()
        with self.assertRaises(ValueError):
            traceability(self.root, self.lookup, self.receipts, view="reader")

    def test_reader_anchors_have_exact_revision_heading_and_location_fixture(self):
        def must_not_call(_):
            self.fail("稿件预览不应读取评估或诊断回执")
        text = "# 样板论文\n\n## V. 证据与适用范围\n\n固定起点对照段落。\n\n## VI. 讨论\n\n边界说明段落。\n"
        (self.root / "paper/drafts/paper_3.md").write_text(text)
        sha = hashlib.sha256(text.encode()).hexdigest()
        self.paper["version_id"] = "fixture-ref001"
        self.paper["manuscript_sha256"] = sha
        self.paper["current_revision"] = dict(id="fixture-rev-1", label="fixture-ref001", version_id="fixture-ref001")
        self.paper["experiments"] = [
            dict(paper_experiment_id=f"E{i}", claim_id=f"P-E{i}", question=f"问题 {i}",
                 scientific_status="待验证", review_status="待复核", limits="样板限制", next="下一步",
                 anchors=[dict(revision_id="fixture-rev-1",
                               heading="V. 证据与适用范围" if i == 0 else "VI. 讨论",
                               quote="固定起点对照段落" if i == 0 else "边界说明段落")],
                 evidence=[])
            for i in range(7)
        ]
        self.write()
        paper = traceability(self.root, must_not_call, must_not_call, view="reader")["papers"][0]
        draft = traceability(self.root, must_not_call, must_not_call, draft_id="paper3")["manuscript"]
        self.assertEqual(draft["state"], "verified_snapshot")
        self.assertEqual(draft["revision_id"], paper["revisions"][0]["id"])
        self.assertEqual(draft["version_id"], "fixture-ref001")
        self.assertEqual(draft["manuscript_sha256"], sha)
        self.assertEqual(sum(v["current"] for v in paper["revisions"]), 1)
        self.assertEqual([r["paper_experiment_id"] for r in paper["experiments"]],
                         ["E0", "E1", "E2", "E3", "E4", "E5", "E6"])
        for retired in ("p3-v03", "p3-v04", "p3-v05"):
            with self.assertRaises(UnknownDraft):
                traceability(self.root, must_not_call, must_not_call, draft_id="paper3", revision_id=retired)
        lines = draft["text"].splitlines()
        for experiment in paper["experiments"]:
            anchor, = [a for a in experiment["anchors"] if a["revision_id"] == draft["revision_id"]]
            self.assertEqual(anchor["revision_id"], draft["revision_id"])
            start, = [i for i, ln in enumerate(lines) if ln.lstrip("#").strip() == anchor["heading"]
                      and ln.startswith("#")]
            end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("#")), len(lines))
            self.assertEqual("\n".join(lines[start + 1:end]).count(anchor["quote"]), 1)

    def test_real_repo_empty_manifest_returns_valid_empty_state(self):
        def must_not_call(_):
            self.fail("空稿目录不应读取评估或诊断回执")
        self.assertEqual(traceability(HEAD, must_not_call, must_not_call), dict(schema=SCHEMA, papers=[]))
        self.assertEqual(traceability(HEAD, must_not_call, must_not_call, view="reader"),
                         dict(schema=SCHEMA, papers=[]))
        with self.assertRaises(UnknownDraft):
            traceability(HEAD, must_not_call, must_not_call, draft_id="paper3")
        for query in ("", "?view=reader"):
            handler = object.__new__(api.Handler)
            handler.path = "/api/paper-traceability" + query
            handler._json = Mock()
            handler.launch_manager = Mock()
            with patch.object(api, "PROJECT_ROOT", HEAD):
                handler.do_GET()
            self.assertEqual(len(handler._json.call_args.args), 1)
            self.assertEqual(handler._json.call_args.args[0], dict(schema=SCHEMA, papers=[]))
            handler.launch_manager.snapshot_for.assert_not_called()


if __name__ == "__main__":
    unittest.main()

