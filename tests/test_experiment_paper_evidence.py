"""Regression tests for exact experiment-to-paper links and citation eligibility."""
from copy import deepcopy
import hashlib
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

from workbench.api import server
from workbench.experiment_paper_evidence import (
    InvalidEvaluationEvidenceQuery,
    experiment_paper_evidence,
)

ROOT = Path(__file__).resolve().parents[1]
EVAL_ID = "67efa024f981"
RUN_ID = "b1k2026__v0__v02__train001"
WEIGHT = "7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6"
UNLINKED = "6caf9e39d487"
ROUTE = "/api/workbench/paper-evidence-link"
FIXTURE_PAPER_ID = "fixture-paper"
FIXTURE_REV_ID = "fixture-r01"
FIXTURE_CLAIM_ID = "P-E0"
FIXTURE_DRAFT = "# 样板论文\n\n## V. 证据与适用范围\n\n仿真中的固定起点对照。\n"


def populate_fixture_root(root: Path) -> Path:
    (root / "paper/traceability").mkdir(parents=True, exist_ok=True)
    (root / "paper/drafts").mkdir(parents=True, exist_ok=True)
    draft = root / "paper/drafts/fixture_paper.md"
    draft.write_text(FIXTURE_DRAFT, encoding="utf-8")
    digest = hashlib.sha256(FIXTURE_DRAFT.encode("utf-8")).hexdigest()
    manifest = {
        "schema": "paper-traceability-v1",
        "papers": [
            {
                "paper_id": FIXTURE_PAPER_ID,
                "title": "样板论文 · 实验证据回归",
                "version_id": FIXTURE_REV_ID,
                "paper_revision": "a" * 40,
                "manuscript": "paper/drafts/fixture_paper.md",
                "manuscript_sha256": digest,
                "current_revision": {
                    "id": FIXTURE_REV_ID,
                    "label": FIXTURE_REV_ID,
                    "summary": "当前样板稿",
                    "version_id": FIXTURE_REV_ID,
                },
                "historical_revisions": [
                    {
                        "id": "fixture-r00",
                        "label": "fixture-r00",
                        "summary": "历史样板稿",
                        "revision": "b" * 40,
                        "sha256": "c" * 64,
                        "version_id": "fixture-r00",
                    }
                ],
                "experiments": [
                    {
                        "paper_experiment_id": "E0",
                        "claim_id": FIXTURE_CLAIM_ID,
                        "question": "样板策略在固定起点下的表现如何？",
                        "scientific_status": "已有配对诊断",
                        "review_status": "待科研复核",
                        "limits": "隔离样板限制",
                        "next": "完成完整配对",
                        "evidence": [
                            {
                                "type": "evaluation",
                                "label": "样板抓袋评估",
                                "method_version": "V0.2 Train001",
                                "run_id": RUN_ID,
                                "checkpoint_sha256": WEIGHT,
                                "eval_id": EVAL_ID,
                                "successes": 10,
                                "effective_n": 10,
                            }
                        ],
                        "anchors": [
                            {
                                "revision_id": FIXTURE_REV_ID,
                                "heading": "V. 证据与适用范围",
                                "quote": "仿真中的固定起点对照",
                            }
                        ],
                    }
                ],
            }
        ],
    }
    (root / "paper/traceability/manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    return root


def row(evaluation_id=EVAL_ID, successes=10):
    return dict(id=evaluation_id, state="complete", task_id="make_microwave_popcorn",
                requested_episodes=10, rollouts=10, checkpoint_sha256=WEIGHT,
                paper_terminal_records_complete=True, paper_evaluation_scope="stage",
                policy_identity={"training_identity": {"run_id": RUN_ID}},
                stage_protocol="diagnostic-stage-v1", stage_plan={"stage_budget_steps": 2000,
                    "selection": {"stage_ids": ["task040_1967bff4ce71"]}},
                stage_summary={"planned_units": 10, "units": [{"valid": 10, "success": successes}]},
                stage_metric_records=[{"unit_id": f"unit-{i:02d}", "valid": True,
                                       "sequence_success": i < successes}
                                      for i in range(10)])


def inspect(result, root=ROOT):
    looked_up = []
    def lookup(job_id):
        looked_up.append(job_id)
        return deepcopy(result)
    final = experiment_paper_evidence(root, result["id"], lookup)
    if looked_up != [result["id"]]:
        raise AssertionError(f"Expected exactly one native lookup, got {looked_up!r}")
    return final


class EvidenceProjectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fixture_root = populate_fixture_root(Path(self.tmp.name))

    def test_known_valid_eval_links_only_to_current_frozen_claim(self):
        result = inspect(row(), root=self.fixture_root)
        self.assertEqual(result["state"], "paper_linked")
        self.assertEqual(result["reference"]["measurement"]["successes"], 10)
        self.assertEqual(result["reference"]["measurement"]["effective_n"], 10)
        self.assertEqual(result["reference"]["budget_steps"], 2000)
        urls = [urlsplit(link["url"]) for link in result["links"]]
        self.assertTrue(any(u.path == "/workbench" and u.fragment == "paper-claim-" + FIXTURE_CLAIM_ID
                            and parse_qs(u.query) == {"section": ["paper"], "paper": [FIXTURE_PAPER_ID],
                                                      "revision": [FIXTURE_REV_ID]}
                            for u in urls))
        self.assertTrue(all(parse_qs(u.query).get("revision") == [FIXTURE_REV_ID] for u in urls))
        dest = parse_qs(urlsplit(result["reference"]["url"]).query)
        self.assertEqual(json.loads(dest["node"][0]), ["eval", "b1k2026", EVAL_ID])

    def test_real_repo_empty_manifest_returns_reference_ready_without_error(self):
        result = inspect(row(), root=ROOT)
        self.assertEqual(result["state"], "reference_ready")
        self.assertEqual(result["links"], [])
        self.assertEqual(result["reference"]["evaluation_id"], EVAL_ID)
        archived = inspect({**row(), "evaluation_category": "archived"}, root=ROOT)
        self.assertEqual(archived["state"], "archived")
        self.assertEqual(archived["links"], [])
        self.assertIsNone(archived["reference"])

    def test_unlinked_zero_success_is_still_a_citable_verified_result(self):
        datum = row(UNLINKED, 0)
        datum["password"] = "not part of evidence"
        datum["output"] = "/nvme3/private/data"
        result = inspect(datum)
        self.assertEqual(result["state"], "reference_ready")
        self.assertEqual(result["links"], [])
        self.assertEqual(result["reference"]["measurement"]["successes"], 0)
        self.assertIn("0/10", result["reference"]["markdown"])
        self.assertIn(WEIGHT, result["reference"]["markdown"])
        self.assertNotIn("private", json.dumps(result))
        self.assertNotIn("password", json.dumps(result))

    def test_official_full_episode_outcome_has_its_own_metric(self):
        datum = row(UNLINKED, 0)
        datum.pop("stage_metric_records")
        datum.pop("stage_plan")
        datum["stage_protocol"] = None
        datum["paper_evaluation_scope"] = "full"
        datum["native_metrics"] = [{"instance_id": 301 + i, "rollout_id": 0,
                                    "valid": True, "success": i == 0} for i in range(10)]
        result = inspect(datum)
        self.assertEqual(result["state"], "reference_ready")
        self.assertEqual(result["reference"]["measurement"]["successes"], 1)
        self.assertIsNone(result["reference"]["budget_steps"])
        self.assertIn("完整任务评估", result["reference"]["label"])
        self.assertIn("引用中的步数上限：未核实", result["reference"]["markdown"])

    def test_partial_no_valid_incomplete_or_unbound_rows_have_no_citation(self):
        for changes in (
            {"state": "failed"}, {"state": "running"}, {"state": "paused"}, {"detail_error": "unreadable"},
            {"paper_terminal_records_complete": False}, {"stage_protocol": "future-stage-2"},
            {"stage_metric_records": [row()["stage_metric_records"][0]] * 10},
            {"stage_summary": {"planned_units": 10, "units": [{"valid": 10, "success": 9}]}},
            {"stage_metric_records": []}, {"stage_metric_records": row()["stage_metric_records"][:3]},
            {"stage_metric_records": [{"valid": False, "sequence_success": False}] * 10},
            {"engineering_smoke": True}, {"research_denominator_eligible": False},
            {"engineering_only": True},
            {"policy_identity": {}},
            {"policy_identity": {"training_identity": {"run_id": RUN_ID, "complete": False}}},
            {"policy_identity": {"training_identity": {"run_id": RUN_ID, "benchmark": "b1k"}}},
            {"policy_identities": [{"checkpoint_sha256": "f" * 64}]},
            {"checkpoint_sha256": "x" * 64},
        ):
            with self.subTest(changes=changes):
                result = inspect({**row(), **changes})
                self.assertEqual(result["state"], "ineligible")
                self.assertIsNone(result["reference"])
                self.assertEqual(result["links"], [])

    def test_duplicate_full_rollout_cannot_replace_missing_episode(self):
        datum = row(UNLINKED)
        datum.update(stage_protocol=None, paper_evaluation_scope="full",
                     native_metrics=[{"instance_id": 301, "rollout_id": 0,
                                      "valid": True, "success": False}] * 10)
        self.assertEqual(inspect(datum)["state"], "ineligible")

    def test_unknown_full_scope_is_not_presented_as_full(self):
        datum = row(UNLINKED)
        datum.update(stage_protocol=None, paper_evaluation_scope=None, native_metrics=[
            {"instance_id": 301+i, "rollout_id": 0, "valid": True, "success": False}
            for i in range(10)])
        result = inspect(datum)
        self.assertEqual(result["state"], "reference_ready")
        self.assertIn("范围待核验", result["reference"]["label"])
        self.assertNotIn("完整任务", result["reference"]["label"])

    def test_archived_record_has_no_new_reference_even_when_verified(self):
        for _id in (EVAL_ID, UNLINKED):
            result = inspect({**row(_id), "evaluation_category": "archived"}, root=self.fixture_root)
            self.assertEqual(result["state"], "archived")
            self.assertIsNone(result["reference"])
            self.assertEqual(bool(result["links"]), _id == EVAL_ID)

    def test_registered_identity_mismatch_cannot_be_quoted_as_ready(self):
        for invalid in (row(successes=9), {**row(), "checkpoint_sha256": "f" * 64}):
            with self.subTest(invalid=invalid):
                result = inspect(invalid, root=self.fixture_root)
                self.assertEqual(result["state"], "registry_conflict")
                self.assertIsNone(result["reference"])
                self.assertEqual(result["links"], [])

    def test_invalid_id_and_unknown_job_do_not_enumerate(self):
        with self.assertRaises(InvalidEvaluationEvidenceQuery):
            experiment_paper_evidence(ROOT, "../not-an-id", lambda _: self.fail("unexpected lookup"))
        result = experiment_paper_evidence(ROOT, UNLINKED, lambda _: None)
        self.assertEqual(result["state"], "unavailable")
        self.assertIsNone(result["reference"])


class NativeSnapshotFixture:
    def __init__(self):
        self.lookups = []

    def snapshot_for(self, job_id, *, kind, paper_evidence):
        self.lookups.append((job_id, kind, paper_evidence))
        return row() if job_id == EVAL_ID else None


class HandlerFixture(server.Handler):
    launch_manager = NativeSnapshotFixture()

    def log_message(self, *_):
        pass


class EvidenceHttpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), HandlerFixture)
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.origin = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def request(self, path, method="GET"):
        try:
            response = urlopen(Request(self.origin + path, method=method), timeout=5)
        except HTTPError as error:
            response = error
        with response:
            return response.status, response.headers, response.read()

    def test_actual_handler_uses_exact_native_selector(self):
        with TemporaryDirectory() as tmp:
            fixture_root = populate_fixture_root(Path(tmp))
            with patch.object(server, "PROJECT_ROOT", fixture_root):
                before = len(HandlerFixture.launch_manager.lookups)
                status, headers, content = self.request(f"{ROUTE}?evaluation={EVAL_ID}")
                self.assertEqual(status, 200)
                self.assertIn("application/json", headers["Content-Type"])
                self.assertEqual(json.loads(content)["state"], "paper_linked")
                self.assertEqual(HandlerFixture.launch_manager.lookups[before:],
                                 [(EVAL_ID, "b1k2026_websocket", True)])

    def test_actual_handler_real_empty_manifest_returns_200_reference_ready(self):
        before = len(HandlerFixture.launch_manager.lookups)
        status, headers, content = self.request(f"{ROUTE}?evaluation={EVAL_ID}")
        self.assertEqual(status, 200)
        self.assertIn("application/json", headers["Content-Type"])
        payload = json.loads(content)
        self.assertEqual(payload["state"], "reference_ready")
        self.assertEqual(payload["links"], [])
        self.assertEqual(payload["reference"]["evaluation_id"], EVAL_ID)
        self.assertEqual(HandlerFixture.launch_manager.lookups[before:],
                         [(EVAL_ID, "b1k2026_websocket", True)])

    def test_bad_selectors_are_rejected_before_native_read(self):
        before = len(HandlerFixture.launch_manager.lookups)
        for query in ("", "?evaluation=", "?evaluation=../secret", "?foo=x",
                      f"?evaluation={EVAL_ID}&evaluation={EVAL_ID}",
                      f"?evaluation={EVAL_ID}&path=private"):
            with self.subTest(query=query):
                self.assertEqual(self.request(ROUTE + query)[0], 400)
        self.assertEqual(len(HandlerFixture.launch_manager.lookups), before)

    def test_component_serves_under_real_routes_and_method_is_read_only(self):
        for name, mime in (("workbench_paper_evidence.js", "application/javascript"),
                           ("workbench_paper_evidence.css", "text/css")):
            status, headers, content = self.request("/" + name)
            self.assertEqual(status, 200)
            self.assertTrue(headers["Content-Type"].startswith(mime))
            self.assertTrue(content)
        before = len(HandlerFixture.launch_manager.lookups)
        self.assertEqual(self.request(f"{ROUTE}?evaluation={EVAL_ID}", method="POST")[0], 404)
        self.assertEqual(len(HandlerFixture.launch_manager.lookups), before)


class NativeProjectionTest(unittest.TestCase):
    def test_native_snapshot_preserves_bounded_episode_identity_and_rejects_symlink_parent(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from groot_web_launch import LaunchManager

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "Output/B1k2026/v0/v00/train001/step020000/eval/task040/eval002"
            first = output / "env01" / "json"
            second = output / "env02" / "json"
            first.mkdir(parents=True)
            second.mkdir(parents=True)
            for i in range(10):
                path = (first if i < 5 else second) / f"rollout-{i}.json"
                path.write_text(json.dumps(dict(instance_id=301 + i, rollout_id=0, valid=True,
                                                steps=2000, success=False)))
            manager = LaunchManager.__new__(LaunchManager)
            manager.root = root
            manager._policy_port = lambda _: 5580
            plan = dict(kind="b1k2026_websocket", benchmark="b1k2026", version="V_0_0",
                        task_id="make_microwave_popcorn", protocol="b1k2026_websocket",
                        rollouts=10, checkpoint_sha256=WEIGHT, output=str(output),
                        evaluator={"argv": ["python", "-m", "omnigibson.eval.eval",
                                             "--mode", "public_test", "--task-name", "make_microwave_popcorn"]},
                        policy_identity={"training_identity": {"run_id": RUN_ID}})
            job = dict(id=UNLINKED, plan=plan, process=SimpleNamespace(pid=27, poll=lambda: 0),
                       started_at="2026-12-19", gpus={0})
            snapshot = manager._native_catalog_entry(job, include_pairing=True)
            self.assertTrue(snapshot["paper_terminal_records_complete"])
            self.assertEqual(snapshot["paper_evaluation_scope"], "full")
            self.assertEqual(inspect(snapshot)["state"], "reference_ready")

            # A second terminal path for instance 301/rollout 0 cannot fill the
            # planned slot of instance 306 even if the batch still has 10 files.
            file = second / "rollout-5.json"
            file.write_text((first / "rollout-0.json").read_text())
            self.assertEqual(inspect(manager._native_catalog_entry(job, include_pairing=True))["state"],
                             "ineligible")
            # A symlinked environment can otherwise look just like a native
            # child directory under the job; it is not evidence of an attempt.
            alias = output / "env03"
            alias.symlink_to(second.parent, target_is_directory=True)
            self.assertFalse(manager._native_catalog_entry(job, include_pairing=True)[
                "paper_terminal_records_complete"])
            alias.unlink()
            file.write_text("{")
            self.assertFalse(manager._native_catalog_entry(job, include_pairing=True)[
                "paper_terminal_records_complete"])


if __name__ == "__main__":
    unittest.main()
