"""Contract checks: discovery follows canonical modes and never starts a job."""
import json
import unittest

from benchmarks.b1k2026.diagnostics.offline_workbench import MODES as OFFLINE_MODES
from workbench.jobs.execution_catalog import execution_catalog, reuse_route
from workbench.mcp.job_control import RESTORE_MODES, _request_config


class TestExecutionCatalog(unittest.TestCase):
    def test_stable_json_and_families(self):
        catalog = execution_catalog()
        self.assertEqual(catalog, json.loads(json.dumps(catalog)))
        self.assertEqual({entry["id"] for entry in catalog["families"]}, {
            "evaluation", "native_benchmark", "offline_benchmark", "isolated_test", "historical",
        })
        self.assertFalse(catalog["reuse_policy"]["automatic_deletion"])
        for entry in catalog["families"]:
            if entry["id"] == "historical":
                self.assertEqual(entry["route"]["tool"], "get_results")
                self.assertNotIn("operation", entry["route"]["arguments"])
            else:
                self.assertIs(entry["route"]["arguments"]["preview"], True)

    def test_modes_and_preview_requests_reuse_native_validation(self):
        self.assertEqual(set(reuse_route("native_benchmark")["modes"]), set(RESTORE_MODES))
        self.assertEqual(set(reuse_route("offline_benchmark")["modes"]), set(OFFLINE_MODES))
        for family, mode, fields in [
            ("native_benchmark", "target_shift_v004", {"gpu": 1}),
            ("offline_benchmark", "expert_labels",
             {"gpu": 1, "dataset_id": "task40_native", "split": "validation", "episode": 0, "start": 0}),
        ]:
            row = reuse_route(family, mode)
            args = row["route"]["arguments"]
            request = _request_config(args["kind"], {**args["parameters"], **fields})
            self.assertEqual(request["mode"], mode)
            self.assertEqual(row["formal_denominator"], "never")

    def test_scope_and_compatibility_do_not_promote_diagnostics(self):
        stage = reuse_route("evaluation", "stage")
        self.assertIn("separate", stage["profiles"]["stage"])
        isolated = reuse_route("isolated_test", "script")
        self.assertEqual(isolated["route"]["arguments"]["parameters"], {"operation": "isolated_test"})
        self.assertEqual(isolated["compatibility_route"]["arguments"]["action"], "test")
        self.assertEqual(isolated["formal_denominator"], "never")
        self.assertEqual(reuse_route("historical", "evaluation")["formal_denominator"], "original_record_only")

    def test_invalid_route_fails_closed_and_rows_are_independent(self):
        for kind, mode in [("file_manage", None), ([], None), ("evaluation", "unknown"),
                           ("native_benchmark", {}), ("offline_benchmark", "target_shift_v004"),
                           ("native_benchmark", "expert_labels"), ("historical", "start")]:
            with self.subTest(kind=kind, mode=mode), self.assertRaises(ValueError):
                reuse_route(kind, mode)
        args = reuse_route("offline_benchmark", "expert_labels")["route"]["arguments"]
        args["preview"] = False
        args["parameters"].clear()
        self.assertEqual(reuse_route("offline_benchmark", "expert_labels")["route"]["arguments"], {
            "kind": "benchmark", "operation": "start", "preview": True,
            "parameters": {"kind": "b1k2026_offline_diagnostic", "mode": "expert_labels"},
        })
