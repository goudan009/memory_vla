"""Read-only engineering snapshot regression tests."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from workbench.api import engineering_status as status


class EngineeringStatusTests(unittest.TestCase):
    def test_receipts_only_expose_bounded_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            file = root / "outputs/memory_vla_mcp/request_ledger.json"
            file.parent.mkdir(parents=True)
            file.write_text(json.dumps({
                "schema": "memory-vla-mcp-request-ledger-v1",
                "requests": {
                    "test-0001": {"updated_at": "2026-12-09T12:00:00+08:00",
                        "state": "completed", "payload_sha256": "private",
                        "result": {"suite": "mcp", "status": "passed", "ok": True,
                            "source_head": "a"*40, "results": [
                                {"tests": 16, "passed": True, "log_tail": "private log"},
                                {"tests": 11, "passed": True}]}},
                    "other-0001": {"updated_at": "2026-12-09T13:00:00+08:00",
                        "state": "failed", "result": {"error": "private error"}}
                }}))
            result = status._receipts(root)
            self.assertEqual(result["tests"][0]["passed"], 27)
            self.assertEqual(result["tests"][0]["total"], 27)
            self.assertEqual(result["recent"][0]["request_id"], "other-0001")
            self.assertNotIn("private", json.dumps(result))

    def test_independent_section_failures_are_unknown_not_zero(self):
        with patch.object(status, "_git", return_value={"head": "a"*40}), \
             patch.object(status, "_health", side_effect=OSError("offline")), \
             patch.object(status, "_agents", return_value={"running": 1}), \
             patch.object(status, "_receipts", side_effect=FileNotFoundError()):
            result = status.snapshot(Path("/unused"))
        self.assertEqual(result["git"]["head"], "a"*40)
        self.assertIsNone(result["health"])
        self.assertIsNone(result["receipts"])
        self.assertEqual(result["agents"]["running"], 1)
        self.assertEqual(set(result["errors"]), {"health", "receipts"})

    def test_fixed_scope_only(self):
        with self.assertRaises(ValueError):
            status._call("engineering_action", {"action": "test"})
        with self.assertRaises(ValueError):
            status._call("agent_query", {"action": "messages", "session_id": "x"})

    def test_health_missing_unit_is_not_healthy(self):
        with patch.object(status, "_call", return_value={
            "units": [{"unit": "memory-vla-mcp.service", "query_ok": True,
                       "LoadState": "loaded", "ActiveState": "active"}],
            "mcp_source_changed": False, "mcp_loaded_head": "a"*40,
        }):
            result = status._health()
        rows = {r["label"]: r for r in result["units"]}
        self.assertTrue(rows["MCP"]["available"])
        self.assertFalse(rows["工作台"]["available"])
        self.assertIsNone(rows["工作台"]["state"])


if __name__ == "__main__":
    unittest.main()
