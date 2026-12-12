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

    def test_engineering_jobs_only_expose_metadata(self):
        from workbench.mcp import isolated_tests as runner
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            runner.write_receipt(root,dict(request_id="engineering-ui-test",status="passed",
                plan=dict(test_files=["tests/engineering/probe.py"],args=["private-args"],
                    expected_commit="a"*40,runtime_profile="service",background=True),
                log_tail="private-log",artifacts={"metrics.json":{"status":"ok","size":5,"content":"private-data"}}))
            result=status._engineering_jobs(root)
            self.assertEqual(result["total"],1)
            self.assertEqual(result["jobs"][0]["files"],["probe.py"])
            self.assertEqual(result["jobs"][0]["artifacts"][0]["name"],"metrics.json")
            self.assertNotIn("private",json.dumps(result))

    def test_independent_section_failures_are_unknown_not_zero(self):
        with patch.object(status, "_git", return_value={"head": "a"*40}), \
             patch.object(status, "_health", side_effect=OSError("offline")), \
             patch.object(status, "_agents", return_value={"running": 1}), \
             patch.object(status, "_receipts", side_effect=FileNotFoundError()), \
             patch.object(status, "_engineering_jobs", return_value={"jobs":[]}):
            result = status.snapshot(Path("/unused"))
        self.assertEqual(result["git"]["head"], "a"*40)
        self.assertIsNone(result["health"])
        self.assertIsNone(result["receipts"])
        self.assertEqual(result["agents"]["running"], 1)
        self.assertEqual(set(result["errors"]), {"health", "receipts"})

    def test_task_summary_binds_latest_dispatch(self):
        messages = [
            {"role": "user", "content": "[MemoryVLA request_id=previous-task]\n【任务】旧任务"},
            {"role": "assistant", "content": "【进度】旧任务完成"},
            {"role": "user", "content": "[MemoryVLA request_id=20261209-v005-native-mode-reload]\n原始技术指令", "timestamp": "2026-12-09T06:31:00Z"},
            {"role": "assistant", "content": "正在执行。"},
        ]
        result = status._task_summary(messages)
        self.assertEqual(result["task"], "准备 V005 诊断")
        self.assertIsNone(result["progress"])
        self.assertEqual(result["dispatched_at"], "2026-12-09T06:31:00Z")

    def test_marked_task_labels_and_progress(self):
        result = status._task_summary([
            {"role": "user", "content": "【任务】测试工作台\n【目的】确认页面可用\n技术指令"},
            {"role": "assistant", "content": "【进度】页面已打开"},
        ])
        self.assertEqual(result["task"], "测试工作台")
        self.assertEqual(result["purpose"], "确认页面可用")
        self.assertEqual(result["progress"], "页面已打开")

    def test_no_raw_commands_or_credentials_in_task_summary(self):
        result = status._task_summary([
            {"role": "user", "content": "【任务】password 12345\n【目的】/etc/passwd"},
            {"role": "assistant", "content": "【进度】Bearer abc123"},
        ])
        self.assertFalse(result["task_known"])
        self.assertIsNone(result["purpose"])
        self.assertIsNone(result["progress"])

    def test_missing_history_keeps_active_session_visible(self):
        def call(name, args):
            if args["action"] == "running":
                return {"ok": True, "status": "ok", "agents": [
                    {"id": "fake", "name": "工作台优化", "status": "running"}]}
            raise OSError("offline")
        with patch.object(status, "_call", side_effect=call):
            result = status._agents()
        self.assertEqual(result["running"], 1)
        self.assertFalse(result["active"][0]["task_known"])
        self.assertEqual(result["active"][0]["state"], "running")

    def test_sections_use_independent_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(status, "_agents", return_value={"running": 1}) as agents, \
                 patch.object(status, "_git", side_effect=AssertionError("not requested")):
                first = status.snapshot(root, "agents")
                second = status.snapshot(root, "agents")
                self.assertEqual(first, second)
                self.assertEqual(first["value"]["running"], 1)
                agents.assert_called_once()
            with self.assertRaises(ValueError):
                status.snapshot(root, "invalid")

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
