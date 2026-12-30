from __future__ import annotations

import asyncio
import base64
import json
import os
import stat
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx

from workbench.mcp.cloudcli_client import (
    CloudCLIAccessDenied,
    CloudCLIClient,
    CloudCLIAuthUnavailable,
    CodexModelSettings,
    PROJECT_PATH,
)
from workbench.mcp.server import RequestLedger
from workbench.mcp.workbench_client import WorkbenchClient


class FakeWorkbenchClient(WorkbenchClient):
    def __init__(self, responses: dict[str, Any]) -> None:
        super().__init__("http://127.0.0.1:8765")
        self.responses = responses

    async def _request(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        key = path
        if params:
            key = f"{path}?{json.dumps(params, sort_keys=True)}"
        value = self.responses[key]
        if isinstance(value, Exception):
            raise value
        return value


class FakeCloudCLIClient(CloudCLIClient):
    def __init__(self) -> None:
        super().__init__(
            "http://127.0.0.1:3010",
            jwt_file=Path("/nonexistent"),
            codex_config=Path("/nonexistent"),
        )
        self.running = False
        self.submitted_frames: list[tuple[dict[str, Any], str]] = []

    async def _running_sessions(self) -> list[dict[str, Any]]:
        return (
            [{"sessionId": "11111111-1111-1111-1111-111111111111"}]
            if self.running
            else []
        )

    async def _session_details(self, session_id: str) -> dict[str, Any]:
        project = (
            PROJECT_PATH
            if session_id == "11111111-1111-1111-1111-111111111111"
            else "/tmp/other-project"
        )
        return {
            "sessionId": session_id,
            "provider": "codex",
            "summary": "MCP test",
            "lastActivity": "2026-12-03T10:00:00+08:00",
            "project": {"fullPath": project},
        }

    async def _active_model(self, session_id: str) -> dict[str, Any]:
        return {"model": "test-model"}

    def _chat_options(self) -> tuple[CodexModelSettings, dict[str, Any]]:
        return (
            CodexModelSettings(model="test-model", effort="high"),
            {
                "model": "test-model",
                "effort": "high",
                "permissionMode": "acceptEdits",
            },
        )

    async def _submit_chat_frame(
        self,
        frame: dict[str, Any],
        session_id: str,
        *,
        expected_ack: str | None = None,
        wait_seconds: float = 2.0,
    ) -> tuple[bool, dict[str, Any] | None]:
        self.submitted_frames.append((frame, session_id))
        return True, None

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        if path == "/api/providers/codex/capabilities":
            return {"supportsSteering": False}
        if path == "/api/providers/sessions":
            return {
                "sessionId": "11111111-1111-1111-1111-111111111111",
                "provider": "codex",
                "projectPath": PROJECT_PATH,
            }
        if path == "/api/providers/sessions/recent":
            return {
                "conversations": [
                    {
                        "sessionId": "11111111-1111-1111-1111-111111111111",
                        "lastActivity": "2026-12-03T10:00:00+08:00",
                    },
                    {
                        "sessionId": "22222222-2222-2222-2222-222222222222",
                        "lastActivity": "2026-12-03T11:00:00+08:00",
                    },
                ]
            }
        raise AssertionError(f"unexpected request: {method} {path}")


class WorkbenchClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_resources_keep_failed_device_unknown(self) -> None:
        client = FakeWorkbenchClient(
            {
                "/api/services": {
                    "local": {
                        "hostname": "server-4090",
                        "checked_at": "11:30",
                        "ok": True,
                        "gpus": [
                            {
                                "index": 0,
                                "name": "RTX 4090",
                                "used_mb": 100,
                                "total_mb": 49140,
                                "utilization": 5,
                            }
                        ],
                        "processes": [{"pid": 123, "used_mb": 100}],
                    },
                    "remote": {
                        "ok": False,
                        "error": "ssh timeout",
                        "gpus": [],
                        "processes": [],
                    },
                    "a6000": {
                        "ok": True,
                        "checked_at": "11:29",
                        "gpus": [],
                        "processes": [],
                    },
                }
            }
        )
        result = await client.get_resources()
        self.assertFalse(result["ok"])
        devices = {item["device"]: item for item in result["devices"]}
        self.assertEqual(devices["local"]["status"], "ok")
        self.assertEqual(devices["remote"]["status"], "unknown")
        self.assertFalse(devices["remote"]["ok"])
        self.assertEqual(devices["remote"]["gpus"], [])
        self.assertFalse(devices["a6000"]["ok"])
        self.assertTrue(devices["a6000"]["reachable"])
        self.assertFalse(devices["a6000"]["telemetry_known"])

    async def test_a6000_is_optional_when_required_hosts_are_healthy(self) -> None:
        healthy = {"ok": True, "gpus": [{"index": 0}], "processes": []}
        client = FakeWorkbenchClient({"/api/services": {
            "local": healthy, "remote": healthy,
            "a6000": {"ok": False, "error": "offline", "gpus": [], "processes": []}}})
        result = await client.get_resources()
        self.assertTrue(result["ok"])
        self.assertEqual(result["read_errors"], [])
        self.assertEqual(result["warnings"][0]["device"], "a6000")
        self.assertEqual(result["devices"][-1]["status"], "optional_unavailable")

    async def test_experiments_sort_active_and_keep_source_errors(self) -> None:
        client = FakeWorkbenchClient(
            {
                '/api/training/jobs?{"benchmark": "b1k2026", "device": "a100"}': {
                    "jobs": [
                        {
                            "id": "old",
                            "state": "complete",
                            "started_at": "2026-12-01",
                        },
                        {
                            "id": "active",
                            "state": "running",
                            "started_at": "2026-12-03",
                        },
                    ]
                },
                '/api/inference/jobs?{"benchmark": "b1k2026", "device": "local"}': {
                    "jobs": []
                },
                '/api/inference/jobs?{"benchmark": "b1k2026", "device": "a100"}': {
                    "jobs": []
                },
                '/api/launch/jobs?{"benchmark": "b1k2026", "coverage": "0", "view": "catalog"}': {
                    "jobs": []
                },
            }
        )
        result = await client.get_experiments(limit=10)
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["active_jobs"][0]["id"], "active")

    async def test_experiment_kind_filter_and_page_do_not_query_other_backends(self):
        client=FakeWorkbenchClient({
            '/api/training/jobs?{"benchmark": "b1k2026", "device": "a100"}':{
                "jobs":[{"id":"active","state":"running"},{"id":"old","state":"complete"}]}})
        first=await client.get_experiments(kind_filter="training",limit=1)
        second=await client.get_experiments(kind_filter="training",limit=1,offset=1)
        self.assertEqual(first["next_offset"],1)
        self.assertEqual(first["total"],2)
        self.assertEqual(first["jobs"][0]["id"],"active")
        self.assertEqual(second["jobs"][0]["id"],"old")
        self.assertIsNone(second["next_offset"])
        self.assertEqual(len(second["active_jobs"]),1)
        self.assertEqual([r["kind"] for r in first["source_status"]],["training"])

    async def test_experiments_report_partial_inventory_and_live_queue(self) -> None:
        client = FakeWorkbenchClient({
            '/api/training/jobs?{"benchmark": "b1k2026", "device": "a100"}': {
                "jobs": [
                    {"id": "waiting", "state": "waiting_for_gpus"},
                    {"id": "worker", "state": "unknown", "worker_alive": True},
                    {"id": "queue", "state": "paused", "queue": {"supervisor_alive": True}},
                    {"id": "finished", "state": "complete"}
                ],
                "device_errors": {"a100": "partial inventory"}
            },
            '/api/inference/jobs?{"benchmark": "b1k2026", "device": "local"}': {"jobs": []},
            '/api/inference/jobs?{"benchmark": "b1k2026", "device": "a100"}': {"jobs": []},
            '/api/launch/jobs?{"benchmark": "b1k2026", "coverage": "0", "view": "catalog"}': {"jobs": []},
        })
        result = await client.get_experiments()
        self.assertEqual(result["status"], "partial")
        self.assertEqual({j["id"] for j in result["active_jobs"]}, {"waiting", "worker", "queue"})
        self.assertEqual(result["read_errors"][0]["code"], "partial_job_inventory")

    async def test_catalog_results_report_partial_device_inventory(self):
        client=FakeWorkbenchClient({
            '/api/launch/jobs?{"benchmark": "b1k2026", "coverage": "0", "view": "catalog"}': {
                "jobs":[{"id":"e","state":"complete","policy_identity":{"checkpoint":"/weight"},
                         "native_metrics":[{"valid":True,"success":True}]}],
                "device_errors":{"a6000":"offline"}},
            '/api/results?{"view": "summary"}': {"runs":[]}})
        result=await client.get_results()
        self.assertEqual(result["status"],"partial")
        self.assertEqual(result["evaluations"][0]["checkpoint"],"/weight")
        self.assertEqual(result["evaluations"][0]["metrics"]["episodes_valid"],1)
        experiments=await client.get_experiments(kind_filter="evaluation")
        self.assertEqual(experiments["jobs"][0]["checkpoint"],"/weight")

    async def test_results_derive_native_round_statistics(self) -> None:
        client = FakeWorkbenchClient(
            {
                '/api/launch/jobs?{"benchmark": "b1k2026", "coverage": "0", "view": "catalog"}': {
                    "jobs": [
                        {
                            "id": "eval",
                            "state": "complete",
                            "task_id": 40,
                            "policy_identity": {
                                "checkpoint": {"path": "/checkpoint"},
                                "checkpoint_sha256": "abc",
                            },
                            "native_metrics": [
                                {
                                    "valid": True,
                                    "success": True,
                                    "q_score": 0.8,
                                    "task_progress": 0.75,
                                    "termination_reason": "success",
                                },
                                {
                                    "valid": True,
                                    "success": False,
                                    "q_score": 0.2,
                                    "task_progress": 0.25,
                                    "termination_reason": "timeout",
                                },
                            ],
                        }
                    ]
                },
                '/api/results?{"view": "summary"}': {"runs": []},
            }
        )
        result = await client.get_results(limit=10)
        evaluation = result["evaluations"][0]
        self.assertEqual(evaluation["metrics"]["episodes_valid"], 2)
        self.assertEqual(evaluation["metrics"]["episodes_successful"], 1)
        self.assertEqual(evaluation["metrics"]["success_rate"], 0.5)
        self.assertEqual(evaluation["checkpoint"], "/checkpoint")
        self.assertEqual(evaluation["checkpoint_sha256"], "abc")
        page = await client.get_results(limit=1, offset=1)
        self.assertEqual(page["evaluations"], [])
        self.assertEqual(page["total"], 1)
        self.assertEqual(page["offset"], 1)
        self.assertIsNone(page["next_offset"])


class CloudCLIClientTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _jwt(expires_in: float) -> str:
        header = base64.urlsafe_b64encode(
            json.dumps({"alg": "none", "typ": "JWT"}).encode()
        ).rstrip(b"=")
        now = int(time.time())
        payload = base64.urlsafe_b64encode(
            json.dumps(
                {
                    "userId": 1,
                    "username": "test",
                    "iat": now,
                    "exp": now + int(expires_in),
                }
            ).encode()
        ).rstrip(b"=")
        return f"{header.decode()}.{payload.decode()}.signature"

    @staticmethod
    def _write_jwt(path: Path, token: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(token, encoding="utf-8")
        os.chmod(path, 0o600)

    async def test_request_persists_rotated_jwt_header(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            jwt_file = Path(directory) / "cloudcli.jwt"
            old_token = self._jwt(6 * 24 * 60 * 60)
            new_token = self._jwt(7 * 24 * 60 * 60)
            self._write_jwt(jwt_file, old_token)
            client = CloudCLIClient(
                "http://127.0.0.1:3010",
                jwt_file=jwt_file,
                codex_config=Path(directory) / "config.toml",
            )
            response = httpx.Response(
                200,
                json={"success": True, "data": {"ok": True}},
                headers={"X-Refreshed-Token": new_token},
            )
            with patch.object(client, "_send", new=AsyncMock(return_value=response)):
                result = await client._request("GET", "/api/providers/sessions/running")

            self.assertEqual(result, {"ok": True})
            self.assertEqual(jwt_file.read_text(encoding="utf-8"), new_token)
            self.assertEqual(stat.S_IMODE(jwt_file.stat().st_mode), 0o600)

    async def test_request_refreshes_expiring_jwt_before_call(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            jwt_file = Path(directory) / "cloudcli.jwt"
            old_token = self._jwt(24 * 60 * 60)
            new_token = self._jwt(7 * 24 * 60 * 60)
            self._write_jwt(jwt_file, old_token)
            client = CloudCLIClient(
                "http://127.0.0.1:3010",
                jwt_file=jwt_file,
                codex_config=Path(directory) / "config.toml",
            )
            refresh_response = httpx.Response(200, json={"token": new_token})
            api_response = httpx.Response(
                200,
                json={"success": True, "data": {"ok": True}},
            )
            send = AsyncMock(side_effect=[refresh_response, api_response])
            with patch.object(client, "_send", new=send):
                result = await client._request("GET", "/api/providers/sessions/running")

            self.assertEqual(result, {"ok": True})
            self.assertEqual(jwt_file.read_text(encoding="utf-8"), new_token)
            self.assertEqual(send.await_count, 2)
            self.assertEqual(send.await_args_list[0].args, ("POST", "/api/auth/refresh"))
            self.assertEqual(send.await_args_list[0].kwargs["token"], old_token)
            self.assertEqual(send.await_args_list[1].args, (
                "GET",
                "/api/providers/sessions/running",
            ))
            self.assertEqual(send.await_args_list[1].kwargs["token"], new_token)

    async def test_expired_jwt_requires_one_login(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            jwt_file = Path(directory) / "cloudcli.jwt"
            self._write_jwt(jwt_file, self._jwt(-60))
            client = CloudCLIClient(
                "http://127.0.0.1:3010",
                jwt_file=jwt_file,
                codex_config=Path(directory) / "config.toml",
            )

            with self.assertRaises(CloudCLIAuthUnavailable) as raised:
                await client.refresh_jwt_if_needed()

            self.assertEqual(raised.exception.code, "cloudcli_auth_expired")

    async def test_list_agents_filters_exact_project(self) -> None:
        client = FakeCloudCLIClient()
        result = await client.list_agents()
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["agents"]), 1)
        self.assertEqual(result["agents"][0]["id"], "11111111-1111-1111-1111-111111111111")
        self.assertEqual(result["agents"][0]["model"], "test-model")

    async def test_running_agents_skips_history_and_model_queries(self) -> None:
        client = FakeCloudCLIClient()
        async def running():
            return [{"sessionId": "11111111-1111-1111-1111-111111111111"},
                    {"sessionId": "22222222-2222-2222-2222-222222222222"}]
        async def unexpected(*args, **kwargs):
            raise AssertionError("historical/model query must not run")
        client._running_sessions = running
        client._request = unexpected
        client._active_model = unexpected
        result = await client.list_running_agents()
        self.assertTrue(result["ok"])
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["agents"][0]["status"], "running")

    async def test_outside_project_is_denied(self) -> None:
        client = FakeCloudCLIClient()
        with self.assertRaises(CloudCLIAccessDenied):
            await client.get_agent_messages(
                "22222222-2222-2222-2222-222222222222"
            )

    async def test_running_codex_does_not_create_or_submit(self) -> None:
        client = FakeCloudCLIClient()
        client.running = True
        result = await client.send_message(
            "11111111-1111-1111-1111-111111111111",
            "continue",
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "running_unsupported")
        self.assertFalse(result["submitted"])
        self.assertEqual(client.submitted_frames, [])

    async def test_create_agent_uses_accept_edits(self) -> None:
        client = FakeCloudCLIClient()
        result = await client.create_agent("Return exactly MCP_TEST_OK")
        self.assertTrue(result["submitted"])
        frame, session_id = client.submitted_frames[0]
        self.assertEqual(session_id, "11111111-1111-1111-1111-111111111111")
        self.assertEqual(frame["type"], "chat.send")
        self.assertEqual(frame["options"]["permissionMode"], "acceptEdits")
        self.assertEqual(frame["options"]["model"], "test-model")

    async def test_create_and_resume_use_real_options_without_escalation(self) -> None:
        # Exercise the real options reader, rather than the fake's override.
        # Permission settings in the model config must not become chat options.
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "model.toml"
            config.write_text(
                'model = "test-model"\n'
                'model_reasoning_effort = "high"\n'
                'sandbox_mode = "danger-full-access"\n'
                'approval_policy = "never"\n'
                '[sandbox_workspace_write]\n'
                'network_access = true\n',
                encoding="utf-8",
            )
            client = FakeCloudCLIClient()
            client.codex_config = config
            client._chat_options = CloudCLIClient._chat_options.__get__(client)

            with patch.dict("os.environ", {"MEMORY_VLA_AGENT_MODEL": "test-model"}):
                created = await client.create_agent("Mocked create; do not execute")
                resumed = await client.send_message(
                    created["session_id"], "Mocked continuation; do not execute"
                )

        self.assertTrue(created["submitted"])
        self.assertTrue(resumed["submitted"])
        self.assertEqual(len(client.submitted_frames), 2)
        for frame, session_id in client.submitted_frames:
            self.assertEqual(session_id, created["session_id"])
            self.assertEqual(frame["type"], "chat.send")
            self.assertEqual(
                frame["options"],
                {
                    "model": "test-model",
                    "effort": "high",
                    "permissionMode": "acceptEdits",
                },
            )


    async def test_dispatch_prefers_deepseek_without_inherited_gpt_effort(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "model.toml"
            config.write_text('model = "gpt-6.1-sol"\nmodel_reasoning_effort = "high"\n')
            client = FakeCloudCLIClient()
            client.codex_config = config
            client._chat_options = CloudCLIClient._chat_options.__get__(client)
            with patch.dict("os.environ", {"MEMORY_VLA_AGENT_MODEL": "deepseek-v4.1-flash"}):
                result = await client.send_message("11111111-1111-1111-1111-111111111111", "test")
            self.assertTrue(result["submitted"])
            self.assertEqual(result["model"], "deepseek-v4.1-flash")
            options = client.submitted_frames[0][0]["options"]
            self.assertEqual(options, {"model": "deepseek-v4.1-flash", "permissionMode": "acceptEdits"})


class ScopedAgentSendTests(unittest.IsolatedAsyncioTestCase):
    async def test_scoped_send_preserves_model_and_rejects_stale_context(self):
        from workbench.mcp.agent_context import context_snapshot,parse_dispatch
        client=FakeCloudCLIClient()
        session="11111111-1111-1111-1111-111111111111"
        h={"session_id":session,"total":2,"messages":[
            {"id":"u","role":"user","content":"【任务】检查\n【目的】验收\n【范围】mcp.test"},
            {"id":"a","role":"assistant","content":"done"}]}
        h["dispatch_context"]=context_snapshot(h)
        client.get_agent_messages=AsyncMock(return_value=h)
        client._active_model=AsyncMock(return_value={"model":"existing-model"})
        task="【任务】检查\n【目的】验收\n【范围】mcp.test\n【衔接】continue\n【上下文】"+h["dispatch_context"]["sha256"]
        dispatch=parse_dispatch(task)
        stale=dict(dispatch,**{"上下文":"f"*64})
        result=await client.send_message(session,task,dispatch=stale)
        self.assertEqual(result["status"],"context_changed")
        self.assertEqual(client.submitted_frames,[])
        result=await client.send_message(session,task,dispatch=dispatch)
        self.assertTrue(result["submitted"])
        self.assertEqual(result["model"],"existing-model")
        self.assertEqual(client.submitted_frames[0][0]["options"],{"model":"existing-model","permissionMode":"acceptEdits"})

class AgentReceiptEvidenceTests(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, *, new_message=False, old_message=False, send_error=False):
        client=CloudCLIClient("http://127.0.0.1:3010",jwt_file=Path("/nonexistent"),codex_config=Path("/nonexistent"))
        session="11111111-1111-1111-1111-111111111111"
        content="[MemoryVLA request_id=receipt-test-001]\nACK"
        message={"id":"old","role":"user","content":content}
        before=[message] if old_message else []
        after=before+([dict(message,id="fresh")] if new_message else [])
        histories=AsyncMock(side_effect=lambda *a,**k: {"messages":after})
        histories.side_effect=None
        histories.return_value={"messages":after}
        # First observation must be a distinct baseline.
        observations=iter([{"messages":before}])
        async def history(*a,**kw):
            return next(observations,{"messages":after})
        class Socket:
            send=AsyncMock(side_effect=OSError("transport interrupted") if send_error else None)
            close=AsyncMock()
        ws=Socket()
        events=AsyncMock(return_value={"kind":"welcome"})
        with patch.object(client,"get_agent_messages",side_effect=history), patch.object(client,"_connect_chat",return_value=ws), patch.object(client,"_receive_json",events), patch.object(client,"_retain_until_complete") as retained:
            # Yield on ignored messages rather than tight-looping in the mock.
            async def receive(*a):
                await asyncio.sleep(.1)
                return {"kind":"welcome"}
            events.side_effect=receive
            result=await client._submit_chat_frame({"type":"chat.send","content":content},session,wait_seconds=.01)
            return result, retained.called

    async def test_new_persisted_message_confirms_dispatch(self):
        result,retained=await self.exercise(new_message=True,old_message=True)
        self.assertEqual(result,(True,None))
        self.assertTrue(retained)

    async def test_welcome_and_old_message_do_not_confirm_dispatch(self):
        result,retained=await self.exercise(old_message=True)
        self.assertFalse(result[0])
        self.assertEqual(result[1]["kind"],"submission_uncertain")
        self.assertTrue(retained)

    async def test_send_transport_failure_is_uncertain_not_rejection(self):
        result,_=await self.exercise(send_error=True)
        self.assertFalse(result[0])
        self.assertEqual(result[1]["code"],"SUBMISSION_UNCONFIRMED")


class RequestLedgerTests(unittest.TestCase):
    def test_duplicate_and_conflicting_request_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ledger = RequestLedger(Path(directory) / "ledger.json")
            self.assertIsNone(ledger.begin("request-001", {"task": "a"}))
            duplicate = ledger.begin("request-001", {"task": "a"})
            self.assertEqual(duplicate["status"], "duplicate_in_progress")
            ledger.finish(
                "request-001",
                {"ok": True, "session_id": "test"},
            )
            replayed = ledger.begin("request-001", {"task": "a"})
            self.assertEqual(replayed["status"], "duplicate_replayed")
            self.assertTrue(replayed["prior_result"]["ok"])
            conflict = ledger.begin("request-001", {"task": "b"})
            self.assertEqual(conflict["status"], "request_id_conflict")


    def test_training_target_survives_ledger_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            run = "b1k2026__v0__v00__train012"
            ledger = RequestLedger(path)
            ledger.begin("request-012", {"tool":"start_training","request":{"run_id":run}})
            self.assertEqual(RequestLedger(path).lookup("request-012")["native_target"],
                             {"kind":"training","job_id":run})
            ledger.begin("request-013", {"tool":"start_training","request":{"run_id":"../bad"}})
            self.assertNotIn("native_target", ledger.lookup("request-013"))


class PublicFacadeTests(unittest.IsolatedAsyncioTestCase):

    async def test_uncertain_training_receipt_observes_exact_job_without_replay(self):
        from workbench.mcp import server
        run = "b1k2026__v0__v00__train012"
        with tempfile.TemporaryDirectory() as directory:
            ledger = RequestLedger(Path(directory)/"ledger.json")
            ledger.begin("request-012", {"tool":"start_training","request":{"run_id":run}})
            with patch.object(server,"ledger",ledger), patch.object(server.job_control,"detail",new_callable=AsyncMock) as detail:
                detail.return_value={"ok":True,"job":{"id":run,"state":"running","progress":{"step":5}}}
                row=await server.get_request_status("request-012")
                self.assertEqual(row["status"],"in_progress")
                self.assertEqual(row["native_observation"]["progress"],{"step":5})
                detail.assert_awaited_once_with("training",run)
                detail.return_value={"ok":True,"job":{"id":"wrong"}}
                row=await server.get_request_status("request-012")
                self.assertEqual(row["native_observation"]["status"],"unconfirmed")
                self.assertEqual(ledger.lookup("request-012")["status"],"in_progress")

    async def test_http_runner_starts_process_level_jwt_keepalive(self) -> None:
        from workbench.mcp import server

        started = asyncio.Event()

        async def keepalive() -> None:
            started.set()
            await asyncio.Event().wait()

        async def serve() -> None:
            await asyncio.wait_for(started.wait(), timeout=1)

        with (
            patch.object(server.cloudcli, "keep_jwt_fresh", new=keepalive),
            patch.object(server.mcp, "run_streamable_http_async", new=serve),
        ):
            await asyncio.wait_for(server._run_http_service(), timeout=1)

        self.assertTrue(started.is_set())

    async def test_exact_public_tool_catalog(self):
        from workbench.mcp import server
        tools = await server.mcp.list_tools()
        self.assertEqual({t.name for t in tools}, {
            "get_resources", "get_experiments", "get_results", "get_git_status",
            "sync_git", "preview_job", "control_job", "engineering_action",
            "agent_query", "agent_control", "notification_status",
            "notification_history", "notification_test",
        })
        self.assertEqual(len(tools), 13)

    async def test_read_views_delegate_without_mutation(self):
        from workbench.mcp import server
        cases = [
            ("get_resources", server.resources_query, {}, ()),
            ("get_storage", server.resources_query, {"view":"storage","host":"A100"}, ("A100","disks",None,0,50)),
            ("get_service_health", server.resources_query, {"view":"health"}, ()),
            ("get_experiments", server.experiments_query, {"limit":5}, (server.DEFAULT_BENCHMARK,5)),
            ("get_experiments", server.experiments_query, {"kind":"training","limit":5,"offset":2}, (server.DEFAULT_BENCHMARK,5,"training",2)),
            ("get_job_detail", server.experiments_query, {"view":"detail","kind":"training","job_id":"train"}, ("training","train")),
            ("get_job_options", server.experiments_query, {"view":"options","kind":"evaluation"}, ("evaluation",None,0,30)),
            ("list_benchmarks", server.experiments_query, {"view":"benchmarks","mode":"x"}, (30,"x")),
            ("get_results", server.results_query, {}, (server.DEFAULT_BENCHMARK,30)),
            ("get_diagnostics", server.results_query, {"view":"diagnostics","job_id":"eval"}, ("eval",None,"summary",None,0,30)),
            ("get_artifact", server.results_query, {"view":"artifact","kind":"training","job_id":"train","artifact":"metrics"}, ("training","train","metrics",None,0,30)),
            ("get_git_status", server.git_query, {}, ()),
            ("get_git_diff", server.git_query, {"view":"diff","paths":["a.py"]}, (["a.py"],"working")),
            ("get_request_status", server.engineering_action, {"action":"receipt","request_id":"request-01"}, ("request-01",)),
            ("list_agents", server.agent_query, {}, (50,)),
            ("get_agent_messages", server.agent_query, {"action":"messages","session_id":"session"}, ("session",50)),
            ("wait_agent_result", server.agent_query, {"action":"wait","session_id":"session","request_id":"request-01","timeout_seconds":0}, ("session","request-01",0)),
        ]
        for target, facade, kwargs, args in cases:
            with self.subTest(target=target), patch.object(server,target,new_callable=AsyncMock) as mock:
                mock.return_value={"ok":True,"target":target}
                self.assertEqual(await facade(**kwargs),mock.return_value)
                mock.assert_awaited_once_with(*args)

    async def test_job_actions_keep_native_preview_and_receipt_identity(self):
        from workbench.mcp import server
        native={"task":40}
        for kind in ("training","inference","evaluation","benchmark"):
            with self.subTest(kind=kind), patch.object(server,"preview_job",new_callable=AsyncMock) as pre, patch.object(server,"_start_native",new_callable=AsyncMock) as start:
                await server.job_action(kind,"start",parameters=native)
                pre.assert_awaited_once_with(kind,native)
                start.assert_not_awaited()
                await server.job_action(kind,"start",parameters=native,preview=False,preview_sha256="sha",request_id="request-01")
                start.assert_awaited_once_with(kind,native,"sha","request-01")
        with patch.object(server,"get_job_detail",new_callable=AsyncMock) as detail, patch.object(server,"stop_job",new_callable=AsyncMock) as stop:
            await server.job_action("benchmark","stop",job_id="job")
            detail.assert_awaited_once_with("benchmark","job")
            stop.assert_not_awaited()
            await server.job_action("benchmark","stop",job_id="job",preview=False,request_id="request-02")
            stop.assert_awaited_once_with("benchmark","job","request-02")
        for kind,operation in (("training","resume"),("training","additional_training"),("training","cancel"),("training","stop_at"),("evaluation","append"),("evaluation","resume")):
            with self.subTest(operation=operation), patch.object(server,"control_job",new_callable=AsyncMock) as control:
                await server.job_action(kind,operation,"job",native,False,"sha","request-03")
                control.assert_awaited_once_with(kind,"job",operation,native,False,"sha","request-03")

    async def _public_call(self, name, arguments):
        from workbench.mcp import server
        value = await server.mcp.call_tool(name, arguments)
        if isinstance(value, dict):
            return value
        if isinstance(value, tuple):
            return value[1]
        return json.loads(value[0].text)

    async def test_registered_isolated_test_preview_and_submission_alias(self):
        from workbench.mcp import isolated_tests, server

        request_id = "execution-catalog-test-01"
        fields = dict(branch="main", expected_commit="a" * 40,
                      test_files=["tests/test_mcp_engineering_cli.py"])
        params = {"operation": "isolated_test", **fields}
        native = dict(kind="benchmark", operation="start", parameters=params)
        legacy = dict(action="test", suite="isolated", request_id=request_id, **fields)
        preview = await self._public_call("control_job", native)
        self.assertTrue(preview["ok"])
        self.assertEqual(preview, await self._public_call("engineering_action", legacy))
        self.assertEqual(preview, await self._public_call(
            "preview_job", {"kind": "benchmark", "request": params}))

        dispatched = {"ok": True, "status": "complete", "request_id": request_id}
        with tempfile.TemporaryDirectory() as directory, patch.object(
            server, "ledger", RequestLedger(Path(directory) / "ledger.json")
        ), patch.object(isolated_tests, "execute", return_value=dispatched) as execute:
            submitted = dict(preview=False, preview_sha256=preview["preview_sha256"])
            bad = await self._public_call("control_job", {
                **native, **submitted, "request_id": request_id, "preview_sha256": "changed",
            })
            self.assertFalse(bad["ok"])
            execute.assert_not_called()
            self.assertEqual(await self._public_call(
                "control_job", {**native, **submitted, "request_id": request_id}
            ), dispatched)
            prior = await self._public_call("engineering_action", {**legacy, **submitted})
            self.assertEqual(prior["status"], "duplicate_replayed")
            self.assertEqual(prior["prior_result"], dispatched)
            execute.assert_called_once()
            self.assertEqual(execute.call_args.args[1], request_id)

    async def test_unified_execution_catalog_and_receipt_are_read_only(self):
        from workbench.mcp import isolated_tests, server

        receipt = {"ok": True, "status": "complete", "request_id": "execution-test-02"}
        with patch.object(server, "get_job_options", new_callable=AsyncMock) as options, patch.object(
            isolated_tests, "status_receipt", return_value=receipt
        ) as read:
            catalog = await self._public_call("get_experiments", {
                "kind": "benchmark", "view": "options", "field": "execution_catalog",
            })
            self.assertTrue(catalog["ok"])
            self.assertTrue(catalog.get("value"))
            options.assert_not_awaited()
            read.assert_not_called()
            value = await self._public_call("get_experiments", {
                "kind": "benchmark", "view": "detail", "field": "isolated_test",
                "job_id": receipt["request_id"],
            })
            self.assertEqual(value, receipt)
            read.assert_called_once_with(server.REPO_ROOT, receipt["request_id"])
        invalid = await self._public_call("control_job", {"kind": "benchmark", "operation": "start",
            "parameters": {"operation": "isolated_test", "storage_operation": "file_manage"}})
        self.assertFalse(invalid["ok"])

    async def test_engineering_and_agent_mutations_delegate_existing_ledger(self):
        from workbench.mcp import server
        cases=[
            ("deploy_source",server.engineering_action,{"action":"deploy","request_id":"request-01","expected_commit":"a"*40},("a"*40,"request-01","a100")),
            ("run_tests",server.engineering_action,{"action":"test","request_id":"request-02","suite":"git"},("git","request-02")),
            ("send_message",server.agent_control,{"action":"send","request_id":"request-03","session_id":"s","message":"test"},("s","test","request-03",True)),
            ("stop_agent",server.agent_control,{"action":"stop","request_id":"request-04","session_id":"s"},("s","request-04")),
            ("create_agent",server.agent_control,{"action":"create","request_id":"request-05","task":"test"},("test","request-05")),
        ]
        for target,facade,kwargs,args in cases:
            with self.subTest(target=target), patch.object(server,target,new_callable=AsyncMock) as mock:
                await facade(**kwargs)
                mock.assert_awaited_once_with(*args)

    async def test_missing_identity_cannot_dispatch_mutations(self):
        from workbench.mcp import server
        with patch.object(server,"_start_native",new_callable=AsyncMock) as start, patch.object(server,"stop_job",new_callable=AsyncMock) as stop, patch.object(server,"send_message",new_callable=AsyncMock) as send:
            self.assertFalse((await server.job_action("training","start",job_id="wrong",preview=False))["ok"])
            self.assertFalse((await server.job_action("training","stop",preview=False))["ok"])
            self.assertFalse((await server.agent_control("send","request-01",message="test"))["ok"])
            for mock in (start,stop,send):
                mock.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()



def test_registered_eval048_navigation_window_preview_contract():
    """Real registered selection/capture/seed/prompt, isolated mock policy and source hashes."""
    from copy import deepcopy
    import pytest
    from workbench.mcp.job_control import _request_config,_preview_digest
    from benchmarks.b1k2026.evaluation.stage_bundle import EXECUTION_SOURCES
    from benchmarks.b1k2026.evaluation.stage_runner import NAVIGATION_WINDOW,navigation_window_binding
    request=json.loads("{\"attempt\":1,\"benchmark\":\"b1k2026\",\"capture_job_id\":\"20261201-001920-c8eb0e81\",\"checkpoint\":\"/fixture/checkpoint\",\"checkpoint_sha256\":\"7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6\",\"engineering_only\":true,\"gpu_index\":1,\"instance\":0,\"language_mode\":\"task_description\",\"model_role\":\"self_trained\",\"native_diagnostics\":false,\"notes\":\"fixture based on registered eval048\",\"policy_host\":\"127.0.0.1\",\"policy_port\":8040,\"protocol\":\"b1k2026_websocket\",\"record_video\":true,\"rollouts\":5,\"seed\":20261223,\"task\":\"make_microwave_popcorn\",\"use_existing_policy\":true,\"version\":\"V_0_2\",\"video_steps_per_render\":1,\"stage_selection\":{\"execution\":\"continuous\",\"language\":\"task\",\"registry_sha256\":\"ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0\",\"stage_ids\":[\"task040_a0a78df61be3\",\"task040_8f4e844fcf43\"]},\"device\":\"local\",\"navigation_observation_mode\":\"task40-navigation-door-window-v1\"}")
    config=_request_config("evaluation",request)
    assert config["language_mode"]=="task_description" and config["navigation_observation_mode"]==NAVIGATION_WINDOW
    prototype=json.loads("{\"unit_id\":\"ep8180-f0-f1209-r001-a01\",\"execution\":\"continuous\",\"source_episode_id\":8180,\"start_frame\":0,\"end_frame_exclusive\":1209,\"state_ref\":\"native-state:2f11f2a7781e3b0841af81caae15c69f43e673cdec9ddfd57e960a992cf944cd\",\"missing\":[],\"transition_gaps\":[],\"stages\":[{\"stage_id\":\"task040_a0a78df61be3\",\"occurrence_id\":\"skill_0\",\"goal_ref\":\"goal:skill_0\",\"prompt\":\"In the kitchen, take the popcorn bag from the countertop, put it into the microwave, and heat it until the popcorn is cooked so the cooked popcorn ends up inside the bag.\"},{\"stage_id\":\"task040_8f4e844fcf43\",\"occurrence_id\":\"skill_1\",\"goal_ref\":\"goal:skill_1\",\"prompt\":\"In the kitchen, take the popcorn bag from the countertop, put it into the microwave, and heat it until the popcorn is cooked so the cooked popcorn ends up inside the bag.\"}],\"seed\":20261223,\"attempt\":1,\"hold_steps\":3,\"budgets\":{\"skill_0\":1560,\"skill_1\":858},\"video_ref\":\"videos/ep8180-f0-f1209-r001-a01.mp4\",\"navigation_observation_mode\":\"task40-navigation-door-window-v1\",\"engineering_only\":true}")
    units=[dict(prototype,seed=request["seed"]+i,unit_id=f"fixture-{i}") for i in range(5)]
    prompt="In the kitchen, take the popcorn bag from the countertop, put it into the microwave, and heat it until the popcorn is cooked so the cooked popcorn ends up inside the bag."
    stage=dict(navigation_observation_mode=NAVIGATION_WINDOW,engineering_only=True,research_denominator_eligible=False,
        selection=dict(stage_ids=request["stage_selection"]["stage_ids"],execution="continuous",language="task"),
        units=units,task_prompt=prompt,bundle_job=request["capture_job_id"],bundle_sha256="397ccdbb4e8f574a83cec5a01b496197ccb34057df3e34869c7481275159d711",
        registry_sha256=request["stage_selection"]["registry_sha256"],checkpoint_sha256=request["checkpoint_sha256"],
        source_sha256={p:"d"*64 for p in EXECUTION_SOURCES})
    native=dict(navigation_observation_mode=NAVIGATION_WINDOW,engineering_only=True,engineering_smoke=False,
        research_denominator_eligible=False,checkpoint_sha256=request["checkpoint_sha256"],stage_plan=stage,
        policy_identity=dict(control_mode="temporal_ensemble",language=dict(mode="task_description",text_prompt=prompt),
            host="127.0.0.1",port=8040,source=dict(revision="fixture"),adapter_source="fixture",
            external_process=dict(pid=42,start_ticks="123",host="127.0.0.1",port=8040)))
    native["navigation_observation_sha256"]=navigation_window_binding(native)
    digest=_preview_digest("evaluation",config,{"plan":native})
    assert digest==_preview_digest("evaluation",config,{"plan":deepcopy(native)})
    changed=deepcopy(native)
    changed["stage_plan"]["source_sha256"][EXECUTION_SOURCES[0]]="e"*64
    with pytest.raises(Exception):_preview_digest("evaluation",config,{"plan":changed})
    changed["navigation_observation_sha256"]=navigation_window_binding(changed)
    assert digest!=_preview_digest("evaluation",config,{"plan":changed})
    for key,value in (("engineering_only",False),("task","turning_on_radio"),("language_mode","official_default"),
                      ("stage_budget_steps",2418),("recovery_mode","native-v1"),("engineering_smoke",True),
                      ("policy_endpoints",[dict(host="127.0.0.1",port=8040)])):
        with pytest.raises(Exception):_request_config("evaluation",dict(request,**{key:value}))
    for change in ("budget","seed","scope","capture","policy","source"):
        bad=deepcopy(native); s=bad["stage_plan"]
        if change=="budget":s["units"][0]["budgets"]["skill_0"]=1559
        if change=="seed":s["units"][0]["seed"]+=1
        if change=="scope":bad["research_denominator_eligible"]=True
        if change=="capture":s["bundle_job"]="bad"
        if change=="policy":bad["policy_identity"]["execution_steps"]=2
        if change=="source":s["source_sha256"].pop(EXECUTION_SOURCES[0])
        with pytest.raises(Exception):_preview_digest("evaluation",config,{"plan":bad})


def test_real_navigation_anchor_uses_frozen_mcp_admission_only():
    import pytest
    from workbench.mcp.job_control import _request_config
    from benchmarks.b1k2026.evaluation.stage_runner import REAL_NAV_ANCHOR,BASE_POSE_CAPTURE,BASE_POSE_CHECKPOINT
    request=dict(attempt=1,benchmark='b1k2026',capture_job_id=BASE_POSE_CAPTURE,checkpoint='/fixture/checkpoint',
        checkpoint_sha256=BASE_POSE_CHECKPOINT,engineering_only=True,gpu_index=1,instance=0,
        language_mode='task_description',model_role='self_trained',native_diagnostics=False,policy_host='127.0.0.1',
        policy_port=8040,protocol='b1k2026_websocket',record_video=True,rollouts=1,seed=20261224,
        task='make_microwave_popcorn',use_existing_policy=True,version='V_0_2',device='local',
        stage_selection=dict(execution='continuous',language='task',
            registry_sha256='ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0',
            stage_ids=['task040_a0a78df61be3','task040_8f4e844fcf43']),
        navigation_observation_mode=REAL_NAV_ANCHOR)
    from copy import deepcopy
    from workbench.mcp.job_control import _preview_digest
    from benchmarks.b1k2026.evaluation.stage_bundle import EXECUTION_SOURCES,BASE_POSE_SOURCES
    from benchmarks.b1k2026.evaluation.stage_runner import navigation_window_binding,NAVIGATION_STAGES
    config=_request_config('evaluation',request)
    unit=dict(unit_id='ep8180-f0-f1209-r001-a01',source_episode_id=8180,seed=20261224,attempt=1,
        navigation_observation_mode=REAL_NAV_ANCHOR,engineering_only=True,state_ref='native-state:'+'a'*64,
        stages=[dict(stage_id=stage,occurrence_id=str(i),goal_ref='goal:'+str(i),prompt='Task') for i,stage in enumerate(NAVIGATION_STAGES)],
        budgets={'0':1560,'1':858})
    plan=dict(navigation_observation_mode=REAL_NAV_ANCHOR,engineering_only=True,research_denominator_eligible=False,
        checkpoint_sha256=BASE_POSE_CHECKPOINT,source_episode_id=8180,bundle_job=BASE_POSE_CAPTURE,bundle_sha256='b'*64,task_prompt='Task',
        selection=dict(stage_ids=list(NAVIGATION_STAGES),execution='continuous',language='task'),
        registry_sha256=request['stage_selection']['registry_sha256'],units=[unit],
        source_sha256={k:'c'*64 for k in EXECUTION_SOURCES+BASE_POSE_SOURCES})
    policy=dict(host='127.0.0.1',port=8040,control_mode='temporal_ensemble',rtc=False,execution_steps=None,
        checkpoint_sha256=BASE_POSE_CHECKPOINT,source=dict(revision='fixture'),adapter_source='fixture',
        language=dict(mode='task_description',text_prompt='Task'),
        external_process=dict(pid=42,start_ticks='123',host='127.0.0.1',port=8040))
    native=dict(navigation_observation_mode=REAL_NAV_ANCHOR,engineering_only=True,engineering_smoke=False,
        research_denominator_eligible=False,checkpoint_sha256=BASE_POSE_CHECKPOINT,stage_plan=plan,policy_identity=policy)
    native['navigation_observation_sha256']=navigation_window_binding(native)
    digest=_preview_digest('evaluation',config,{'plan':native})
    assert digest==_preview_digest('evaluation',config,{'plan':deepcopy(native)})
    bad=deepcopy(native);bad['policy_identity']['gripper_te_mode']='latest-v1'
    with pytest.raises(Exception):_preview_digest('evaluation',config,{'plan':bad})
    assert _request_config('evaluation',request)['navigation_observation_mode']==REAL_NAV_ANCHOR
    for name,value in (('seed',20261240),('rollouts',2),('capture_job_id','other'),('checkpoint_sha256','a'*64),
            ('record_video',False),('gripper_te_mode','latest-v1'),('engineering_only',False)):
        with pytest.raises(Exception):_request_config('evaluation',dict(request,**{name:value}))
