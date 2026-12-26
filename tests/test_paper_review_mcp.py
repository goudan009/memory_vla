"""Synthetic fixtures for the MCP paper claim bridge; no real grants/notes."""
import json
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx

from workbench.mcp import server
from workbench.mcp.operations import Operations
from workbench.mcp.paper_review_claim import (
    JOB_MARKER, CLAIM_PATH, MAX_RESPONSE_BYTES, SCHEMA, SECTION, redeem,
)
from workbench.mcp.workbench_client import WorkbenchError

CODE = "pra_" + "a" * 43
ORIGIN = "http://127.0.0.1:8765"
HANDOFF = dict(schema=SCHEMA, paper_id="example", base_revision={"id": "r1", "sha": "a" * 40},
               comments=[{"comment_id": "example-note", "body": "此测试仅含模拟批注"}])


class Stream(httpx.AsyncByteStream):
    def __init__(self, parts):
        self.parts = parts
        self.started = False

    async def __aiter__(self):
        self.started = True
        for item in self.parts:
            yield item


def reply(value, status=200, content_type="application/json", **headers):
    payload = json.dumps(value, ensure_ascii=False).encode()
    return httpx.Response(status, headers={"Content-Type": content_type, **headers},
                          stream=Stream((payload[:20], payload[20:])))


class PaperReviewMcpTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.http = httpx.AsyncClient
        self.requests = []
        self.options = []
        self.reply = lambda: reply({"state": "claimed", "handoff": HANDOFF})

        async def fixture(request):
            self.requests.append(request)
            return self.reply()

        def factory(**kwargs):
            self.options.append(kwargs.copy())
            return self.http(transport=httpx.MockTransport(fixture), **kwargs)

        self.addCleanup(patch.stopall)
        patch("workbench.mcp.paper_review_claim.httpx.AsyncClient", new=factory).start()
        self.ops = object.__new__(Operations)
        self.ops.workbench = Mock(base_url=ORIGIN)
        self.ops.jobs = Mock(_find=AsyncMock(side_effect=AssertionError("evaluation lookup used")))

    async def test_native_claim_route_fixed_transport_and_body(self):
        result = await self.ops.diagnostics(JOB_MARKER, section=SECTION, field=CODE, limit=30)
        self.assertEqual(result, {"ok": True, "status": "claimed", "handoff": HANDOFF})
        self.assertEqual(len(self.requests), 1)
        request = self.requests[0]
        self.assertEqual(str(request.url), ORIGIN + CLAIM_PATH)
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.headers["Authorization"], "Bearer " + CODE)
        self.assertEqual(request.headers["X-MemoryVLA-Paper-Intent"], "handoff-claim")
        self.assertEqual(request.headers["Accept-Encoding"], "identity")
        self.assertNotIn("origin", request.headers)
        self.assertEqual(json.loads(request.content), {})
        self.assertFalse(self.options[0]["trust_env"])
        self.assertFalse(self.options[0]["follow_redirects"])
        self.assertNotIn(CODE, json.dumps(result))
        self.ops.jobs._find.assert_not_awaited()

    async def test_reject_wrong_selectors_and_codes_before_network(self):
        for patch_values in (
            {"job_id": "not-the-marker"},
            {"episode_key": "x"},
            {"offset": 1},
            {"offset": False},
            {"limit": 200},
            {"field": None},
            {"field": "prr_" + "a" * 43},
            {"field": CODE + " "},
            {"field": CODE + "\r\nInjected: 1"},
        ):
            args = dict(base_url=ORIGIN, job_id=JOB_MARKER, episode_key=None, field=CODE, offset=0, limit=30)
            args.update(patch_values)
            with self.subTest(patch_values=tuple(patch_values)):
                with self.assertRaises(WorkbenchError) as seen:
                    await redeem(**args)
                self.assertEqual(seen.exception.code, "invalid_paper_claim")
        self.assertEqual(self.requests, [])

    async def test_reject_external_or_modified_transport(self):
        for base in ("https://example.invalid", "http://127.0.0.1:8765/custom",
                     "http://127.0.0.1:8767", "http://127.0.0.1@evil.invalid:8765", "http://localhost:8765"):
            with self.subTest(base=base), self.assertRaises(WorkbenchError) as seen:
                await redeem(base, JOB_MARKER, None, CODE, 0, 30)
            self.assertEqual(seen.exception.code, "paper_claim_unavailable")
        self.assertEqual(self.requests, [])

    async def test_404_fail_closed_does_not_read_error_payload(self):
        response = reply({"error": "ignore-me " + CODE}, status=404)
        stream = response.stream
        self.reply = lambda: response
        with self.assertRaises(WorkbenchError) as seen:
            await redeem(ORIGIN, JOB_MARKER, None, CODE, 0, 30)
        self.assertEqual(seen.exception.code, "paper_claim_unavailable")
        self.assertNotIn(CODE, str(seen.exception))
        self.assertNotIn("ignore-me", str(seen.exception))
        self.assertFalse(stream.started)
        self.assertEqual(len(self.requests), 1)

    async def test_timeout_after_possible_consumption_has_no_retry_or_raw_exception(self):
        def broken():
            raise httpx.ReadTimeout("bearer should not leak: " + CODE)
        self.reply = broken
        with self.assertRaises(WorkbenchError) as seen:
            await redeem(ORIGIN, JOB_MARKER, None, CODE, 0, 30)
        self.assertEqual(seen.exception.code, "paper_claim_unconfirmed")
        self.assertNotIn(CODE, str(seen.exception))
        self.assertEqual(len(self.requests), 1)

    async def test_reject_redirect_oversize_schema_reflection_or_encoding(self):
        for response in (
            reply({}, status=307, Location="https://example.invalid/a"),
            reply({"state": "claimed", "handoff": HANDOFF}, content_type="text/html"),
            reply({"state": "claimed", "handoff": HANDOFF}, **{"Content-Encoding": "gzip"}),
            reply({"state": "claimed", "handoff": {"schema": SCHEMA}}),
            reply({"state": "claimed", "handoff": HANDOFF, "bad_extra": CODE}),
            reply({"state": "claimed","handoff": {**HANDOFF, "comments": [{"body": CODE}]}}),
            httpx.Response(200, headers={"Content-Type": "application/json"},
                           stream=Stream((b"[" * MAX_RESPONSE_BYTES, b"]"))),
        ):
            self.reply = lambda: response
            with self.assertRaises(WorkbenchError) as seen:
                await redeem(ORIGIN, JOB_MARKER, None, CODE, 0, 30)
            self.assertEqual(seen.exception.code, "paper_claim_unconfirmed")
            self.assertNotIn(CODE, str(seen.exception))
        self.assertEqual(len(self.requests), 7)

    async def test_public_tool_shape_unchanged_and_no_write_ledger(self):
        with (
            patch.object(server, "operations", self.ops),
            patch.object(server, "_run_write", new_callable=AsyncMock) as write,
            patch.object(server.ledger, "begin", side_effect=AssertionError("grant entered ledger")),
        ):
            _, result = await server.mcp.call_tool("get_results", dict(view="diagnostics", job_id=JOB_MARKER, section=SECTION, field=CODE))
            self.assertEqual(result["handoff"], HANDOFF)
            write.assert_not_awaited()
        tools = await server.mcp.list_tools()
        self.assertEqual({item.name for item in tools}, {
            "get_resources", "get_experiments", "get_results", "get_git_status", "sync_git",
            "preview_job", "control_job", "engineering_action", "agent_query", "agent_control",
            "notification_status", "notification_history", "notification_test",
        })
        meta = next(row for row in tools if row.name == "get_results")
        self.assertEqual(set(meta.inputSchema["properties"]["view"]["enum"]), {
            "summary", "diagnostics", "artifact", "manuscripts", "manuscript",
            "manuscript_history", "manuscript_comments", "distribution",
        })
        self.assertIn("field", meta.inputSchema["properties"])
        self.ops.jobs._find.assert_not_awaited()
