"""Bounded result waiting: do not mistake prior replies for a new task."""
import asyncio
from pathlib import Path
import unittest

from workbench.mcp.cloudcli_client import CloudCLIClient, CloudCLIError, CloudCLIAccessDenied

SID = "11111111-1111-1111-1111-111111111111"
RID = "wait-test-001"
MARKER = f"[MemoryVLA request_id={RID}]"


def msg(id, role, content, kind="text"):
    return dict(id=id, role=role, kind=kind, content=content)


OLD = [msg("old-u", "user", "old task"), msg("old-a", "assistant", "old reply")]
USER = msg("new-u", "user", MARKER + "\nshort task")
REPLY = msg("new-a", "assistant", "TEST_DONE")


class Fake(CloudCLIClient):
    def __init__(self, snapshots, *, allowed=True):
        super().__init__("http://127.0.0.1:3010", jwt_file=Path("/nonexistent"),
                         codex_config=Path("/nonexistent"))
        self.snapshots = list(snapshots)
        self.index = 0
        self.allowed = allowed

    async def get_agent_messages(self, session_id, *, limit=100):
        if not self.allowed:
            raise CloudCLIAccessDenied("session_outside_project", "denied")
        messages, _ = self.snapshots[min(self.index, len(self.snapshots)-1)]
        return dict(messages=messages, total=len(messages))

    async def _is_running(self, session_id):
        _, running = self.snapshots[min(self.index, len(self.snapshots)-1)]
        self.index += 1
        return running


class WaitTests(unittest.IsolatedAsyncioTestCase):
    async def test_matching_final_reply(self):
        c = Fake([(OLD+[USER], True), (OLD+[USER, REPLY], False),
                  (OLD+[USER, REPLY], False)])
        r = await c.wait_agent_result(SID, RID, timeout_seconds=3)
        self.assertEqual(r["status"], "finished")
        self.assertEqual(r["latest_reply"], "TEST_DONE")
        self.assertTrue(r["finished"])
        self.assertIsNone(r["task_success"])
        self.assertEqual(r["user_message_id"], "new-u")

    async def test_old_idle_reply_not_completion(self):
        r = await Fake([(OLD, False)]).wait_agent_result(SID, RID, timeout_seconds=0)
        self.assertEqual(r["status"], "request_not_visible")
        self.assertFalse(r["finished"])

    async def test_partial_text_during_tool_call(self):
        messages = OLD+[USER, REPLY, msg("tool", None, None, "tool_use")]
        r = await Fake([(messages, False)]).wait_agent_result(SID, RID, timeout_seconds=0)
        self.assertFalse(r["finished"])

    async def test_later_user_supersedes_request(self):
        r = await Fake([(OLD+[USER, REPLY, msg("other", "user", "next")], True)]
                       ).wait_agent_result(SID, RID, timeout_seconds=0)
        self.assertEqual(r["status"], "superseded")
        self.assertFalse(r["finished"])

    async def test_duplicate_marker_rejected(self):
        r = await Fake([(OLD+[USER, REPLY, USER], False)]
                       ).wait_agent_result(SID, RID, timeout_seconds=0)
        self.assertEqual(r["status"], "ambiguous_request")

    async def test_owner_required(self):
        with self.assertRaises(CloudCLIAccessDenied):
            await Fake([(OLD, False)], allowed=False).wait_agent_result(SID, RID, timeout_seconds=0)

    async def test_invalid_timeout(self):
        with self.assertRaises(CloudCLIError):
            await Fake([(OLD, False)]).wait_agent_result(SID, RID, timeout_seconds=60)

    async def test_network_call_timeout_bounded(self):
        class Slow(Fake):
            async def get_agent_messages(self, *a, **kw):
                await asyncio.sleep(5)
                return await super().get_agent_messages(*a, **kw)
        r = await Slow([(OLD, False)]).wait_agent_result(SID, RID, timeout_seconds=.1)
        self.assertEqual(r["status"], "timeout")
        self.assertFalse(r["finished"])
        self.assertLess(r["elapsed_seconds"], 1)
