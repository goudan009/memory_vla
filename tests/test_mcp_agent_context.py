from __future__ import annotations
import unittest
from unittest.mock import AsyncMock, patch
from workbench.mcp.agent_context import parse_dispatch, context_snapshot, check_dispatch
from workbench.mcp import server

def history(scope="mcp.reliability",total=2,tail_id="a1",session="s1"):
    return {"session_id":session,"total":total,"messages":[
        {"id":"u1","role":"user","kind":"text","content":"【任务】验收\n【目的】验证\n【范围】"+scope},
        {"id":tail_id,"role":"assistant","kind":"text","content":"done"}]}

def message(digest,scope="mcp.reliability",mode="continue"):
    return "【任务】验收\n【目的】核对回执\n【范围】"+scope+"\n【衔接】"+mode+"\n【上下文】"+digest+"\n技术任务"

class AgentContextTests(unittest.TestCase):
    def test_continue_requires_same_scope_and_current_revision(self):
        snapshot=context_snapshot(history())
        h=parse_dispatch(message(snapshot["sha256"]))
        self.assertIsNone(check_dispatch(h,snapshot))
        self.assertEqual(check_dispatch(h,context_snapshot(history(tail_id="a2",total=3))),"context_changed")
        self.assertEqual(check_dispatch(h,context_snapshot(history(session="s2"))),"context_changed")
        self.assertEqual(check_dispatch(parse_dispatch(message(snapshot["sha256"],"data.audit")),snapshot),"context_scope_mismatch")

    def test_handoff_is_explicit_and_legacy_scope_unbound(self):
        data=history()
        data["messages"][0]["content"]="old unstructured request"
        snapshot=context_snapshot(data)
        self.assertIsNone(snapshot["scope"])
        self.assertEqual(check_dispatch(parse_dispatch(message(snapshot["sha256"])),snapshot),"context_scope_mismatch")
        self.assertIsNone(check_dispatch(parse_dispatch(message(snapshot["sha256"],mode="handoff")),snapshot))

    def test_unavailable_history_not_dispatchable(self):
        snapshot=context_snapshot({"session_id":"s1","total":12,"messages":[]})
        self.assertEqual(snapshot["state"],"history_unavailable")
        self.assertEqual(check_dispatch(parse_dispatch(message("a"*64,mode="handoff")),snapshot),"context_unavailable")
        self.assertEqual(context_snapshot({"session_id":"s1","total":0,"messages":[]})["state"],"empty_history")

    def test_headers_require_scope_and_explicit_mode(self):
        for text in ("continue", "【任务】检查\n【目的】核对",message("a"*64,mode="guess")):
            with self.assertRaises(ValueError):
                parse_dispatch(text)
        self.assertEqual(parse_dispatch("【任务】检查\n【目的】验收\n【范围】mcp.reliability",creating=True)["衔接"],"new")

class AgentContextServerTests(unittest.IsolatedAsyncioTestCase):
    async def test_unscoped_send_does_not_reach_client(self):
        async def write(request,payload,action):
            return await action()
        with patch.object(server,"_run_write",side_effect=write),patch.object(server.cloudcli,"send_message",new_callable=AsyncMock) as send:
            result=await server.send_message("s","continue","context-test-01",True)
            self.assertEqual(result["status"],"context_required")
            send.assert_not_awaited()

    async def test_handoff_appends_clear_scope_boundary(self):
        async def write(request,payload,action):
            return await action()
        with patch.object(server,"_run_write",side_effect=write),patch.object(server.cloudcli,"send_message",new_callable=AsyncMock) as send:
            send.return_value={"ok":True,"submitted":True}
            result=await server.send_message("s",message("a"*64,mode="handoff"),"context-test-02",True)
            self.assertTrue(result["tracked"])
            args=send.await_args
            self.assertIn("【任务交接】",args.args[1])
            self.assertEqual(args.kwargs["dispatch"]["范围"],"mcp.reliability")
