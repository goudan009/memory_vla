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


class AgentRolloverTests(unittest.TestCase):
    def test_explicit_rollover_and_dedup_persisted(self):
        import tempfile
        from pathlib import Path
        from workbench.mcp.agent_context import check_rollover, ledger_target
        previous="11111111-1111-1111-1111-111111111111"
        successor="22222222-2222-2222-2222-222222222222"
        snap=context_snapshot(history(total=13000,session=previous))
        self.assertTrue(snap["rollover_review"])
        task=("【任务】接替工程验收\n【目的】避免长上下文污染\n【范围】mcp.reliability\n"
              f"【前序会话】{previous}\n【前序上下文】{snap['sha256']}\n"
              "【交接摘要】已验证服务和固定客户端；只读检查实际状态，禁止执行旧任务。")
        h=parse_dispatch(task,creating=True)
        self.assertEqual(h["衔接"],"rollover")
        self.assertIsNone(check_rollover(h,snap,running=False))
        self.assertEqual(check_rollover(h,snap,running=True),"context_running_handoff")
        self.assertEqual(check_rollover(h,context_snapshot(history(total=13001,session=previous)),running=False),"context_changed")
        self.assertEqual(check_rollover(h,context_snapshot(history(scope="data.audit",total=13000,session=previous)),running=False),"context_scope_mismatch")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"ledger.json"
            ledger=server.RequestLedger(path)
            payload={"tool":"create_agent","task":task}
            self.assertIsNone(ledger.begin("rollover-test-001",payload))
            self.assertEqual(ledger.begin("rollover-test-002",payload)["status"],"rollover_already_recorded")
            ledger.finish("rollover-test-001",{"ok":True,"submitted":True,"session_id":successor})
            recovered=server.RequestLedger(path)
            directory=recovered.agent_directory()
            self.assertEqual(directory["successors"][previous],successor)
            self.assertEqual(directory["bindings"][0]["role"]["key"],"mcp")
            self.assertEqual(recovered.begin("rollover-test-003",payload)["status"],"rollover_already_recorded")
            self.assertNotIn("已验证服务",path.read_text())


    def test_uncertain_rollover_reconciles_only_exact_stable_reply(self):
        import tempfile
        from pathlib import Path
        previous="11111111-1111-1111-1111-111111111111"
        successor="22222222-2222-2222-2222-222222222222"
        snap=context_snapshot(history(total=13000,session=previous))
        task=("【任务】接替工程验收\n【目的】避免长上下文污染\n【范围】mcp.reliability\n"
              f"【前序会话】{previous}\n【前序上下文】{snap['sha256']}\n"
              "【交接摘要】已验证服务和固定客户端；只读检查实际状态，禁止执行旧任务。")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"ledger.json"
            ledger=server.RequestLedger(path)
            rid="rollover-reconcile-01"
            self.assertIsNone(ledger.begin(rid,{"tool":"create_agent","task":task}))
            ledger.finish(rid,{"ok":False,"submitted":None,"status":"submission_unknown","session_id":successor})
            self.assertEqual(ledger.agent_directory()["successors"],{})
            observation={"ok":True,"finished":True,"running":False,"request_id":rid,"session_id":successor,
                         "user_message_id":"u1","reply_id":"a1",
                         "completion_evidence":"tracked_user_message_and_stable_idle_reply"}
            self.assertFalse(ledger.reconcile_agent_observation(rid,dict(observation,session_id=previous)))
            self.assertFalse(ledger.reconcile_agent_observation(rid,dict(observation,finished=False)))
            self.assertTrue(ledger.reconcile_agent_observation(rid,observation))
            restored=server.RequestLedger(path)
            self.assertEqual(restored.agent_directory()["successors"][previous],successor)
            receipt=restored.lookup(rid)
            self.assertEqual(receipt["status"],"completed")
            self.assertEqual(receipt["initial_agent_result"]["status"],"submission_unknown")
            self.assertIsNone(receipt["value"]["task_success"])
            self.assertFalse(restored.reconcile_agent_observation(rid,observation))


class AgentVersionTests(unittest.TestCase):
    def test_rollover_generation_and_continuation_stability(self):
        import tempfile
        from pathlib import Path
        old="11111111-1111-1111-1111-111111111111"
        new="22222222-2222-2222-2222-222222222222"
        newer="33333333-3333-3333-3333-333333333333"
        def rollover(previous):
            return ("【任务】工作台验收\n【目的】接替长会话\n【范围】workbench.reliability\n"
                    f"【前序会话】{previous}\n【前序上下文】{'a'*64}\n"
                    "【交接摘要】核对当前已验证的工作台工程任务，保留历史，不继续未授权的待办。")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"ledger.json"
            ledger=server.RequestLedger(path)
            self.assertIsNone(ledger.begin("version-rollover-01",{"tool":"create_agent","task":rollover(old)}))
            target=ledger.lookup("version-rollover-01")["agent_target"]
            self.assertEqual(target["predecessor_identity"]["display_name"],"工作台优化-1")
            self.assertEqual(target["identity"]["display_name"],"工作台优化-2")
            ledger.finish("version-rollover-01",{"ok":True,"submitted":True,"session_id":new})
            ledger=server.RequestLedger(path)
            self.assertIsNone(ledger.begin("version-continue-01",{"tool":"send_message","session_id":new,
                             "message":message("a"*64,scope="workbench.reliability")}))
            self.assertEqual(ledger.lookup("version-continue-01")["agent_target"]["identity"]["generation"],2)
            ledger.finish("version-continue-01",{"ok":True,"submitted":True,"session_id":new})
            self.assertIsNone(ledger.begin("version-rollover-02",{"tool":"create_agent","task":rollover(new)}))
            self.assertEqual(ledger.lookup("version-rollover-02")["agent_target"]["identity"]["generation"],3)
            ledger.finish("version-rollover-02",{"ok":True,"submitted":True,"session_id":newer})
            directory=ledger.agent_directory()
            self.assertEqual([r["display_name"] for r in directory["version_history"]],["工作台优化-1","工作台优化-2","工作台优化-3"])
            self.assertEqual([r["status"] for r in directory["version_history"]],["superseded","superseded","registered"])
            row={"name":"native title"}
            server.annotate_agent_name(row,old,directory)
            self.assertEqual(row["name"],"工作台优化-1")
            self.assertEqual(row["native_name"],"native title")

    def test_migrate_existing_rollover_deterministically(self):
        from workbench.mcp.agent_context import migrate_agent_identities,role_directory
        old="11111111-1111-1111-1111-111111111111"
        new="22222222-2222-2222-2222-222222222222"
        records={"legacy":{"created_at":"2026-12-13T00:00:00","agent_target":{
            "session_id":new,"predecessor_session_id":old,"scope":"workbench.reliability","mode":"rollover"},
            "result":{"ok":True,"submitted":True}}}
        self.assertTrue(migrate_agent_identities(records))
        self.assertFalse(migrate_agent_identities(records))
        self.assertEqual([v["generation"] for v in role_directory(records)["version_history"]],[1,2])
