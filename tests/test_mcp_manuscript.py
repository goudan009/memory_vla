from __future__ import annotations

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from workbench.mcp import manuscript_client, server
from workbench.mcp.workbench_client import WorkbenchError


class ManuscriptClientTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.requests=[]
        self.responses=[]
        client_type=httpx.AsyncClient
        def factory(**kwargs):
            async def handler(request):
                self.requests.append(request)
                value,status=self.responses.pop(0)
                return httpx.Response(status,json=value)
            kwargs["transport"]=httpx.MockTransport(handler)
            return client_type(**kwargs)
        self.patch=patch.object(manuscript_client.httpx,"AsyncClient",new=factory)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    async def test_loopback_only_and_conflict_is_preserved_without_retry(self):
        for base in ("https://example.invalid","http://127.0.0.1:8765/custom",
                     "http://127.0.0.1@evil.invalid:8765"):
            with self.subTest(base=base), self.assertRaises(WorkbenchError):
                await manuscript_client.list_manuscripts(base)
        self.responses.append(({"ok":False,"error":"稿件已变化"},409))
        with self.assertRaises(WorkbenchError) as seen:
            await manuscript_client.update_manuscript(
                "http://127.0.0.1:8765",{"paper_id":"paper3"},preview=True
            )
        self.assertEqual(seen.exception.code,"manuscript_conflict")
        self.assertEqual(len(self.requests),1)

    async def test_write_headers_and_chapter_readback(self):
        payload={"paper_id":"paper3","preview":False,"preview_sha256":"a"*64}
        self.responses.extend([
            ({"ok":True,"status":"committed","paper_id":"paper3",
              "section_path":["摘要"],"after_sha256":"b"*64,"working_sha256":"c"*64},200),
            ({"ok":True,"paper_id":"paper3","working_sha256":"c"*64,
              "chapters":[{"path":["摘要"],"sha256":"b"*64}]},200),
        ])
        result=await manuscript_client.update_manuscript(
            "http://127.0.0.1:8765",payload,preview=False
        )
        self.assertTrue(result["readback"]["verified"])
        request=self.requests[0]
        self.assertEqual(request.headers["x-memoryvla-paper-intent"],"manuscript-update")
        self.assertEqual(request.headers["content-type"],"application/json")
        self.assertEqual(int(request.headers["content-length"]),len(request.content))
        self.assertEqual(request.url.path,"/api/paper-manuscripts/update")
        self.assertEqual(self.requests[1].url.path,"/api/paper-manuscripts/content")

    async def test_history_section_path_is_json_encoded(self):
        self.responses.append(({"ok":True,"revisions":[]},200))
        await manuscript_client.get_manuscript_history(
            "http://127.0.0.1:8765","paper3",["I. 引言","A. 子章节"]
        )
        self.assertEqual(self.requests[0].url.params["section_path"],
                         '["I. 引言","A. 子章节"]')


class ManuscriptFacadeTests(unittest.IsolatedAsyncioTestCase):
    async def test_read_views_share_only_workbench_client(self):
        with patch.object(server,"workbench",type("W",(),{"base_url":"http://127.0.0.1:8765"})()), \
             patch.object(server.manuscript_client,"list_manuscripts",new=AsyncMock(return_value={"ok":True,"papers":[]})) as listing, \
             patch.object(server.manuscript_client,"get_manuscript",new=AsyncMock(return_value={"ok":True,"text":"same"})) as content:
            self.assertTrue((await server.results_query(view="manuscripts"))["ok"])
            listing.assert_awaited_once_with("http://127.0.0.1:8765")
            result=await server.results_query(view="manuscript",paper_id="paper3",section_path=["摘要"])
            self.assertEqual(result["text"],"same")
            content.assert_awaited_once_with("http://127.0.0.1:8765","paper3",["摘要"])

    async def test_tool_catalog_and_update_requires_preview_token(self):
        tools=await server.mcp.list_tools()
        results=next(row for row in tools if row.name=="get_results")
        self.assertIn("manuscript_history",results.inputSchema["properties"]["view"]["enum"])
        self.assertIn("manuscript_comments",results.inputSchema["properties"]["view"]["enum"])
        result=await server.manuscript_update("update",{"paper_id":"paper3"},preview=False)
        self.assertFalse(result["ok"])

    async def test_create_end_to_end_from_empty_via_existing_mcp(self):
        from http.server import ThreadingHTTPServer
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from threading import Thread
        from workbench.api import server as api
        from contextlib import nullcontext

        with TemporaryDirectory() as d:
            root = Path(d)
            manifest = root / "paper/traceability/manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text('{"schema":"paper-traceability-v1","papers":[]}')
            class Handler(api.Handler):
                paper_manuscript_state_dir = root / "private"
                def log_message(self, *_): pass
            http = ThreadingHTTPServer(("127.0.0.1",0),Handler)
            thread = Thread(target=http.serve_forever,daemon=True); thread.start()
            try:
                base=f"http://127.0.0.1:{http.server_port}"
                with patch.object(api,"PROJECT_ROOT",root), \
                     patch.object(server,"workbench",type("W",(),{"base_url":base})()), \
                     patch.object(server,"ledger",server.RequestLedger(root/"requests.json")), \
                     patch.object(server,"maintenance_guard",lambda *_:nullcontext()):
                    tools = await server.mcp.list_tools()
                    tool = next(t for t in tools if t.name == "engineering_action")
                    self.assertIn("create", json.dumps(tool.inputSchema))
                    self.assertEqual((await server.results_query(view="manuscripts"))["total"],0)
                    args={"action":"manuscript","manuscript_operation":"create",
                          "manuscript_request":{"paper_id":"new","title":"论文","text":"# 论文\n\n## 摘要\n\n初稿\n"}}
                    preview=await server.engineering_action(**args,request_id="create-preview-001")
                    self.assertTrue(preview["ok"],preview)
                    self.assertFalse((root/"private").exists())
                    submit={**args,"request_id":"create-submit-001","preview":False,
                            "preview_sha256":preview["preview_sha256"]}
                    result=await server.engineering_action(**submit)
                    self.assertTrue(result["ok"],result)
                    self.assertTrue(result["readback"]["verified"])
                    replay=await server.engineering_action(**submit)
                    self.assertEqual(replay["status"],"duplicate_replayed")
                    self.assertEqual(replay["prior_result"],result)
                    listing=await server.results_query(view="manuscripts")
                    self.assertEqual(listing["total"],1)
                    self.assertEqual(listing["current_paper_id"],"new")
                    current=await server.results_query(view="manuscript",paper_id="new")
                    self.assertEqual(current["text"],args["manuscript_request"]["text"])
                    self.assertFalse(current["frozen"])
            finally:
                http.shutdown();thread.join(timeout=5);http.server_close()

    async def test_real_repo_empty_manuscripts_view_returns_ok_empty_list(self):
        from http.server import ThreadingHTTPServer
        from pathlib import Path
        from threading import Thread
        from workbench.api import server as api

        class QuietHandler(api.Handler):
            def log_message(self, *_):
                pass

        repo_root = Path(__file__).resolve().parents[1]
        with patch.object(api, "PROJECT_ROOT", repo_root):
            http = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
            thread = Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{http.server_port}"
                with patch.object(server, "workbench", type("W", (), {"base_url": base})()):
                    result = await server.results_query(view="manuscripts")
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["papers"], [])
                self.assertEqual(result["total"], 0)
                self.assertIsNone(result["current_paper_id"])
                self.assertEqual(result["current_selection"], "empty")
                self.assertTrue(result["empty"])
                self.assertTrue(result["message"])
            finally:
                http.shutdown()
                thread.join(timeout=5)
                http.server_close()


if __name__=="__main__":
    unittest.main()
