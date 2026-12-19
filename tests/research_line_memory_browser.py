"""Actual Workbench graph and HTTP API against an isolated research graph."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import os
from urllib.parse import urlparse

import httpx
from playwright.sync_api import expect, sync_playwright

from workbench.api import server
from workbench.experiments.research_graph import ResearchGraph
from workbench.mcp.operations import Operations
from workbench.mcp.workbench_client import WorkbenchClient, WorkbenchError

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = ROOT / "Output/B1k2026/engineering/graph_defaults.json"
A, B = "rg-v00-lr-values", "rg-eng-stage"
FIELDS = dict(objective="相同节拍的开门试验", verified="<em>只作纯文字存储</em>",
              hypotheses="速度需求或会降低", next_step="补录真实手位", sources="Task40 原生附件")


class Handler(server.Handler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        route = urlparse(self.path).path
        # Only unrelated inventories are fixture responses. Graph, memory and UI
        # routes reach the same Handler used by the production Workbench.
        if route == "/api/engineering-catalog":
            self._json({"jobs": []})
        elif route == "/api/training/jobs" and "benchmark=b1k2026" in self.path and "device=a100" in self.path:
            self._json({"jobs": [dict(run="b1k2026__v0__v00__train001",benchmark="b1k2026",version="V_0_0",
                                    arm="baseline",state="complete",formal_training_number=1,step=6000)]})
        elif route in ("/api/training/jobs", "/api/launch/jobs", "/api/benchmarks/jobs"):
            self._json({"jobs": []})
        elif route in ("/api/agent-experiments", "/api/results", "/api/training/auto-evaluation"):
            self._json({"experiments": [], "runs": [], "plans": []})
        else:
            super().do_GET()


async def use_mcp(origin):
    op = Operations(WorkbenchClient(origin), None)
    listing = await op.diagnostics("research-line-index", "b1k2026", "research_line_memory")
    assert A in {x["id"] for x in listing["items"]}
    recovered = await op.diagnostics(A, section="research_line_memory")
    assert recovered["revision"] == 2 and recovered["current"]["verified"] == FIELDS["verified"]
    research = dict(objective="检查同一参考轨迹。",
        verified="隔离测试通过。",
        hypotheses="后续实验待验证。",
        next_step="打开原始结果。",
        sources="测试样例，不是实际实验数据。")
    params = {"expected_revision": 0, "expected_scope": "b1k2026", "expected_kind": "scheme", "memory": research}
    try:
        await op.control("benchmark", B, "append", {**params,"additional_episodes":1}, True, "")
    except WorkbenchError:
        pass
    else:
        raise AssertionError("research line append leaked into the job router")
    params = {"research_line_memory": params}
    preview = await op.control("benchmark", B, "append", params, True, "")
    try:
        await op.control("benchmark", B, "append", params, False, "invalid")
    except WorkbenchError:
        pass
    else:
        raise AssertionError("changed preview accepted")
    reply = await op.control("benchmark", B, "append", params, False, preview["preview_sha256"])
    assert reply["revision"] == 1
    assert (await op.diagnostics(A, section="research_line_memory"))["revision"] == 2
    b = await op.diagnostics(B, section="research_line_memory")
    assert b["revision"] == 1 and b["current"]["verified"] == research["verified"]
    assert b["use"] == "research_context_not_authorization"
    print("恢复示例：",b["line"]["title"], b["line"]["id"], "#"+str(b["revision"]))


def run(origin, scratch, browser_path):
    client = httpx.Client(trust_env=False)
    def open_read_api(x):
        return origin+"/api/research-line-memory?line="+x
    initial=client.get(open_read_api(A)); assert initial.status_code==200, initial.text
    assert initial.json()["revision"] == 0
    assert not (scratch/"research_line_memory.sqlite3").exists(), "GET must not write"
    assert client.get(open_read_api("rg-missing")).status_code == 404
    assert client.get(open_read_api(A)+"&line="+B).status_code == 400
    assert client.get(origin+"/api/research-line-memory?scope=no").status_code == 400
    payload = {"line": A, "expected_revision": 0, "expected_scope": "b1k2026", "expected_kind": "scheme", "memory": FIELDS}
    assert client.post(open_read_api(B), json=payload).status_code == 400
    assert client.post(open_read_api(A), json=payload, headers={"Origin":"https://foreign.invalid"}).status_code == 400
    assert client.post(open_read_api(A), json={**payload,"expected_scope":"libero"}).status_code == 409
    assert not (scratch/"research_line_memory.sqlite3").exists()
    if os.environ.get("RUN_BROWSER") == "0":
        assert client.post(open_read_api(A),json=payload).status_code == 200
        assert client.post(open_read_api(A),json={**payload,"expected_revision":1,
                           "memory":{**FIELDS,"next_step":"补验当前认定"}}).status_code == 200
        assert client.post(open_read_api(A),json=payload).status_code == 409
        row=client.get(open_read_api(A)).json()
        assert row["revision"] == 2 and row["history"][0]["revision"] == 1
        asyncio.run(use_mcp(origin))
        assert not (scratch/"graph.json").exists()
        print("actual Workbench API and MCP flow (browser not exercised): passed")
        return
    graph_before = server.RESEARCH_GRAPH.read()
    with sync_playwright() as p:
        options = dict(args=["--no-sandbox","--disable-gpu"])
        if browser_path:
            options["executable_path"] = browser_path
        browser = p.chromium.launch(**options)
        try:
            for width in (1440,390):
                page = browser.new_page(viewport=dict(width=width,height=900))
                page.goto(origin+"/workbench?section=experiment&view=graph")
                plan_depth=page.locator('[data-depth="1"]')
                item=page.locator(f'[data-rg-node="{A}"]')
                # The catalog and graph arrive independently. Open the scheme
                # view after the fixture has drawn its real left navigation.
                expect(page.locator("#tree").get_by_text("V0.0",exact=True)).to_have_count(1,timeout=12000)
                for _ in range(8):
                    plan_depth.click()
                    if item.count():
                        break
                    page.wait_for_timeout(250)
                expect(item).to_have_count(1,timeout=12000)
                if width == 390:
                    for _ in range(6):
                        page.locator('.rg-zoom [data-cmd="minus"]').click()
                item.click(force=True)
                card = page.locator(f'[data-line="{A}"]')
                card.locator(":scope > summary").click()
                if width == 1440:
                    card.get_by_role("button",name="记录这条线").click()
                    card.get_by_label("在研究什么").fill(FIELDS["objective"])
                    card.get_by_label("已核实的发现").fill(FIELDS["verified"])
                    card.get_by_label("待验证的假设或阻塞").fill(FIELDS["hypotheses"])
                    card.get_by_label("下一步",exact=True).fill(FIELDS["next_step"])
                    card.get_by_label("证据出处").fill(FIELDS["sources"])
                    card.get_by_role("button",name="保存本次更新").click()
                    expect(card.get_by_text(FIELDS["verified"],exact=True)).to_be_visible()
                    assert card.locator("em").count() == 0
                    card.get_by_role("button",name="更新记忆").click()
                    card.get_by_label("下一步",exact=True).fill("本页未保存的草稿")
                    def write(v):
                        return client.post(open_read_api(A),json={**payload,"expected_revision":1,
                                      "memory":{**FIELDS,"next_step":v}}).status_code
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        assert sorted(pool.map(write, ["另一次更新甲","另一次更新乙"])) == [200,409]
                    card.get_by_role("button",name="保存本次更新").click()
                    expect(card.get_by_text("原内容未被覆盖",exact=False)).to_be_visible()
                    expect(card.get_by_label("下一步",exact=True)).to_have_value("本页未保存的草稿")
                    card.get_by_role("button",name="查看最新内容").click()
                    expect(card.get_by_text("已保存的最新版本 #2",exact=True)).to_be_visible()
                else:
                    expect(card.get_by_text("当前记忆 · 第 2 次更新",exact=True)).to_be_visible()
                    card.get_by_text("修改历史",exact=False).click()
                    card.get_by_text("第 1 次",exact=False).click()
                    expect(card.get_by_text(FIELDS["next_step"],exact=True)).to_be_visible()
                page.close()
        finally:
            browser.close()
    asyncio.run(use_mcp(origin))
    assert server.RESEARCH_GRAPH.read() == graph_before, "Research graph must remain unchanged"
    print("1440px + 390px Graph UI, exact GET, persisted revision history, concurrent conflict, MCP recovery and append all passed")


def main(browser_path=None):
    with TemporaryDirectory() as scratch:
        old = server.RESEARCH_GRAPH
        server.RESEARCH_GRAPH = ResearchGraph(Path(scratch)/"graph.json",DEFAULTS)
        try:
            with ThreadingHTTPServer(("127.0.0.1",0), Handler) as http:
                t=threading.Thread(target=http.serve_forever,daemon=True)
                t.start()
                try:
                    run(f"http://127.0.0.1:{http.server_port}",Path(scratch),browser_path)
                finally:
                    http.shutdown()
                    t.join()
        finally:
            server.RESEARCH_GRAPH = old


if __name__=="__main__":
    import sys
    main(sys.argv[1] if len(sys.argv)>1 else None)
