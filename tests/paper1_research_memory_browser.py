"""Actual isolated Workbench graph + HTTP browser check for the paper1 memory."""
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import os

import httpx
from playwright.sync_api import expect, sync_playwright

from research_line_memory_browser import DEFAULTS, Handler
from test_paper1_research_memory import CURRENT, TOPIC
from workbench.api import server
from workbench.experiments.research_graph import ResearchGraph
from workbench.experiments.research_line_memory import append, read

LEGACY = "rg-v00-lr-values"


def run(origin, graph, scratch):
    graph.save(dict(graph.read(), items=[*graph.read()["items"], TOPIC]))
    topic = TOPIC["id"]
    url = origin + "/api/research-line-memory?line=" + topic
    with httpx.Client(trust_env=False) as client:
        assert client.get(url).json()["revision"] == 0
        assert not (scratch / "research_line_memory.sqlite3").exists()
        payload = dict(line=topic, expected_revision=0, expected_scope="b1k2026",
                       expected_kind="topic", memory=CURRENT)
        good = client.post(url, json=payload)
        assert good.status_code == 200, good.text
        assert good.json()["line"]["parent"] == TOPIC["parent"]
    legacy = dict(objective="旧线保持原样", verified="旧证据原文", hypotheses="",
                  next_step="旧线下一步", sources="")
    append(graph, dict(line=LEGACY, expected_revision=0, expected_scope="b1k2026",
                       expected_kind="scheme", memory=legacy))

    with sync_playwright() as api:
        browser = api.chromium.launch(
            executable_path=os.environ.get("CHROMIUM_PATH", "/usr/bin/chromium"),
            args=["--no-sandbox", "--disable-gpu"])
        try:
            for width in (1440, 390):
                page = browser.new_page(viewport={"width":width, "height":900})
                page.goto(origin + "/workbench?section=experiment&view=graph&benchmark=b1k2026")
                node = page.locator(f'[data-rg-node="{topic}"]')
                expect(node).to_have_count(1, timeout=18000)
                assert node.get_attribute("data-rg-parent") == '["research","b1k2026"]'
                if width == 1440:
                    for zone in ("engineering", "history", "archive"):
                        page.locator(f'[data-experiment-kind="{zone}"]').click()
                        expect(node).to_have_count(0)
                    for zone in ("all", "research"):
                        page.locator(f'[data-experiment-kind="{zone}"]').click()
                        expect(node).to_have_count(1)
                        assert node.get_attribute("data-rg-parent") == '["research","b1k2026"]'
                page.locator('.rg-zoom [data-cmd="fit"]').click()
                node.click(force=True)
                panel = page.locator(f'[data-line="{topic}"].rg-paper-memory')
                expect(panel.get_by_text("AI 在研究什么",exact=True)).to_be_visible()
                expect(panel.get_by_text("怎么跑",exact=True)).to_be_visible()
                expect(panel.get_by_text("Agent 进展",exact=True)).to_be_visible()
                expect(panel.locator(".rg-paper-memory-current ol li")).to_have_count(3)
                expect(panel.locator(".rg-paper-agent-list li")).to_have_count(6)
                expect(panel.get_by_text("旧证据原文",exact=True)).to_have_count(0)
                expect(page.get_by_role("link",name="Agent 历史")).to_have_count(0)
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
                if width == 1440:
                    panel.get_by_role("button",name="更新记忆").click()
                    addition = "只核同动作正控，不提前排训练。"
                    panel.get_by_label("怎么跑",exact=True).fill(addition)
                    panel.get_by_role("button",name="保存本次更新").click()
                    expect(panel.get_by_text(addition,exact=True)).to_be_visible()
                    expect(panel.locator("details").filter(has_text="修改历史").first).not_to_have_attribute("open","")
                    stored = read(graph,topic)
                    assert stored["revision"] == 2 and stored["history"][0]["next_step"] == CURRENT["next_step"]
                    assert read(graph,LEGACY)["current"]["verified"] == "旧证据原文"
                    # Restore the current summary for the mobile read; preserve
                    # the temporary edited version through existing history.
                    append(graph, dict(payload, expected_revision=2))
                    page.locator('[data-depth="1"]').click()
                    page.locator('.rg-zoom [data-cmd="fit"]').click()
                    old = page.locator(f'[data-rg-node="{LEGACY}"]')
                    expect(old).to_have_count(1)
                    old.click(force=True)
                    expect(page.locator(".rg-paper-memory")).to_have_count(0)
                    old_panel = page.locator(f'[data-line="{LEGACY}"]')
                    old_panel.locator(":scope > summary").click()
                    expect(old_panel.get_by_text("旧证据原文",exact=True)).to_be_visible()
                page.close()
        finally:
            browser.close()


def main():
    with TemporaryDirectory() as temp:
        scratch = Path(temp)
        old = server.RESEARCH_GRAPH
        graph = server.RESEARCH_GRAPH = ResearchGraph(scratch / "graph.json",DEFAULTS)
        try:
            with ThreadingHTTPServer(("127.0.0.1",0),Handler) as http:
                thread=Thread(target=http.serve_forever,daemon=True)
                thread.start()
                try:
                    run(f"http://127.0.0.1:{http.server_port}",graph,scratch)
                finally:
                    http.shutdown()
                    thread.join()
        finally:
            server.RESEARCH_GRAPH = old
    print("1440px/390px Workbench graph entry, current summary, saved revision, legacy isolation passed")


if __name__ == "__main__":
    main()
