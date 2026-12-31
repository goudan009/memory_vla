"""Exercise reading and commenting on an isolated Workbench shared draft."""
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import expect, sync_playwright

from paper_reader_browser import connect
from workbench import paper_manuscript
from workbench.api import server as api


DRAFT = """# 回归测试稿

> **英文题目**：🟡【待定：英文名称】
> 英文题目的第二行。

## I. Introduction

这里是**研究问题**与推导 $x^2$，🟡【待补：一组数据】。

- **背景**：一个章节点。
  - **子项**：核对术语。
  1. 第一项。
  2. 第二项。

### A. 小节

当前小节有一个表格。

| 指标 | 测量值 |
| --- | --- |
| 阶段 | **良好** |
"""


def make_handler(root, store):
    class Handler(api.Handler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path.startswith("/api/paper-manuscripts"):
                return paper_manuscript.handle(self, root, directory=store)
            if path == "/api/paper-traceability":
                return self._json({"papers": []})
            if path.startswith("/api/") and path != "/api/paper-revision-trash":
                return self._json({})
            return super().do_GET()

        def do_POST(self):
            return paper_manuscript.handle(self, root, write=True, directory=store)

    return Handler


def add_note(page, node, body, select=True):
    node.scroll_into_view_if_needed()
    if select:
        node.evaluate("""node=>{
            const range=document.createRange();
            range.selectNodeContents(node);
            const selection=window.getSelection();
            selection.removeAllRanges();
            selection.addRange(range);
        }""")
        page.locator("[data-paper-select-note]").click()
    else:
        node.click()
    page.locator("#paper-review-body").fill(body)
    with page.expect_response(lambda r: r.url.endswith("/comments") and r.request.method == "POST") as response:
        page.locator("#paper-review-compose [data-paper-save-note]").click()
    result = response.value
    assert result.ok, result.json()
    note = result.json()["comment"]
    return note["comment_id"], note["anchor_quote"]


def run(page, base):
    page.goto(base + "/workbench?section=paper")
    manuscript = page.locator("#manuscript")
    marks = manuscript.locator("mark.paper-intro-fill-in")
    expect(marks).to_have_count(2)
    expect(marks.first).to_have_css("background-color", "rgb(255, 242, 184)")
    expect(marks.first).to_have_text("【待定：英文名称】", use_inner_text=True)
    expect(manuscript.locator("ul > li > ul > li")).to_have_count(1)
    expect(manuscript.locator("ul > li > ol > li")).to_have_count(2)
    selection = "[data-paper-purpose-active]"
    for target in (
        manuscript.locator("p[data-paper-block]").first,
        manuscript.locator("[data-paper-note-text]").filter(has_text="核对术语"),
        manuscript.locator("blockquote p").first,
    ):
        target.click()
        expect(manuscript.locator(selection)).to_have_count(1)
        expect(target).to_have_attribute("data-paper-purpose-active", "1")
        expect(target).to_have_css("background-color", "rgb(232, 239, 249)")
        assert target.evaluate("node=>getComputedStyle(node,'::selection').backgroundColor") == "rgb(173, 194, 223)"
    expect(marks.first).to_have_css("background-color", "rgb(255, 242, 184)")

    ids = []
    opening, quote = add_note(page, manuscript.locator("blockquote > .paper-note-anchored-row > p").first, "题目批注")
    assert "**：" in quote and "\n> 英文题目的第二行" in quote
    ids.append(opening)
    listing, quote = add_note(page, manuscript.locator("[data-paper-note-text]").filter(has_text="核对术语"), "列表批注")
    assert quote == "子项**：核对术语。"
    ids.append(listing)
    abstract, quote = add_note(page, manuscript.locator("p[data-paper-block]").first, "带公式的批注")
    assert "$x^2$" in quote
    ids.append(abstract)
    table = manuscript.locator(".paper-note-tablebar")
    table.get_by_text("批注表格", exact=True).click()
    table.get_by_label("批注表格列").select_option("2")
    cell, quote = add_note(page, table.get_by_role("button", name="批注此格"), "单元格批注", False)
    assert quote == "良好"
    ids.append(cell)

    page.reload()
    expect(page.locator("#paper-review-notes")).to_be_visible()
    for comment_id in ids:
        card = page.locator(f'[data-paper-note-id="{comment_id}"]')
        expect(card.get_by_role("button", name="跳到原文")).to_be_enabled()
    page.locator(f'[data-paper-note-id="{cell}"]').get_by_role("button", name="跳到原文").click()
    expect(manuscript.locator("td.paper-note-target")).to_have_text("良好")

    page.locator("#paper-toc").get_by_role("link", name="A. 小节").click()
    page.get_by_role("button", name="编辑此节").click()
    dialog = page.get_by_role("dialog", name="共享工作稿")
    editor = dialog.locator("[data-shared-text]")
    expect(editor).to_be_focused()
    original = editor.input_value()
    assert original.startswith("### A. 小节")
    editor.fill(original.replace("当前小节", "更新后的小节"))
    dialog.locator("[data-shared-reason]").fill("验证回读")
    dialog.get_by_role("button", name="预览修改").click()
    dialog.get_by_role("button", name="确认提交").click()
    expect(dialog.locator("[data-shared-status]")).to_contain_text("提交并回读验证")
    dialog.get_by_role("button", name="关闭", exact=True).click()
    expect(manuscript).to_contain_text("更新后的小节")
    page.get_by_role("button", name="章节修订").click()
    expect(dialog.locator("[data-shared-history]")).to_contain_text("验证回读")

    held = []

    def delay_section(route):
        query = parse_qs(urlsplit(route.request.url).query)
        if json.loads(query.get("section", ["[]"])[0]) == ["I. Introduction"]:
            held.append(route)
        else:
            route.continue_()

    page.route("**/api/paper-manuscripts/content?*", delay_section)
    selector = dialog.locator("[data-shared-section]")
    with page.expect_request(lambda request: "/content?" in request.url):
        selector.select_option('["I. Introduction"]')
    expect(editor).to_be_disabled()
    selector.select_option('["I. Introduction","A. 小节"]')
    expect(editor).to_have_value(original.replace("当前小节", "更新后的小节"))
    with page.expect_response(lambda response: "section=%5B%22I.+Introduction%22%5D" in response.url):
        held[0].continue_()
    expect(editor).to_have_value(original.replace("当前小节", "更新后的小节"))
    page.unroute("**/api/paper-manuscripts/content?*", delay_section)
    dialog.get_by_role("button", name="关闭", exact=True).click()

    listings = []

    def delay_first_listing(route):
        if listings:
            route.continue_()
        else:
            listings.append(route)

    page.route("**/api/paper-manuscripts", delay_first_listing)
    toc = page.locator("#paper-toc")
    toc.get_by_role("link", name="I. Introduction").click()
    with page.expect_request(lambda request: request.url.endswith("/api/paper-manuscripts")):
        page.get_by_role("button", name="编辑此节").click()
    expect(editor).to_be_disabled()
    dialog.get_by_role("button", name="关闭", exact=True).click()
    toc.get_by_role("link", name="A. 小节").click()
    page.get_by_role("button", name="编辑此节").click()
    expect(editor).to_have_value(original.replace("当前小节", "更新后的小节"))
    with page.expect_response(lambda response: response.url.endswith("/api/paper-manuscripts")):
        listings[0].continue_()
    expect(editor).to_have_value(original.replace("当前小节", "更新后的小节"))


def main():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        manifest = root / "paper/traceability/manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({"schema": "paper-traceability-v1", "papers": []}))
        store = root / "state"
        draft = dict(paper_id="test-draft", title="回归测试稿", text=DRAFT)
        preview = paper_manuscript._create(root, store, draft)
        paper_manuscript._create(root, store, dict(draft, preview=False, preview_sha256=preview["preview_sha256"]))
        with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(root, store)) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            try:
                with sync_playwright() as playwright:
                    with connect(playwright) as browser:
                        run(browser.new_page(viewport={"width": 1440, "height": 900}), f"http://127.0.0.1:{server.server_port}")
            finally:
                server.shutdown()
    print("PASS: shared draft highlights, nested lists, persisted notes, section editing and history")


if __name__ == "__main__":
    main()
