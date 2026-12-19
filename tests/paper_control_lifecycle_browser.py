"""Isolated actual workbench entry and frozen registry; no production writes or AI requests."""
import argparse
import json
import tempfile
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from playwright.sync_api import expect, sync_playwright
from paper_reader_browser import ReaderHarness, connect


def check(base, width, baseline, browser):
    mobile = width < 731
    page = browser.new_page(viewport={"width": width, "height": 844 if mobile else 950},
                            device_scale_factor=1, has_touch=mobile, is_mobile=mobile)
    page.set_default_timeout(8000)
    errors, writes = [], []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("request", lambda r: writes.append(r.url) if r.method not in {"HEAD","GET"} else None)
    page.goto(base + "/workbench?section=paper&paper=paper3", wait_until="domcontentloaded")
    article = page.locator("#manuscript")
    expect(article).to_be_visible()
    assert page.locator("[data-paper-reader]").get_attribute("data-paper-embedded") == "true"
    mode = lambda name: page.locator('[data-reader-mode="%s"]' % name)
    author = page.locator("#paper-author-open")
    def source():
        author.click()
        page.locator("#paper-source-open").click()
    notes = page.locator("#paper-review-notes")
    observations = {}
    populated = page.locator("#paper-revision option").count() > 1
    banner = page.locator("#paper-revision-status")
    if populated:
        mode("revision").click()
        expect(banner).to_be_visible()
        expect(banner).not_to_contain_text("正在核对")
    else:
        expect(mode("revision")).to_be_visible()
    source()
    observations["writing_toggle"] = author.inner_text().strip()
    page.locator("#paper-author-close").click()
    observations["restored_revision_status"] = banner.is_visible() if populated else None
    if populated:
        mode("read").click()
    # No external upload: produce a real exact-base backup from this isolated browser's editor.
    source()
    page.locator("#paper-author-advanced > summary").click()
    with page.expect_download() as dl:
        page.get_by_role("button",name="导出备份",exact=True).click()
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp, "backup.json")
        dl.value.save_as(path)
        assert json.loads(path.read_text())["base"]["paper_id"] == "paper3"
        page.locator("#paper-authoring input[type=file]").set_input_files(str(path))
        apply = page.get_by_role("button",name="确认载入",exact=True)
        expect(apply).to_be_visible()
        page.locator("#paper-author-close").click()
        source()
        observations["backup_confirmation_leaked"] = apply.is_visible()
        page.locator("#paper-author-close").click()
    # Create an actual scoped paragraph annotation, then try the same control from compare.
    add = page.locator("#manuscript [data-paper-add-note]").first
    if mobile and not baseline: article.locator("p[data-paper-block]").first.click()
    if mobile or baseline: page.locator("#paper-notes-toggle").click()
    else: notes.get_by_role("button",name="批注",exact=True).click()
    if mobile and not baseline: notes.get_by_role("button",name="＋ 批注本段",exact=True).click()
    else: add.click()
    body = page.locator("#paper-review-body")
    body.fill("隔离回归：核对该段原文与对照，不发送到 AI。")
    page.locator("[data-paper-save-note]").click()
    jump = notes.locator("[data-paper-jump-note]").first
    expect(jump).to_be_visible()
    if mobile or baseline: page.locator("#close-paper-notes").click()
    if populated:
        mode("compare").click()
        expect(article).to_be_hidden()
    if mobile or baseline: page.locator("#paper-notes-toggle").click()
    else: notes.get_by_role("button",name="批注",exact=True).click()
    jump.click()
    observations["jump_reveals_body"] = article.is_visible()
    observations["jump_target_focused"] = page.evaluate("!!document.activeElement?.closest('#manuscript')")
    observations["mobile_dock_dismissed"] = not notes.is_visible()
    if not baseline:
        assert observations["writing_toggle"] == "改稿", observations
        assert not populated or observations["restored_revision_status"], observations
        assert not observations["backup_confirmation_leaked"], observations
        assert observations["jump_reveals_body"] and observations["jump_target_focused"], observations
        assert not mobile or observations["mobile_dock_dismissed"], observations
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+2")
        if mobile and notes.is_visible(): page.locator("#close-paper-notes").click()
        source()
        if page.locator("#paper-author-advanced").get_attribute("open") is None:
            page.locator("#paper-author-advanced > summary").click()
        start=page.locator("#paper-author-candidate")
        expect(start).to_be_disabled()
        field=page.locator("#paper-author-text")
        edited=field.input_value()+"\n隔离候选核对：只保存在这个测试浏览器。"
        field.fill(edited)
        start.click()
        dialog=page.locator("#paper-candidate-dialog")
        expect(dialog).to_be_visible()
        expect(dialog.locator("#paper-candidate-comparison")).to_contain_text("隔离候选核对")
        expect(dialog.locator("#paper-candidate-confirm")).to_be_disabled()
        dialog.locator("#paper-candidate-close").click()
        expect(start).to_be_focused()
        assert field.input_value()==edited
        start.click()
        reason=dialog.locator("#paper-candidate-reason")
        reason.fill("隔离审阅：只接受当前稿件的写作改动。")
        confirm=dialog.locator("#paper-candidate-confirm")
        expect(confirm).to_be_enabled()
        confirm.click()
        expect(dialog.locator("#paper-candidate-ledger")).to_contain_text("本地写稿.md")
        dialog.locator("#paper-candidate-close").click()
        assert field.input_value()==edited
        observations["candidate_without_file_roundtrip"]=True
    assert not errors and not writes, (errors,writes)
    print(width, json.dumps(observations, ensure_ascii=False), flush=True)
    page.close()


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true",help="Report the observed behavior without requiring the fixes.")
    opts=parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1",0),ReaderHarness) as http:
        Thread(target=http.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as pw:
                for width in (1440,390):
                    browser=connect(pw)
                    try: check(f"http://127.0.0.1:{http.server_port}",width,opts.baseline,browser)
                    finally: browser.close()
        finally: http.shutdown()
