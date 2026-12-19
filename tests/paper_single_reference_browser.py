"""Validate the one published Paper snapshot and retention of local review state.

Run from an exact checkout with PYTHONPATH=.:src:tests and optionally
PAPER_TEST_CHROMIUM. Serves the real Handler on a private loopback address;
temporary manuscript registry and browser stores only, no network writes.
"""
import hashlib
import json
import re
import subprocess
import tempfile
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlencode, urlsplit
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright

from paper_reader_browser import PAPER_PATH, ReaderHarness, body, connect, status
from workbench.api import server
from workbench.paper_plan_review import BASE as PLAN, definitions

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = Path("paper/traceability/manifest.json")
PRIOR = "02d7bae6e41f774a5fc2afa2388508ed0557353d"
RENAMED = "75f9857328888074b00cf21ae738a779ac347c54"
RETIRED = {"p3-v03", "p3-v04"}
NAME = "paper1-ref001"
DRAFT = "隔离验收草稿：改名后仍可恢复。"
NOTE = "隔离验收批注：改名后保留定位。"


class Harness(ReaderHarness):
    def do_GET(self):
        if urlsplit(self.path).path == PLAN:
            return server.Handler.do_GET(self)
        return super().do_GET()

    def do_POST(self):
        self._json({"error": "no writes in this fixture"}, 403)


def check(base, browser, width, registry, previous, final, scope):
    mobile = width == 390
    page = browser.new_page(viewport={"width": width, "height": 900}, has_touch=mobile, is_mobile=mobile)
    errors, writes = [], []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("request", lambda r: writes.append(r.url) if r.method not in {"GET", "HEAD"} else None)
    registry.write_bytes(previous)
    url = base + "/workbench?section=paper&paper=paper3"
    page.goto(url, wait_until="domcontentloaded")
    article = page.locator("#manuscript")
    expect(article).to_be_visible()
    expect(page.locator("#paper-kicker")).to_have_text("Paper V0.5")
    assert page.locator("#paper-revision option").count() == 3
    page.locator("#paper-notes-toggle").click()
    article.locator("[data-paper-add-note]").first.click()
    page.locator("#paper-review-body").fill(NOTE)
    page.locator("[data-paper-save-note]").click()
    rail = page.locator("#paper-review-notes")
    expect(rail).to_contain_text(NOTE)
    page.locator("#close-paper-notes").click()
    page.locator("#paper-author-open").click()
    editor = page.locator("#paper-author-text")
    editor.fill(editor.input_value() + "\n" + DRAFT)
    expect(page.locator("#paper-author-status")).to_contain_text("已在此浏览器保存")
    page.locator("#paper-author-candidate").click()
    page.locator("#paper-candidate-reason").fill("本机写稿更名回归")
    page.locator("#paper-candidate-confirm").click()
    expect(page.locator("#paper-candidate-ledger")).to_contain_text("本机写稿更名回归")
    page.locator("#paper-candidate-close").click()
    page.locator("#paper-author-close").click()

    registry.write_bytes(final)
    page.reload(wait_until="domcontentloaded")
    expect(article).to_be_visible()
    expect(page.locator("#paper-kicker")).to_have_text(NAME)
    revision = page.locator("#paper-revision")
    expect(revision).to_have_value(scope["revision_id"])
    expect(revision).to_be_disabled()
    expect(revision.locator("option")).to_have_count(1)
    expect(page.locator(".reader-modes")).to_be_hidden()
    expect(page.locator("#paper-original")).to_have_attribute(
        "href", "https://github.com/goudan009/memory_vla/blob/" + scope["paper_revision"] + "/paper/drafts/paper_3.md")
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+2")
    page.locator("#paper-notes-toggle").click()
    expect(rail).to_contain_text(NOTE)
    expect(rail.get_by_role("button", name="跳到原文")).to_be_enabled()
    page.locator("#close-paper-notes").click()
    page.locator("#paper-author-open").click()
    expect(editor).to_have_value(re.compile(re.escape(DRAFT)))
    page.locator("#paper-author-close").click()
    page.locator("#paper-candidate-open").click()
    page.locator("#paper-candidate-ledger-tab").click()
    expect(page.locator("#paper-candidate-ledger")).to_contain_text("本机写稿更名回归")
    page.locator("#paper-candidate-close").click()
    page.locator("#paper-plan-toggle").click()
    expect(page.locator("#paper-plan-review [data-plan-id]")).to_have_count(5)
    page.locator("#paper-plan-close").click()
    for retired in RETIRED:
        page.goto(url + "&revision=" + retired + "#paper-claim-P3-E0", wait_until="domcontentloaded")
        expect(page.locator("#paper-status")).to_contain_text("未登记")
        expect(article).to_be_hidden()
    page.locator("#paper-status").get_by_role("button", name="打开当前登记稿").click()
    expect(page.locator("#paper-kicker")).to_have_text(NAME)
    expect(article).to_be_visible()
    assert not errors and not writes, (errors, writes)
    page.close()
    print(f"PASS {width}px: paper1-ref001 only, no old routes, existing draft/notes/decision retained, five plans", flush=True)


def main():
    previous = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{PRIOR}:{REGISTRY}"])
    # Pure rename is a historical regression, not a contract for a later rewrite.
    final = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{RENAMED}:{REGISTRY}"])
    before, after = (next(p for p in json.loads(raw)["papers"] if p["paper_id"] == "paper3")
                     for raw in (previous, final))
    scope = {k: after[k] for k in ("paper_id", "paper_revision", "manuscript_sha256")}
    scope["revision_id"] = after["current_revision"]["id"]
    assert scope["revision_id"] == before["current_revision"]["id"]
    assert after["manuscript_sha256"] == before["manuscript_sha256"]
    assert after["paper_revision"] == before["paper_revision"]
    source = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{RENAMED}:{after['manuscript']}"])
    assert hashlib.sha256(source).hexdigest() == after["manuscript_sha256"]
    assert after["future_plans"] == before["future_plans"]
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        registry = root / REGISTRY
        registry.parent.mkdir(parents=True)
        draft = root / after["manuscript"]
        draft.parent.mkdir(parents=True)
        draft.write_bytes(source)
        registry.write_bytes(previous)
        a = definitions(root, scope)
        registry.write_bytes(final)
        b = definitions(root, scope)
        assert a == b and len(b) == 5, "existing plan receipts would no longer match"
        with (patch.object(server, "PROJECT_ROOT", root),
              patch.object(Harness, "paper_plan_state_dir", root / "review-state", create=True),
              ThreadingHTTPServer(("127.0.0.1", 0), Harness) as http):
            Thread(target=http.serve_forever, daemon=True).start()
            base = "http://127.0.0.1:" + str(http.server_port)
            try:
                for retired in RETIRED:
                    assert status(base + PAPER_PATH + "?draft=paper3&revision=" + retired) == 404
                    assert status(base + PAPER_PATH + "?view=compare&paper=paper3&from=" + retired +
                                  "&to=" + scope["revision_id"]) == 404
                    prior = next(row for row in before["historical_revisions"] if row["id"] == retired)
                    assert status(base + PAPER_PATH + "?" + urlencode(dict(view="evidence", paper="paper3",
                        claim="P3-E0", revision=retired, paper_commit=prior["revision"]))) == 409
                    assert status(base + PLAN + "?" + urlencode(dict(scope, revision_id=retired,
                        paper_revision=prior["revision"], manuscript_sha256=prior["sha256"]))) == 409
                snap = json.loads(body(base + PAPER_PATH + "?draft=paper3"))["manuscript"]
                assert snap["text"].encode() == source and snap["label"] == NAME
                with sync_playwright() as pw:
                    for width in (1440, 390):
                        browser = connect(pw)
                        try:
                            check(base, browser, width, registry, previous, final, scope)
                        finally:
                            browser.close()
            finally:
                http.shutdown()


if __name__ == "__main__":
    main()
