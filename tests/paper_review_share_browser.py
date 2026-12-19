"""Local Chromium interaction test for the explicit share dialog.

The protocol responses and notes in this test are synthetic; no deployment,
manuscript write, external AI, or out-of-process service is used.
"""
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright

from paper_reader_browser import connect

ASSET = Path(__file__).resolve().parents[1] / "workbench/ui/paper_review_handoff.js"
TEMP_CODE = "claim_" + "A" * 43
TEMP_REVOKE = "revoke_" + "B" * 43
PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8">
<script src="/paper_review_handoff.js"></script><body>
<button id="open" type="button">交给 AI</button>
<script>
const time='2026-12-19T04:45:01.000Z', revisionSha='b'.repeat(40);
const ctx={paperId:'example-paper',revisionId:'example-r04',revisionSha,current:true};
const note=(id,body)=>({id,body,paperId:ctx.paperId,revisionId:ctx.revisionId,revisionSha,
  headingId:'sec-1',heading:'示例摘要',paragraphId:'paper-block-2',quote:'选中示例',start:0,end:4,
  prefix:'',suffix:'',updatedAt:time,status:'pending',anchorState:'exact'});
const notes=[note('chosen','只共享这条'),note('private','不得提交此未选记录')];
window.paperReaderContext=()=>ctx;
document.getElementById('open').onclick=()=>paperReviewHandoff.openDialog(ctx,notes,{
  selectedIds:['chosen'],
  comparison:{from:{id:'example-r03',sha:'a'.repeat(40)},to:{id:ctx.revisionId,sha:revisionSha}}
});
</script></body></html>""".encode("utf-8")


class TestServer(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            value, media = PAGE, "text/html"
        elif self.path == "/paper_review_handoff.js":
            value, media = ASSET.read_bytes(), "text/javascript"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", media+"; charset=utf-8")
        self.send_header("Content-Length", str(len(value)))
        self.end_headers()
        self.wfile.write(value)

    def log_message(self, fmt, *args):
        pass


def main():
    with ThreadingHTTPServer(("127.0.0.1", 0), TestServer) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with sync_playwright() as pw:
                browser = connect(pw)
                try:
                    run(browser.new_page(viewport={"width":390, "height":760}), base)
                finally:
                    browser.close()
        finally:
            server.shutdown()
    print("PASS: explicit AI sharing dialog, scope and optional comparison, code isolation and revocation")


def run(page, base):
    calls = []

    def synthetic(route):
        req = route.request
        calls.append((req.url, req.method, req.headers, req.post_data_json))
        if req.url.endswith("/create"):
            expires = (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(timespec="seconds")
            route.fulfill(status=201, json=dict(claim_token=TEMP_CODE, revoke_token=TEMP_REVOKE,
                         expires_at=expires, note_count=1))
        else:
            route.fulfill(status=200, json={"state":"revoked"})

    page.route("**/api/paper-review-handoff/*", synthetic)
    page.goto(base+"/")
    page.get_by_role("button",name="交给 AI").click()
    dialog = page.get_by_role("dialog", name="把选中的批注交给 AI")
    expect(dialog).to_be_visible()
    assert not calls, "Opening the dialog shared material before approval"
    expect(dialog.get_by_text("不会上传其他批注",exact=False)).to_be_visible()
    expect(dialog.locator("[data-paper-handoff-option=chosen]")).to_be_checked()
    expect(dialog.locator("[data-paper-handoff-option=private]")).not_to_be_checked()
    expect(dialog.locator("[data-paper-handoff-include-compare]")).not_to_be_checked()
    expect(dialog.locator("[data-paper-handoff-code]")).to_have_count(0)
    assert page.locator("dialog").evaluate("(e) => e.scrollWidth <= e.clientWidth + 2")
    dialog.locator("[data-paper-handoff-submit]").click()
    expect(dialog.locator("[data-paper-handoff-code]")).to_have_value(TEMP_CODE)
    assert len(calls) == 1
    url, method, headers, body = calls[0]
    assert url.endswith("/create") and "?" not in url and method == "POST"
    assert headers.get("x-memoryvla-paper-intent") == "handoff-create"
    assert [n["comment_id"] for n in body["comments"]] == ["chosen"]
    assert "comparison" not in body and "不得提交" not in json.dumps(body, ensure_ascii=False)
    assert TEMP_CODE not in page.url and TEMP_REVOKE not in page.url
    assert page.evaluate("Object.keys(localStorage)") == []
    assert page.evaluate("Object.keys(sessionStorage)") == []
    expect(dialog.get_by_text(TEMP_REVOKE,exact=False)).to_have_count(0)
    dialog.locator("[data-paper-handoff-revoke]").click()
    expect(dialog.get_by_text("交接已撤销。")).to_be_visible()
    expect(dialog.locator("[data-paper-handoff-code]")).to_have_count(0)
    url, method, headers, body = calls[1]
    assert url.endswith("/revoke") and "?" not in url and method == "POST"
    assert headers.get("authorization") == "Bearer "+TEMP_REVOKE and body == {}
    dialog.locator("[data-paper-handoff-close]").click()
    expect(dialog).to_have_count(0)
    expect(page.locator("#open")).to_be_focused()

    page.locator("#open").click()
    dialog.locator("[data-paper-handoff-include-compare]").check()
    dialog.locator("[data-paper-handoff-submit]").click()
    expect(dialog.locator("[data-paper-handoff-code]")).to_have_value(TEMP_CODE)
    assert calls[-1][3]["comparison"]["from"]["id"]=="example-r03"
    assert calls[-1][3]["comparison"]["to"]["id"]=="example-r04"
    dialog.locator("[data-paper-handoff-close]").click()
    expect(dialog).to_have_count(0)
    assert len(calls) == 3, "Dismissal automatically made a request"
    assert page.evaluate("Object.keys(localStorage)") == []


if __name__ == "__main__":
    main()
