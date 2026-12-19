"""Isolated browser author interaction and exact-byte recovery regression.

Run with Playwright Chromium, or set PAPER_TEST_CHROMIUM to an executable.
The reader integration is separately exercised by the paper journey test.
"""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1] / "workbench" / "ui"
PAGE = b"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="/paper_authoring.css">
<button type="button" id="paper-author-open">Open draft</button>
<section id="paper-authoring" hidden></section>
<script src="/paper_authoring.js"></script>
<script>
const source='# Title\\r\\n\\r\\n## A\\r\\n\\r\\nAlpha\\r\\n\\r\\n## B\\r\\n\\r\\nBeta\\r\\n';
const base={paperId:'paper3', revisionId:'current',revisionSha:'a'.repeat(40),
  manuscriptSha256:'b'.repeat(64),manuscript:source,heading:'A',revisionLabel:'Draft'};
const app=paperAuthoring.mount({slot:document.querySelector('#paper-authoring'),
  trigger:document.querySelector('#paper-author-open'),getContext:()=>base,
  renderMarkdown:(target,s)=>{const p=document.createElement('p');p.textContent=s;target.replaceChildren(p);},
  compareLines:(a,b)=>({before:[[1,a]],after:[[1,b]],beforeCount:1,afterCount:1})});
</script>"""


class Harness(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(PAGE)
        elif path in {"/paper_authoring.js", "/paper_authoring.css"}:
            super().do_GET()
        else:
            self.send_error(404)


def enter(page, base, first=False):
    page.goto(base, wait_until="domcontentloaded")
    page.locator("#paper-author-open").click()
    box = page.locator("#paper-author-text")
    expect(box).to_be_focused()
    if first:
        expect(box).to_have_value("## A\n\nAlpha")
    return box


def save(page, box, content):
    box.fill(content)
    expect(page.locator("#paper-author-status")).to_contain_text("已在此浏览器保存")


def rows(page):
    return page.evaluate("""Object.keys(localStorage).filter(k=>k.startsWith('memoryvla.paper-author.v1:'))
                            .map(k=>JSON.parse(localStorage.getItem(k)).text)""")


def verify(browser, base):
    context = browser.new_context(accept_downloads=True, viewport={"width": 1240, "height": 850})
    desktop = context.new_page()
    errors, remote = [], []
    desktop.on("pageerror", lambda e: errors.append(str(e)))
    desktop.on("request", lambda r: remote.append(r.url) if not r.url.startswith(base) else None)
    box = enter(desktop, base, first=True)
    save(desktop, box, "## A\n\nChanged **text**")
    desktop.locator("#paper-author-preview").click()
    expect(desktop.locator("#paper-author-rendered")).to_contain_text("Changed **text**")
    desktop.locator("#paper-author-diff").click()
    expect(desktop.locator("#paper-author-changes ins")).to_contain_text("Changed")
    with desktop.expect_download() as receipt:
        desktop.locator("#paper-author-advanced > summary").click()
        desktop.locator("#paper-author-download").click()
    expected = b"# Title\r\n\r\n## A\r\n\r\nChanged **text**\r\n\r\n## B\r\n\r\nBeta\r\n"
    assert receipt.value.path().read_bytes() == expected
    assert desktop.evaluate("base.manuscript") == "# Title\r\n\r\n## A\r\n\r\nAlpha\r\n\r\n## B\r\n\r\nBeta\r\n"
    desktop.locator("#paper-author-close").click()
    expect(desktop.locator("#paper-author-open")).to_be_focused()

    for cycle in range(10):
        box = enter(desktop, base)
        save(desktop, box, f"## A\n\nCycle {cycle}")
        assert len(rows(desktop)) == 1
    alternate = context.new_page()
    other = enter(alternate, base)
    save(desktop, box, "## A\n\nPrimary")
    save(alternate, other, "## A\n\nStale tab retained")
    observed = rows(alternate)
    assert len(observed) == 2 and any("Primary" in x for x in observed) and any("Stale tab retained" in x for x in observed), observed
    alternate.locator("#paper-author-advanced > summary").click()
    alternate.locator("#paper-author-recover summary").click()
    alternate.locator("#paper-author-restore").click()
    expect(other).to_have_value("## A\n\nPrimary")

    assert not errors, errors
    assert not remote, remote
    # External single-process Chromium builds may exit when their only browser
    # context is closed; use one context and a dedicated compact-width tab.
    desktop.evaluate("localStorage.clear()")
    mobile=context.new_page()
    mobile.set_viewport_size({"width":390,"height":844})
    touch=enter(mobile,base,first=True)
    assert mobile.evaluate("document.documentElement.scrollWidth <= innerWidth")
    mobile.evaluate("() => { Storage.prototype.setItem=()=>{throw new DOMException('quota','QuotaExceededError');}; }")
    touch.fill("## A\n\nRecoverable after storage failure")
    expect(mobile.locator("#paper-author-status")).to_contain_text("未能保存")
    with mobile.expect_download() as backup:
        mobile.locator("#paper-author-advanced > summary").click()
        mobile.locator("#paper-author-download").click()
    assert b"Recoverable after storage failure" in backup.value.path().read_bytes()
    assert not rows(mobile)
    context.close()


def main():
    server=ThreadingHTTPServer(("127.0.0.1",0),partial(Harness,directory=ROOT))
    worker=Thread(target=server.serve_forever,daemon=True)
    worker.start()
    try:
        with sync_playwright() as playwright:
            binary=os.environ.get("PAPER_TEST_CHROMIUM")
            flags=["--no-sandbox","--disable-dev-shm-usage"]
            if binary:
                flags.extend(["--single-process","--no-zygote","--in-process-gpu"])
            browser=playwright.chromium.launch(executable_path=binary,args=flags)
            try:
                verify(browser,f"http://127.0.0.1:{server.server_port}")
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        worker.join()
    print("Authoring browser: exact CRLF full export, scoped preview/diff, 10 restarts on one draft, stale-tab recovery, mobile storage-failure download passed")


if __name__=="__main__":
    main()
