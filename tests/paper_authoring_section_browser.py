"""Browser acceptance for switching exact source sections on one local working draft."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

UI = Path(__file__).resolve().parents[1] / "workbench" / "ui"
PAGE = br"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="/paper_authoring.css"><button id="paper-author-open">Open</button>
<section id="paper-authoring" hidden></section>
<script src="/paper_authoring.js"></script><script>
const source='# Title\r\n\r\n## A\r\n\r\n### Common\r\n\r\nAlpha\r\n\r\n## B\r\n\r\n### Common\r\n\r\nBeta\r\n';
const base={paperId:'paper3',revisionId:'current',revisionSha:'a'.repeat(40),manuscriptSha256:'b'.repeat(64),
    manuscript:source,heading:'A',revisionLabel:'Draft',current:true};
const scopes=[], modes=[];
window.app=paperAuthoring.mount({slot:document.getElementById('paper-authoring'),trigger:document.getElementById('paper-author-open'),
    getContext:()=>base, onScope:s=>scopes.push(s), onView:v=>modes.push(v),
    renderMarkdown:(el,s)=>el.textContent=s,
    compareLines:(a,b)=>({before:[[1,a]],after:[[1,b]],beforeCount:1,afterCount:1})});
</script>"""


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        if urlsplit(self.path).path != "/":
            return super().do_GET()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(PAGE)


def verify(browser, base):
    page = browser.new_page(viewport={"width": 390, "height": 844})
    errors, mutations = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: mutations.append(request.url) if request.method != "GET" else None)
    page.goto(base)
    box = page.locator("#paper-author-text")
    assert not page.evaluate("app.openSection({heading:'Common'})")
    assert not page.evaluate("app.openSection({heading:'Common',path:['Missing','Common']})")
    assert page.evaluate("app.openSection({heading:'Common',path:['B','Common']},{focus:false})")
    expect(box).to_have_value("## B\n\n### Common\n\nBeta\n")
    assert not page.evaluate("document.activeElement.id==='paper-author-text'")
    expect(page.locator("#paper-author-save")).to_be_disabled()
    box.fill("## B\n\n### Common\n\nEdited Beta\n")
    expect(page.locator("#paper-author-status")).to_contain_text("已在此浏览器保存")
    page.locator("#paper-author-save").click()
    expect(page.locator("#paper-author-status")).to_contain_text("已在此浏览器保存")
    assert page.evaluate("app.openSection({heading:'A',path:['A']},{view:'edit'})")
    expect(box).to_have_value("## A\n\n### Common\n\nAlpha")
    box.fill("## A\n\n### Common\n\nEdited Alpha")
    expect(page.locator("#paper-author-status")).to_contain_text("已在此浏览器保存")
    assert page.evaluate("app.openSection({heading:'B',path:['B']},{view:'diff'})")
    expect(page.locator("#paper-authoring")).to_have_attribute("data-paper-author-view", "diff")
    expect(page.locator("#paper-author-changes")).to_contain_text("「B」对冻结基准")
    expect(page.locator("#paper-author-changes ins")).to_contain_text("Edited Beta")
    expect(page.locator("#paper-author-changes ins")).not_to_contain_text("Edited Alpha")
    page.locator("#paper-author-chapter").select_option(label="1 · A")
    assert page.evaluate("scopes.at(-1).path.join('/')==='A' && modes.at(-1)==='diff'")
    assert page.evaluate("app.setView('edit')")
    expect(box).to_have_value("## A\n\n### Common\n\nEdited Alpha")
    box.fill("## Renamed\n\n### Common\n\nEdited Alpha")
    expect(page.locator("#paper-author-status")).to_contain_text("已在此浏览器保存")
    assert not page.evaluate("app.openSection({heading:'A',path:['A']})")
    expect(page.locator("#paper-author-status")).to_contain_text("无法唯一定位")
    expect(box).to_have_value("## Renamed\n\n### Common\n\nEdited Alpha")
    assert page.evaluate(r"""() => {
        const items=Object.keys(localStorage).filter(k=>k.startsWith('memoryvla.paper-author.v1:'));
        const draft=JSON.parse(localStorage.getItem(items[0])).text;
        return items.length===1 && draft.includes('Edited Alpha\r\n\r\n## B') &&
          draft.includes('Edited Beta\r\n') && !base.manuscript.includes('Edited') &&
          document.documentElement.scrollWidth <= innerWidth;
    }""")
    assert not errors and not mutations, (errors, mutations)


def main():
    with ThreadingHTTPServer(("127.0.0.1", 0),partial(Handler,directory=UI)) as server:
        worker=Thread(target=server.serve_forever,daemon=True)
        worker.start()
        try:
            with sync_playwright() as playwright:
                binary=os.environ.get("PAPER_TEST_CHROMIUM")
                args=["--no-sandbox","--disable-dev-shm-usage"]
                if binary:
                    args += ["--single-process","--no-zygote","--in-process-gpu"]
                browser=playwright.chromium.launch(executable_path=binary,args=args)
                try:
                    verify(browser,f"http://127.0.0.1:{server.server_port}")
                finally:
                    browser.close()
        finally:
            server.shutdown()
            worker.join(timeout=4)
    print("Exact source section entry, local save, scoped diff, renamed-heading guard, and mobile verified.")


if __name__=="__main__":
    main()
