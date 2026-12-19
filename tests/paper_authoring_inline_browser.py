"""Exercise direct-manuscript draft bridge through the real mounted engine."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

UI = Path(__file__).resolve().parents[1] / "workbench" / "ui"
PAGE = br"""<!doctype html><meta charset="utf-8"><button id="paper-author-open">Open</button>
<section id="paper-authoring" hidden></section><script src="/paper_authoring.js"></script><script>
const source='# Title\r\n\r\n## A\r\n\r\nAlpha\r\n\r\n## B\r\n\r\nBeta\r\n';
let ctx={paperId:'paper3',revisionId:'current',revisionSha:'a'.repeat(40),manuscriptSha256:'b'.repeat(64),
    manuscript:source,heading:'A',revisionLabel:'Draft',current:true};
const changes=[], toggles=[];
window.app=paperAuthoring.mount({slot:document.getElementById('paper-authoring'),trigger:document.getElementById('paper-author-open'),
    getContext:()=>ctx, onToggle:v=>toggles.push(v), onInlineStatus:i=>changes.push(i),
    renderMarkdown:(el,s)=>el.textContent=s,
    compareLines:(before,after)=>({before:[[1,before]],after:[[1,after]],beforeCount:1,afterCount:1})});
function records() {
  return Object.keys(localStorage).filter(k=>k.startsWith('memoryvla.paper-author.v1:'))
    .map(k=>JSON.parse(localStorage.getItem(k)));
}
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
    page=browser.new_page()
    errors, mutations=[], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: mutations.append(request.url) if request.method != "GET" else None)
    page.goto(base)
    assert page.evaluate(r"""async () => {
      const scope=paperAuthoring.identity(ctx);
      if (app.applyInline({before:source,after:source}).state!=='unavailable') return false;
      if (app.inlineText()!==source) return false;
      let release;
      await new Promise(ready=>navigator.locks.request('memoryvla.paper-author.v1:'+scope,()=>{
        ready();return new Promise(resolve=>release=resolve);
      }));
      window.release=release;
      const one=source.replace('Alpha','First');
      window.result=one.replace('Beta','Second');
      const a=app.applyInline({before:source,after:one,scope});
      const b=app.applyInline({before:one,after:result,scope});
      const stale=app.applyInline({before:source,after:one,scope});
      return a.state==='saving' && b.state==='saving' && stale.state==='conflict' &&
        records().length===0 && toggles.length===0 && !app.isOpen() && app.inlineText()===result;
    }""")
    page.evaluate("release()")
    page.wait_for_function("changes.at(-1)?.state==='saved'")
    assert page.evaluate("records().length===1 && records()[0].text===result && ctx.manuscript===source && toggles.length===0")
    assert page.evaluate("""() => app.openSection({heading:'A',path:['A']}) &&
      document.getElementById('paper-author-text').value.includes('First') &&
      app.applyInline({before:result,after:source}).state==='editor_open' && app.close({focus:false})""")
    page.reload()
    assert page.evaluate("app.inlineText()===source.replace('Alpha','First').replace('Beta','Second')")
    assert page.evaluate(r"""() => {
      const scope=paperAuthoring.identity(ctx);
      const old=app.inlineText();
      const put=Storage.prototype.setItem;
      window.restoreStorage=()=>Storage.prototype.setItem=put;
      Storage.prototype.setItem=()=>{throw new DOMException('quota','QuotaExceededError');};
      window.unsaved=old.replace('Second','Retained');
      return app.applyInline({before:old,after:unsaved,scope}).ok;
    }""")
    page.wait_for_function("changes.at(-1)?.state==='memory_only'")
    assert page.evaluate("app.inlineText()===unsaved && records().every(r=>!r.text.includes('Retained'))")
    assert page.evaluate("restoreStorage(); app.applyInline({before:unsaved,after:unsaved}).ok")
    page.wait_for_function("changes.at(-1)?.state==='saved' && records().some(r=>r.text.includes('Retained'))")
    assert page.evaluate(r"""() => {
      const scope=paperAuthoring.identity(ctx);
      const before=app.inlineText();
      ctx={...ctx,revisionId:'different',revisionSha:'c'.repeat(40),current:true};
      document.dispatchEvent(new CustomEvent('paper:context',{detail:ctx}));
      const current=app.inlineText();
      return current===source && app.applyInline({before:current,after:before,scope}).state==='unavailable' &&
        app.applyInline({before:current,after:'invalid\0'}).state==='invalid' &&
        records().length===1;
    }""")
    assert not errors and not mutations, (errors,mutations)


def main():
    with ThreadingHTTPServer(("127.0.0.1", 0),partial(Handler,directory=UI)) as server:
        worker=Thread(target=server.serve_forever,daemon=True)
        worker.start()
        try:
            with sync_playwright() as playwright:
                binary=os.environ.get("PAPER_TEST_CHROMIUM")
                args=["--no-sandbox","--disable-dev-shm-usage"]
                if binary: args.extend(["--single-process","--no-zygote","--in-process-gpu"])
                browser=playwright.chromium.launch(executable_path=binary,args=args)
                try: verify(browser,f"http://127.0.0.1:{server.server_port}")
                finally: browser.close()
        finally:
            server.shutdown()
            worker.join(timeout=4)
    print("Direct draft bridge: pending local lock, CAS, quota recovery, exact scope, and no remote mutations verified.")


if __name__=="__main__":
    main()
