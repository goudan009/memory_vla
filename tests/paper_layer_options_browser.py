"""Run with PYTHONPATH=.:src:tests, using the real Handler and synthetic drafts."""
from base64 import urlsafe_b64encode
from gzip import compress
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright
from paper_plan_review_browser import fixture
from paper_reader_browser import connect
from paper_workbench_journey_browser import forbid_other_origins

FROZEN="/workbench?section=paper&paper=paper3&revision=paper1-ref001"
LOCAL_PREFIX="memoryvla:writing-options:v1:"


def data(scope):
    out=dict(scope,schema_version=1,section="引言",batch_id="synthetic-four-layer-test")
    out["variants"]=[
        dict(id=letter,title="合成 "+letter,summary="仅用于测试",
             body="\n\n".join(f"{letter} 层 {i}，合成原文。" for i in range(1,5)))
        for letter in "ABCDE"
    ]
    return out


def link(base,pack,prefix="g"):
    raw=json.dumps(pack,ensure_ascii=False,separators=(",",":")).encode()
    if prefix=="g":
        raw=compress(raw,mtime=0)
    return base+FROZEN+"#intro-pack="+prefix+"."+urlsafe_b64encode(raw).decode().rstrip("=")


def scrubbed(p):
    assert not urlsplit(p.url).fragment.startswith('intro-pack=')
    assert "#intro-pack=" not in (p.locator("#page-tab-paper").get_attribute("href") or "")
    assert p.evaluate("!JSON.stringify(history.state).includes('intro-pack=')")


def check(browser, base, scope, width):
    context=browser.new_context(viewport={"width":width,"height":844}, is_mobile=width==390,has_touch=width==390)
    forbid_other_origins(context,base);p=context.new_page()
    errors=[];writes=[];paths=[]
    p.on("pageerror",lambda e: errors.append(str(e)))
    p.on("request",lambda r: (paths.append(r.url),writes.append(r.url) if r.method not in ("GET","HEAD") else None))
    good=data(scope);bad=dict(good,paper_revision="a"*40)
    dialog=p.locator("#paper-options-dialog");s=p.locator("#popt-status")
    p.goto(link(base,bad,"r"),wait_until="domcontentloaded")
    expect(s).to_contain_text("不匹配");scrubbed(p)
    assert p.evaluate("(pref)=>!Object.keys(localStorage).some(k=>k.startsWith(pref))",LOCAL_PREFIX)
    p.goto(base+FROZEN,wait_until="domcontentloaded")
    paper=p.locator("#manuscript")
    expect(paper).to_be_visible();before=paper.inner_text()
    # Pre-existing file imports and review preferences survive a private re-open.
    p.locator("#paper-options-open").click()
    p.locator("#popt-file").set_input_files(dict(name="prior.json",mimeType="application/json",
        buffer=json.dumps({k:v for k,v in good.items() if k!="paper_revision"}).encode()))
    expect(p.locator("#popt-left option")).to_have_count(5)
    p.locator("#popt-left").select_option("E");p.locator("#popt-note").fill("原来的整体偏好")
    p.locator("#popt-choose-left").click()
    p.locator("#popt-close").click()
    # Same-document hash navigation (no hard refresh).
    p.evaluate("(href)=>location.assign(href)",link(base,good))
    expect(dialog).to_be_visible()
    expect(p.locator("#popt-layer-heading")).to_contain_text("场景与价值")
    scrubbed(p)
    expect(p.locator("#popt-note")).to_have_value("原来的整体偏好")
    expect(p.locator("#popt-selection")).to_contain_text("E")
    expect(p.locator("#popt-layer-grid article")).to_have_count(5)
    p.locator("#popt-filter").get_by_label("B",exact=True).uncheck()
    expect(p.locator("#popt-layer-grid article")).to_have_count(4)
    p.locator('#popt-layer-grid [data-option-id="C"]').get_by_role("button",name="选 C 作为这一层").click()
    p.locator("#popt-layer-note").fill("第一层整体批注")
    p.locator("#popt-layer-save").click()
    p.locator('#popt-layer-grid [data-option-id="A"] summary').click()
    p.get_by_role("textbox",name="A · 场景与价值 · 批注",exact=True).fill("A 的专属批注")
    p.get_by_role("button",name="保存 A 的批注").click()
    p.locator('#popt-layer-nav [data-layer="2"]').click()
    expect(p.locator("#popt-layer-note")).to_have_value("")
    p.locator('#popt-layer-grid [data-option-id="D"]').get_by_role("button",name="选 D 作为这一层").click()
    p.locator("#popt-layer-note").fill("第三层整体批注")
    p.locator("#popt-layer-save").click()
    p.locator('#popt-layer-nav [data-layer="0"]').click()
    expect(p.locator("#popt-layer-note")).to_have_value("第一层整体批注")
    p.locator("#popt-handoff").click()
    export=p.locator("#popt-export").input_value()
    assert all(z in export for z in ["场景与价值：选 C","C 层 1，合成原文。","科学缺口：选 D","D 层 3，合成原文。","第一层整体批注","第三层整体批注","A 批注：A 的专属批注","原来的整体偏好"])
    assert dialog.evaluate("(d)=>d.scrollWidth<=d.clientWidth+2")
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth+2")
    p.locator("#popt-close").click();assert paper.inner_text()==before
    p.reload(wait_until="domcontentloaded");expect(paper).to_be_visible()
    expect(dialog).to_be_hidden()
    p.locator("#paper-options-open").click()
    p.locator('#popt-layer-nav [data-layer="0"]').click()
    expect(p.locator("#popt-layer-note")).to_have_value("第一层整体批注")
    expect(p.locator("#popt-layer-choice")).to_contain_text("C")
    p.locator('#popt-layer-grid [data-option-id="A"] summary').click()
    expect(p.get_by_role("textbox",name="A · 场景与价值 · 批注",exact=True)).to_have_value("A 的专属批注")
    p.locator("#popt-close").click()
    changed=json.loads(json.dumps(good));changed["variants"][0]["body"]=changed["variants"][0]["body"].replace("合成原文","同名冲突")
    p.evaluate("(href)=>location.assign(href)",link(base,changed))
    expect(s).to_contain_text("同名轮次")
    expect(p.locator("#popt-layer-choice")).to_contain_text("C")
    assert not errors and not writes
    assert all("#intro-pack=" not in v for v in paths)
    context.close()
    print(f"PASS {width}px: hash consumed, mismatch rejected, prior full choice retained, per-layer and candidate notes isolated, exact handoff, no writes.",flush=True)


def main():
    repo=Path.cwd()
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        with fixture(repo,Path(tmp)) as (base,scope,*_):
            for width in (1440,390):
                browser=connect(pw)
                try:check(browser,base,scope,width)
                finally:browser.close()


if __name__=="__main__":
    main()
