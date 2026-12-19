"""Check contextual five-option review with real reader/Handler and synthetic options."""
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


def link(base, spec):
    payload=urlsafe_b64encode(compress(json.dumps(spec,ensure_ascii=False).encode(),mtime=0)).decode().rstrip("=")
    return base+"#intro-pack=g."+payload


def check(browser,base,scope,width):
    context=browser.new_context(viewport={"width":width,"height":850},is_mobile=width==390,has_touch=width==390)
    context.add_init_script("Object.defineProperty(navigator,'clipboard',{configurable:true,value:null})")
    forbid_other_origins(context,base);p=context.new_page();writes=[];errors=[];urls=[]
    p.on("pageerror",lambda e: errors.append(str(e)))
    p.on("request",lambda r:(urls.append(r.url),writes.append(r.method) if r.method not in ("GET","HEAD") else None))
    path=base+"/workbench?section=paper&paper=paper3&revision="+scope["revision_id"]
    p.goto(path,wait_until="domcontentloaded")
    article=p.locator("#manuscript"); expect(article).to_be_visible()
    assert p.locator(".reader-review-actions #paper-options-open").count()==0
    assert p.locator("h2",has_text="参考文献").evaluate("(el)=>!el.nextElementSibling.matches('.paper-context-options')")
    target=article.get_by_role("button",name="摘要 · AI 方案",exact=True)
    expect(target).to_be_visible();target.click()
    dialog=p.locator("#paper-options-dialog");expect(dialog).to_be_visible()
    expect(dialog.get_by_role("heading",name="摘要 · AI 方案")).to_be_visible()
    expect(p.locator("#popt-status")).to_contain_text("还没有候选")
    p.locator("#popt-request").click()
    copied=p.locator("#popt-request-copy").input_value()
    bound=next(json.loads(line.split("：",1)[1]) for line in copied.splitlines() if line.startswith("方案绑定："))
    assert "5 个" in copied and "## 摘要" in copied.split("此处当前稿原文：",1)[1]
    assert "AI 方案" not in copied.split("此处当前稿原文：",1)[1]
    assert bound["section"]=="摘要" and bound["paper_revision"]==scope["paper_revision"]
    assert bound["manuscript_sha256"]==scope["manuscript_sha256"]
    spec=dict(bound, variants=[dict(id=i,title="合成候选 "+i,summary="测试",body=f"选项{i}摘要文字。") for i in "ABCDE"])
    # Directly returning a packet from AI on a fresh navigation restores the same section.
    p.locator("#popt-close").click()
    p.goto(link(path,spec),wait_until="domcontentloaded")
    expect(dialog).to_be_visible()
    expect(dialog.get_by_role("heading",name="摘要 · AI 方案")).to_be_visible()
    expect(p.locator("#popt-left option")).to_have_count(5)
    assert urlsplit(p.url).fragment==bound["scope_id"]
    assert "intro-pack=" not in p.locator("#page-tab-paper").get_attribute("href")
    assert p.evaluate("!JSON.stringify(history.state).includes('intro-pack=')")
    p.locator("#popt-left").select_option("C")
    expect(p.locator("#popt-left-prose")).to_contain_text("选项C摘要文字。")
    p.locator("#popt-note").fill("摘要测试：保留结论前置")
    p.locator("#popt-choose-left").click()
    p.locator("#popt-request").click()
    revised=p.locator("#popt-request-copy").input_value()
    assert "选项C摘要文字。" in revised and "摘要测试：保留结论前置" in revised
    p.locator("#popt-return").click();expect(dialog).to_be_hidden()
    intro=p.locator("#paper-options-open");intro.click()
    expect(dialog.get_by_role("heading",name="I. 引言 · AI 方案")).to_be_visible()
    expect(p.locator("#popt-status")).to_contain_text("还没有候选")
    p.locator("#popt-request").click()
    assert "摘要测试" not in p.locator("#popt-request-copy").input_value()
    p.locator("#popt-close").click()
    wrong=dict(spec,section="I. 引言",batch_id="wrong-scope")
    p.goto(link(path,wrong),wait_until="domcontentloaded")
    expect(p.locator("#popt-status")).to_contain_text("不匹配")
    expect(p.locator("#popt-selection")).to_contain_text("C")
    assert dialog.evaluate("(d)=>d.scrollWidth<=d.clientWidth+2")
    assert not [u for u in urls if "#intro-pack=" in u]
    assert not writes and not errors,(writes,errors)
    context.close()
    print(f"PASS {width}px: section entry, exact non-UI request, same-heading private return, five choices, selected text/feedback in next round, heading isolation, zero writes.",flush=True)


def main():
    with TemporaryDirectory() as tmp,sync_playwright() as pw,fixture(Path.cwd(),Path(tmp)) as (base,scope,*_):
        for width in (1440,390):
            browser=connect(pw)
            try:check(browser,base,scope,width)
            finally:browser.close()


if __name__=="__main__":
    main()
