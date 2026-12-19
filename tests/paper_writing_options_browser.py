"""Exercise private peer introduction choices through the real workbench reader.
Run from the checkout: PYTHONPATH=.:src:tests python tests/paper_writing_options_browser.py
Only synthetic candidate documents and preferences are used.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright
from paper_reader_browser import connect
from paper_plan_review_browser import fixture
from paper_workbench_journey_browser import forbid_other_origins


def run(context, base, width):
    forbid_other_origins(context, base)
    page = context.new_page()
    errors, writes = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: writes.append(r.url) if r.method not in ("GET", "HEAD") else None)
    path = base + "/workbench?section=paper&paper=paper3&revision=paper1-ref001"
    page.goto(path, wait_until="domcontentloaded")
    manuscript = page.locator("#manuscript")
    expect(manuscript).to_be_visible()
    original = manuscript.inner_text()
    ctx = page.evaluate("""() => {const c=paperReaderContext();return {
      schema_version:1,paper_id:c.paperId,revision_id:c.revisionId,
      manuscript_sha256:c.manuscriptSha256,section:'引言',batch_id:'qa-round-01'}}""")
    variants = [dict(id=c, title="合成写法 "+c, summary="临时验收记录", body=f"第一段{c}。\n\n第二段{c}。\n\n第三段{c}。\n\n第四段{c}。")
                for c in "ABCDE"]
    def upload(**changes):
        data=dict(ctx, variants=variants)
        data.update(changes)
        page.locator("#popt-file").set_input_files(dict(
            name="synthetic.json", mimeType="application/json", buffer=json.dumps(data).encode()))
    page.locator("#paper-options-open").click()
    dialog=page.locator("#paper-options-dialog")
    expect(dialog).to_be_visible()
    expect(page.locator("#popt-status")).to_contain_text("还没有")
    upload(manuscript_sha256="a"*64)
    expect(page.locator("#popt-status")).to_contain_text("不是当前冻结稿")
    upload()
    expect(page.locator("#popt-left option")).to_have_count(5)
    page.locator("#popt-left").select_option("C")
    page.locator("#popt-right").select_option("D")
    expect(page.locator("#popt-left-prose")).to_contain_text("第四段C")
    expect(page.locator("#popt-right-prose")).to_contain_text("第四段D")
    assert dialog.evaluate("(d) => d.scrollWidth<=d.clientWidth+2")
    page.locator("#popt-note").fill("仅本测试浏览器可见的偏好")
    page.locator("#popt-choose-right").click()
    expect(page.locator("#popt-selection")).to_contain_text("D")
    page.locator("#popt-handoff").click()
    exported=page.locator("#popt-export").input_value()
    assert "仅本测试浏览器可见" in exported and "第四段D" in exported
    changed=[dict(v) for v in variants];changed[0]["body"]="另一个同名批次"
    upload(variants=changed)
    expect(page.locator("#popt-status")).to_contain_text("正文不同")
    upload(batch_id="qa-round-02")
    expect(page.locator("#popt-selection")).to_have_text("尚未选择")
    page.locator("#popt-round").select_option("qa-round-01")
    expect(page.locator("#popt-selection")).to_contain_text("D")
    page.locator("#popt-close").click()
    assert original==manuscript.inner_text()
    page.reload(wait_until="domcontentloaded");page.locator("#paper-options-open").click()
    expect(page.locator("#popt-note")).to_have_value("仅本测试浏览器可见的偏好")
    expect(page.locator("#popt-left")).to_have_value("D")
    assert not errors and not writes, (errors,writes)
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+2")
    page.close()
    print(f"PASS {width}px: five private alternatives, same-round conflict, retained choice, scoped handoff, zero write requests, source unchanged.")


def main():
    repo=Path.cwd()
    with TemporaryDirectory() as temp, sync_playwright() as play:
        with fixture(repo, Path(temp)) as (base, *_):
            for width in (1440,390):
                browser=connect(play)
                try:
                    context=browser.new_context(viewport={"width":width,"height":880},
                        is_mobile=width==390, has_touch=width==390)
                    run(context,base,width)
                finally:
                    browser.close()


if __name__=="__main__":
    main()
