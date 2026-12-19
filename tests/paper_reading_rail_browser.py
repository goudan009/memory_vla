"""Exercise the actual paper reader's persistent rail without submitting a plan."""
import re
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.parse import urlsplit
from playwright.sync_api import expect, sync_playwright
from paper_reader_browser import ReaderHarness, api, connect


class RailHarness(ReaderHarness):
    def do_GET(self):
        if urlsplit(self.path).path == '/api/paper-plan-review':
            return api.Handler.do_GET(self)
        return super().do_GET()

    def do_POST(self):
        self._json({'error': 'isolated test: no writes allowed'}, 405)


def check(browser, base, width):
    mobile = width < 1100
    page = browser.new_page(viewport={'width': width, 'height': 860}, is_mobile=width<500, has_touch=width<500)
    errors, writes, plan_fetches = [], [], []
    page.on('pageerror', lambda e: errors.append(str(e)))
    def handle(r):
        if r.method not in {'GET','HEAD'}: writes.append(r.url)
        if urlsplit(r.url).path == '/api/paper-plan-review': plan_fetches.append(r.url)
    page.on('request', handle)
    page.goto(base+'/workbench?section=paper&paper=paper3', wait_until='domcontentloaded')
    article, rail = page.locator('#manuscript'), page.locator('#paper-review-notes')
    expect(article).to_be_visible()
    expect(rail).to_be_hidden() if mobile else expect(rail).to_be_visible()
    assert not plan_fetches
    if width<731: page.locator('#toc-toggle').click()
    page.locator('#paper-toc').get_by_role('link', name=re.compile('引言')).click()
    expect(article.get_by_role('heading',name=re.compile('引言'))).to_be_in_viewport()
    if mobile:
        expect(rail).to_be_hidden()
        page.locator('#paper-notes-toggle').click()
        expect(rail).to_be_visible()
    else:
        a, r = article.bounding_box(), rail.bounding_box()
        assert r['x'] >= a['x']+a['width']-2
    purpose=page.locator('#paper-purpose-card')
    expect(purpose).to_contain_text('研究背景')
    if not mobile:
        p2=article.locator('p[data-paper-block]').filter(has_text='以拉开柜门为例').first
        p2.click()
        expect(purpose).to_contain_text('第 2 段')
        expect(purpose).to_contain_text(re.compile('场景|意义'))
        p4=article.locator('p[data-paper-block]').filter(has_text='然而，仅在动作表示').first
        p4.click()
        expect(purpose).to_contain_text('第 4 段')
        expect(purpose).to_contain_text(re.compile('难点|缺口|不足|问题'))
    rail.get_by_role('button',name='修改日志',exact=True).click()
    expect(page.locator('#paper-chapter-log')).to_contain_text('当前稿为起点')
    rail.get_by_role('button',name='批注',exact=True).click()
    expect(page.locator('#paper-review-notes-content')).to_be_visible()
    rail.locator('#paper-plan-toggle').click()
    expect(page.locator('#paper-plan-review')).to_contain_text('全部')
    page.locator('#paper-plan-review').get_by_role('button',name='全部',exact=True).click()
    expect(page.locator('#paper-plan-review .ppr-card').first).to_be_visible()
    assert len(plan_fetches)==1
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 2')
    if mobile:
        page.locator('#close-paper-notes').click()
        expect(rail).to_be_hidden()
    else:
        page.keyboard.press('Escape')
        expect(rail).to_be_visible()
    assert not errors and not writes,(errors,writes)
    page.close()
    print(width,'paper rail passed',flush=True)


if __name__=='__main__':
    with ThreadingHTTPServer(('127.0.0.1',0),RailHarness) as http:
        Thread(target=http.serve_forever,daemon=True).start()
        try:
            with sync_playwright() as pw:
                for width in (1440,1024,390):
                    browser=connect(pw)
                    try: check(browser,f'http://127.0.0.1:{http.server_port}',width)
                    finally: browser.close()
        finally: http.shutdown()
