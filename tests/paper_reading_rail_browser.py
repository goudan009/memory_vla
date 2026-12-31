"""Exercise the actual paper reader's persistent rail without submitting a plan."""
import re
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.parse import urlsplit
from playwright.sync_api import expect, sync_playwright
from paper_reader_browser import ReaderHarness, api, connect


class RailHarness(ReaderHarness):
    def do_GET(self):
        if urlsplit(self.path).path in ('/api/paper-plan-review','/api/paper-plan-review/roadmap'):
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
    checked=page.locator('#paper-toc a[aria-current=location]')
    expect(checked).to_contain_text('引言')
    assert checked.evaluate('''node => {
      const css=getComputedStyle(node);
      const other=[...node.closest('ol').querySelectorAll('a:not([aria-current])')].find(a=>!a.closest('.toc-sub'));
      const normal=getComputedStyle(other);
      return css.backgroundColor==='rgb(233, 238, 245)' &&
        css.borderLeftWidth==='0px' && css.fontWeight===normal.fontWeight && css.color===normal.color;
    }''')
    purpose=page.locator('#paper-purpose-card')
    first=article.locator('p[data-paper-block]').filter(has_text='开门取物、搬运和装配').first
    second=article.locator('p[data-paper-block]').filter(has_text='以拉开柜门为例').first
    if not mobile:
        a, r = article.bounding_box(), rail.bounding_box()
        assert r['x'] >= a['x']+a['width']-2
        expect(purpose).to_have_text('点击正文段落查看用途。')
    first.click()
    expect(first).to_have_css('background-color','rgb(243, 246, 250)')
    assert first.evaluate("node => getComputedStyle(node,'::before').content === 'none'")
    if mobile:
        expect(rail).to_be_hidden()
        page.locator('#paper-notes-toggle').click()
        expect(rail).to_be_visible()
    expect(purpose).to_have_text('交代移动双臂的研究背景。')
    assert purpose.locator('button,select,small,strong').count()==0
    assert rail.evaluate("(node)=>node.lastElementChild.firstElementChild.id==='paper-purpose-card'")
    if not mobile:
        before=rail.bounding_box()
        foot=purpose.bounding_box()
        prior=page.evaluate('scrollY')
        page.mouse.move(610,430); page.mouse.wheel(0,760)
        page.wait_for_function('(old)=>scrollY>old+150',arg=prior)
        expect(purpose).to_have_text('交代移动双臂的研究背景。')
        after=rail.bounding_box()
        assert abs(after['y']-before['y'])<2 and abs(after['height']-before['height'])<2
        assert abs(purpose.bounding_box()['y']-foot['y'])<2
    elif page.locator('#close-paper-notes').is_visible():
        page.locator('#close-paper-notes').click()
    second.click()
    if mobile: page.locator('#paper-notes-toggle').click()
    expect(purpose).to_have_text('用开门说明构型影响余量。')
    custom='说明开门时为什么要留速度余量。'
    edit=rail.get_by_role('button',name='编辑段落用途',exact=True)
    edit.click()
    field=rail.get_by_role('textbox',name='段落用途',exact=True)
    field.fill(custom)
    field.press('Enter')
    expect(purpose).to_have_text(custom)
    expect(article).not_to_contain_text(custom)
    edit.click(); field.fill('这句应被取消。'); field.press('Escape')
    expect(rail).to_be_visible()
    expect(purpose).to_have_text(custom)
    rail.get_by_role('button',name='修改日志',exact=True).click()
    expect(page.locator('#paper-chapter-log')).to_contain_text('当前稿为起点')
    rail.get_by_role('button',name='批注',exact=True).click()
    expect(page.locator('#paper-review-notes-content')).to_be_visible()
    assert rail.locator('#paper-plan-toggle, #paper-plan-review').count()==0
    if mobile: page.locator('#close-paper-notes').click()
    page.locator('#paper-plan-toggle').click()
    dialog=page.get_by_role('dialog',name='研究计划')
    expect(dialog).to_be_visible()
    expect(dialog.locator('.ppr-roadmap')).to_be_visible()
    expect(dialog.locator('.ppr-card').first).not_to_be_visible()
    dialog.locator('.ppr-approvals > summary').click()
    expect(dialog.locator('.ppr-card').first).to_be_visible()
    page.locator('#paper-plan-close').click()
    expect(dialog).to_be_hidden()
    assert len(plan_fetches)==1
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 2')
    if mobile:
        expect(rail).to_be_hidden()
    else:
        page.keyboard.press('Escape')
        expect(rail).to_be_visible()
    page.reload(wait_until='domcontentloaded')
    expect(article).to_be_visible()
    first.click()
    if mobile: page.locator('#paper-notes-toggle').click()
    expect(purpose).to_have_text('交代移动双臂的研究背景。')
    if mobile: page.locator('#close-paper-notes').click()
    second.click()
    if mobile: page.locator('#paper-notes-toggle').click()
    expect(purpose).to_have_text(custom)
    edit.click(); field.fill(''); rail.get_by_role('button',name='保存',exact=True).click()
    expect(purpose).to_have_text('用开门说明构型影响余量。')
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
