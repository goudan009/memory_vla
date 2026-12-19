"""Direct prose edits and tracked changes via the actual Workbench reader."""
from http.server import ThreadingHTTPServer
from threading import Thread
import json
import re
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright
from paper_reader_browser import PAPER_PATH, ReaderHarness, body, connect


class Harness(ReaderHarness):
    writes=[]
    def do_POST(self):
        self.writes.append(self.path)
        self._json({'error':'isolated test: no writes allowed'},405)


def check(browser, base, width):
    mobile=width<500
    page=browser.new_page(viewport={'width':width,'height':920 if not mobile else 844},is_mobile=mobile,has_touch=mobile)
    errors=[];writes=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('request',lambda r:writes.append(r.url) if r.method not in ('GET','HEAD') else None)
    page.goto(base+'/workbench?section=paper&paper=paper3#chapter-3',wait_until='domcontentloaded')
    article=page.locator('#manuscript'); source=page.locator('#paper-authoring')
    edit=page.locator('#paper-author-open')
    revised=page.locator('[data-reader-mode=revision]')
    read=page.locator('[data-reader-mode=read]')
    headline=article.get_by_role('heading',name=re.compile('引言'))
    expect(headline).to_be_visible()
    original=article.locator('p[data-paper-block]').filter(has_text='开门取物、搬运和装配').first.inner_text()
    screen2='插接';screen3='换料'
    page.evaluate('window.__inlineCheck=123')
    edit.click()
    expect(edit).to_have_attribute('aria-pressed','true')
    expect(source).to_be_hidden()
    p=article.locator('p[data-paper-inline]').filter(has_text='开门取物、搬运和').first
    np=article.locator('p[data-paper-inline]').filter(has_text='以拉开柜门为例').first
    expect(p).to_have_attribute('contenteditable','plaintext-only')
    preserved=np.inner_text()
    p.evaluate("node=>window.__directParagraph=node")
    p.focus()
    plain=p.inner_text()
    assert '装配' in plain
    p.fill(plain.replace('装配',screen2,1))
    revised.click()
    expect(source).to_be_hidden()
    expect(revised).to_have_attribute('aria-pressed','true')
    assert p.evaluate('node=>node===window.__directParagraph')
    expect(p.locator('del')).to_have_text('装配')
    expect(p.locator('ins')).to_have_text(screen2)
    p.locator('ins').click()
    expect(p).to_be_focused()
    expect(p).not_to_contain_text('装配')
    p.fill(p.inner_text().replace(screen2,screen3,1))
    # A chapter control performs normal blur/flush; no explicit save is required.
    if mobile: page.locator('#toc-toggle').click()
    page.locator('#paper-toc').get_by_role('link',name=re.compile('相关工作')).click()
    expect(p.locator('del')).to_have_text('装配')
    expect(p.locator('ins')).to_have_text(screen3)
    expect(np).to_have_text(preserved)
    expect(article).not_to_contain_text(screen2)
    assert urlsplit(page.url).path=='/workbench'
    assert page.evaluate('window.__inlineCheck')==123
    read.click()
    expect(article.locator('p[data-paper-block]').filter(has_text='开门取物、搬运和装配').first).to_have_text(original)
    expect(article.locator('[data-paper-inline]')).to_have_count(0)
    page.reload(wait_until='domcontentloaded')
    edit.click()
    expect(p).to_contain_text(screen3)
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+2')
    assert not errors and not writes and not Harness.writes,(errors,writes,Harness.writes)
    print(width,'in-place edit, repeat revision, isolation and reload verified',flush=True)
    page.close()


if __name__=='__main__':
    with ThreadingHTTPServer(('127.0.0.1',0),Harness) as http:
        Thread(target=http.serve_forever,daemon=True).start()
        base=f'http://127.0.0.1:{http.server_port}'
        query=base+PAPER_PATH+'?draft=paper3'
        before=json.loads(body(query))['manuscript']
        try:
            with sync_playwright() as pw:
                for width in (1440,390):
                    browser=connect(pw)
                    try: check(browser,base,width)
                    finally: browser.close()
            after=json.loads(body(query))['manuscript']
            assert (after['text'],after['revision'],after['manuscript_sha256'])==(before['text'],before['revision'],before['manuscript_sha256'])
        finally: http.shutdown()
