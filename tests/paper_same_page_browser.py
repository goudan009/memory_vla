"""Verify in-place paper modes against the Workbench's real reader and frozen draft."""
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.parse import urlsplit, parse_qs
import json
import re

from playwright.sync_api import expect, sync_playwright
from paper_reader_browser import PAPER_PATH, ReaderHarness, body, connect

TOKEN='同页阅读改稿修订验收标记 E539'


class Harness(ReaderHarness):
    writes=[]
    def do_POST(self):
        self.writes.append(self.path)
        self._json({'error':'test is read-only'},405)


def browser_case(browser, base, mobile):
    page=browser.new_page(viewport={'width':390 if mobile else 1440,'height':844 if mobile else 950},
                          device_scale_factor=1,is_mobile=mobile,has_touch=mobile)
    page.set_default_timeout(8000)
    writes=[]; errors=[]
    page.on('request',lambda request: writes.append(request.url) if request.method=='POST' else None)
    page.on('pageerror',lambda error:errors.append(str(error)))
    assert page.goto(base+'/workbench?section=paper&paper=paper3',wait_until='domcontentloaded').ok
    frozen=page.locator('#manuscript'); sidebar=page.locator('#paper-toc'); review=page.locator('#paper-review-notes')
    read=page.locator('[data-reader-mode=read]'); edit=page.locator('#paper-author-open'); rev=page.locator('[data-reader-mode=revision]')
    advanced=page.locator('#paper-source-open');
    editor=page.locator('#paper-authoring'); text=page.locator('#paper-author-text'); toggle=page.locator('#toc-toggle')
    expect(frozen).to_be_visible()
    for btn,label in ((read,'阅读'),(edit,'改稿'),(rev,'修订')):
        expect(btn).to_be_visible(); expect(btn).to_have_text(label)
    page.evaluate("window.__samePaperDoc='sentinel'")

    def same_document():
        loc=urlsplit(page.url)
        assert loc.path=='/workbench' and parse_qs(loc.query).get('section')==['paper'], page.url
        assert page.evaluate('window.__samePaperDoc')=='sentinel'

    def choose(label):
        if mobile and not sidebar.is_visible():
            expect(toggle).to_be_visible(); toggle.click()
        sidebar.get_by_role('link',name=re.compile(label)).click()

    choose('引言')
    edit.click(); advanced.click(); expect(editor).to_be_visible(); expect(text).to_be_visible(); same_document()
    expect(edit).to_have_attribute('aria-pressed','true')
    assert editor.evaluate("n=>n.previousElementSibling.textContent.includes('引言')")
    expect(frozen.get_by_role('heading',name=re.compile('相关工作'))).to_be_visible()
    if mobile: expect(toggle).to_be_visible()
    else:
        expect(sidebar).to_be_visible();expect(review).to_be_visible()
    intro=text.input_value(); assert '引言' in intro
    text.fill(intro+'\n\n'+TOKEN)
    page.locator('#paper-author-save').click()
    expect(page.locator('#paper-author-status')).to_contain_text(re.compile('保存|已存'))
    choose('相关工作'); expect(text).to_have_value(re.compile('相关工作'))
    assert TOKEN not in text.input_value()
    choose('引言'); expect(text).to_have_value(intro+'\n\n'+TOKEN)
    page.locator("#paper-author-diff").click(); same_document()
    compare=page.locator('#paper-author-changes')
    expect(compare).to_be_visible(); expect(compare).to_contain_text(TOKEN)
    if not mobile:
        expect(sidebar).to_be_visible(); expect(review).to_be_visible()
    read.click(); same_document(); expect(frozen).to_be_visible();expect(frozen).not_to_contain_text(TOKEN)
    expect(read).to_have_attribute('aria-pressed','true')
    edit.click(); advanced.click(); same_document(); expect(text).to_have_value(intro+'\n\n'+TOKEN)
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 2')
    assert not writes and not Harness.writes and not errors, (writes,Harness.writes,errors)
    page.close()


if __name__=='__main__':
    with ThreadingHTTPServer(('127.0.0.1',0),Harness) as http:
        worker=Thread(target=http.serve_forever,daemon=True);worker.start()
        base=f'http://127.0.0.1:{http.server_port}'
        def frozen_draft():
            return json.loads(body(f'{base}{PAPER_PATH}?draft=paper3'))['manuscript']
        before=frozen_draft(); assert before['state']=='verified_snapshot' and TOKEN not in before['text']
        try:
            with sync_playwright() as pw:
                for mobile in (False,True):
                    browser=connect(pw)
                    try: browser_case(browser,base,mobile)
                    finally: browser.close()
            after=frozen_draft()
            assert (after['revision'],after['manuscript_sha256'],after['text'])==(before['revision'],before['manuscript_sha256'],before['text'])
        finally: http.shutdown(); worker.join(5)
    print('PASS: same-page reading, chapter editing and local revision on desktop/mobile; registered draft unchanged')
