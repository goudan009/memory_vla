"""Independent, isolated Workbench QA for exact anchors and reviewer round-trips.

Only the synthetic messages and in-memory verification grants created by this
test are used. Never point at a live Workbench. Requires Python Playwright.
Run with PYTHONPATH=.:src and PAPER_TEST_CHROMIUM=/path if using an alternate
Chromium executable. The repo's frozen manuscript bytes are not modified.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright

from paper_reader_browser import ReaderHarness, body, connect
from paper_review_browser import setup_reader
from workbench.api.server import Handler as ActualHandler
from workbench.paper_traceability import _local_git_blob

NATIVE = "/api/paper-review-handoff"
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "paper/traceability/manifest.json"
MANUSCRIPT = "paper/drafts/paper_3.md"
TABLE_NOTE = "隔离验收意见：保留原始成功回合分母。"
BODY_NOTE = "隔离验收意见：不改动这段已冻结正文。"
CAPTION = "图 2：这是一条独立浏览器验收使用的合成图注。"
CAPTION_NOTE = "隔离验收意见：已准确定位合成图注。"
PREVIEW = "独立验收用修改，仅进入本地候选。"


class ObservedHarness(ReaderHarness):
    records = []

    def do_GET(self):
        if urlsplit(self.path).path.startswith(NATIVE):
            return ActualHandler.do_GET(self)
        return super().do_GET()

    def log_message(self, fmt, *args):
        self.records.append(fmt % args)


# This regression intentionally checks the original column caption, cell coordinates
# and one-use grant against their *real*, known V0.4 document. Never apply
# historical assertions to whatever document is the latest on this branch.
FROZEN_READER_REGISTRY = "be2b6d9297ab245c2150798662f53b2d5b1c950f"
FROZEN_V04 = "c19648e1bd702a2f71ec319138e2d80bd5b1e43b"

@contextmanager
def frozen_v04_fixture(*, caption=None):
    registry=json.loads(_local_git_blob(ROOT,FROZEN_READER_REGISTRY,MANIFEST))
    paper=next(row for row in registry["papers"] if row["paper_id"]=="paper3")
    assert paper["paper_revision"]==FROZEN_V04 and paper["current_revision"]["id"]=="p3-v04"
    source=_local_git_blob(ROOT,FROZEN_V04,MANUSCRIPT)
    assert hashlib.sha256(source).hexdigest()==paper["manuscript_sha256"]
    if caption is not None:
        # Only the separate synthetic caption case changes the private fixture.
        source+=f"\n\n{caption}\n".encode("utf-8")
        paper["manuscript_sha256"]=hashlib.sha256(source).hexdigest()
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/MANUSCRIPT).parent.mkdir(parents=True)
        (root/MANIFEST).parent.mkdir(parents=True)
        (root/MANUSCRIPT).write_bytes(source)
        (root/MANIFEST).write_text(json.dumps(registry,ensure_ascii=False),encoding="utf-8")
        yield root


@contextmanager
def serve(root=None):
    from workbench.api import server
    ObservedHarness.records.clear()
    from workbench.paper_handoff import HandoffStore
    def listening():
        with TemporaryDirectory() as transient, ThreadingHTTPServer(("127.0.0.1",0),ObservedHarness) as workbench:
            with patch.object(ObservedHarness,"paper_handoff_store",HandoffStore(Path(transient)/"private"),create=True):
                Thread(target=workbench.serve_forever,daemon=True).start()
                try:
                    yield f"http://127.0.0.1:{workbench.server_port}"
                finally:
                    workbench.shutdown()
    if root is not None:
        with patch.object(server,"PROJECT_ROOT",root):
            yield from listening()
    else:
        with frozen_v04_fixture() as frozen, patch.object(server,"PROJECT_ROOT",frozen):
            yield from listening()


def request(base,path,*,method="GET",json_body=None,headers=None):
    assert base.startswith("http://127.0.0.1:"), "Only owned loopback fixtures permitted here"
    supplied = {**({"Content-Type":"application/json"} if json_body is not None else {}),
                **(headers or {})}
    req = Request(base+path,method=method,headers=supplied,
                  data=None if json_body is None else json.dumps(json_body).encode("utf-8"))
    try:
        response = urlopen(req,timeout=5)
    except HTTPError as error:
        response = error
    with response:
        value = response.read()
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = None
        return response.status, parsed, response.headers


def uploaded(name,content,mime="application/json"):
    raw = content if isinstance(content,bytes) else json.dumps(content,ensure_ascii=False).encode()
    return {"name":name,"mimeType":mime,"buffer":raw}


def download_json(page, locator):
    with page.expect_download() as download:
        locator.click()
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / "review.json"
        download.value.save_as(str(output))
        return json.loads(output.read_text(encoding="utf-8"))


def paper_contents(base):
    data = json.loads(body(base+"/api/paper-traceability?draft=paper3"))["manuscript"]
    assert data["state"] == "verified_snapshot"
    return data


def note_rail(page):
    rail = page.locator("#paper-review-notes")
    if rail.is_hidden():
        page.locator("#paper-notes-toggle").click()
    expect(rail).to_be_visible()
    return rail


def add_paragraph_note(page, text):
    rail = note_rail(page)
    para = page.locator("#manuscript p").filter(has_text="策略需要协调底盘、躯干和双臂").first
    para.locator("xpath=..").locator("[data-paper-add-note]").click()
    rail.locator("#paper-review-body").fill(text)
    rail.locator("[data-paper-save-note]").click()
    expect(rail.locator("[data-paper-note-id]").filter(has_text=text)).to_be_visible()
    return rail


def real_table_note(page):
    rail = note_rail(page)
    # The known cell is a genuine frozen manuscript value, not an injected metric.
    # Keep row context so three independent 5/10 matches won't silently shift anchor.
    cell = page.locator("#manuscript tr").filter(has_text="抓袋 seed 42–51").get_by_role("cell",name="5/10",exact=True)
    expect(cell).to_be_visible()
    cell.click()
    control = cell.locator('xpath=ancestor::*[@data-paper-block][1]/following-sibling::*[@data-paper-table-note-controls][1]')
    expect(control.locator("[data-paper-table-row]")).to_have_value("4")
    expect(control.locator("[data-paper-table-column]")).to_have_value("3")
    control.locator("[data-paper-add-table-cell]").click()
    rail.locator("#paper-review-body").fill(TABLE_NOTE)
    rail.locator("[data-paper-save-note]").click()
    expect(rail.locator("[data-paper-note-id]").filter(has_text=TABLE_NOTE)).to_be_visible()

    baseline = download_json(page,rail.locator("[data-paper-export-notes]"))
    exact = next(row for row in baseline["comments"] if row["body"]==TABLE_NOTE)
    assert exact["target_type"] == "table_cell"
    assert exact["anchor"]["quote"] == "5/10"
    assert (exact["anchor"]["table_row"], exact["anchor"]["table_column"]) == (4,3)
    assert exact["anchor"]["table_row_label"] == "抓袋 seed 42–51"
    assert "Train002" in exact["anchor"]["table_header"]
    expect(cell).to_have_text("5/10")
    return baseline


def test_one_time_transfer(page, base):
    mutations = []
    page.on("request",lambda r: mutations.append(r) if urlsplit(r.url).path.startswith(NATIVE) else None)
    setup_reader(page,base)
    rail = add_paragraph_note(page,BODY_NOTE)
    packet = real_table_note(page)
    assert not mutations, "Viewing, saving local notes and local export must not send one-time share requests"
    rail.locator("[data-paper-handoff-notes]").click()
    dialog = page.locator("#paper-handoff-dialog")
    expect(dialog).to_be_visible()
    assert not mutations, "Opening the handoff dialog must not auto-send anything"
    table_comment = next(row for row in packet["comments"] if row["body"]==TABLE_NOTE)
    body_comment = next(row for row in packet["comments"] if row["body"]==BODY_NOTE)
    dialog.locator(f'input[data-paper-handoff-option="{body_comment["comment_id"]}"]').uncheck()
    selected = dialog.locator(f'input[data-paper-handoff-option="{table_comment["comment_id"]}"]')
    expect(selected).to_be_checked()
    with page.expect_response(lambda r:urlsplit(r.url).path==NATIVE+"/create") as issued:
        dialog.locator("[data-paper-handoff-submit]").click()
    assert issued.value.ok
    assert len(mutations)==1 and mutations[0].method=="POST"
    code_box = dialog.locator("[data-paper-handoff-code]")
    expect(code_box).to_be_visible()
    grant = issued.value.json()
    code = grant["claim_token"]
    revoke_code = grant["revoke_token"]
    expires = datetime.fromisoformat(grant["expires_at"].replace("Z","+00:00"))
    assert 0 < (expires-datetime.now(timezone.utc)).total_seconds() <= 16*60
    assert grant["note_count"]==1
    assert revoke_code.startswith("prv_") and revoke_code != code and revoke_code not in dialog.inner_text()
    assert code.startswith("pra_") and code not in page.url, "Share code must never be added to a browser address"
    rendered = code_box.evaluate("el => el.value || el.textContent").strip()
    assert rendered == code, "Author-facing box must expose only the issued scoped read code"

    sent = mutations[0].post_data_json
    wrong_origin = request(base,NATIVE+"/create",method="POST",json_body=sent,headers={
        "Origin":"https://unrelated.invalid",
        "X-MemoryVLA-Paper-Intent":"handoff-create",
    })
    assert wrong_origin[0] in (400,403,404), "An undeclared origin cannot issue a grant"
    discovery = request(base,NATIVE)
    assert discovery[0] in (404,405), "There must be no grant enumeration"
    assert not (discovery[1] or {}).get("handoff")

    def redeem(secret):
        return request(base,NATIVE+"/claim",method="POST",json_body={},
                       headers={"Authorization":"Bearer "+secret,
                                "X-MemoryVLA-Paper-Intent":"handoff-claim"})
    denied_origin = request(base,NATIVE+"/claim",method="POST",json_body={},headers={
        "Origin":"https://unrelated.invalid",
        "Authorization":"Bearer "+code,
        "X-MemoryVLA-Paper-Intent":"handoff-claim",
    })
    assert denied_origin[0]==403, "A rejecting read must neither disclose nor consume the code"
    status, response, headers = redeem(code)
    assert status==200 and response, "Selected exact handoff grant could not be redeemed once"
    handoff = response.get("handoff",response.get("packet",response))
    assert handoff["paper_id"]=="paper3"
    assert len(handoff["comments"])==1 and handoff["comments"][0]["comment_id"]==table_comment["comment_id"]
    assert handoff["comments"][0]["anchor"]["quote"]=="5/10"
    assert not handoff.get("comparison"), "Unselected compare data must not be included"
    assert "no-store" in headers.get("Cache-Control",""), "Single-use response must not be cached"
    status, replay, _ = redeem(code)
    assert status==404 and not (replay or {}).get("handoff"), "Consumed grant cannot be read again"
    assert all(code not in line for line in ObservedHarness.records), "Server logs contain a share secret"
    assert BODY_NOTE not in json.dumps(handoff,ensure_ascii=False)
    # A redeem establishes receipt output, not authorization to mutate a note.
    assert not (replay or {}).get("handoff"), "Replay must not reveal the handoff's payload"
    # Revoke a second independent grant issued by this loopback test. It was not
    # submitted from the UI and must not be required for the selected grant flow.
    status,second,_ = request(base,NATIVE+"/create",method="POST",json_body=sent,headers={
        "Origin":base, "X-MemoryVLA-Paper-Intent":"handoff-create",
    })
    assert status==201
    status, revoked, _ = request(base,NATIVE+"/revoke",method="POST",json_body={},headers={
        "Origin":base, "X-MemoryVLA-Paper-Intent":"handoff-revoke",
        "Authorization":"Bearer "+second["revoke_token"],
    })
    assert status==200 and revoked=={"state":"revoked"}
    status, revoked_claim, _ = redeem(second["claim_token"])
    assert status==404 and revoked_claim==replay, "Missing, spent and revoked grants should be indistinguishable"
    assert all(second["claim_token"] not in line and second["revoke_token"] not in line
               for line in ObservedHarness.records), "Server logs contain a share or revoke secret"
    return packet


def test_candidate(page, base, packet):
    original = paper_contents(base)
    setup_reader(page,base)
    page.locator("#paper-candidate-open").click()
    dialog = page.locator("#paper-candidate-dialog")
    expect(dialog).to_be_visible()
    source = dialog.locator("#paper-candidate-file")
    source.set_input_files(uploaded("unchanged.md",original["text"].encode(),"text/markdown"))
    expect(dialog.locator("#paper-candidate-file-status")).to_contain_text("完全相同")
    expect(dialog.locator("#paper-candidate-confirm")).to_be_disabled()
    edited = (original["text"]+"\n\n"+PREVIEW+"\n").encode()
    source.set_input_files(uploaded("synthetic-candidate.md",edited,"text/markdown"))
    preview = dialog.locator("#paper-candidate-comparison")
    expect(preview).to_contain_text(PREVIEW)
    confirm = dialog.locator("#paper-candidate-confirm")
    expect(confirm).to_be_disabled()
    selected = next(row for row in packet["comments"] if row["body"] == TABLE_NOTE)
    receipt = {
      "schema":"memoryvla.paper-review.receipts.v1","paper_id":"paper3",
      "base_revision":{"id":"p3-v04","sha":"8"*40},
      "candidate_sha256":hashlib.sha256(edited).hexdigest(),
      "receipts":[{
        "comment_id":selected["comment_id"],"note_updated_at":selected["note_updated_at"],
        "resolution":"applied","why":"合成验收 AI 回执，仅供本地测试。",
        "result_revision":{"id":"synthetic-v05","sha":"9"*40},
      }],
    }
    upload = dialog.locator("#paper-candidate-receipts")
    status = dialog.locator("#paper-candidate-receipts-status")
    upload.set_input_files(uploaded("wrong-base-receipt.json",receipt))
    expect(status).to_contain_text("未加入回执")
    receipt["base_revision"]["sha"]=original["revision"]
    correct_candidate = receipt["candidate_sha256"]
    receipt["candidate_sha256"]="7"*64
    upload.set_input_files(uploaded("wrong-candidate-receipt.json",receipt))
    expect(status).to_contain_text("候选稿 SHA-256")
    receipt["candidate_sha256"]=correct_candidate
    upload.set_input_files(uploaded("valid-receipt.json",receipt))
    expect(status).to_contain_text("已核对 1 条 AI 回执")
    dialog.locator("#paper-candidate-reason").fill("隔离验收：明确由作者确认这份本地副本。")
    expect(confirm).to_be_enabled()
    confirm.click()
    page.locator("#paper-candidate-open").click() if dialog.is_hidden() else None
    ledger = page.locator("#paper-candidate-ledger")
    expect(ledger).to_contain_text("隔离验收：明确由作者确认这份本地副本")
    entry = download_json(page,ledger.locator("[data-candidate-export]").last)
    assert entry["base"]["revision_sha"] == original["revision"]
    assert entry["base"]["sha256"] == hashlib.sha256(original["text"].encode()).hexdigest()
    assert entry["decision"]["status"]=="author_confirmed_local"
    assert not entry["decision"]["git_registered"] and not entry["decision"]["evidence_confirmed"]
    assert entry["ai_receipts"]["binding"]=="same_candidate_sha256"
    assert len(entry["ai_receipts"]["notes"])==1
    assert entry["ai_receipts"]["notes"][0]["commentId"]==selected["comment_id"]
    assert entry["candidate"]["sha256"] == hashlib.sha256(edited).hexdigest()
    assert paper_contents(base)["text"]==original["text"], "Confirming a candidate changed the frozen manuscript"
    page.reload(wait_until="domcontentloaded")
    expect(page.locator("#paper-title")).to_contain_text("任务优先级运动学引导")
    page.locator("#paper-candidate-open").click()
    dialog.locator("#paper-candidate-ledger-tab").click()
    expect(ledger).to_contain_text("synthetic-candidate.md")
    expect(ledger).to_contain_text("未登记 Git")
    expect(ledger).to_contain_text("关联 AI 回执：1 条")




def test_mobile_authoring(browser,base):
    page=browser.new_page(viewport={"width":390,"height":844},device_scale_factor=1,
                          is_mobile=True,has_touch=True)
    posts=[]
    page.on("request",lambda r:posts.append(urlsplit(r.url).path) if r.method=="POST" else None)
    try:
        setup_reader(page,base)
        page.locator("#paper-candidate-open").tap()
        dialog=page.locator("#paper-candidate-dialog")
        expect(dialog).to_be_visible()
        expect(dialog.locator("#paper-candidate-file")).to_be_enabled()
        assert page.evaluate("""() => {
          const dialog=document.getElementById('paper-candidate-dialog');
          const x=dialog.getBoundingClientRect();
          return x.left>=0 && x.right<=window.innerWidth+2 &&
            dialog.scrollWidth<=dialog.clientWidth+2;
        }"""), "Candidate dialog overflows phone width"
        dialog.locator("#paper-candidate-close").click()
        rail=add_paragraph_note(page,"手机隔离测试：仅本地留存。")
        rail.locator("[data-paper-handoff-notes]").click()
        handoff=page.locator("#paper-handoff-dialog")
        expect(handoff).to_be_visible()
        assert page.evaluate("""() => {
          const dialog=document.getElementById('paper-handoff-dialog');
          const x=dialog.getBoundingClientRect();
          return x.left>=0 && x.right<=window.innerWidth+2;
        }"""), "Handoff dialog overflows phone width"
        assert posts==[], "Typing and viewing review controls sent a native write"
    finally:
        page.close()

def test_wrong_frozen_bytes(browser, base):
    page = browser.new_page(viewport={"width":1440,"height":950})
    try:
        def provide_mismatch(route):
            response = route.fetch()
            data = response.json()
            data["manuscript"]["manuscript_sha256"]="0"*64
            route.fulfill(response=response,json=data)
        def current_snapshot(url):
            parsed = urlsplit(url)
            query = parse_qs(parsed.query)
            return (parsed.path == "/api/paper-traceability" and
                    query.get("draft") == ["paper3"] and query.get("revision") == ["p3-v04"])

        page.route(current_snapshot, provide_mismatch)
        assert page.goto(base + "/workbench?section=paper&paper=paper3&revision=p3-v04",
                         wait_until="domcontentloaded").ok
        expect(page.locator("#paper-status")).to_contain_text("暂不可读")
        expect(page.locator("#manuscript")).to_be_hidden()
        expect(page.locator("#paper-author-open")).to_be_disabled()
        expect(page.locator("#paper-candidate-open")).to_be_disabled()
    finally:
        page.close()

def test_caption_fixture(pw):
    # Paper 3 has no real figure caption. Use a separately generated frozen
    # fixture, retaining the production ReaderHandler and static assets.
    with frozen_v04_fixture(caption=CAPTION) as root:
        source=(root/MANUSCRIPT).read_bytes()
        with serve(root) as base:
            browser=connect(pw)
            try:
                page=browser.new_page(viewport={"width":1440,"height":950},accept_downloads=True)
                setup_reader(page,base)
                rail=note_rail(page)
                caption=page.locator("#manuscript p").filter(has_text=CAPTION)
                expect(caption).to_be_visible()
                wrapper=caption.locator("xpath=..")
                control=wrapper.locator("[data-paper-add-figure-caption]")
                control.click()
                rail.locator("#paper-review-body").fill(CAPTION_NOTE)
                rail.locator("[data-paper-save-note]").click()
                export=download_json(page,rail.locator("[data-paper-export-notes]"))
                assert export["comments"][0]["target_type"]=="figure_caption"
                assert export["comments"][0]["anchor"]["quote"]==CAPTION
                assert export["comments"][0]["anchor"]["figure_id"]
                expect(caption).to_have_text(CAPTION)
                assert (root/MANUSCRIPT).read_bytes()==source
            finally:
                browser.close()


def main():
    checksum=hashlib.sha256((ROOT/MANUSCRIPT).read_bytes()).digest()
    with sync_playwright() as pw:
        with serve() as base:
            browser=connect(pw)
            try:
                page=browser.new_page(viewport={"width":1440,"height":950},accept_downloads=True)
                writes, errors = [], []
                page.on("request",lambda r:writes.append(urlsplit(r.url).path) if r.method=="POST" else None)
                page.on("pageerror",lambda e:errors.append(str(e)))
                packet=test_one_time_transfer(page,base)
                test_candidate(page,base,packet)
                assert writes==[NATIVE+"/create"], "Unexpected native writer called in review flow"
                assert not errors, errors
            finally:
                browser.close()
        with serve() as base:
            invalid_browser=connect(pw)
            try:
                test_wrong_frozen_bytes(invalid_browser,base)
            finally:
                invalid_browser.close()
        test_caption_fixture(pw)
        with serve() as base:
            mobile_browser=connect(pw)
            try:
                test_mobile_authoring(mobile_browser,base)
            finally:
                mobile_browser.close()
    assert hashlib.sha256((ROOT/MANUSCRIPT).read_bytes()).digest()==checksum
    print("PASS isolated: exact table / caption anchors, explicit one-use native handoff, local candidate and unchanged frozen manuscript")


if __name__=="__main__":
    main()
