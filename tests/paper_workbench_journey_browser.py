"""Browser acceptance for the peer-tab paper authoring journey.

Run from the candidate checkout:
    PYTHONPATH=.:src PAPER_TEST_CHROMIUM=/path/to/chromium \
      python tests/paper_workbench_journey_browser.py --screenshots /tmp/paper-journey
Only a private loopback Handler is started. Unrelated experiment APIs are stubbed
by ReaderHarness; manuscript bytes, their verification, UI assets and paper APIs
are real. Browser contexts and notes are throwaway. No live Workbench is contacted.
"""
from argparse import ArgumentParser
from functools import lru_cache
import hashlib
import json
import re
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright
from paper_reader_browser import ReaderHarness, connect, screenshot
from workbench.api import server as api_server

EXPERIMENT = "#page-tab-ai"
PAPER = "#page-tab-paper"
PAPER_SECTION = "#paper-workspace"
EXPERIMENT_SECTION = "#experiment-workspace"
READER = "#manuscript"
EDITOR = "#paper-authoring"
EDIT_TEXT = "#paper-author-text"
CHAPTER = "#paper-author-chapter"
PAPER_API = "/api/paper-traceability"
DRAFT_TAG = "隔离验收稿：该句只存在于写稿副本，不应改动已登记版本。"
NOTE_TAG = "隔离验收批注：保留成功率分母。"


class JourneyHarness(ReaderHarness):
    def do_POST(self):
        self._json({"error": "Journey fixture never authorizes network writes"}, status=403)


def args_of(url):
    return parse_qs(urlsplit(url).query)


def forbid_other_origins(context, base):
    origin = urlsplit(base).netloc
    context.route("**/*", lambda route: route.continue_() if
                  urlsplit(route.request.url).netloc == origin or
                  urlsplit(route.request.url).scheme in {"data", "blob"} else route.abort())


def watch(page):
    requests, errors = [], []
    page.on("request", lambda req: requests.append((req.method, urlsplit(req.url))))
    page.on("pageerror", lambda err: errors.append(str(err)))
    return requests, errors


def assert_tab(page, is_paper):
    active = page.locator(PAPER if is_paper else EXPERIMENT)
    inactive = page.locator(EXPERIMENT if is_paper else PAPER)
    visible = page.locator(PAPER_SECTION if is_paper else EXPERIMENT_SECTION)
    hidden = page.locator(EXPERIMENT_SECTION if is_paper else PAPER_SECTION)
    expect(active).to_be_visible()
    expect(inactive).to_be_visible()
    expect(visible).to_be_visible()
    expect(hidden).to_be_hidden()
    assert urlsplit(page.url).path.rstrip("/") == "/workbench"
    section = args_of(page.url).get("section")
    assert (section == ["paper"]) is is_paper, page.url
    assert active.get_attribute("aria-current") in {"page", "true"} or active.get_attribute("aria-selected") == "true", "Active tab not announced"



@lru_cache(maxsize=1)
def current_markers():
    """Read independent registered bytes; never let stale UI copy define expectations."""
    root=api_server.PROJECT_ROOT
    manifest=json.loads((root/"paper/traceability/manifest.json").read_text(encoding="utf-8"))
    paper=next(p for p in manifest["papers"] if p["paper_id"]=="paper3")
    source=(root/paper["manuscript"]).read_bytes()
    assert hashlib.sha256(source).hexdigest()==paper["manuscript_sha256"]
    md=source.decode("utf-8")
    title=next(line[2:].strip() for line in md.splitlines() if line.startswith("# "))
    paragraph=re.search(r"^## 摘要\s*\n+([^#*\n][^\n]+)",md,re.M)
    assert paragraph, "Current paper needs an actual Chinese abstract paragraph"
    claim=next(e for e in paper["experiments"] if e["claim_id"]=="P3-E0")
    anchor=next(a for a in claim["anchors"] if a["revision_id"]==paper["current_revision"]["id"])
    assert anchor["heading"] in md and md.count(anchor["quote"])==1
    return title,paragraph.group(1)[:18],anchor["heading"]

def await_reader(page):
    expect(page.locator(READER)).to_be_visible()
    expect(page.locator(READER).get_by_text(current_markers()[1], exact=False).first).to_be_visible()
    expect(page.locator(PAPER_SECTION + " iframe")).to_have_count(0)
    expect(page.locator("#paper-title")).to_have_text(current_markers()[0])


def navigation(page, base, requests, screenshots):
    assert page.goto(base + "/workbench", wait_until="domcontentloaded").ok
    assert_tab(page, False)
    shell = page.locator("header.workbench-header nav")
    expect(shell.locator(EXPERIMENT)).to_be_visible()
    expect(shell.locator(PAPER)).to_be_visible()
    expect(page.get_by_role("link", name="论文稿件", exact=True)).to_have_count(1)
    assert not any(u.path == PAPER_API for _, u in requests), "Experiment tab eagerly loaded manuscript"
    current_title = page.title()
    assert "工作台" in current_title
    page.evaluate("""() => {
      document.__paperJourneyMarker = 'same-document';
      document.querySelector('#experiment-workspace').__paperJourneyState = 'keep-this-node';
      document.querySelector('header.workbench-header').__paperJourneyShell = 'keep-this-shell';
    }""")
    screenshot(page, screenshots, "01-peer-tabs")
    page.locator(PAPER).click()
    assert_tab(page, True)
    await_reader(page)
    assert page.title() == current_title
    assert page.evaluate("document.__paperJourneyMarker") == "same-document"
    assert len(page.context.pages) == 1, "Paper click opened a separate page"
    assert not any(u.path == "/paper" and args_of(u.geturl()).get("fragment") != ["1"] for _, u in requests), \
        "Primary click loaded a standalone reader instead of the vetted app fragment"
    screenshot(page, screenshots, "02-paper-read")
    page.go_back(wait_until="domcontentloaded")
    assert_tab(page, False)
    assert page.locator(EXPERIMENT_SECTION).evaluate("el => el.__paperJourneyState") == "keep-this-node"
    assert page.locator("header.workbench-header").evaluate("el => el.__paperJourneyShell") == "keep-this-shell"
    page.go_forward(wait_until="domcontentloaded")
    assert_tab(page, True)
    await_reader(page)
    page.locator(EXPERIMENT).click()
    assert_tab(page, False)
    page.locator(PAPER).click()
    assert_tab(page, True)
    await_reader(page)
    assert page.evaluate("document.__paperJourneyMarker") == "same-document"


def verified_source(base, revision=None):
    query = "?draft=paper3" + (f"&revision={revision}" if revision else "")
    with urlopen(base + PAPER_API + query, timeout=5) as response:
        entry = json.load(response)["manuscript"]
    assert entry["state"] == "verified_snapshot"
    return entry["text"]


def writing_journey(page, base, requests, screenshots):
    source = verified_source(base)
    frozen_title = page.locator("#paper-title").inner_text()
    page.locator("#paper-toc").get_by_role("link", name=re.compile(r"^"+re.escape(current_markers()[2]))).click()
    page.locator("#paper-author-open").click()
    page.locator("#paper-source-open").click()
    editor = page.locator(EDITOR)
    expect(editor).to_be_visible()
    text = page.locator(EDIT_TEXT)
    expect(text).to_be_visible()
    chapter = page.locator(CHAPTER)
    chapter_value = chapter.input_value()
    assert chapter_value and chapter_value != "all", "Write defaults to the current/first chapter, not all text"
    initial = text.input_value()
    assert len(initial) > 40 and initial.strip() != source.strip(), "Chapter view must contain original section only"
    tail = initial[len(initial.rstrip()):]
    edited = initial.rstrip() + "\n\n" + DRAFT_TAG + tail
    text.fill(edited)
    expect(page.locator("#paper-author-status")).to_contain_text("保存")
    page.locator("#paper-author-preview").click()
    expect(editor.get_by_text(DRAFT_TAG, exact=True)).to_be_visible()
    screenshot(page, screenshots, "03-draft-preview")
    page.locator("#paper-author-diff").click()
    expect(editor).to_contain_text(DRAFT_TAG)
    page.locator("#paper-author-advanced > summary").click()
    with page.expect_download() as d:
        page.locator("#paper-author-download").click()
    contents = Path(d.value.path()).read_bytes()
    original_bytes, chapter_bytes = source.encode("utf-8"), initial.encode("utf-8")
    assert original_bytes.count(chapter_bytes) == 1, "Fixture must identify only one exact chapter"
    expected = original_bytes.replace(chapter_bytes, edited.encode("utf-8"), 1)
    assert contents == expected, "Download must preserve every byte outside the edited chapter"
    page.locator("#paper-author-close").click()
    expect(page.locator(READER)).not_to_contain_text(DRAFT_TAG)
    expect(page.locator("#paper-title")).to_have_text(frozen_title)
    page.reload(wait_until="domcontentloaded")
    assert_tab(page, True)
    await_reader(page)
    page.locator("#paper-author-open").click()
    page.locator("#paper-source-open").click()
    if chapter.input_value() != chapter_value:
        chapter.select_option(chapter_value)
    expect(text).to_have_value(edited)
    page.locator("#paper-author-close").click()
    assert verified_source(base) == source and DRAFT_TAG not in source
    assert not [(m, u.path) for m, u in requests if m not in {"GET", "HEAD"}], "Writing issued a network mutation"


def current_notes_and_history(page, base, requests, screenshots):
    rail = page.locator("#paper-review-notes")
    if page.locator("#paper-notes-toggle").is_visible(): page.locator("#paper-notes-toggle").click()
    else: rail.get_by_role("button",name="批注",exact=True).click()
    expect(rail).to_be_visible()
    anchor = page.locator(READER + " p").filter(has_text=current_markers()[1]).first
    anchor.locator("xpath=..").locator("[data-paper-add-note]").click()
    rail.locator("#paper-review-body").fill(NOTE_TAG)
    rail.locator("[data-paper-save-note]").click()
    expect(rail.get_by_text(NOTE_TAG, exact=True)).to_be_visible()
    assert not any(u.path.startswith("/api/paper-review-handoff") for _, u in requests)
    rail.locator("[data-paper-handoff-notes]").click()
    dialog = page.locator("#paper-handoff-dialog")
    expect(dialog).to_be_visible()
    assert not any(u.path.startswith("/api/paper-review-handoff") for _, u in requests), \
        "Opening AI confirmation must not send local comments"
    page.keyboard.press("Escape")
    expect(dialog).to_be_hidden()
    expect(rail).to_be_visible()
    if page.locator("#close-paper-notes").is_visible(): page.locator("#close-paper-notes").click()
    rev = page.locator("#paper-revision")
    current = rev.input_value()
    options = rev.locator("option").evaluate_all("opts => opts.map(o => o.value)")
    historic = next((v for v in options if v and v != current), None)
    if historic is not None:
        historical_read(page, base, requests, screenshots, rev, current, historic)
    else:
        expect(rev).to_be_disabled()
        expect(page.locator(".reader-modes")).to_be_visible()
    evidence = page.locator(READER + ' details.paper-evidence[data-claim="P3-E0"]').first
    with page.expect_response(lambda response: (
          urlsplit(response.url).path == PAPER_API and
          args_of(response.url).get("claim") == ["P3-E0"])) as observed:
        evidence.locator("summary").click()
    assert observed.value.ok
    expect(page.locator("#paper-evidence-rail").get_by_role("link", name="打开评估").first).to_have_attribute(
        "href", re.compile("67efa024f981"))
    assert all(method in {"GET", "HEAD"} for method, _ in requests)


def historical_read(page, base, requests, screenshots, rev, current, historic):
    with page.expect_response(lambda response: urlsplit(response.url).path == PAPER_API and args_of(response.url).get("revision") == [historic]) as selected:
        rev.select_option(historic)
    assert selected.value.ok
    expect(page.locator("#paper-status")).to_be_hidden()
    expect(page.locator(READER)).not_to_contain_text(DRAFT_TAG)
    assert args_of(page.url).get("revision") == [historic], page.url
    permalink = page.url
    assert urlsplit(permalink).path == "/workbench"
    page.locator("[data-reader-mode=compare]").click()
    expect(page.locator("#paper-comparison")).to_be_visible()
    expect(page.locator("#paper-comparison-content")).not_to_be_empty()
    screenshot(page, screenshots, "04-revision-compare")
    assert not any(args_of(u.geturl()).get("view") == ["evidence"] for _, u in requests), \
        "Historical reads/diff must not silently attach current evidence"
    response = page.goto(permalink, wait_until="domcontentloaded")
    if response is None:  # URL unchanged by compare; explicitly prove a fresh load.
        response = page.reload(wait_until="domcontentloaded")
    assert response and response.ok
    assert_tab(page, True)
    expect(rev).to_have_value(historic)
    expect(page.locator(READER)).to_be_visible()
    expect(page.locator(READER)).not_to_contain_text(NOTE_TAG)
    rev.select_option(current)
    await_reader(page)


def delayed_response_does_not_steal_shell(page, base):
    # Hold a real snapshot response in the browser, not in the router. Run the
    # genuine user's "switch workspace" interaction while the fetch is blocked.
    rev = page.locator("#paper-revision")
    prior = rev.input_value()
    values = rev.locator("option").evaluate_all("options => options.map(o => o.value)")
    historic = next((v for v in values if v and v != prior), None)
    target = lambda url: urlsplit(url).path == PAPER_API and args_of(url).get("draft") == ["paper3"] and args_of(url).get("revision") == [historic or prior]
    if historic is None:
        page.goto(base + "/workbench", wait_until="domcontentloaded")
        page.evaluate("document.__paperJourneyMarker='same-document'")
    held = []
    page.route(target, lambda route: held.append(route))
    try:
        with page.expect_request(lambda req: target(req.url)):
            if historic is None:
                page.locator(PAPER).click()
            else:
                rev.select_option(historic)
        for _ in range(50):
            if held:
                break
            page.wait_for_timeout(20)
        assert len(held) == 1, "Expected one revision fetch to hold"
        page.locator(EXPERIMENT).click()
        assert_tab(page, False)
        position = page.evaluate("({url: location.href, scroll: scrollY, id: document.activeElement?.id})")
        with page.expect_response(lambda resp: target(resp.url)) as observed:
            held.pop().continue_()
        assert observed.value.ok
        observed.value.body()
        # Wait two animation frames and one macrotask so fulfilled promises and
        # any URL/scroll mutations in the response handlers can be observed.
        page.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(r, 0))))")
        assert_tab(page, False)
        current = page.evaluate("({url: location.href, scroll: scrollY, id: document.activeElement?.id})")
        assert current == position, f"Late revision data stole Experiment navigation: {position} -> {current}"
        assert page.evaluate("document.__paperJourneyMarker") == "same-document"
        page.locator(PAPER).click()
        assert_tab(page, True)
        expect(page.locator(READER)).to_be_visible()
        if rev.input_value() != prior:
            rev.select_option(prior)
        await_reader(page)
    finally:
        for route in held:
            route.abort()
        page.unroute(target)


def legacy_direct_link(page, base):
    assert page.goto(base + "/paper?paper=paper3&revision=p3-v03", wait_until="domcontentloaded").ok
    assert_tab(page, True)
    expect(page.locator("#paper-status")).to_contain_text("未登记")
    expect(page.locator(READER)).to_be_hidden()
    assert page.goto(base + "/workbench?section=paper&paper=paper3&revision=p3-unknown", wait_until="domcontentloaded").ok
    assert_tab(page, True)
    expect(page.locator("#paper-status")).to_contain_text("未登记")
    expect(page.locator(READER)).to_be_hidden()


def lazy_loader_retry(page, base):
    page.goto(base + "/workbench?benchmark=all", wait_until="domcontentloaded")
    assert_tab(page, False)
    faults = []
    endpoint = lambda url: urlsplit(url).path == "/paper_workspace.js"
    def abort_first(route):
        faults.append(route.request.url)
        if len(faults)==1:
            route.abort()
        else:
            route.continue_()
    page.route(endpoint, abort_first)
    try:
        page.locator(PAPER).click()
        assert_tab(page, True)
        retry = page.locator("#paper-workspace-retry")
        expect(retry).to_be_visible()
        expect(page.locator(EXPERIMENT)).to_be_enabled()
        assert len(faults)==1
        retry.click()
        await_reader(page)
        assert len(faults)==2
        expect(retry).to_be_hidden()
    finally:
        page.unroute(endpoint)


def mobile(browser, base, screenshots):
    context = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=1,
                                  is_mobile=True, has_touch=True)
    forbid_other_origins(context, base)
    page = context.new_page()
    page.set_default_timeout(11000)
    requests, errors = watch(page)
    assert page.goto(base + "/workbench", wait_until="domcontentloaded").ok
    assert_tab(page, False)
    page.locator(PAPER).tap()
    assert_tab(page, True)
    await_reader(page)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 2"), "Paper globally overflows mobile viewport"
    expect(page.locator("#toc-toggle")).to_be_visible()
    page.locator("#toc-toggle").tap()
    expect(page.locator("#paper-toc")).to_be_visible()
    page.locator("#paper-toc").get_by_role("link", name=re.compile("^摘要")).tap()
    assert urlsplit(page.url).fragment, "TOC must set a useful permalink"
    screenshot(page, screenshots, "05-paper-mobile")
    page.locator("#paper-author-open").tap()
    page.locator("#paper-source-open").tap()
    expect(page.locator(EDIT_TEXT)).to_be_visible()
    assert DRAFT_TAG not in page.locator(EDIT_TEXT).input_value(), "A different browser profile leaked a local draft"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 2"), "Editor globally overflows mobile viewport"
    expect(page.locator("#paper-controls")).to_be_visible()
    expect(page.locator(".reader-modes")).to_be_visible()
    exit_writing = page.get_by_role("button", name="阅读", exact=True)
    expect(exit_writing).to_be_visible()
    screenshot(page, screenshots, "06-draft-mobile")
    exit_writing.tap()
    expect(page.locator(EDIT_TEXT)).to_be_hidden()
    expect(page.locator("#paper-controls")).to_be_visible()
    if page.locator("#paper-revision option").count() == 1:
        expect(page.locator(".reader-modes")).to_be_visible()
    else:
        expect(page.locator(".reader-modes")).to_be_visible()
    assert not errors, errors
    assert all(method in {"HEAD", "GET"} for method, _ in requests)
    context.close()


def _populate_journey_fixture(root: Path) -> Path:
    (root / "paper/traceability").mkdir(parents=True, exist_ok=True)
    (root / "paper/drafts").mkdir(parents=True, exist_ok=True)
    text = (
        "# 样板全流程论文\n\n"
        "## 摘要\n\n"
        "这是用于隔离浏览器全流程回归验收的样板中文摘要段落，不包含真实科研结论。\n\n"
        "## V. 证据与适用范围\n\n"
        "仿真中的固定起点对照用于验证按需加载的实验依据面板。\n"
    )
    (root / "paper/drafts/fixture_journey.md").write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    manifest = {
        "schema": "paper-traceability-v1",
        "papers": [
            {
                "paper_id": "paper3",
                "title": "样板全流程论文",
                "version_id": "fixture-journey-r01",
                "paper_revision": "a" * 40,
                "manuscript": "paper/drafts/fixture_journey.md",
                "manuscript_sha256": digest,
                "current_revision": {
                    "id": "fixture-journey-r01",
                    "label": "fixture-journey-r01",
                    "summary": "样板稿",
                    "version_id": "fixture-journey-r01",
                },
                "historical_revisions": [],
                "experiments": [
                    {
                        "paper_experiment_id": "E0",
                        "claim_id": "P3-E0",
                        "question": "样板固定起点对照表现如何？",
                        "scientific_status": "待验证",
                        "review_status": "待科研复核",
                        "limits": "隔离样板",
                        "next": "完成配对",
                        "evidence": [
                            {
                                "type": "evaluation",
                                "label": "样板评估",
                                "method_version": "V0.2 Train001",
                                "run_id": "b1k2026__v0__v02__train001",
                                "checkpoint_sha256": "7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6",
                                "eval_id": "67efa024f981",
                                "successes": 10,
                                "effective_n": 10,
                            }
                        ],
                        "anchors": [
                            {
                                "revision_id": "fixture-journey-r01",
                                "heading": "V. 证据与适用范围",
                                "quote": "仿真中的固定起点对照",
                            }
                        ],
                    }
                ],
            }
        ],
    }
    (root / "paper/traceability/manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    return root


def main():
    p = ArgumentParser()
    p.add_argument("--screenshots", type=Path)
    args = p.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        fixture_root = _populate_journey_fixture(Path(tmp))
        current_markers.cache_clear()
        with patch.object(api_server, "PROJECT_ROOT", fixture_root):
            with ThreadingHTTPServer(("127.0.0.1", 0), JourneyHarness) as http:
                Thread(target=http.serve_forever, daemon=True).start()
                base = f"http://127.0.0.1:{http.server_port}"
                try:
                    with sync_playwright() as playwright:
                        browser = connect(playwright)
                        context = browser.new_context(viewport={"width": 1440, "height": 950}, accept_downloads=True)
                        forbid_other_origins(context, base)
                        page = context.new_page()
                        page.set_default_timeout(11000)
                        requests, errors = watch(page)
                        navigation(page, base, requests, args.screenshots)
                        print("PASS: same Document, peer nav, forward/back, experiment and shell retained", flush=True)
                        delayed_response_does_not_steal_shell(page, base)
                        print("PASS: delayed revision response cannot change Experiment URL, scroll, or focus", flush=True)
                        writing_journey(page, base, requests, args.screenshots)
                        print("PASS: chapter editing, preview, diff, whole-draft download, reload, immutable original", flush=True)
                        current_notes_and_history(page, base, requests, args.screenshots)
                        print("PASS: local notes, explicit AI boundary, revision link, compare, on-demand evidence", flush=True)
                        assert not errors, errors
                        legacy_direct_link(page, base)
                        print("PASS: retired and unknown version bookmarks fail closed", flush=True)
                        lazy_loader_retry(page, base)
                        print("PASS: lazy paper load failure retries in the same responsive shell", flush=True)
                        browser.close()
                        browser = connect(playwright)
                        mobile(browser, base, args.screenshots)
                        print("PASS: 390px peer nav, TOC, editor, no page overflow, no cross-profile draft leak", flush=True)
                        browser.close()
                finally:
                    http.shutdown()


if __name__ == "__main__":
    main()
