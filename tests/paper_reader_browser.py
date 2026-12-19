"""Isolated browser acceptance for the real Workbench manuscript entry.

Run from the checkout with Python Playwright and Chromium installed:
  PYTHONPATH=.:src PAPER_TEST_CHROMIUM=/path/to/chromium \
    python tests/paper_reader_browser.py --screenshots /tmp/manuscript-check
Without PAPER_TEST_CHROMIUM, Playwright's installed Chromium is used.
The real HTTP handler, papers, metadata and UI assets are used. Only unrelated
runtime endpoint responses and one evaluation catalog row are fixture data.
This never starts the production Workbench or modifies a manuscript.
"""
import argparse
import hashlib
from collections import Counter
from http.server import ThreadingHTTPServer
import json
import os
import re
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, urlsplit
from urllib.error import HTTPError
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright

from workbench.api import server as api

PAPER_PATH = "/api/paper-traceability"
ROUTE_SHELL_FIXTURES = dict(
    jobs=[], runs=[], experiments=[], devices=[], detail=None, live=None,
    comparisons=[], schemes=[], nodes=[], edges=[],
)


class RegisteredCatalogFixture:
    """Instrument catalog lookup without importing runtime evaluation assets."""

    retrieved = Counter()

    def snapshot_for(self, job_id, *, kind, paper_evidence):
        assert kind == "b1k2026_websocket" and paper_evidence
        self.retrieved[job_id] += 1
        if job_id != "67efa024f981":
            return None
        # A controlled provenance/link fixture with the same registered ID and
        # expected value. Never used in screenshots of linked evidence.
        sha = "7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6"
        return dict(id=job_id, state="complete", requested_episodes=10,
                    checkpoint_sha256=sha, stage_protocol="diagnostic-stage-v1",
                    policy_identity=dict(training_identity=dict(
                        run_id="b1k2026__v0__v02__train001",
                    )),
                    stage_metric_records=[dict(valid=True, sequence_success=True)
                                          for _ in range(10)])


class ReaderHarness(api.Handler):
    launch_manager = RegisteredCatalogFixture()

    def do_GET(self):
        path = urlsplit(self.path).path
        if path.startswith("/api/") and path != PAPER_PATH:
            self._json(ROUTE_SHELL_FIXTURES)
        else:
            super().do_GET()


def body(url):
    with urlopen(url, timeout=5) as response:
        return response.read()


def connect(playwright):
    executable = os.environ.get("PAPER_TEST_CHROMIUM") or None
    args = ["--no-sandbox", "--disable-dev-shm-usage"]
    if executable:
        args += ["--single-process", "--no-zygote", "--in-process-gpu"]
    return playwright.chromium.launch(executable_path=executable, args=args)


def status(url):
    try:
        with urlopen(url, timeout=5) as response:
            return response.status
    except HTTPError as error:
        return error.code


def check_reader_api(base):
    lane = ReaderHarness.launch_manager
    lane.retrieved.clear()
    reader = json.loads(body(f"{base}{PAPER_PATH}?view=reader"))
    paper = next(p for p in reader["papers"] if p["paper_id"] == "paper3")
    assert paper["revisions"], "Paper 3 needs a registered revision"
    a = json.loads(body(f"{base}{PAPER_PATH}?draft=paper3"))["manuscript"]
    assert a["state"] == "verified_snapshot"
    assert hashlib.sha256(a["text"].encode("utf-8")).hexdigest() == a["manuscript_sha256"]
    assert not lane.retrieved, "Default reader/catalog unexpectedly reads evaluation jobs"
    for v in paper["revisions"]:
        assert len(v["revision"]) == 40
        assert v["revision"] in v["url"]
    assert status(f"{base}{PAPER_PATH}?draft=unregistered") == 404
    assert not lane.retrieved
    return paper


def attach_observers(page):
    requests, page_errors = [], []
    page.on("request", lambda r: requests.append(urlsplit(r.url)) if r.method == "GET" else None)
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))
    return requests, page_errors


def expect_lazy(requests):
    for r in requests:
        assert r.path != PAPER_PATH or r.query, "Legacy all-evidence query happened before user interaction"
        if r.path == PAPER_PATH:
            assert parse_qs(r.query).get("view") != ["evidence"], "Evidence request fired automatically"
        assert r.path not in {"/api/rollouts", "/api/evaluations", "/api/evaluation-matrix"}, r.geturl()


def screenshot(page, directory, label, **kwargs):
    if directory is not None:
        page.evaluate("document.fonts.ready")
        page.screenshot(path=str(directory / (label + ".png")), animations="disabled", **kwargs)


def check_reader_desktop(browser, base, paper, screenshots):
    page = browser.new_page(viewport={"width": 1440, "height": 950})
    page.set_default_timeout(8000)
    requests, errors = attach_observers(page)
    lane = ReaderHarness.launch_manager
    lane.retrieved.clear()
    assert page.goto(f"{base}/workbench", wait_until="domcontentloaded").ok
    entry = page.get_by_role("link", name="论文稿件", exact=True)
    expect(entry).to_be_visible()
    screenshot(page, screenshots, "01-工作台论文稿件入口",
               clip={"x": 0, "y": 0, "width": 1440, "height": 380})
    entry.click()
    expect(page).to_have_url(re.compile(r"/workbench\?[^#]*\bsection=paper\b"))
    article = page.get_by_role("article", name="稿件正文")
    expect(article).to_be_visible()
    draft = json.loads(body(f"{base}{PAPER_PATH}?draft=paper3"))["manuscript"]
    title = next(line[2:].strip() for line in draft["text"].splitlines() if line.startswith("# "))
    expect(page.locator("#paper-title")).to_have_text(title)
    toc = page.get_by_role("navigation", name="章节目录")
    expect(toc).to_be_visible()
    expect(toc.get_by_role("link", name="摘要", exact=True)).to_be_visible()
    # Opening the current manuscript is enough for the initial UI. Evaluation
    # reads must occur only after the user inspects a paragraph's evidence.
    expect_lazy(requests)
    assert not lane.retrieved
    screenshot(page, screenshots, "02-论文稿件默认阅读视图")
    if next(v for v in paper["revisions"] if v["current"]).get("summary"):
        revision_details = page.locator("#paper-changes")
        revision_details.locator("summary").click()
        expect(revision_details).to_contain_text(
            next(v for v in paper["revisions"] if v["current"])["summary"]
        )
        revision_details.locator("summary").click()

    def claim_mark(claim_id):
        e = next(e for e in paper["experiments"] if e["claim_id"] == claim_id)
        return next(a["heading"] for a in e["anchors"] if a["revision_id"] == draft["revision_id"])
    target = toc.get_by_role("link", name=claim_mark("P3-E0"), exact=True)
    expect(target).to_be_visible()
    target.click()
    assert urlsplit(page.url).fragment, "Chapter click didn't establish a shareable anchor"
    anchor = article.get_by_role("heading", name=claim_mark("P3-E0"), exact=True)
    expect(anchor).to_be_in_viewport()
    matched = article.locator('details.paper-evidence[data-claim="P3-E0"]').first
    opener = matched.locator("summary")
    expect(opener).to_be_visible()
    expect_lazy(requests)
    with page.expect_response(lambda response: (
           urlsplit(response.url).path == PAPER_PATH and
           parse_qs(urlsplit(response.url).query).get("view") == ["evidence"] and
           parse_qs(urlsplit(response.url).query).get("claim") == ["P3-E0"]
    )) as receipt:
        opener.click()
    assert receipt.value.ok
    expect(matched).to_have_attribute("open", "")
    panel = page.locator("#paper-evidence-rail")
    limits = receipt.value.json()["experiment"].get("limits")
    if limits:
        expect(panel).to_contain_text(limits)
    evidence_link = panel.get_by_role("link", name="打开评估").first
    expect(evidence_link).to_have_attribute("href", re.compile("67efa024f981"))
    assert "67efa024f981" in lane.retrieved
    assert len(lane.retrieved) <= len(receipt.value.json()["experiment"]["evidence"]) * 2
    page.get_by_role("button", name="关闭实验依据").click()
    expect(matched).not_to_have_attribute("open", "")

    # E2 has no measurement. Screen capture of this panel has no synthetic result.
    toc.get_by_role("link", name=claim_mark("P3-E2"), exact=True).click()
    pending = article.locator('details.paper-evidence[data-claim="P3-E2"]')
    with page.expect_response(lambda response: (
           urlsplit(response.url).path == PAPER_PATH and
           parse_qs(urlsplit(response.url).query).get("claim") == ["P3-E2"]
    )) as pending_receipt:
        pending.locator("summary").click()
    assert pending_receipt.value.ok
    expect(panel).to_contain_text("待验证")
    expect(panel).to_contain_text("还没有可引用的实验结果")
    assert "%" not in panel.inner_text()
    # Keep the paragraph immediately above the badge visible in the capture.
    pending.evaluate("e => e.scrollIntoView({block: 'center'})")
    screenshot(page, screenshots, "04-段落旁实验依据")
    page.get_by_role("button", name="关闭实验依据").click()

    version = page.get_by_label("稿件版本")
    expect(version).to_be_visible()
    available = paper["revisions"]
    if len(available) > 1:
        current = next(v for v in available if v["current"])
        historic = next(v for v in available if not v["current"])
        request_count = sum(r.path == PAPER_PATH and
                            parse_qs(r.query).get("view") == ["evidence"] for r in requests)
        with page.expect_response(lambda response: (
            urlsplit(response.url).path == PAPER_PATH and
            parse_qs(urlsplit(response.url).query).get("revision") == [historic["id"]]
        )) as historical:
            version.select_option(historic["id"])
        assert historical.value.ok
        history = historical.value.json()["manuscript"]
        expect(version).to_have_value(historic["id"])
        if history["state"] == "verified_snapshot":
            old_title = next(line[2:].strip() for line in history["text"].splitlines() if line.startswith("# "))
            expect(page.locator("#paper-title")).to_have_text(old_title)
            assert not article.locator("details.paper-evidence").count(), "Current revision's anchors leaked to historical draft"
        else:
            assert history["state"] == "snapshot_unavailable"
            expect(page.locator(f'a[href="{historic["url"]}"]').first).to_be_visible()
        loaded = [r for r in requests if r.path == PAPER_PATH and
                  parse_qs(r.query).get("revision") == [historic["id"]]]
        assert loaded, "History was selected without fetching the registered immutable revision"
        version.select_option(current["id"])
        expect(page.locator("#paper-title")).to_have_text(title)
        assert request_count == sum(r.path == PAPER_PATH and
                                    parse_qs(r.query).get("view") == ["evidence"] for r in requests)
    else:
        assert version.locator("option").count() == 1, "UI invented a revision not in the catalog"

    # Use the reader's explicit back affordance; do not depend on history after
    # chapter hashes or switching revisions.
    page.locator("#page-tab-ai").click()
    assert urlsplit(page.url).path == "/workbench"
    assert parse_qs(urlsplit(page.url).query).get("section") != ["paper"]
    expect(page.get_by_role("link", name="论文稿件", exact=True)).to_be_visible()
    assert not errors, errors
    page.close()


def check_mobile(browser, base, screenshots):
    page = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=1,
                            is_mobile=True, has_touch=True)
    page.set_default_timeout(8000)
    requests, errors = attach_observers(page)
    page.goto(f"{base}/workbench", wait_until="domcontentloaded")
    page.get_by_role("link", name="论文稿件", exact=True).tap()
    article = page.get_by_role("article", name="稿件正文")
    expect(article).to_be_visible()
    expect(page.locator("#paper-title")).not_to_be_empty()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 2"), "Mobile page horizontally overflows"
    expect_lazy(requests)
    screenshot(page, screenshots, "03-论文稿件手机阅读视图")
    toggle = page.get_by_role("button", name=re.compile("^章节目录"))
    expect(toggle).to_be_visible()
    toc = page.get_by_role("navigation", name="章节目录")
    toggle.tap()
    expect(toc).to_be_visible()
    toc.get_by_role("link", name="摘要", exact=True).tap()
    expect(article.get_by_role("heading", name="摘要", exact=True)).to_be_in_viewport()
    assert not errors, errors
    page.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    with ThreadingHTTPServer(("127.0.0.1", 0), ReaderHarness) as http:
        Thread(target=http.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{http.server_port}"
            old = body(f"{base}/ai")
            assert b'id="agent-board"' in old
            assert b'id="agent-tab-task"' in old
            assert b'id="agent-tab-results"' in old
            data = check_reader_api(base)
            with sync_playwright() as pw:
                browser = connect(pw)
                check_reader_desktop(browser, base, data, args.screenshots)
                browser.close()
                # Single-process container Chromium may stop after closing its final context.
                browser = connect(pw)
                check_mobile(browser, base, args.screenshots)
                browser.close()
        finally:
            http.shutdown()
    print("PASS: actual Workbench and reader HTTP routes, registered manuscript, deep link, lazy paragraph evidence, revisions, workbench return, and mobile")


if __name__ == "__main__":
    main()
