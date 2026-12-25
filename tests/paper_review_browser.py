"""Browser regression for local manuscript review and explicit AI handoffs.

Uses the same isolated HTTP harness as paper_reader_browser.py. No Workbench
service, experiment, manuscript, or real author note is changed. All notes
and AI receipts created by this test are synthetic disposable browser data.
"""
import argparse
import hashlib
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import expect, sync_playwright

from paper_reader_browser import (
    PAPER_PATH, ReaderHarness, body, check_reader_api, connect, screenshot,
)

CANDIDATE = "synthetic QA receipt only"
NOTE = "隔离验收用批注：这段要保留原有条件限定。"
SECTION = "VI. 已有结果与讨论（探索性证据）"


def request(page, **wanted):
    def match(response):
        url = urlsplit(response.url)
        if url.path != PAPER_PATH:
            return False
        query = parse_qs(url.query)
        return all(query.get(key) == [value] for key, value in wanted.items())
    return page.expect_response(match)


def setup_reader(page, base):
    page.set_default_timeout(8000)
    page.goto(f"{base}/workbench", wait_until="domcontentloaded")
    page.get_by_role("link", name="论文稿件", exact=True).click()
    expect(page.locator("#paper-title")).to_contain_text("任务优先级运动学引导")
    expect(page.locator("#manuscript")).to_be_visible()


def compare(body_json, paper):
    model = body_json["comparison"]
    assert model["state"] in {"verified", "available", "verified_snapshot", "ready", "snapshot_unavailable"}, model["state"]
    known = {v["id"]: v["revision"] for v in paper["revisions"]}
    assert model["from"]["revision"] == known["p3-v03"]
    assert model["to"]["revision"] == known["p3-v04"]
    assert isinstance(model["rows"], list)
    if model["state"] == "snapshot_unavailable":
        assert not model["rows"]
    else:
        assert model["rows"], "Neither inserted nor deleted frozen text can be blank"
        assert sum(model["summary"].get(k, 0) for k in ("added", "removed", "changed", "ambiguous")) > 0
    for row in model["rows"]:
        if row["state"] == "ambiguous" or row["numeric_state"] != "aligned":
            assert not row["numeric"], "Response asserts numeric changes on an ambiguous/unmatched row"
        for change in row["numeric"]:
            assert change["before"] != change["after"]
            assert change["unit"], "Compare must retain the actual matched unit or marker"
    return model


def page_has_chapter(page, heading):
    current = page.locator('#paper-toc [aria-current="location"]')
    expect(current).to_have_text(heading)


def test_desktop_compare(page, base, paper, shots):
    page.goto(f"{base}/workbench", wait_until="domcontentloaded")
    compare_calls = []
    page.on("request", lambda event: compare_calls.append(event)
            if parse_qs(urlsplit(event.url).query).get("view") == ["compare"] else None)
    page.get_by_role("link", name="论文稿件", exact=True).click()
    expect(page.locator("#paper-title")).to_contain_text("任务优先级运动学引导")
    assert not compare_calls, "A normal read loaded a diff before the author asked for one"
    assert page.locator("#paper-revision").input_value() == "p3-v04"
    page.locator("#paper-toc").get_by_role("link", name=SECTION, exact=True).click()
    active_hash = urlsplit(page.url).fragment
    assert active_hash
    page_has_chapter(page, SECTION)
    with request(page, view="compare", paper="paper3", **{"from":"p3-v03","to":"p3-v04"}) as response:
        page.get_by_role("button", name="修订痕迹", exact=True).click()
    assert response.value.ok
    checked = compare(response.value.json(), paper)
    assert checked["state"] != "snapshot_unavailable", "Cloud test checkout should have both frozen snapshots"
    expect(page.get_by_role("button", name="修订痕迹", exact=True)).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#paper-baseline")).to_have_value("p3-v03")
    expect(page.locator("#paper-revision")).to_have_value("p3-v04")
    expect(page.locator("#manuscript")).to_be_visible()
    page_has_chapter(page, SECTION)
    assert page.locator("#manuscript math").count() > 0, "TeX did not render as local MathML"
    assert page.locator("#manuscript .revision-mark").count() > 0 or page.locator("#paper-revision-status").is_visible()
    screenshot(page, shots, "01-稿件修订痕")

    page.locator('[data-reader-mode=compare]').click()
    expect(page.locator('[data-reader-mode=compare]')).to_have_attribute("aria-pressed", "true")
    comparison = page.get_by_role("region", name="两版对照")
    expect(comparison).to_be_visible()
    expect(comparison).to_contain_text("Paper V0.3")
    expect(comparison).to_contain_text("Paper V0.4")
    changes_only = page.get_by_label("仅看改动")
    expect(changes_only).to_be_checked()
    if shots:
        summary_diff = comparison.locator('.paper-diff-section[data-paper-section="摘要"]')
        expect(summary_diff).to_be_visible()
        saved_scroll = page.evaluate("window.scrollY")
        # Capture an actual common chapter where both revisions have prose.
        summary_diff.evaluate("e => e.scrollIntoView({block:'start'})")
        screenshot(page, shots, "02-两版并排对照")
        page.evaluate("y => window.scrollTo(0,y)", saved_scroll)
    diff_pair = comparison.locator(".diff-pair").first
    assert len(diff_pair.evaluate("e => getComputedStyle(e).gridTemplateColumns").split()) == 2
    changes_only.uncheck()
    expect(changes_only).not_to_be_checked()
    if any(section.get("unchanged", 0) for section in checked["sections"]):
        expect(comparison.get_by_text("个段落一致", exact=False).first).to_be_visible()
    changes_only.check()
    only_numbers = page.get_by_label("仅数值变化")
    only_numbers.check()
    expect(only_numbers).to_be_checked()
    numeric_count = sum(len(row["numeric"]) for row in checked["rows"])
    if numeric_count == 0:
        expect(comparison.locator(".diff-numeric")).to_have_count(0)
        expect(comparison.get_by_text("没有对齐的数值变化", exact=False)).to_be_visible()
    else:
        assert comparison.locator(".diff-numeric li").count() <= numeric_count
    only_numbers.uncheck()
    load_more = comparison.get_by_role("button", name="加载更多变动", exact=True)
    if checked.get("next_offset") is not None:
        expect(load_more).to_be_visible()
        count = comparison.locator(".paper-diff-row").count()
        with request(page, view="compare", offset=str(checked["next_offset"])) as response:
            load_more.click()
        assert response.value.ok
        assert comparison.locator(".paper-diff-row").count() > count
    page.get_by_role("button", name="正文", exact=True).click()
    expect(page.locator("#manuscript")).to_be_visible()
    page_has_chapter(page, SECTION)
    assert urlsplit(page.url).fragment == active_hash
    expect(page.locator("#manuscript").get_by_role("heading",name=SECTION,exact=True)).to_be_in_viewport()

    # The selector must support either pair direction rather than a fixed
    # latest-vs-oldest comparison.
    page.locator('[data-reader-mode=compare]').click()
    expect(comparison).to_contain_text("Paper V0.3")
    with request(page, view="compare", paper="paper3", **{"from":"p3-v04","to":"p3-v03"}) as reversed_response:
        page.locator("#paper-revision").select_option("p3-v03")
    assert reversed_response.value.ok
    reversed_model = reversed_response.value.json()["comparison"]
    assert reversed_model["from"]["revision_id"] == "p3-v04"
    assert reversed_model["to"]["revision_id"] == "p3-v03"
    assert reversed_model["summary"]["added"] == checked["summary"]["removed"]
    assert reversed_model["summary"]["removed"] == checked["summary"]["added"]
    expect(page.locator("#paper-baseline")).to_have_value("p3-v04")
    expect(page.locator("#paper-revision")).to_have_value("p3-v03")
    return checked


def receipt_file(packet, *, matches=True):
    base = packet["base_revision"]
    note = packet["comments"][0]
    report = dict(
        schema="memoryvla.paper-review.receipts.v1", paper_id=packet["paper_id"],
        base_revision=dict(id=base["id"], sha=base["sha"] if matches else "8" * 40),
        receipts=[dict(
            comment_id=note["comment_id"], note_updated_at=note["note_updated_at"],
            resolution="applied", why=CANDIDATE,
            result_revision=dict(id="proposed-v05", sha="9" * 40),
        )],
    )
    return dict(name="isolated-receipt.json", mimeType="application/json",
                buffer=json.dumps(report, ensure_ascii=False).encode("utf-8"))


def test_local_notes(page, base, shots):
    setup_reader(page, base)
    paper_slug = page.locator("#paper-revision").input_value()
    assert paper_slug == "p3-v04"
    clause = page.locator("#manuscript p").filter(has_text="策略需要协调底盘、躯干和双臂").first
    expect(clause).to_be_visible()
    text_at_start = clause.inner_text()
    page.locator("#paper-notes-toggle").click()
    rail = page.locator("#paper-review-notes")
    expect(rail).to_be_visible()

    # Use the actual draft paragraph's affordance, carrying its anchor into the note.
    section_add = clause.locator("[data-paper-add-note]")
    if not section_add.count():
        section_add = clause.locator("xpath=..").locator("[data-paper-add-note]").first
    if not section_add.count():
        section_add = clause.locator("xpath=following-sibling::*[1]").locator("[data-paper-add-note]").first
    section_add.click()
    field = rail.locator("#paper-review-body")
    expect(field).to_be_visible()
    field.fill(NOTE)
    rail.locator("[data-paper-save-note]").click()
    note = rail.locator("li[data-paper-note-id]").filter(has_text=NOTE)
    expect(note).to_be_visible()
    assert clause.inner_text() == text_at_start, "Comment changed the manuscript prose"
    top_overlap = round(page.evaluate(
        """() => document.querySelector('.reader-header').getBoundingClientRect().bottom -
                 document.querySelector('#paper-review-notes .reader-evidence-head').getBoundingClientRect().top"""
    ))
    assert top_overlap <= 1, "Sticky toolbar overlaps the desktop notes rail header"
    screenshot(page, shots, "03-段落批注-测试便签")

    page.reload(wait_until="domcontentloaded")
    expect(page.locator("#paper-title")).to_contain_text("任务优先级运动学引导")
    if rail.is_hidden():
        page.locator("#paper-notes-toggle").click()
    expect(note).to_be_visible()

    with page.expect_download() as event:
        rail.locator("[data-paper-export-notes]").click()
    with TemporaryDirectory() as directory:
        output = Path(directory) / "handoff.json"
        event.value.save_as(str(output))
        packet = json.loads(output.read_text(encoding="utf-8"))
    assert packet["schema"] == "memoryvla.paper-review.handoff.v1"
    assert packet["paper_id"] == "paper3" and packet["base_revision"]["id"] == "p3-v04"
    assert len(packet["base_revision"]["sha"]) == 40
    assert packet["base_revision"]["sha"] in packet["base_revision"]["source_url"]
    assert len(packet["comments"]) == 1
    comment = packet["comments"][0]
    assert comment["body"] == NOTE and comment["anchor"]["quote"] in text_at_start
    assert comment["anchor"]["heading"] == "摘要", comment["anchor"]
    assert comment["note_updated_at"], "Receipt cannot be tied to latest note edit"

    # Simulate a stale anchor in the isolated browser, not a changed Git file.
    storage_key = "memoryvla:paper-review:v1:paper3:p3-v04:" + packet["base_revision"]["sha"]
    raw = page.evaluate("(key) => localStorage.getItem(key)", storage_key)
    assert raw, "Note is not stored in the frozen revision scope"
    broken = json.loads(raw)
    broken["notes"][0]["quote"] = "＊" * len(broken["notes"][0]["quote"])
    page.evaluate("([key,value]) => localStorage.setItem(key, value)",
                  [storage_key,json.dumps(broken,ensure_ascii=False)])
    page.reload(wait_until="domcontentloaded")
    expect(page.locator("#paper-title")).to_contain_text("任务优先级运动学引导")
    if rail.is_hidden():
        page.locator("#paper-notes-toggle").click()
    expect(note).to_contain_text("原文位置待核对")
    expect(note.get_by_role("button",name="跳到原文")).to_be_disabled()
    expect(rail.locator("[data-paper-export-notes]")).to_be_disabled()
    page.evaluate("([key,value]) => localStorage.setItem(key, value)", [storage_key,raw])
    page.reload(wait_until="domcontentloaded")
    expect(page.locator("#paper-title")).to_contain_text("任务优先级运动学引导")
    if rail.is_hidden():
        page.locator("#paper-notes-toggle").click()
    expect(note).to_be_visible()
    expect(note.get_by_role("button",name="跳到原文")).to_be_enabled()

    ingest = rail.locator("input[data-paper-import-receipts]")
    ingest.set_input_files(receipt_file(packet, matches=False))
    expect(note).to_be_visible()
    expect(rail.get_by_text(CANDIDATE, exact=False)).to_have_count(0)
    ingest.set_input_files(receipt_file(packet, matches=True))
    expect(rail.get_by_text(CANDIDATE, exact=False)).to_be_visible()
    expect(note).to_be_visible()
    expect(page.locator("#paper-revision")).to_have_value("p3-v04")
    assert clause.inner_text() == text_at_start, "AI receipt changed frozen manuscript prose"

    page.locator("#paper-revision").select_option("p3-v03")
    expect(page.locator("#paper-title")).to_contain_text("可恢复性引导")
    assert not page.locator("#manuscript [data-paper-add-note]:visible").count()
    if rail.is_visible():
        expect(rail.get_by_text(NOTE, exact=False)).to_have_count(0)
    page.locator("#paper-revision").select_option("p3-v04")
    expect(page.locator("#paper-title")).to_contain_text("任务优先级运动学引导")
    if rail.is_hidden():
        page.locator("#paper-notes-toggle").click()
    expect(note).to_be_visible()



def test_local_fork(page, base):
    setup_reader(page, base)
    assert page.locator("#paper-revision").input_value() == "p3-v04"
    draft = json.loads(body(f"{base}{PAPER_PATH}?draft=paper3"))["manuscript"]["text"]
    page.locator("#paper-author-open").click()
    dialog = page.locator("#paper-authoring")
    expect(dialog).to_be_visible()
    dialog.locator("#paper-author-chapter").select_option("all")
    editable = dialog.locator("#paper-author-text")
    assert editable.input_value() == draft, "Fork was not based on exact frozen Markdown"
    suffix = "\n\n临时验收补充词（只在下载副本）\n"
    editable.fill(draft+suffix)
    dialog.locator("#paper-author-preview").click()
    expect(dialog.get_by_text("临时验收补充词（只在下载副本）", exact=False).last).to_be_visible()
    with page.expect_download() as event:
        dialog.locator("#paper-author-download").click()
    assert event.value.suggested_filename.endswith(".md")
    with TemporaryDirectory() as directory:
        output = Path(directory) / "candidate.md"
        event.value.save_as(str(output))
        assert output.read_text(encoding="utf-8").endswith(suffix)
    assert json.loads(body(f"{base}{PAPER_PATH}?draft=paper3"))["manuscript"]["text"] == draft

def test_mobile_review(pw, base, shots):
    browser = connect(pw)
    page = browser.new_page(viewport={"width":390,"height":844}, device_scale_factor=1,
                            is_mobile=True, has_touch=True)
    try:
        setup_reader(page, base)
        page.locator('[data-reader-mode=compare]').tap()
        expect(page.get_by_role("region", name="两版对照")).to_be_visible()
        expect(page.locator("#paper-baseline")).to_have_value("p3-v03")
        diff_pair = page.locator("#paper-comparison .diff-pair").first
        expect(diff_pair).to_be_visible()
        assert len(diff_pair.evaluate("e => getComputedStyle(e).gridTemplateColumns").split()) == 1
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 2")
        screenshot(page, shots, "04-手机两版对照")
        page.get_by_role("button", name="正文", exact=True).tap()
        expect(page.locator("#manuscript")).to_be_visible()
        page.locator("#paper-notes-toggle").tap()
        expect(page.locator("#paper-review-notes")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 2")
    finally:
        browser.close()


def main():
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from workbench.api import server as api_server
    from workbench.paper_traceability import _local_git_blob

    repo = Path(__file__).resolve().parents[1]
    frozen_registry_commit = "be2b6d9297ab245c2150798662f53b2d5b1c950f"
    frozen_draft_commit = "c19648e1bd702a2f71ec319138e2d80bd5b1e43b"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "paper/traceability").mkdir(parents=True)
        (root / "paper/drafts").mkdir(parents=True)
        (root / ".git").write_text("gitdir: " + str((repo / ".git").resolve()) + "\n")
        (root / "paper/traceability/manifest.json").write_bytes(
            _local_git_blob(repo, frozen_registry_commit, "paper/traceability/manifest.json")
        )
        main_file = root / "paper/drafts/paper_3.md"
        main_file.write_bytes(
            _local_git_blob(repo, frozen_draft_commit, "paper/drafts/paper_3.md")
        )
        checksum = hashlib.sha256(main_file.read_bytes()).digest()
        with patch.object(api_server, "PROJECT_ROOT", root):
            with ThreadingHTTPServer(("127.0.0.1", 0), ReaderHarness) as http:
                Thread(target=http.serve_forever, daemon=True).start()
                try:
                    base = f"http://127.0.0.1:{http.server_port}"
                    assert b'id="agent-board"' in body(f"{base}/ai")
                    metadata = check_reader_api(base)
                    with sync_playwright() as pw:
                        browser = connect(pw)
                        try:
                            page = browser.new_page(viewport={"width":1440,"height":950}, accept_downloads=True)
                            mutations, errors = [], []
                            page.on("request", lambda r: mutations.append((r.method, r.url))
                                    if r.method not in {"GET", "HEAD"} else None)
                            page.on("pageerror", lambda exc: errors.append(str(exc)))
                            test_desktop_compare(page, base, metadata, args.screenshots)
                            test_local_notes(page, base, args.screenshots)
                            test_local_fork(page, base)
                            assert not mutations, mutations
                            assert not errors, errors
                        finally:
                            browser.close()
                        test_mobile_review(pw, base, args.screenshots)
                finally:
                    http.shutdown()
        assert hashlib.sha256(main_file.read_bytes()).digest() == checksum
    print("PASS: real 8765 routes, explicit comparison with numeric guard, local notes/reload, "
          "exact handoff + candidate receipt roundtrip, local fork, frozen manuscript unchanged, mobile, no writes")


if __name__ == "__main__":
    main()
