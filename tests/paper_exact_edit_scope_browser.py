"""A real Handler test for replacing paper1-ref001 without inheriting decisions.

Run from repository root with PYTHONPATH=.:src:tests and optional PAPER_TEST_CHROMIUM.
The previous published registration and current bytes are read-only inputs.
Approval is synthetic and stored only in a temporary SQLite ledger.
"""
import hashlib
import json
import subprocess
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
from urllib.parse import urlencode, urlsplit

from playwright.sync_api import expect, sync_playwright

from paper_plan_review_browser import PLAN, Harness, request
from paper_reader_browser import PAPER_PATH, connect
from paper_workbench_journey_browser import forbid_other_origins
from workbench.api import server

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = "paper/traceability/manifest.json"
PREVIOUS = "75f9857328888074b00cf21ae738a779ac347c54"
SUPPLEMENT = "paper/traceability/paper1-ref001-diagnostics.md"
SYNTH_ID = "QA-edit-boundary"
NOTE = "隔离旧稿批注：新内容不可继承。"


def frozen(path):
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{PREVIOUS}:{path}"])


def paper(manifest):
    out = next(row for row in manifest["papers"] if row["paper_id"] == "paper3")
    # Exercise inheritance for a stable identifier, without approving a real plan.
    out["future_plans"][0].update(plan_id=SYNTH_ID, title="隔离写作验收，不是科研计划")
    return out


def scope(p):
    return {
        **{key: p[key] for key in ("paper_id", "paper_revision", "manuscript_sha256")},
        "revision_id": p["current_revision"]["id"],
    }


def plan_route(plan_scope):
    return PLAN + "?" + urlencode(plan_scope)


def user_path(plan_scope=None):
    query = {"section": "paper", "paper": "paper3"}
    if plan_scope is not None:
        query["revision"] = plan_scope["revision_id"]
    return "/workbench?" + urlencode(query)


def verify_browser(page, base, old, new, install, before, after):
    errors, writes = [], []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("request", lambda event: writes.append(event.url) if event.method not in {"GET", "HEAD"} else None)
    install(*before)
    current = base + user_path()
    page.goto(current, wait_until="domcontentloaded")
    manuscript = page.locator("#manuscript")
    expect(manuscript).to_be_visible()
    expect(page.locator("#paper-revision")).to_have_value(old["revision_id"])
    notes = page.locator("#paper-review-notes")
    page.locator("#paper-notes-toggle").click()
    manuscript.locator("[data-paper-add-note]").first.click()
    notes.locator("#paper-review-body").fill(NOTE)
    notes.locator("[data-paper-save-note]").click()
    expect(notes).to_contain_text(NOTE)
    page.locator("#close-paper-notes").click()

    install(*after)
    page.goto(base + user_path(old) + "#paper-claim-P3-E0", wait_until="domcontentloaded")
    # Only a fragment may have changed in the already open old document.
    # A fresh bookmark request must consult the newly registered snapshot.
    page.reload(wait_until="domcontentloaded")
    expect(page.locator("#paper-status")).to_contain_text("未登记")
    expect(manuscript).to_be_hidden()
    page.locator("#paper-status").get_by_role("button", name="打开当前登记稿").click()
    expect(manuscript).to_be_visible()
    expect(page.locator("#paper-kicker")).to_have_text("paper1-ref001")
    expect(page.locator("#paper-revision")).to_have_value(new["revision_id"])
    expect(page.locator("#paper-revision option")).to_have_count(1)
    expect(page.locator("#paper-original")).to_have_attribute(
        "href", f"https://github.com/goudan009/memory_vla/blob/{new['paper_revision']}/paper/drafts/paper_3.md"
    )
    expect(manuscript.get_by_role("link", name="补充材料", exact=True)).to_have_attribute(
        "href", f"https://github.com/goudan009/memory_vla/blob/{new['paper_revision']}/{SUPPLEMENT}"
    )
    page.locator("#paper-notes-toggle").click()
    expect(notes).not_to_contain_text(NOTE)
    page.locator("#close-paper-notes").click()
    page.locator("#paper-plan-toggle").click()
    dialog = page.locator("#paper-plan-dialog")
    expect(dialog.locator("[data-plan-id]")).to_have_count(5)
    expect(dialog.locator(f"[data-plan-id={SYNTH_ID}] .ppr-state")).to_have_text("待审批")
    for p in after[0]["papers"][0]["future_plans"]:
        dialog.locator(f"[data-plan-id={p['plan_id']}]").get_by_role("button", name="定位原文").click()
        expect(dialog).to_be_hidden()
        assert urlsplit(page.url).fragment == "paper-claim-" + p["claim_id"]
        expect(manuscript.locator(f"details[data-claim={p['claim_id']}]")).to_have_count(1)
        page.locator("#paper-plan-toggle").click()
    page.locator("#paper-plan-close").click()
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+2")
    # Old browser notes were neither copied to new prose nor erased.
    install(*before)
    page.goto(current, wait_until="domcontentloaded")
    page.locator("#paper-notes-toggle").click()
    expect(notes).to_contain_text(NOTE)
    assert not writes and not errors, (writes, errors)


def main():
    old_registry = json.loads(frozen(REGISTRY))
    new_registry = json.loads((ROOT / REGISTRY).read_bytes())
    prev, latest = paper(old_registry), paper(new_registry)
    old, new = scope(prev), scope(latest)
    assert all(old[k] != new[k] for k in ("revision_id", "paper_revision", "manuscript_sha256"))
    assert not latest["historical_revisions"]
    old_bytes = frozen(prev["manuscript"])
    latest_bytes = (ROOT / latest["manuscript"]).read_bytes()
    supplement = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{new['paper_revision']}:{SUPPLEMENT}"])
    assert supplement == (ROOT / SUPPLEMENT).read_bytes()
    for binding, contents in ((old, old_bytes), (new, latest_bytes)):
        assert hashlib.sha256(contents).hexdigest() == binding["manuscript_sha256"]
    with TemporaryDirectory(prefix="memoryvla-exact-edit-") as tmp:
        root = Path(tmp)
        registry, draft = root / REGISTRY, root / latest["manuscript"]
        for path in (registry, draft):
            path.parent.mkdir(parents=True)
        def install(manifest, contents):
            draft.write_bytes(contents)
            registry.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        original, fresh = (old_registry, old_bytes), (new_registry, latest_bytes)
        install(*original)
        ledger = root / "private-state"
        Harness.routes.clear()
        with (patch.object(server, "PROJECT_ROOT", root),
              patch.object(Harness, "paper_plan_state_dir", ledger, create=True),
              ThreadingHTTPServer(("127.0.0.1", 0), Harness) as http,
              sync_playwright() as playwright):
            Thread(target=http.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{http.server_port}"
            try:
                status, state = request(base, plan_route(old))
                assert status == 200
                pending = next(p for p in state["plans"] if p["plan_id"] == SYNTH_ID)
                approval = dict(old, plan_id=SYNTH_ID, fingerprint=pending["fingerprint"],
                                expected_version=0, decision="approved", reason="", confirmed=True)
                assert request(base, PLAN + "/decision", approval)[0] == 200
                install(*fresh)
                legacy_evidence = urlencode(dict(view="evidence", paper=old["paper_id"], claim="P3-E0",
                                                revision=old["revision_id"], paper_commit=old["paper_revision"]))
                assert request(base, PAPER_PATH + "?" + legacy_evidence)[0] == 409
                assert request(base, plan_route(old))[0] == 409
                assert request(base, PLAN + "/decision", approval)[0] == 409
                status, state = request(base, plan_route(new))
                assert status == 200
                assert all(p["status"] == "pending" and p["history"] == [] for p in state["plans"])
                current = next(p for p in state["plans"] if p["plan_id"] == SYNTH_ID)
                assert current["fingerprint"] != pending["fingerprint"]
                for width in (1440, 390):
                    browser = connect(playwright)
                    context = browser.new_context(viewport={"width": width, "height": 844},
                                                  is_mobile=width == 390, has_touch=width == 390)
                    forbid_other_origins(context, base)
                    try:
                        verify_browser(context.new_page(), base, old, new, install, original, fresh)
                    finally:
                        browser.close()
                    print(f"PASS {width}px: rewritten exact source, old bookmark rejected, five exact plans, no write or old approval/note inherited.", flush=True)
                status, kept = request(base, plan_route(old))
                assert status == 200 and next(p for p in kept["plans"] if p["plan_id"] == SYNTH_ID)["status"] == "approved"
                assert [url for method, url in Harness.routes if method == "POST"] == [PLAN + "/decision"] * 2
            finally:
                http.shutdown()


if __name__ == "__main__":
    main()
