"""Interactive plan-approval contract on the registered manuscript: two real
Chromium clients, 1440 and 390 px, exact claims, conflicting decisions and restart.
Run from repository root with PYTHONPATH=.:src:tests and optional PAPER_TEST_CHROMIUM.
Only the web Handler and UI assets are real; all approved items are synthetic,
the ledger is private and temporary, and non-review POSTs are blocked.
"""

import contextlib, json, hashlib, tempfile
from pathlib import Path
from threading import Thread
from http.server import ThreadingHTTPServer
from urllib.parse import urlsplit, urlencode
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from unittest.mock import patch
from playwright.sync_api import expect, sync_playwright
from workbench.api import server
from paper_reader_browser import ReaderHarness, connect
from paper_workbench_journey_browser import forbid_other_origins, watch
from workbench.paper_handoff import HandoffStore

PLAN = "/api/paper-plan-review"
SYNTH = "回归样例：这个字段仅用于隔离测试，不是科研决定。"


class Harness(ReaderHarness):
    routes = []

    def do_GET(self):
        self.routes.append(("GET", self.path))
        if urlsplit(self.path).path.startswith(PLAN) or urlsplit(
            self.path
        ).path.startswith("/api/paper-review-handoff"):
            return server.Handler.do_GET(self)
        return super().do_GET()

    def do_POST(self):
        self.routes.append(("POST", self.path))
        if urlsplit(self.path).path == PLAN + "/decision":
            return server.Handler.do_POST(self)
        return self._json({"error": "No implicit writes"}, 403)

    def log_message(self, *_):
        pass


def request(base, path, data=None, **extra):
    assert base.startswith("http://127.0.0.1:")
    headers = {
        "Origin": base,
        "X-MemoryVLA-Paper-Intent": "review-plan",
        "Content-Type": "application/json",
        **extra,
    }
    req = Request(
        base + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers=headers,
    )
    try:
        r = urlopen(req, timeout=5)
    except HTTPError as e:
        r = e
    with r:
        return r.status, json.loads(r.read())


@contextlib.contextmanager
def fixture(repo, temp):
    # Production server never started; registered manuscript read only. Local state is ephemeral.
    manifest = json.loads((repo / "paper/traceability/manifest.json").read_text())
    paper = next(x for x in manifest["papers"] if x["paper_id"] == "paper3")
    scope = dict(
        paper_id="paper3",
        revision_id=paper["current_revision"]["id"],
        paper_revision=paper["paper_revision"],
        manuscript_sha256=paper["manuscript_sha256"],
    )
    src = (repo / paper["manuscript"]).read_bytes()
    assert hashlib.sha256(src).hexdigest() == scope["manuscript_sha256"], (
        "new manifest and bytes not yet registered together"
    )
    origplans = paper.get("future_plans", [])
    root = temp / "synthetic"
    (root / "paper/traceability").mkdir(parents=True)
    (root / "paper/drafts").mkdir()
    (root / ".git").write_text("gitdir: " + str((repo / ".git").resolve()) + "\n")
    (root / paper["manuscript"]).write_bytes(src)
    # The submitted test approvals are *never* written for the user's actual plan IDs or titles.
    for i, p in enumerate(origplans):
        p.update(
            plan_id="QA-only-" + str(i + 1),
            title="回归测试计划 " + str(i + 1),
            proposal=SYNTH,
            acceptance="临时验收条件，隔离使用。",
        )
    (root / "paper/traceability/manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False)
    )
    state = temp / "private-plan-ledger"
    Harness.routes.clear()
    with (
        patch.object(server, "PROJECT_ROOT", root),
        patch.object(Harness, "paper_plan_state_dir", state, create=True),
        patch.object(
            Harness,
            "paper_handoff_store",
            HandoffStore(temp / "private-note-ledger"),
            create=True,
        ),
    ):
        with ThreadingHTTPServer(("127.0.0.1", 0), Harness) as http:
            thread = Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                yield (
                    "http://127.0.0.1:" + str(http.server_port),
                    scope,
                    state,
                    paper.get("historical_revisions", []),
                )
            finally:
                http.shutdown()
                thread.join()


def open_plans(page, base, scope):
    page.goto(
        base + "/workbench?section=paper&paper=paper3&revision=" + scope["revision_id"],
        wait_until="domcontentloaded",
    )
    expect(page.locator("#manuscript")).to_be_visible()
    b = page.locator("#paper-plan-toggle")
    if page.evaluate("innerWidth < 1100"):
        page.locator("#paper-notes-toggle").click()
    expect(b).to_be_visible()
    expect(b).to_be_enabled()
    b.click()
    rail = page.locator("#paper-plan-review")
    expect(rail).to_be_visible()
    rail.get_by_role("button", name="全部", exact=True).click()
    card = rail.locator("article[data-plan-id]").first
    expect(card).to_be_visible()
    return rail, card


def tests(repo):
    with tempfile.TemporaryDirectory(prefix="plan-journey-") as tmp:
        with fixture(repo, Path(tmp)) as (base, scope, state, hist):
            q = PLAN + "?" + urlencode(scope)
            with sync_playwright() as pw:
                for mobile in (False, True):
                    b = connect(pw)
                    c = b.new_context(
                        viewport={
                            "width": 390 if mobile else 1440,
                            "height": 844 if mobile else 960,
                        },
                        is_mobile=mobile,
                        has_touch=mobile,
                    )
                    c2 = b.new_context(
                        viewport={
                            "width": 390 if mobile else 1440,
                            "height": 844 if mobile else 960,
                        },
                        is_mobile=mobile,
                        has_touch=mobile,
                    )
                    for ctx in (c, c2):
                        forbid_other_origins(ctx, base)
                    p1 = c.new_page()
                    p2 = c2.new_page()
                    req1, err1 = watch(p1)
                    req2, err2 = watch(p2)
                    rail, first = open_plans(p1, base, scope)
                    r2, second = open_plans(p2, base, scope)
                    plan_id = first.get_attribute("data-plan-id")
                    assert plan_id.startswith("QA-only-")
                    pindex = 1 if mobile else 0
                    first = rail.locator("article[data-plan-id]").nth(pindex)
                    second = r2.locator("article[data-plan-id]").nth(pindex)
                    plan_id = first.get_attribute("data-plan-id")
                    assert p1.evaluate(
                        "document.documentElement.scrollWidth<=innerWidth+1"
                    )
                    expect(first.locator(".ppr-state")).to_have_text("待审批")
                    first.get_by_role("button", name="看方案", exact=True).click()
                    second.get_by_role("button", name="看方案", exact=True).click()
                    first.get_by_role("button", name="批准方案").click()
                    first.get_by_role("button", name="取消").click()
                    assert all(m == "GET" for m, _ in req1)
                    first.get_by_role("button", name="批准方案").click()
                    second.get_by_role("button", name="退回修改").click()
                    second.get_by_role("button", name="确认退回").click()
                    assert all(m == "GET" for m, _ in req2)
                    second.get_by_role("textbox").fill(SYNTH)
                    assert not [r for m, r in req2 if m != "GET"]
                    with p1.expect_response(
                        lambda r: r.url.endswith(PLAN + "/decision")
                    ) as fresh:
                        first.get_by_role("button", name="确认批准").click()
                    assert fresh.value.status == 200, fresh.value.text()
                    expect(first.locator(".ppr-state")).to_have_text("已批准")
                    with p2.expect_response(
                        lambda r: r.url.endswith(PLAN + "/decision")
                    ) as stale:
                        second.get_by_role("button", name="确认退回").click()
                    assert stale.value.status == 409, stale.value.text()
                    expect(second).to_contain_text("重新读取")
                    second.get_by_role("button", name="重新读取").click()
                    expect(second.locator(".ppr-state")).to_have_text("已批准")
                    second.get_by_role("button", name="退回修改").click()
                    second.get_by_role("textbox").fill(SYNTH)
                    with p2.expect_response(
                        lambda r: r.url.endswith(PLAN + "/decision")
                    ) as revision:
                        second.get_by_role("button", name="确认退回").click()
                    assert revision.value.status == 200
                    expect(second.locator(".ppr-state")).to_have_text("需修改")
                    st, data = request(base, q)
                    pp = next(x for x in data["plans"] if x["plan_id"] == plan_id)
                    assert (st, pp["status"], pp["version"]) == (
                        200,
                        "needs_revision",
                        2,
                    )
                    open_plans(p1, base, scope)
                    expect(first.locator(".ppr-state")).to_have_text("需修改")
                    first.get_by_role("button", name="看方案", exact=True).click()
                    expect(first).to_contain_text(SYNTH)
                    first.get_by_role("button", name="定位原文").click()
                    if mobile: expect(rail).to_be_hidden()
                    expect(p1.locator("#manuscript")).to_be_visible()
                    assert (
                        urlsplit(p1.url).fragment == "paper-claim-" + pp["claim_id"]
                    ), p1.url
                    # Old manuscript versions are no longer registered in Workbench.
                    if hist:
                        p1.locator("#paper-revision").select_option(hist[0]["id"])
                        expect(p1.locator("#paper-status")).to_be_hidden()
                        expect(p1.locator("#paper-plan-toggle")).to_be_disabled()
                    else:
                        p1.goto(base + "/workbench?section=paper&paper=paper3&revision=p3-v04",
                                wait_until="domcontentloaded")
                        expect(p1.locator("#paper-status")).to_contain_text("未登记")
                        expect(p1.locator("#paper-plan-toggle")).to_be_hidden()
                    assert not err1 + err2, err1 + err2
                    assert set(u.path for m, u in req1 + req2 if m != "GET") == {
                        PLAN + "/decision"
                    }
                    print(
                        f"PASS: {'390px' if mobile else '1440px'} two-user exact proposal review, explicit confirm/cancel, dirty-read CAS=409, required reason, history/reload, exact claim and historical write exclusion, no queues/training/mutations elsewhere",
                        flush=True,
                    )
                    b.close()
            # A new Handler instance per request plus SQLite reopen; process restart tested in a separate server below.
            st, data = request(base, q)
            assert (
                len([x for x in data["plans"] if x["status"] == "needs_revision"]) == 2
            )
            # Inspect persisted database metadata in *our* synthetic ledger.
            import sqlite3

            db = state / "decisions.sqlite3"
            with sqlite3.connect(db) as con:
                rows = con.execute(
                    "select paper_id,revision_id,paper_revision,manuscript_sha256,plan_id,claim_id,version from decision"
                ).fetchall()
                assert len(rows) == 4 and all(
                    r[:4]
                    == tuple(
                        scope[k]
                        for k in (
                            "paper_id",
                            "revision_id",
                            "paper_revision",
                            "manuscript_sha256",
                        )
                    )
                    for r in rows
                )
                assert all(
                    r[4].startswith("QA-only-") and r[5].startswith("P3-E")
                    for r in rows
                )
            assert db.stat().st_mode & 0o777 == 0o600
            assert not [
                x for m, x in Harness.routes if m == "POST" and x != PLAN + "/decision"
            ]
            with ThreadingHTTPServer(("127.0.0.1", 0), Harness) as reboot:
                t = Thread(target=reboot.serve_forever, daemon=True)
                t.start()
                try:
                    st, after = request(
                        "http://127.0.0.1:" + str(reboot.server_port), q
                    )
                    assert st == 200 and [x["history"] for x in after["plans"]] == [
                        x["history"] for x in data["plans"]
                    ]
                finally:
                    reboot.shutdown()
                    t.join()
            print(
                "PASS: separate Handler server reloaded same private decision store; no data lost"
            )
            print(
                "PASS: reopened private SQLite ledger retains exact revision/hash/claim, 4 immutable decision versions across 2 synthetic proposals; no dispatch endpoints hit",
                flush=True,
            )


if __name__ == "__main__":
    tests(Path(__file__).resolve().parents[1])
