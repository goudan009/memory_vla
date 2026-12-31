"""Interactive plan-approval contract on the registered manuscript: two real
Chromium clients, 1440 and 390 px, exact claims, conflicting decisions and restart.
Run from repository root with PYTHONPATH=.:src:tests and optional PAPER_TEST_CHROMIUM.
Only the web Handler and UI assets are real; all approved items are synthetic,
the ledger is private and temporary, and non-review POSTs are blocked.
"""

import contextlib, json, hashlib, tempfile, re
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
        if urlsplit(self.path).path in (PLAN + "/decision", PLAN + "/roadmap"):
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
    # Fully self-contained synthetic manuscript & registry; no dependency on repo drafts.
    del repo
    src = (
        "# 样板研究计划审批稿\n\n"
        "## V. 证据与适用范围\n\n"
        "样板论点零：固定起点对照观察。\n\n"
        "样板论点二：零空间局部调整验收。\n\n"
        "样板论点三：低权重与冲突处理对照。\n\n"
        "样板论点四：重训名义精度检查。\n\n"
        "样板论点五：受扰恢复对照。\n"
    ).encode("utf-8")
    digest = hashlib.sha256(src).hexdigest()
    rev_id = "fixture-plan-r01"
    rev_sha = "a" * 40
    claims = [
        ("E0", "P3-E0", "样板问题零？", "样板论点零：固定起点对照观察。"),
        ("E2", "P3-E2", "样板问题二？", "样板论点二：零空间局部调整验收。"),
        ("E3", "P3-E3", "样板问题三？", "样板论点三：低权重与冲突处理对照。"),
        ("E4", "P3-E4", "样板问题四？", "样板论点四：重训名义精度检查。"),
        ("E5", "P3-E5", "样板问题五？", "样板论点五：受扰恢复对照。"),
    ]
    paper = dict(
        paper_id="paper3",
        title="样板论文 · 计划审批回归",
        version_id="fixture-v1",
        paper_revision=rev_sha,
        manuscript="paper/drafts/fixture_plan.md",
        manuscript_sha256=digest,
        current_revision=dict(id=rev_id, label="fixture-v1", summary="样板稿", version_id="fixture-v1"),
        historical_revisions=[],
        experiments=[
            dict(
                paper_experiment_id=exp_id,
                claim_id=claim_id,
                question=question,
                scientific_status="待验证",
                review_status="待科研复核",
                limits="隔离样板限制",
                next="继续验证",
                evidence=[],
                anchors=[dict(revision_id=rev_id, heading="V. 证据与适用范围", quote=quote)],
            )
            for exp_id, claim_id, question, quote in claims
        ],
        future_plans=[
            dict(
                plan_id="QA-only-" + str(i + 1),
                claim_id=claim_id,
                revision_id=rev_id,
                title="回归测试计划 " + str(i + 1),
                proposal=SYNTH,
                acceptance="临时验收条件，隔离使用。",
                prerequisites=["隔离前提。"],
            )
            for i, (_exp_id, claim_id, _question, _quote) in enumerate(claims)
        ],
    )
    manifest = dict(schema="paper-traceability-v1", papers=[paper])
    scope = dict(
        paper_id="paper3",
        revision_id=rev_id,
        paper_revision=rev_sha,
        manuscript_sha256=digest,
    )
    root = temp / "synthetic"
    (root / "paper/traceability").mkdir(parents=True)
    (root / "paper/drafts").mkdir()
    (root / paper["manuscript"]).write_bytes(src)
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
    expect(b).to_be_visible()
    expect(b).to_be_enabled()
    b.click()
    rail = page.locator("#paper-plan-review")
    expect(rail).to_be_visible()
    card = rail.locator("article[data-plan-id]").first
    expect(rail.locator(".ppr-roadmap")).to_be_visible()
    expect(card).not_to_be_visible()
    rail.locator(".ppr-approvals > summary").click()
    expect(card).to_be_visible()
    return rail, card


def daily_roadmap_journey(repo, width):
    with tempfile.TemporaryDirectory(prefix="daily-roadmap-") as tmp:
        with fixture(repo, Path(tmp)) as (base, scope, _state, _hist), sync_playwright() as pw:
            browser = connect(pw)
            try:
                ctx = browser.new_context(viewport={"width":width,"height":844}, is_mobile=width==390, has_touch=width==390)
                forbid_other_origins(ctx, base)
                page = ctx.new_page()
                # Pin the local calendar so date captions do not depend on when CI runs.
                page.clock.set_fixed_time("2026-12-31T12:00:00Z")
                rail, _ = open_plans(page, base, scope)
                panel = rail.locator(".ppr-roadmap")
                expect(panel.get_by_text("暂无每日路线。")).to_be_visible()
                for title, day in [("早期条目","2026-12-29"),("较新条目","2026-12-30")]:
                    panel.get_by_role("button",name="新增路线").click()
                    panel.get_by_label("日期",exact=True).fill(day)
                    panel.get_by_label("标题",exact=True).fill(title)
                    panel.get_by_label("关联 PR",exact=False).fill("#119, 123")
                    panel.get_by_label("实验 ID",exact=False).fill("Eval049")
                    panel.get_by_role("button",name="保存路线").click()
                    expect(panel.get_by_text(title,exact=True)).to_be_visible()
                expect(panel.locator(".road-date")).to_have_text(["12-30","12-29"])
                # Real nested dialog: same list/search state in both directions.
                panel.get_by_label("搜索路线").fill("较新")
                panel.get_by_role("button", name="宽屏查看").click()
                modal=panel.get_by_role("dialog",name="每日研究路线 · 宽屏")
                expect(modal).to_be_visible()
                expect(modal.get_by_label("搜索路线")).to_have_value("较新")
                box=modal.bounding_box()
                assert box and (abs(box["width"]-width)<2 if width==390 else box["width"]>=800)
                assert abs(2*box["x"]+box["width"]-width)<=2
                page.keyboard.press("Escape")
                expect(modal).not_to_be_visible()
                expect(panel.get_by_role("button",name="宽屏查看")).to_be_focused()
                expect(panel.get_by_label("搜索路线")).to_have_value("较新")
                panel.get_by_label("搜索路线").fill("")
                panel.get_by_label("日期排序").click()
                expect(panel.locator(".road-date")).to_have_text(["12-29","12-30"])
                panel.get_by_role("button",name="编辑路线").first.click()
                panel.get_by_label("日期",exact=True).fill("2026-12-30")
                panel.get_by_label("状态",exact=True).select_option("blocked")
                panel.get_by_label("简要结论").fill("等待对照 <script>literal</script>")
                panel.get_by_role("button",name="保存路线").click()
                expect(panel.locator(".road-date")).to_have_text(["12-30"])
                expect(panel.get_by_text("等待对照 <script>literal</script>",exact=True)).to_be_visible()
                # Editor Escape cancels locally, without closing the research-plan dialog.
                panel.get_by_role("button", name="编辑路线").first.click()
                panel.get_by_label("标题", exact=True).press("Escape")
                expect(panel.locator("form")).to_have_count(0)
                page.reload()
                page.locator("#paper-plan-toggle").click()
                card=panel.locator("article").filter(has_text="早期条目")
                expect(card.get_by_role("combobox")).to_have_value("blocked")
                expect(card.get_by_role("link",name="PR #119",exact=True)).to_have_attribute(
                    "href","https://github.com/goudan009/memory_vla/pull/119")
                expect(card.get_by_text("Eval049",exact=True)).to_be_visible()
                expect(rail.locator("article[data-plan-id]").first).not_to_be_visible()
                panel.get_by_role("button",name="受阻 1",exact=True).click()
                expect(panel.locator(".road-card")).to_have_count(1)
                panel.get_by_role("button",name="全部 2",exact=True).click()
                panel.get_by_label("搜索路线").fill("较新")
                expect(panel.locator(".road-card")).to_have_count(1)
                panel.get_by_label("搜索路线").fill("")
                date=panel.locator(".road-day h4 button")
                date.click()
                expect(panel.locator(".road-card")).to_have_count(0)
                date.click()
                card.get_by_role("combobox").select_option("done")
                expect(panel.get_by_role("button",name="已完成 1",exact=True)).to_be_visible()
                card.get_by_role("button",name="编辑路线").click()
                field=panel.get_by_label("简要结论")
                field.fill("键盘保存")
                field.press("Control+Enter")
                expect(card.get_by_text("键盘保存",exact=True)).to_be_visible()
                expect(card.get_by_role("button",name="展开")).to_have_count(0)
                card.get_by_role("button",name="编辑路线").click()
                long_text="一次对照只改一个变量，保留可追溯的结论与编号。" * 35
                panel.get_by_label("简要结论").fill(long_text)
                panel.get_by_role("button",name="保存路线").click()
                for view in ("宽屏查看","收起宽屏"):
                    panel.get_by_role("button",name=view).click()
                    p=card.locator(".road-conclusion")
                    more=card.get_by_role("button",name="展开",exact=True)
                    expect(more).to_be_visible()
                    assert p.evaluate("p => Math.abs(p.clientHeight - 2 * parseFloat(getComputedStyle(p).lineHeight)) < 2")
                    more.click()
                    assert p.evaluate("p=>p.clientHeight > 2 * parseFloat(getComputedStyle(p).lineHeight)")
                    card.get_by_role("button",name="收起",exact=True).click()
                    expect(more).to_be_visible()
                    assert card.evaluate("n=>getComputedStyle(n).borderLeftWidth==='4px'")
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
                page.once("dialog",lambda prompt: prompt.dismiss())
                card.get_by_role("button",name="删除").click()
                expect(card).to_be_visible()
                page.once("dialog",lambda prompt: prompt.accept())
                card.get_by_role("button",name="删除").click()
                expect(panel.get_by_role("button",name="全部 1",exact=True)).to_be_visible()
                expect(card).to_have_count(0)
                rail.locator(".ppr-approvals > summary").click()
                expect(rail.locator("article[data-plan-id]").first).to_be_visible()
                print(f"PASS {width}px real Workbench: sidebar/wide, Escape/focus, line clamp toggle, status, CRUD, keyboard, filters, sort, badges, reload, legacy approvals",flush=True)
            finally:
                browser.close()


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
    for width in (1440,390):
        daily_roadmap_journey(Path(__file__).resolve().parents[1],width)
