"""Exercise Workbench research catalog, Paper handoff and navigation via actual HTTP Handler.

Run from an exact checkout: PYTHONPATH=.:src:tests PAPER_TEST_CHROMIUM=/path/to/chromium
python tests/workbench_ia_browser.py [--baseline] [--screenshots path].
Only a private loopback server hosts the real application; fixture training,
evaluation and storage rows contain no live paths, GPU actions or user writes.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright
from workbench.api import server as api


BENCH = "b1k2026"
VERSION = "V_0_2"
TRAIN = "b1k2026__v0__v02__train001"
TRAIN_OUTPUT = "/fixture/Output/B1k2026/v0/v02/train001"
ACTUAL_SHA = "7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6"
CHECKPOINTS = [
    dict(step=20_000, path=TRAIN_OUTPUT + "/step020000/checkpoint", sha=ACTUAL_SHA, tasks=[0, 40]),
    dict(step=15_000, path=TRAIN_OUTPUT + "/step015000/checkpoint", sha="b" * 64, tasks=[0, 40]),
]
TRAIN_JOB = dict(run=TRAIN, benchmark=BENCH, version=VERSION, arm="position_fk",
                 output=TRAIN_OUTPUT, category="formal_training", task=40, task_ids=[0, 40],
                 state="complete", formal_training_number=1, train_number=1, step=20_000,
                 started_at="2026-12-19T01:25:00+08:00", max_steps=20_000, gpus=[2])
OPEN = "task040_8f4e844fcf43"
GRASP = "task040_1967bff4ce71"
CLOSE = "task040_ffd654eaff30"
POWER = "task040_b57d225aa65a"
REGISTERED = "67efa024f981"
FULL_ZERO = "aa0000000001"
FULL_REPEAT = "aa0000000002"
OPEN_ZERO = "aa0000000003"
CLOSE_ONE = "aa0000000004"
TASK0 = "aa0000000005"
INVALID = "aa0000000006"
OLD = "aa0000000007"
LOWER = "aa0000000008"
MULTI = "aa0000000009"
HIDDEN_ACTIVE = "aa000000000a"
ENGINEERING = "eng042"
PAPER = "/api/paper-traceability"
LINK = "/api/workbench/paper-evidence-link"


def node_id(kind, *keys):
    return json.dumps([kind, *keys], ensure_ascii=False, separators=(",", ":"))


def evaluation(job_id, number, *, cp=0, task=40, stages=(), wins=0, state="complete",
               valid=10, category="complete", identity_override=None, sha_override=None):
    checkpoint = CHECKPOINTS[cp]
    checkpoint_sha = checkpoint["sha"]
    identity = dict(run_id=TRAIN, optimizer_step=checkpoint["step"], complete=True,
                    checkpoint_sha256=checkpoint_sha, **(identity_override or {}))
    path = checkpoint["path"].removesuffix("/checkpoint") + f"/eval/task{task:03d}/eval{number:03d}"
    label = {OPEN: "开门", GRASP: "抓袋", CLOSE: "关门", POWER: "开机"}
    result = dict(id=job_id, kind="b1k2026_websocket", benchmark=BENCH, version=VERSION,
                  task_id={0: "turning_on_radio", 40: "make_microwave_popcorn"}[task],
                  task=task, task_number=task, folder=path, output=path, state=state,
                  checkpoint_sha256=sha_override or checkpoint_sha,
                  policy_identity=dict(checkpoint=checkpoint["path"], training_identity=identity),
                  requested_episodes=10, planned_episodes=10, valid_episodes=valid,
                  recorded_episodes=valid, completed_episodes=valid,
                  evaluation_category=category, evaluation_number=number,
                  display_evaluation_name=f"Eval{number:03d}", physical_evaluation_name=f"eval{number:03d}",
                  evaluation_purpose=" / ".join(label[s] for s in stages) if stages else "完整任务",
                  evaluation_budget_steps=2000, evaluation_stage_ids=list(stages), seed=42,
                  evaluation_request=dict(scope="stage" if stages else "full", seed=42, requested_episodes=10),
                  paper_terminal_records_complete=True, paper_evaluation_scope="stage" if stages else "full",
                  native_metrics=[dict(valid=True, success=i < wins, instance_id=i+301, rollout_id=0)
                                  for i in range(valid)])
    if stages:
        result.update(stage_protocol="diagnostic-stage-v1",
                      stage_selection={"stage_ids": list(stages)},
                      stage_summary=dict(protocol="diagnostic-stage-v1", planned_units=10, recorded_units=valid,
                                         stages=[dict(stage_id=s, label=label[s]) for s in stages],
                                         units=[dict(stage_id=s, valid=valid, success=wins) for s in stages[:1]]),
                      stage_metric_records=[dict(valid=True, sequence_success=i < wins, unit_id=f"unit-{i}")
                                            for i in range(valid)])
    return result


# Slot numbers and source arrival intentionally disagree with task-stage order.
# Eval007 is repeated across checkpoints, and one receipt has two stages; their
# labels alone cannot choose a result, rank a stage, or supply its denominator.
ROWS = [
    evaluation(CLOSE_ONE, 1, stages=(CLOSE,), wins=1),
    evaluation(INVALID, 10, state="failed", valid=0, category="no_valid_result"),
    evaluation(REGISTERED, 3, stages=(GRASP,), wins=10),
    evaluation(TASK0, 1, task=0, wins=1),
    {**evaluation(FULL_REPEAT, 7, wins=2),
     "policy_identity": {"checkpoint": CHECKPOINTS[0]["path"]}},
    evaluation(MULTI, 11, stages=(OPEN, GRASP), wins=4),
    evaluation(FULL_ZERO, 2, wins=0),
    evaluation(OLD, 8, sha_override="c" * 64),
    evaluation(LOWER, 7, cp=1, stages=(OPEN,), wins=5),
    evaluation(OPEN_ZERO, 9, stages=(OPEN,), wins=0),
    {**evaluation(HIDDEN_ACTIVE, 12, stages=(OPEN,), state="running", valid=0, category="engineering"),
     "engineering_smoke": True},
]
BY_ID = {row["id"]: row for row in ROWS}


class FixtureCatalog:
    def __init__(self):
        self.lookups = Counter()

    def snapshot_for(self, job_id, *, kind="b1k2026_websocket", paper_evidence=False, **kwargs):
        assert kind == "b1k2026_websocket"
        self.lookups[job_id] += 1
        return BY_ID.get(job_id)


class Harness(api.Handler):
    """Application Handler owns all static files and real Paper reads."""
    launch_manager = FixtureCatalog()
    records = []
    attempted_writes = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        parsed = urlsplit(self.path)
        route, q = parsed.path, parse_qs(parsed.query)
        self.records.append((route, q))
        if route in (PAPER, LINK) or not route.startswith("/api/"):
            return super().do_GET()
        data = {"jobs": [], "runs": [], "experiments": [], "devices": [], "comparisons": [],
                "plans": [], "items": [], "links": [], "styles": [], "revision": 0}
        if route == "/api/training/jobs" and q.get("device") == ["a100"] and q.get("benchmark") == [BENCH]:
            data = {"jobs": [TRAIN_JOB]}
        elif route == "/api/training/detail":
            assert q.get("run") == [TRAIN], q
            data = {"job": TRAIN_JOB, "checkpoints": CHECKPOINTS,
                    "configuration": {"tasks": [0, 40], "optimizer_steps": 20_000}}
        elif route == "/api/launch/jobs" and q.get("benchmark") == [BENCH]:
            data = {"jobs": ROWS, "evaluation_coverage": []}
        elif route == "/api/engineering-catalog":
            data = {"jobs": [dict(eng_id=ENGINEERING, tested_version="V0.2", status="complete", purpose="回归测试")] }
        elif route == "/api/checkpoint-notes":
            data = {"notes": {}, "devices": {}}
        self._json(data)

    def do_POST(self):
        self.attempted_writes.append(("POST", self.path))
        self._json({"error": "local read-only fixture"}, 405)

    def do_PUT(self):
        self.attempted_writes.append(("PUT", self.path))
        self._json({"error": "local read-only fixture"}, 405)

    do_DELETE = do_PUT
    do_PATCH = do_PUT


def _write_ia_paper_fixture(root: Path) -> Path:
    (root / "paper/traceability").mkdir(parents=True, exist_ok=True)
    (root / "paper/drafts").mkdir(parents=True, exist_ok=True)
    text = "# 样板论文\n\n## V. 证据与适用范围\n\n仿真中的固定起点对照。\n"
    (root / "paper/drafts/fixture_ia.md").write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    manifest = {
        "schema": "paper-traceability-v1",
        "papers": [
            {
                "paper_id": "paper3",
                "title": "样板论文 · 工作台证据链",
                "version_id": "fixture-ia-r01",
                "paper_revision": "a" * 40,
                "manuscript": "paper/drafts/fixture_ia.md",
                "manuscript_sha256": digest,
                "current_revision": {
                    "id": "fixture-ia-r01",
                    "label": "fixture-ia-r01",
                    "summary": "隔离样板稿",
                    "version_id": "fixture-ia-r01",
                },
                "historical_revisions": [],
                "experiments": [
                    {
                        "paper_experiment_id": "E0",
                        "claim_id": "P3-E0",
                        "question": "固定起点对照结果如何？",
                        "scientific_status": "已有配对诊断",
                        "review_status": "待科研复核",
                        "limits": "隔离样板限制",
                        "next": "完成完整配对",
                        "evidence": [
                            {
                                "type": "evaluation",
                                "label": "抓袋样板评估",
                                "method_version": "V0.2 Train001",
                                "run_id": TRAIN,
                                "checkpoint_sha256": ACTUAL_SHA,
                                "eval_id": REGISTERED,
                                "successes": 10,
                                "effective_n": 10,
                            }
                        ],
                        "anchors": [
                            {
                                "revision_id": "fixture-ia-r01",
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


@contextmanager
def running_fixture():
    Harness.records.clear()
    Harness.attempted_writes.clear()
    Harness.launch_manager.lookups.clear()
    with TemporaryDirectory() as tmp:
        fixture_root = _write_ia_paper_fixture(Path(tmp))
        with patch.object(api, "PROJECT_ROOT", fixture_root):
            with ThreadingHTTPServer(("127.0.0.1", 0), Harness) as server:
                Thread(target=server.serve_forever, daemon=True).start()
                try:
                    yield f"http://127.0.0.1:{server.server_port}"
                finally:
                    server.shutdown()


def browser_for(pw):
    executable = os.environ.get("PAPER_TEST_CHROMIUM")
    args = ["--no-sandbox", "--disable-dev-shm-usage"]
    if executable:
        args += ["--single-process", "--no-zygote", "--in-process-gpu", "--disable-gpu", "--disable-software-rasterizer"]
    return pw.chromium.launch(executable_path=executable, args=args)


def watch(context, base):
    requests, errors = [], []

    def request(handler):
        if handler.request.url.startswith(base + "/"):
            handler.continue_()
        else:
            handler.abort()
    context.route("**/*", request)
    context.on("request", lambda r: requests.append((r.method, urlsplit(r.url))))
    context.on("page", lambda p: p.on("pageerror", lambda exc: errors.append(str(exc))))
    return requests, errors


def one(page, id):
    return page.locator(f"#tree [data-node={json.dumps(id)}]")


def row(page, id):
    return one(page, id).locator("xpath=parent::*")


def ensure_open(button):
    expect(button).to_be_visible()
    if button.get_attribute("aria-expanded") == "false":
        button.click()


def open_node(page, id):
    ensure_open(row(page, id).locator("[data-expand]"))


def reveal_training(page, train):
    version = node_id("version", "V0.2")
    if not one(page, version).is_visible():
        for k, label in (("research", BENCH), ("family", "V0")):
            button = row(page, node_id(k, label)).locator("[data-expand]")
            if button.is_visible():
                ensure_open(button)
    if not one(page, train).is_visible():
        open_node(page, version)
    expect(one(page, train)).to_be_visible()
    open_node(page, train)


def children(page, id, kind):
    # Direct child within a tree branch, never infer ancestry from nearby strings.
    return one(page, id).locator("xpath=ancestor::li[1]").locator(f":scope > ul > li > .tree-row [data-kind={kind}]")


def ids(loc):
    return loc.evaluate_all("els => els.map(e=>e.dataset.node)")


def take(page, directory, label):
    if directory:
        page.evaluate("document.fonts.ready")
        page.screenshot(path=str(directory / (label + ".png")), animations="disabled")


def ready(page):
    expect(page.locator("#source-state")).to_contain_text("已同步", timeout=15000)


def reveal_by_expanding(page, exact_id):
    """Find a deliberately separated record using the real tree controls."""
    for _ in range(30):
        target = one(page, exact_id)
        if target.count() and target.is_visible():
            return target
        pending = page.locator("#tree [data-expand][aria-expanded=false]:enabled").first
        if not pending.count():
            break
        pending.click()
    raise AssertionError(f"Could not locate exact separated receipt {exact_id!r}; {page.locator('#tree').inner_text()}")


def purpose_of(loc):
    return loc.evaluate_all("els => els.map(e=>[e.dataset.laneKind,e.dataset.laneKey,e.innerText])")


def evaluation_order(lanes, marker):
    matches = [i for i, lane in enumerate(lanes) if lane[1] == "stage:" + marker]
    assert len(matches) == 1, (marker, lanes)
    return matches[0]


def raw_json(base, path):
    with urlopen(base + path, timeout=8) as response:
        return json.load(response)



def training_and_tasks(page, base):
    prior_reads = len(Harness.records)
    assert page.goto(base + "/workbench?benchmark=" + BENCH, wait_until="domcontentloaded").ok
    ready(page)
    expect(page.locator("#experiment-graph .rg-canvas svg")).to_be_visible()
    expect(page.locator("#content")).to_be_hidden()
    expect(page.locator("#experiment-graph [data-rg-kind=lineage]").filter(has_text="按训练谱系")).to_be_visible()
    assert not page.locator("#experiment-graph").get_by_text("未归类记录", exact=True).count()
    assert page.locator(".center-head #directory-mode, .center-head #crumb, [data-cmd=left]").count() == 0
    expect(page.get_by_label("Benchmark", exact=True)).to_have_value(BENCH)
    assert not any(route == PAPER or route == "/paper_workspace.js" for route, _ in Harness.records[prior_reads:])
    folder_picker = page.locator("#mobile-directory")
    if folder_picker.is_visible() and folder_picker.get_attribute("aria-expanded") == "false":
        folder_picker.tap()
        expect(page.locator("#experiment-directory #directory-mode")).to_be_visible()
        expect(page.locator("#experiment-graph")).to_be_hidden()
    train = node_id("train", "a100", TRAIN, "position_fk")
    reveal_training(page, train)
    cps = children(page, train, "checkpoint")
    expect(cps).to_have_count(2)
    cp_ids = ids(cps)
    expected = {node_id("checkpoint", train, c["path"]) for c in CHECKPOINTS}
    assert set(cp_ids) == expected, cp_ids
    cp = node_id("checkpoint", train, CHECKPOINTS[0]["path"])
    open_node(page, cp)
    tasks = children(page, cp, "task")
    expect(tasks).to_have_count(2)
    task_ids = ids(tasks)
    task40 = next(x for x in task_ids if json.loads(x)[-1] in ("task_040", "40", 40))
    task0 = next(x for x in task_ids if x != task40)
    assert json.loads(task0)[-1] in ("task_000", "0", 0), task_ids
    open_node(page, task40)
    return train, cp, task40, task0


def desktop(pw, base, args):
    browser = browser_for(pw)
    ctx = browser.new_context(viewport={"width":1440,"height":940}, accept_downloads=True)
    requests, errors = watch(ctx, base)
    page = ctx.new_page()
    page.set_default_timeout(10_000)
    train, cp, task40, task0 = training_and_tasks(page, base)
    lanes = children(page, task40, "evaluation_lane")
    if args.baseline:
        assert lanes.count() == 0, "Baseline already has separated full/stage lanes"
        assert children(page, task40, "eval").count() >= 4
        print("EXPECTED BASELINE GAP: native tree places full/stage executions directly under the task", flush=True)
        browser.close()
        return
    expect(lanes.first).to_be_visible()
    observed = [[k, key or "", text] for k, key, text in purpose_of(lanes)]
    assert observed[0][0] == "full" and "完整任务" in observed[0][2], observed
    single = [r for r in observed if r[0] == "stage"]
    assert evaluation_order(single, OPEN) < evaluation_order(single, GRASP) < evaluation_order(single, CLOSE), observed
    # Planned-but-unrun powering-on cannot be a navigable detail.
    assert not any(POWER in key for _, key, _ in observed), observed
    full_id = ids(lanes)[0]
    open_node(page, full_id)
    full = children(page, full_id, "eval")
    expect(full).to_have_count(2)
    assert ids(full) == [node_id("eval", BENCH, FULL_ZERO), node_id("eval", BENCH, FULL_REPEAT)]
    expect(full.first).to_contain_text("0/10")
    expect(full.nth(1)).to_contain_text("2/10")
    multi = [node for i, node in enumerate(ids(lanes)) if observed[i][1].startswith("stages:")]
    assert len(multi) == 1, observed
    open_node(page, multi[0])
    assert ids(children(page, multi[0], "eval")) == [node_id("eval", BENCH, MULTI)]
    close_lane = ids(lanes)[evaluation_order(observed, CLOSE)]
    open_node(page, close_lane)
    assert ids(children(page, close_lane, "eval")) == [node_id("eval", BENCH, CLOSE_ONE)]
    grasp_lane = ids(lanes)[evaluation_order(observed, GRASP)]
    open_node(page, grasp_lane)
    assert ids(children(page, grasp_lane, "eval")) == [node_id("eval", BENCH, REGISTERED)]
    open_node(page, task0)
    task0_lanes = children(page, task0, "evaluation_lane")
    assert purpose_of(task0_lanes)[0][0] == "full"
    open_node(page, ids(task0_lanes)[0])
    assert ids(children(page, ids(task0_lanes)[0], "eval")) == [node_id("eval", BENCH, TASK0)]
    assert not one(page, node_id("eval", BENCH, OLD)).count(), "Wrong-SHA receipt appeared under verified research"
    assert not one(page, node_id("eval", BENCH, INVALID)).count(), "No-result launch failure appeared under research"
    print("PASS: exact version/train/2 checkpoints/2 tasks, full first, stages ordered, repeated evaluation IDs, valid 0/10 retained", flush=True)
    take(page, args.screenshots, "01-experiment-catalog")
    one(page, task40).click()
    empty = page.locator("[data-cell-state=unrun]")
    expect(empty.first).to_be_visible()
    assert not empty.evaluate_all("""els => els.some(e =>
        e.matches('a,button,[data-node],[tabindex="0"]') ||
        e.querySelector('a,button,[data-node],[tabindex="0"]'))""")
    print("PASS: unrun is explicitly empty and never a result link", flush=True)
    scopes = page.locator("#experiment-kind")
    direct = scopes.locator(":scope > button")
    assert direct.all_text_contents() == ["已归档", "全部", "科研记录", "工程实践"]
    geometry = direct.evaluate_all("buttons => buttons.map(button => button.getBoundingClientRect().top)")
    assert geometry[0] == geometry[1] < geometry[2] == geometry[3], geometry
    research = scopes.locator("[data-experiment-kind=research]")
    history = scopes.locator("[data-experiment-kind=history]")
    more = scopes.locator(".experiment-zone-more summary")
    expect(history).to_be_hidden()
    more.click()
    expect(history).to_be_visible()
    history.click()
    expect(history).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#tree")).to_contain_text("待核验")
    more.click()
    expect(history).to_be_hidden()
    expect(scopes.locator(".experiment-zone-current")).to_be_visible()
    old = reveal_by_expanding(page, node_id("eval", BENCH, OLD))
    assert not old.evaluate("(e, known) => Boolean(e.closest('li')?.parentElement?.closest('li')?.querySelector(':scope > .tree-row [data-node]')?.dataset.node===known)", cp)
    engineering = page.locator("#experiment-kind [data-experiment-kind=engineering]")
    engineering.click()
    expect(page.locator("#tree")).to_contain_text("工程")
    failed = reveal_by_expanding(page, node_id("eval", BENCH, INVALID))
    assert "成功 0/10" not in failed.inner_text() and "成功率 0%" not in failed.inner_text()
    print("PASS: wrong-SHA history and zero-valid engineering receipts remain accessible, not 0% scientific results", flush=True)
    research.click()
    ready(page)
    reveal_training(page, train)
    assert not one(page, node_id("eval", BENCH, HIDDEN_ACTIVE)).count()
    one(page, cp).click()
    page.locator("#inspector .node-management summary").click()
    guarded = page.locator("#inspector [data-action=delete]")
    expect(guarded).to_be_visible()
    expect(guarded).to_be_disabled()
    assert "仍在运行" in guarded.get_attribute("title"), guarded.get_attribute("title")
    assert not Harness.attempted_writes
    print("PASS: hidden running engineering receipt prevents checkpoint deletion in Research view; no POST", flush=True)

    open_node(page, cp)
    open_node(page, task40)
    open_node(page, full_id)
    one(page, node_id("eval", BENCH, FULL_ZERO)).click()
    direct = page.url
    assert parse_qs(urlsplit(direct).query)["node"] == [node_id("eval", BENCH, FULL_ZERO)]
    page.reload(wait_until="domcontentloaded")
    ready(page)
    expect(one(page, node_id("eval", BENCH, FULL_ZERO))).to_have_attribute("aria-current", "true")
    assert parse_qs(urlsplit(page.url).query)["node"] == [node_id("eval", BENCH, FULL_ZERO)]
    page.evaluate("window.__wbAcceptanceSentinel='same-document'")
    page.get_by_role("link", name="论文稿件", exact=True).click()
    expect(page.locator("#paper-title")).to_be_visible()
    page.go_back(wait_until="domcontentloaded")
    expect(one(page, node_id("eval", BENCH, FULL_ZERO))).to_have_attribute("aria-current", "true")
    assert page.evaluate("window.__wbAcceptanceSentinel") == "same-document"
    page.go_forward(wait_until="domcontentloaded")
    expect(page.locator("#paper-title")).to_be_visible()
    page.get_by_role("link", name="实验管理", exact=True).click()
    expect(one(page, node_id("eval", BENCH, FULL_ZERO))).to_have_attribute("aria-current", "true")
    print("PASS: exact evaluation deep link, reload, sibling paper/back/forward and retained experiment selection", flush=True)
    evidence_journey(page, base, task40, grasp_lane, args.screenshots)
    graph_roundtrip(page)
    assert not errors, errors
    assert all(m in ("GET","HEAD") for m, _ in requests), requests
    browser.close()


def evidence_journey(page, base, task40, grasp_lane, screenshots):
    request_count = sum(route == LINK for route, _ in Harness.records)
    lookup = page.locator("[data-paper-evidence-lookup]")
    expect(lookup).to_be_visible()
    assert sum(route == LINK for route, _ in Harness.records) == request_count, "Reverse evidence API is not lazy"
    with page.expect_response(lambda r: urlsplit(r.url).path == LINK) as response:
        lookup.locator("summary").click()
    assert response.value.ok, response.value.text()
    payload = response.value.json()
    assert payload["state"] == "reference_ready" and payload["reference"]["evaluation_id"] == FULL_ZERO, payload
    assert payload["reference"]["measurement"]["effective_n"] == 10
    assert payload["reference"]["measurement"]["successes"] == 0
    assert page.locator("[data-paper-evidence-paper-link]").count() == 0
    expect(page.locator("[data-paper-evidence-download]")).to_be_visible()
    with page.expect_download() as event:
        page.locator("[data-paper-evidence-download]").click()
    raw = Path(event.value.path()).read_text()
    assert FULL_ZERO in raw and "P3-E0" not in raw, raw
    open_node(page, task40)
    open_node(page, grasp_lane)
    one(page, node_id("eval", BENCH, REGISTERED)).click()
    with page.expect_response(lambda r: urlsplit(r.url).path == LINK) as response:
        lookup.locator("summary").click()
    assert response.value.ok, response.value.text()
    assert response.value.json()["state"] == "paper_linked"
    assert "P3-E0" in json.dumps(response.value.json()), response.value.text()
    paper_link = page.locator("[data-paper-evidence-paper-link]").first
    expect(paper_link).to_be_visible()
    take(page, screenshots, "02-experiment-evidence")
    paper_link.click()
    expect(page.locator("#paper-title")).to_be_visible()
    assert page.evaluate("window.__wbAcceptanceSentinel") == "same-document", "Registered evidence left Workbench"
    query = parse_qs(urlsplit(page.url).query)
    registry = json.loads((api.PROJECT_ROOT / "paper/traceability/manifest.json").read_text())
    active = next(p for p in registry["papers"] if p["paper_id"] == "paper3")
    assert query.get("paper") == ["paper3"] and query.get("revision") == [active["current_revision"]["id"]], query
    assert urlsplit(page.url).fragment == "paper-claim-P3-E0", page.url
    expect(page.locator("#paper-evidence-rail")).to_be_visible()
    assert BY_ID[INVALID]["valid_episodes"] == 0
    failure = raw_json(base, LINK + "?evaluation=" + INVALID)
    assert failure["state"] == "ineligible" and not failure.get("links") and not failure.get("reference"), failure
    print("PASS: lazy exact evidence export and registered evidence opens correct Paper version; no mutation", flush=True)



def graph_roundtrip(page):
    page.get_by_role("link", name="实验管理", exact=True).click()
    mode = page.locator("#directory-mode")
    mode.locator("[data-directory-mode=graph]").click()
    expect(page.locator("#experiment-graph")).to_be_visible()
    expect(page.locator("#experiment-graph .rg-canvas svg")).to_be_visible()
    page.get_by_role("link", name="论文稿件", exact=True).click()
    expect(page.locator("#paper-title")).to_be_visible()
    page.get_by_role("link", name="实验管理", exact=True).click()
    expect(page.locator("#experiment-graph .rg-canvas svg")).to_be_visible()
    current = page.locator("#tree [aria-current=true]").first
    expect(current).to_be_visible()
    current.click()
    expect(page.locator("#experiment-graph")).to_be_hidden()
    expect(page.locator("#content")).to_be_visible()
    expect(page.locator("#title")).to_have_text("实验记录")
    assert not page.locator("#content .folder-entry, #content [data-return-directory]").count()
    print("PASS: relationship graph is primary; paper peer roundtrip survives and the left tree opens exact records", flush=True)



def mobile(pw, base, screenshots):
    browser = browser_for(pw)
    ctx = browser.new_context(viewport={"width":390,"height":844}, device_scale_factor=1, is_mobile=True, has_touch=True)
    requests, errors = watch(ctx, base)
    page = ctx.new_page()
    page.set_default_timeout(10_000)
    train, cp, task40, _ = training_and_tasks(page, base)
    expect(page.get_by_role("link", name="论文稿件", exact=True)).to_be_visible()
    expect(page.locator("#experiment-search")).to_be_visible()
    one(page, task40).tap()
    task_title = page.locator("#title").inner_text()
    expect(page.locator("#mobile-directory")).to_have_attribute("aria-expanded", "false")
    take(page, screenshots, "03-task-mobile")
    overflow = page.evaluate("document.documentElement.scrollWidth - innerWidth")
    assert overflow <= 1, overflow
    assert not any(r.path == PAPER for _, r in requests)
    page.get_by_role("link", name="论文稿件", exact=True).tap()
    expect(page.locator("#paper-title")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth - innerWidth") <= 1
    page.get_by_role("link", name="实验管理", exact=True).tap()
    expect(page.locator("#title")).to_have_text(task_title)
    page.locator("#mobile-directory").tap()
    expect(one(page, task40)).to_have_attribute("aria-current","true")
    assert not errors, errors
    assert all(m in ("GET","HEAD") for m, _ in requests), requests
    print("PASS: 390px usable experiment catalog/filters and task matrix, no page overflow, paper peer retains task", flush=True)
    browser.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", action="store_true", help="Prove the previous tree has no scientific lanes.")
    p.add_argument("--screenshots", type=Path)
    args = p.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    with running_fixture() as base, sync_playwright() as pw:
        desktop(pw, base, args)
        if not args.baseline:
            mobile(pw, base, args.screenshots)
        assert not Harness.attempted_writes, Harness.attempted_writes


if __name__ == "__main__":
    main()
