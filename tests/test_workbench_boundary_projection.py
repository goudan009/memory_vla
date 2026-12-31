from pathlib import Path
import sys
from types import SimpleNamespace
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation/scripts"))

from workbench.artifacts.episodes import (
    navigation_observation_job,
    navigation_observation_records,
    native_rows,
)
from workbench.experiments.evaluation_ledger import describe, is_navigation_observation
from workbench.mcp.workbench_client import _normalise_evaluation_job, _normalise_result


PROTOCOL = "task40-nav-door-boundary-v2"


def _boundary_row():
    record = {
        "unit_id": "unit-1",
        "source_episode_id": 8180,
        "seed": 28,
        "valid": True,
        "sequence_success": False,
        "continuous_boundary_protocol": PROTOCOL,
        "continuous_boundary_observation": {
            "actual_steps": 2418,
            "native_open": {"ever": True, "first_true_tick": 12},
            "strict_open_gate": {"ever": True, "first_pass_tick": 26},
            "ordered_sequence": {"assessable": True, "success": True,
                                 "outcome": "ordered_open_hold"},
        },
        "legacy_shadow": {"valid": False, "steps": 202},
        "stages": [
            {"stage_id": "task040_a0a78df61be3", "status": "success"},
            {"stage_id": "task040_8f4e844fcf43", "status": "not_reached"},
        ],
    }
    summary = {
        "protocol": "diagnostic-stage-v1",
        "continuous_boundary_protocol": PROTOCOL,
        "recorded_units": 1,
        "planned_units": 1,
        "units": [{"execution": "continuous", "planned": 1, "valid": 1,
                   "invalid": 0, "success": 0}],
        "legacy_shadow": {"units": [{"valid": 0, "invalid": 1, "success": 0}]},
        "continuous_boundary": {
            "planned": 1, "valid": 1, "invalid": 0,
            "native_open_any": 1, "strict_open_hold_any": 1,
            "actual_steps": [2418], "research_denominator_eligible": False,
            "ordered_sequence_denominator": 1, "ordered_sequence_successes": 1,
            "ordered_sequence_success_rate": 1.0,
            "ordered_sequence_outcomes": {"ordered_open_hold": 1},
        },
        "research_denominator_eligible": False,
    }
    return {
        "id": "boundary-job",
        "kind": "b1k2026_websocket",
        "state": "complete",
        "task_id": "make_microwave_popcorn",
        "stage_protocol": "diagnostic-stage-v1",
        "continuous_boundary_protocol": PROTOCOL,
        "research_denominator_eligible": False,
        "stage_plan": {"selection": {"execution": "continuous", "stage_ids": [
            "task040_a0a78df61be3", "task040_8f4e844fcf43"]}},
        "stage_summary": summary,
        "stage_records": [record],
        "continuous_boundary_observation_records": [record],
        "continuous_boundary": summary["continuous_boundary"],
        "legacy_shadow": summary["legacy_shadow"],
        "continuous_boundary_observation": record["continuous_boundary_observation"],
        "execution_summary": {
            "schema": "b1k2026-execution-summary-v1",
            "status": "incomplete",
            "coverage": {"listed_episodes": 1, "complete_episodes": 0},
            "episodes": [{"episode_id": "unit-1", "summary": {
                "execution_counts": {"policy_forward_including_transport": {
                    "value": 17, "status": "recorded"}}}}],
        },
    }


def test_v2_is_not_misread_as_legacy_window_and_keeps_engineering_counts():
    row = _boundary_row()
    assert is_navigation_observation(row) is False
    assert describe(row) == {
        "evaluation_family": None,
        "evaluation_category": "engineering",
        "evaluation_archive_reason": None,
        "valid_episodes": 1,
        "invalid_episodes": 0,
        "validity_unknown_episodes": 0,
        "planned_episodes": 1,
        "evaluation_purpose": "连续导航 → 开门 · 边界观察（不计成绩）",
        "evaluation_budget_steps": 2418,
        "evaluation_capture": None,
        "evaluation_condition": None,
        "evaluation_stage_ids": ["task040_a0a78df61be3", "task040_8f4e844fcf43"],
    }


def test_v2_navigation_records_and_native_episode_projection():
    row = _boundary_row()
    assert navigation_observation_job(row)
    records = navigation_observation_records(row)
    assert records[0]["continuous_boundary_observation"]["native_open"]["ever"] is True
    assert records[0]["legacy_shadow"]["valid"] is False
    episode = native_rows(row)[0]
    assert episode["key"] == "native:unit-1"
    assert episode["instance_id"] == 8180
    assert episode["continuous_boundary_observation"] == records[0]["continuous_boundary_observation"]


def test_v2_mcp_list_and_results_preserve_diagnostics_without_scoring():
    row = _boundary_row()
    listed = _normalise_evaluation_job(row)
    result = _normalise_result(row)
    assert listed["evaluation_category"] == "engineering"
    assert listed["continuous_boundary_protocol"] == PROTOCOL
    assert result["continuous_boundary_observation"] == row["continuous_boundary_observation_records"][0]["continuous_boundary_observation"]
    assert result["legacy_shadow"] == row["stage_summary"]["legacy_shadow"]
    assert result["execution_summary"] == row["execution_summary"]
    assert result["metrics"]["episodes_valid"] == 1
    assert result["metrics"]["success_rate"] is None


def test_v2_notification_uses_ordered_result_and_keeps_execution_unknowns():
    from workbench.notifications import navigation_observation_completion

    row = _boundary_row()
    row["execution_summary"] = {
        "schema": "b1k2026-execution-summary-v1",
        "status": "incomplete",
        "coverage": {"listed_episodes": 1, "complete_episodes": 0},
        "episodes": [{"summary": {"execution_counts": {
            "policy_forward_including_transport": {"value": 12, "status": "recorded"},
            "apply_actions_calls": {"value": None, "status": "unknown"},
            "native_step_calls": {"value": 12, "status": "recorded"},
            "application_acknowledged_control_steps": {"value": None, "status": "unknown"},
            "action_blocks": {"value": None, "status": "unknown"},
        }, "position": {"by_joint": {"joint-a": {"safety_clamp_ticks": None}}}}}],
    }

    message = navigation_observation_completion(row)

    assert "新有序目标：1/1（100%）" in message
    assert "ordered_open_hold 1" in message
    assert "原门禁 shadow" in message
    assert "策略调用 / 应用调用 / 环境 step / 确认控制步 / 动作块：12 / 未知 / 12 / 未知 / 未知" in message
    assert "安全限幅触发：未知（限幅不是实际跟踪误差）" in message


def test_mcp_list_and_detail_preserve_explicit_engineering_category_without_family():
    row = {
        "id": "f327916b676e",
        "kind": "b1k2026_websocket",
        "state": "complete",
        "engineering_only": True,
        "research_denominator_eligible": False,
        "task_id": "make_microwave_popcorn",
        "version": "V_0_2",
        "rollouts": 10,
        "recorded_episodes": 10,
        "completed_episodes": 10,
        "native_metrics": [{"valid": True, "success": False}],
        "result_ready": True,
    }

    listed = _normalise_evaluation_job(row)
    detail = _normalise_result(row)

    assert listed["evaluation_category"] == "engineering"
    assert listed["state"] == detail["state"] == "complete"
    assert listed["progress"]["completed_episodes"] == 10
    assert detail["evaluation_category"] == "engineering"
    assert detail["metrics"]["episodes_valid"] == 1
    assert detail["metrics"]["success_rate"] is None


def test_v2_result_page_renderer_uses_ordered_scores_and_keeps_unknown_fields(tmp_path):
    source = Path(__file__).resolve().parents[1] / "workbench/ui/result_viewer.html"
    text = source.read_text(encoding="utf-8")
    function = text.split("  function renderStageResults(r){", 1)[1].split(
        "  function renderSummary(r) {", 1)[0]
    script = r"""
const assert = require('node:assert/strict');
const esc = value => String(value ?? '');
const resultStageName = (_r, id) => id;
const stageRate = value => typeof value === 'number' ? (100 * value).toFixed(1) + '%' : '—';
function renderStageResults(r){""" + function + r"""
const html = renderStageResults({
  _raw: {continuous_boundary_protocol: 'task40-nav-door-boundary-v2',
    execution_summary: {schema: 'b1k2026-execution-summary-v1',
      coverage: {listed_episodes: 2, complete_episodes: 1}, episodes: []}},
  continuous_boundary_protocol: 'task40-nav-door-boundary-v2',
  _stage_summary: {protocol: 'diagnostic-stage-v1', recorded_units: 2, planned_units: 2,
    continuous_boundary: {valid: 1, invalid: 1, ordered_sequence_denominator: 1,
      ordered_sequence_successes: 1, ordered_sequence_success_rate: 1,
      ordered_sequence_outcomes: {ordered_open_hold: 1}, native_open_any: 1,
      strict_open_hold_any: 1},
    legacy_shadow: {units: [{valid: 0, invalid: 2}]}, stages: [], units: []}
});
assert.match(html, /连续导航.*开门/);
assert.match(html, /1\s*\/\s*1/);
assert.match(html, /旧门禁/);
assert.match(html, /执行证据覆盖/);
"""
    import os
    import subprocess
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_full_result_summary_separates_terminal_progress_from_valid_denominator():
    source = Path(__file__).resolve().parents[1] / "workbench/ui/result_viewer.html"
    text = source.read_text(encoding="utf-8")
    function = text.split("  function renderSummary(r) {", 1)[1].split(
        "  const task40FlowCache", 1)[0]
    script = r"""
const assert = require('node:assert/strict');
const host = {innerHTML: '', classList: {toggle(){}}};
const duration = {};
const $ = id => id === 'summary' ? host : duration;
const esc = value => String(value ?? '');
const num = value => String(value);
const metric = (label,value,hint='',primary=false) => '<metric>'+label+':'+value+(hint?' '+hint:'')+'</metric>';
const resultIsStage = () => false;
const resultTime = () => '0s';
const resultType = () => ({id:'full'});
const progressPercent = value => String(value);
""" + "function renderSummary(r){" + function + r"""
renderSummary({_benchmark:'b1k2026',task_id:40,completed_episodes:0,recorded_episodes:10,
  requested_episodes:10,progress_completed_episodes:10,valid_episodes:0,
  invalid_episodes:0,validity_unknown_episodes:10});
assert.match(host.innerHTML, /<label>进度完成 \/ 计划<\/label><strong>10 \/ 10<\/strong>/);
assert.match(host.innerHTML, /<label>有效 \/ 计划回合<\/label><strong>0 \/ 10<\/strong>/);
assert.match(host.innerHTML, /<label>无效 \/ 有效性未知<\/label><strong>0 \/ 10<\/strong>/);
"""
    import subprocess
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_result_list_exposes_engineering_without_adding_it_to_research_membership():
    source = Path(__file__).resolve().parents[1] / "workbench/ui/result_viewer.html"
    text = source.read_text(encoding="utf-8")
    accessible = text.split("  function resultAccessible(r){", 1)[1].split(
        "  function advancedResultSearch", 1)[0]
    visible = text.split("  function visibleRuns() {", 1)[1].split(
        "  function resultLabels()", 1)[0]
    script = r"""
const assert = require('node:assert/strict');
const runs = [
  {_benchmark:'b1k2026',evaluation_category:'engineering',status:'complete',evaluation_mode:'native-eval'},
  {_benchmark:'b1k2026',evaluation_category:'complete',status:'complete',evaluation_mode:'native-eval'},
  {_benchmark:'b1k2026',evaluation_category:'unverified',status:'complete',evaluation_mode:'native-eval'}
];
const resultNatureOf = r => r.evaluation_category === 'complete' ? 'research' :
  r.evaluation_category === 'engineering' ? 'engineering' : 'unknown';
const resultType = () => ({id:'full'});
const researchResultVisible = r => r._benchmark !== 'b1k2026' ||
  (resultNatureOf(r) === 'research' && ['failed','cancelled'].includes(r.status) === false);
function resultAccessible(r){""" + accessible + r"""
const $ = id => id === 'run-search' ? {value:''} : {value:''};
const taskLabel = resultPurpose = resultTitle = resultTrainNote = () => '';
const window = {workbenchBenchmarks:{display:{matchesSearch:()=>true}}};
let resultKind='all', resultNature='all';
function resultIsStage(){return false;}
function visibleRuns(){""" + visible + r"""
assert.deepEqual(visibleRuns().map(r => r.evaluation_category), ['engineering','complete']);
assert.equal(researchResultVisible(runs[0]), false);
"""
    import subprocess
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_catalog_projects_bound_v2_summary_records_and_execution_summary(tmp_path, monkeypatch):
    row = _boundary_row()
    output = tmp_path / "evaluation"
    output.mkdir()
    stage_plan = {"selection": {"execution": "continuous", "stage_ids": [
        "task040_a0a78df61be3", "task040_8f4e844fcf43"]}}
    (output / "stage_diagnostics.json").write_text(json.dumps({
        "protocol": "diagnostic-stage-v1",
        "plan": stage_plan,
        "execution_summary": row["execution_summary"],
    }), encoding="utf-8")

    import benchmarks.b1k2026.evaluation.workbench as stage_workbench
    monkeypatch.setattr(stage_workbench, "stage_job_summary", lambda *args, **kwargs: {
        "summary": row["stage_summary"], "records": row["stage_records"],
    })
    plan = {
        "kind": "b1k2026_websocket", "output": str(output),
        "task_id": "make_microwave_popcorn", "version": "V_0_2",
        "stage_protocol": "diagnostic-stage-v1",
        "continuous_boundary_protocol": PROTOCOL,
        "research_denominator_eligible": False,
        "rollouts": 1,
        "stage_plan": stage_plan,
    }
    job = {"id": "boundary-job", "plan": plan,
           "process": SimpleNamespace(pid=7, poll=lambda: 0),
           "started_at": "2026-12-30 12:00:00", "gpus": [], "process_start": None}
    from groot_web_launch import LaunchManager
    manager = object.__new__(LaunchManager)
    manager.root = tmp_path
    catalog = manager._native_catalog_entry(job)
    assert catalog["continuous_boundary_protocol"] == PROTOCOL
    assert catalog["continuous_boundary"]["valid"] == 1
    assert catalog["legacy_shadow"]["units"][0]["invalid"] == 1
    assert catalog["continuous_boundary_observation_records"][0]["continuous_boundary_observation"]["actual_steps"] == 2418
    assert catalog["execution_summary"]["schema"] == "b1k2026-execution-summary-v1"


def test_progress_identity_keeps_different_seeds_and_folds_same_evidence():
    from groot_web_launch import _completed_native_episode_count
    rows = [
        {"instance_id": 8180, "rollout_id": 0, "seed": 28, "success": True},
        {"instance_id": 8180, "rollout_id": 0, "seed": 29, "success": True},
        {"instance_id": 8180, "rollout_id": 0, "seed": 28, "success": True},
    ]
    assert _completed_native_episode_count(rows, ["env01/json/a.json", "env02/json/a.json", "json/a.json"]) == 2
