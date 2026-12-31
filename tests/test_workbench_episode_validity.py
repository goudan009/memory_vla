import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation/scripts"))
from groot_web_launch import LaunchManager
from workbench.mcp.workbench_client import _native_episode_summary, _normalise_evaluation_job, _normalise_result
from workbench.experiments.evaluation_ledger import describe


def test_shared_summary_requires_an_explicit_boolean():
    summary = _native_episode_summary([
        {"valid": True, "success": True, "q_score": 0.8},
        {"valid": False, "success": True, "termination_reason": "success"},
        {"success": False, "termination_reason": "invalid"},
        {"valid": "true", "success": True},
    ])
    assert (summary["episodes_total"], summary["episodes_valid"],
            summary["episodes_invalid"], summary["episodes_validity_unknown"]) == (4, 1, 1, 2)
    assert summary["episodes_successful"] == 1
    assert summary["success_rate"] is None
    assert summary["verified_subset_success_rate"] == 1.0
    assert summary["mean_q_score"] == 0.8


def test_native_catalog_and_mcp_keep_same_validity_denominator(tmp_path):
    output = tmp_path / "registered-output"
    (output / "json").mkdir(parents=True)
    records = [
        {"valid": True, "success": True},
        {"valid": False, "success": True},
        {"success": False},
    ]
    for index, record in enumerate(records):
        (output / "json" / f"{index}.json").write_text(json.dumps(record), encoding="utf-8")
    plan = {"output": str(output), "task_id": "other", "rollouts": 3,
            "kind": "b1k2026_websocket"}
    job = {"id": "catalog-job", "plan": plan,
           "process": SimpleNamespace(pid=7, poll=lambda: 0), "started_at": "2026-12-30 12:00:00",
           "gpus": [], "process_start": None}
    manager = object.__new__(LaunchManager)
    manager.root = tmp_path
    catalog = manager._native_catalog_entry(job)
    assert catalog["episode_validity"] == {
        "episodes_total": 3, "episodes_valid": 1,
        "episodes_invalid": 1, "episodes_validity_unknown": 1,
    }
    assert catalog["completed_episodes"] == 3
    assert catalog["validity_unknown_episodes"] == 1

    catalog.update(describe(catalog))
    normalized = _normalise_evaluation_job(catalog)
    result = _normalise_result(catalog)
    assert normalized["valid_episodes"] == 1
    assert result["metrics"]["episodes_valid"] == 1
    assert result["metrics"]["episodes_invalid"] == 1
    assert result["metrics"]["episodes_validity_unknown"] == 1


def test_mcp_preserves_continuous_boundary_identity_without_scoring_it():
    job = {
        "id": "boundary", "state": "complete", "task_id": 40,
        "stage_protocol": "diagnostic-stage-v1",
        "continuous_boundary_protocol": "task40-nav-door-boundary-v2",
        "continuous_boundary_observation": {"opaque": "preserved"},
        "legacy_shadow": {"opaque": "also-preserved"},
        "stage_summary": {"recorded_units": 0, "units": []},
        "native_metrics": [],
    }
    normalized = _normalise_evaluation_job(job)
    result = _normalise_result(job)
    assert normalized["continuous_boundary_protocol"] == "task40-nav-door-boundary-v2"
    assert result["continuous_boundary_observation"] == {"opaque": "preserved"}
    assert result["legacy_shadow"] == {"opaque": "also-preserved"}
    assert result["metrics"]["episodes_valid"] == 0
    assert result["metrics"]["episodes_validity_unknown"] == 0
