import json
from hashlib import sha256

import pytest

from benchmarks.b1k2026.evaluation.execution_summary_adapter import (
    summarize_declared_execution_manifest,
    summarize_full_evaluation,
    summarize_stage_diagnostics,
)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _action_rows(connection, count=2, *, delta_tick=None):
    server, applied = [], []
    for tick in range(1, count + 1):
        before = [0.0] * 23
        after = before.copy()
        if tick == delta_tick:
            before[20] = 1.10
            after[20] = 1.0471980224354958
        server.append({"tick": tick, "connection_id": connection,
                       "a_vla": before, "a_final": after,
                       "source": {"torso": "MODEL", "left_arm": "MODEL",
                                  "right_arm": "MODEL"}})
        applied.append({"event": "action_mux_applied", "tick": tick,
                        "control_tick": tick, "connection_id": connection,
                        "applied_action": after})
    return server, applied


def test_full_evaluation_manifest_keeps_native_episode_identity_and_summarizes(tmp_path):
    env = tmp_path / "env01"
    native_a = "env01/json/task_301_0.json"
    native_b = "env01/json/task_302_1.json"
    _write_json(tmp_path / native_a, {"instance_id": 301, "rollout_id": 0, "steps": 2})
    _write_json(tmp_path / native_b, {"instance_id": 302, "rollout_id": 1, "steps": 2})
    server_a, applied_a = _action_rows("c301", delta_tick=2)
    server_b, applied_b = _action_rows("c302")
    _write_jsonl(env / "action_mux_server/301_r0.jsonl", server_a)
    _write_jsonl(env / "action_mux_applied/301_r0.jsonl", applied_a)
    _write_jsonl(env / "action_mux_server/302_r1.jsonl", server_b)
    _write_jsonl(env / "action_mux_applied/302_r1.jsonl", applied_b)
    evaluation = tmp_path / "evaluation.json"
    _write_json(evaluation, {
        "workbench_job_id": "job-a",
        "native_episode_keys": [native_a, native_b],
        "metrics": [
            {"instance_id": 301, "rollout_id": 0, "steps": 2},
            {"instance_id": 302, "rollout_id": 1, "steps": 2},
        ],
    })

    result = summarize_full_evaluation(evaluation)

    assert result["status"] == "complete"
    assert result["coverage"] == {"listed_episodes": 2, "complete_episodes": 2}
    first, second = result["episodes"]
    assert first["identity"] == {"instance_id": 301, "rollout_id": 0}
    assert second["identity"] == {"instance_id": 302, "rollout_id": 1}
    assert first["summary"]["position"]["changed_ticks"] == 1
    assert second["summary"]["position"]["changed_ticks"] == 0
    assert first["summary"]["identity"]["connection_id"] == "c301"
    assert second["summary"]["identity"]["connection_id"] == "c302"


def test_missing_declared_action_file_is_unknown_not_zero(tmp_path):
    native = "env01/json/task_301_0.json"
    _write_json(tmp_path / native, {"instance_id": 301, "rollout_id": 0, "steps": 2})
    evaluation = tmp_path / "evaluation.json"
    _write_json(evaluation, {
        "workbench_job_id": "job-missing",
        "native_episode_keys": [native],
        "metrics": [{"instance_id": 301, "rollout_id": 0, "steps": 2}],
    })

    result = summarize_full_evaluation(evaluation)

    assert result["status"] == "incomplete"
    assert result["coverage"] == {"listed_episodes": 1, "complete_episodes": 0}
    assert result["episodes"][0]["summary"]["position"]["changed_ticks"] is None
    assert result["episodes"][0]["missing_files"]


def test_missing_action_mux_keeps_native_forward_and_apply_counters(tmp_path):
    native = "json/task_301_0.json"
    _write_json(tmp_path / native, {"instance_id": 301, "rollout_id": 0, "steps": 2})
    evaluation = tmp_path / "evaluation.json"
    _write_json(evaluation, {
        "native_episode_keys": [native],
        "metrics": [{"instance_id": 301, "rollout_id": 0, "steps": 2,
                     "evaluation_performance": {"scopes": {
                         "policy_forward_including_transport": {"calls": 2},
                         "apply_actions_sim_render_metrics": {"calls": 2},
                         "native_step": {"calls": 2},
                     }}}],
    })

    result = summarize_full_evaluation(evaluation)
    counts = result["episodes"][0]["summary"]["execution_counts"]

    assert counts["policy_forward_including_transport"] == {
        "value": 2, "status": "recorded",
        "source": "native_metrics.evaluation_performance.scopes.policy_forward_including_transport.calls"}
    assert counts["apply_actions_calls"]["value"] == 2
    assert counts["native_step_calls"]["value"] == 2
    assert counts["application_acknowledged_control_steps"]["value"] is None
    assert counts["model_invocations"]["status"] == "unknown"


def test_native_key_and_metrics_identity_must_match(tmp_path):
    native = "env01/json/task_301_0.json"
    _write_json(tmp_path / native, {"instance_id": 301, "rollout_id": 0, "steps": 1})
    evaluation = tmp_path / "evaluation.json"
    _write_json(evaluation, {
        "native_episode_keys": [native],
        "metrics": [{"instance_id": 301, "rollout_id": 1, "steps": 1}],
    })

    with pytest.raises(ValueError, match="identity"):
        summarize_full_evaluation(evaluation)


def test_declared_manifest_rejects_path_escape_and_cross_episode_file_reuse(tmp_path):
    manifest = {
        "schema": "b1k2026-execution-evidence-manifest-v1",
        "episodes": [
            {"episode_id": "ep-a", "control_mode": "temporal_ensemble",
             "expected_control_steps": 1,
             "files": {"action_mux_server": "../outside.jsonl"}},
        ],
    }
    with pytest.raises(ValueError, match="relative"):
        summarize_declared_execution_manifest(tmp_path, manifest)

    repeated = {
        "schema": "b1k2026-execution-evidence-manifest-v1",
        "episodes": [
            {"episode_id": "ep-a", "files": {"action_mux_server": "same.jsonl"}},
            {"episode_id": "ep-b", "files": {"action_mux_server": "same.jsonl"}},
        ],
    }
    (tmp_path / "same.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="multiple episodes"):
        summarize_declared_execution_manifest(tmp_path, repeated)


def test_declared_stage_manifest_checks_connection_epoch_and_short_tail(tmp_path):
    rows = []
    for tick in range(1, 34):
        rows.append({
            "event": "stage_chunk_applied", "connection_id": "stage-c", "epoch": 4,
            "tick": tick, "control_tick": tick, "chunk_index": (tick - 1) % 16,
            "execution_steps": 16,
            "dispatch_status": "client_application_acknowledged",
            "a_final": [0.0] * 23, "a_applied": [0.0] * 23,
        })
    _write_jsonl(tmp_path / "stage/unit-a.jsonl", rows)
    manifest = {
        "schema": "b1k2026-execution-evidence-manifest-v1",
        "episodes": [{
            "episode_id": "unit-a", "control_mode": "receding_horizon",
            "execution_steps": 16, "expected_control_steps": 33,
            "identity": {"connection_id": "stage-c", "epoch": 4},
            "files": {"stage_chunk_applied": "stage/unit-a.jsonl"},
        }],
    }

    result = summarize_declared_execution_manifest(tmp_path, manifest)

    assert result["episodes"][0]["summary"]["replanning"]["chunk_lengths"] == [16, 16, 1]
    assert result["episodes"][0]["summary"]["position"]["changed_ticks"] is None

    manifest["episodes"][0]["identity"]["epoch"] = 5
    with pytest.raises(ValueError, match="epoch identity mismatch"):
        summarize_declared_execution_manifest(tmp_path, manifest)


def test_stage_diagnostics_manifest_checks_receipt_hash_and_exact_unit_file(tmp_path):
    rows = []
    for tick in range(1, 18):
        rows.append({
            "event": "stage_chunk_applied", "connection_id": "stage-c", "epoch": 2,
            "tick": tick, "control_tick": tick, "chunk_index": (tick - 1) % 16,
            "execution_steps": 16,
            "dispatch_status": "client_application_acknowledged",
            "a_final": [0.0] * 23, "a_applied": [0.0] * 23,
        })
    receipt_path = tmp_path / "stage_chunk_applied/unit-1.jsonl"
    _write_jsonl(receipt_path, rows)
    digest = sha256(receipt_path.read_bytes()).hexdigest()
    stage_path = tmp_path / "stage_diagnostics.json"
    _write_json(stage_path, {
        "protocol": "diagnostic-stage-v1",
        "plan": {"stage_chunk_ack": True, "units": [{"unit_id": "unit-1"}]},
        "records": [{
            "unit_id": "unit-1", "attempt_index": 1, "steps": 17,
            "stage_chunk_receipt": {"complete": True, "native_applied_count": 17,
                                     "ack_count": 17, "cache_epochs": [2],
                                     "journal_sha256": digest},
        }],
    })

    result = summarize_stage_diagnostics(stage_path)

    assert result["status"] == "complete"
    assert result["episodes"][0]["summary"]["replanning"]["chunk_lengths"] == [16, 1]
    assert result["episodes"][0]["summary"]["identity"]["epoch"] == 2

    _write_json(stage_path, {
        "protocol": "diagnostic-stage-v1",
        "plan": {"stage_chunk_ack": True, "units": [{"unit_id": "unit-1"}]},
        "records": [{
            "unit_id": "unit-1", "attempt_index": 1, "steps": 17,
            "stage_chunk_receipt": {"complete": True, "native_applied_count": 17,
                                     "ack_count": 17, "cache_epochs": [2],
                                     "journal_sha256": "0" * 64},
        }],
    })
    invalid = summarize_stage_diagnostics(stage_path)
    assert invalid["status"] == "incomplete"
    assert invalid["episodes"][0]["summary"]["position"]["changed_ticks"] is None
    assert invalid["episodes"][0]["integrity_errors"] == ["stage_chunk_applied:sha256_mismatch"]
