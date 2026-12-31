import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation/scripts"))
from groot_web_launch import LaunchManager
from groot_web_launch import _native_progress_summary
from benchmarks.b1k2026.evaluation.progress import native_episode_metrics


def _catalog(tmp_path, episodes):
    output = tmp_path / "Output/B1k2026/v0/v00/train001/step004000/eval/task040/eval001"
    for relative, episode in episodes:
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(episode), encoding="utf-8")
    plan = {
        "kind": "b1k2026_websocket",
        "version": "V_0_0",
        "output": str(output),
        "task_id": "make_microwave_popcorn",
        "rollouts": 4,
    }
    job = {
        "id": "progress-fixture",
        "plan": plan,
        "process": SimpleNamespace(pid=0, poll=lambda: 0),
        "started_at": "2026-12-30 00:00:00",
        "gpus": {0},
    }
    manager = object.__new__(LaunchManager)
    manager.root = tmp_path
    return manager._native_catalog_entry(job)


def test_catalog_progress_is_separate_from_validity_and_requires_terminal_success(tmp_path):
    row = _catalog(tmp_path, [
        ("json/valid.json", {"instance_id": 1, "rollout_id": 0,
                              "success": True, "valid": True}),
        ("json/unknown.json", {"instance_id": 2, "rollout_id": 0,
                                "success": False}),
        ("json/invalid.json", {"instance_id": 3, "rollout_id": 0,
                                "success": False, "valid": False}),
        ("json/no-success.json", {"instance_id": 4, "rollout_id": 0,
                                   "valid": True}),
        ("json/.unfinished.tmp.json", {"instance_id": 5, "rollout_id": 0,
                                        "success": True, "valid": True}),
    ])

    assert row["recorded_episodes"] == 4
    assert row["completed_episodes"] == 3
    assert row["episode_validity"] == {
        "episodes_total": 4,
        "episodes_valid": 2,
        "episodes_invalid": 1,
        "episodes_validity_unknown": 1,
    }
    assert row["validity_unknown_episodes"] == 1


def test_catalog_progress_does_not_merge_distinct_unknown_seed_files(tmp_path):
    row = _catalog(tmp_path, [
        ("env01/json/task_301_0.json", {"instance_id": 301, "rollout_id": 0,
                                         "success": True}),
        ("env02/json/task_301_0.json", {"instance_id": 301, "rollout_id": 0,
                                         "success": True}),
        ("env02/json/task_302_0.json", {"instance_id": 302, "rollout_id": 0,
                                         "success": False}),
    ])

    assert row["recorded_episodes"] == 3
    assert row["completed_episodes"] == 3
    assert row["progress_identity_unknown_episodes"] == 3
    assert row["episode_validity"]["episodes_validity_unknown"] == 3


def test_catalog_without_native_results_has_no_completed_progress(tmp_path):
    row = _catalog(tmp_path, [])

    assert row["result_ready"] is False
    assert row["recorded_episodes"] == 0
    assert row["completed_episodes"] == 0
    assert row["invalid_episodes"] == 0
    assert row["validity_unknown_episodes"] == 0


def test_catalog_uses_job_bound_legacy_manifest_when_native_files_are_archived(tmp_path):
    output = tmp_path / "Output/B1k2026/v0/v00/train001/step004000/eval/task040/eval001"
    output.mkdir(parents=True)
    rows = [{"instance_id": 301, "rollout_id": index, "success": False,
             "q_score": 0.0} for index in range(10)]
    keys = [f"env01/json/make_microwave_popcorn_301_{index}.json" for index in range(10)]
    (output / "evaluation.json").write_text(json.dumps({
        "schema": "b1k2026-evaluation-v1", "workbench_job_id": "f7518606c5f6",
        "state": "complete", "task_id": 40, "seed": 0,
        "checkpoint_sha256": "c" * 64, "native_episode_keys": keys, "metrics": rows,
    }), encoding="utf-8")
    plan = {"kind": "b1k2026_websocket", "version": "V_0_0", "output": str(output),
            "task_id": "make_microwave_popcorn", "rollouts": 10,
            "checkpoint_sha256": "c" * 64}
    job = {"id": "f7518606c5f6", "plan": plan,
           "process": SimpleNamespace(pid=0, poll=lambda: 0),
           "started_at": "2026-12-30 00:00:00", "gpus": {0}}
    manager = object.__new__(LaunchManager)
    manager.root = tmp_path

    row = manager._native_catalog_entry(job)

    assert row["completed_episodes"] == 10
    assert row["recorded_episodes"] == 10
    assert row["episode_validity"] == {
        "episodes_total": 10, "episodes_valid": 0, "episodes_invalid": 0,
        "episodes_validity_unknown": 10,
    }
    assert row["validity_unknown_episodes"] == 10
    assert row["progress_identity_unknown_episodes"] == 10


def test_progress_uses_rollout_receipt_seed_and_does_not_fill_from_current_plan(tmp_path):
    output = tmp_path / "evaluation"
    episode_dir = output / "env01"
    episode_dir.mkdir(parents=True)
    (episode_dir / "initial-scene-checks.jsonl").write_text(json.dumps({
        "event": "rollout", "rollout_id": 0, "instance_ids": [301], "seed": 9123,
    }) + "\n", encoding="utf-8")
    metric = native_episode_metrics({
        "instance_id": 301, "rollout_id": 0, "success": False, "steps": 8,
    })

    progress = _native_progress_summary(
        [metric], ["env01/json/episode.json"], default_seed=42, output=output,
    )

    assert "seed" not in metric
    assert progress == {"completed": 1, "identity_ambiguous": 0, "identity_unknown": 0}


def test_legacy_missing_receipts_keep_distinct_files_unknown_and_same_file_is_idempotent(tmp_path):
    metric = native_episode_metrics({
        "instance_id": 301, "rollout_id": 0, "success": False, "steps": 8,
    })
    keys = ["json/episode-a.json", "json/episode-a.json", "env02/json/episode-b.json"]

    progress = _native_progress_summary(
        [metric, metric, metric], keys, default_seed=42, output=tmp_path,
    )

    assert progress == {"completed": 2, "identity_ambiguous": 0, "identity_unknown": 2}


def test_native_seed_conflicting_with_rollout_receipt_is_ambiguous_not_counted(tmp_path):
    output = tmp_path / "evaluation"
    episode_dir = output / "env01"
    episode_dir.mkdir(parents=True)
    (episode_dir / "initial-scene-checks.jsonl").write_text(json.dumps({
        "event": "rollout", "rollout_id": 0, "instance_ids": [301], "seed": 9123,
    }) + "\n", encoding="utf-8")
    metric = native_episode_metrics({
        "instance_id": 301, "rollout_id": 0, "seed": 9124, "success": True,
    })

    progress = _native_progress_summary(
        [metric], ["env01/json/episode.json"], default_seed=42, output=output,
    )

    assert progress == {"completed": 0, "identity_ambiguous": 1, "identity_unknown": 0}


def test_present_but_invalid_native_seed_is_not_treated_as_missing(tmp_path):
    metric = native_episode_metrics({
        "instance_id": 301, "rollout_id": 0, "seed": True, "success": False,
    })

    progress = _native_progress_summary(
        [metric], ["json/episode.json"], output=tmp_path,
    )

    assert progress == {"completed": 0, "identity_ambiguous": 1, "identity_unknown": 0}


def test_explicit_native_seed_resolves_multiple_append_receipts(tmp_path):
    output = tmp_path / "evaluation"
    episode_dir = output / "env01"
    episode_dir.mkdir(parents=True)
    receipt = episode_dir / "initial-scene-checks.jsonl"
    receipt.write_text("\n".join(json.dumps({
        "event": "rollout", "rollout_id": 0, "instance_ids": [301], "seed": seed,
    }) for seed in (9123, 9124)) + "\n", encoding="utf-8")
    metric = native_episode_metrics({
        "instance_id": 301, "rollout_id": 0, "seed": 9124, "success": True,
    })

    progress = _native_progress_summary(
        [metric], ["env01/json/episode.json"], output=output,
    )

    assert progress == {"completed": 1, "identity_ambiguous": 0, "identity_unknown": 0}
