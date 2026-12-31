import pytest

from workbench.mcp.service_restart import service_source_path
from workbench.episode_validity import episode_validity_summary
from workbench.mcp.workbench_client import (
    _native_episode_summary,
    _normalise_evaluation_job,
    _normalise_result,
)


def test_unknown_validity_cannot_produce_official_success_rate():
    result = _normalise_result({
        "state": "complete", "rollouts": 2,
        "native_metrics": [
            {"instance_id": 301, "rollout_id": 0, "seed": 42,
             "valid": True, "success": True},
            {"instance_id": 302, "rollout_id": 0, "seed": 42,
             "success": False, "q_score": 1},
        ],
    })
    metrics = result["metrics"]
    assert result["evaluation_category"] == "unverified"
    assert result["research_denominator_eligible"] is False
    assert metrics["success_rate"] is None
    assert metrics["verified_subset_success_rate"] == 1.0
    assert metrics["episodes_valid"] == 1
    assert metrics["episodes_validity_unknown"] == 1


def test_missing_outcome_on_valid_episode_keeps_rate_empty():
    result = _normalise_result({
        "state": "complete", "rollouts": 1,
        "native_metrics": [{"instance_id": 301, "rollout_id": 0,
                            "seed": 42, "valid": True}],
    })
    assert result["metrics"]["episodes_valid"] == 1
    assert result["metrics"]["episodes_outcome_unknown"] == 1
    assert result["metrics"]["success_rate"] is None


def test_repeated_strong_native_identity_counts_once_in_raw_list_and_result():
    episode = {"instance_id": 301, "rollout_id": 0, "seed": 42,
               "valid": True, "success": True, "q_score": 0.5}
    metrics = _native_episode_summary([episode, dict(episode)])
    assert metrics["episodes_total"] == 1
    assert metrics["episodes_valid"] == 1
    assert metrics["episodes_successful"] == 1
    assert metrics["success_rate"] == 1.0
    assert episode_validity_summary([episode, dict(episode)]) == {
        "episodes_total": 1, "episodes_valid": 1, "episodes_invalid": 0,
        "episodes_validity_unknown": 0}

    job = {"id": "duplicate-catalog", "state": "complete", "rollouts": 1,
           "catalog_only": True, "native_metrics": [episode, dict(episode)],
           "completed_episodes": 2, "recorded_episodes": 2,
           "episode_validity": {"episodes_total": 2, "episodes_valid": 2,
                                "episodes_invalid": 0,
                                "episodes_validity_unknown": 0}}
    result = _normalise_result(job)
    listed = _normalise_evaluation_job(job)
    assert result["metrics"]["episodes_total"] == 1
    assert result["metrics"]["episodes_successful"] == 1
    assert listed["valid_episodes"] == 1
    assert listed["progress"]["recorded_episodes"] == 1
    assert listed["progress"]["completed_episodes"] == 1


def test_conflicting_strong_identity_is_one_unknown_and_excluded_from_score():
    rows = [
        {"instance_id": 301, "rollout_id": 0, "seed": 42,
         "valid": True, "success": True},
        {"instance_id": 301, "rollout_id": 0, "seed": 42,
         "valid": True, "success": False},
    ]
    metrics = _native_episode_summary(rows)
    assert metrics["episodes_total"] == 1
    assert metrics["episodes_valid"] == 0
    assert metrics["episodes_validity_unknown"] == 1
    assert metrics["episodes_identity_conflicts"] == 1
    assert metrics["success_rate"] is None


def test_distinct_seed_and_unknown_identity_rows_are_not_deduplicated():
    base = {"instance_id": 301, "rollout_id": 0,
            "valid": True, "success": True}
    metrics = _native_episode_summary([
        {**base, "seed": 42}, {**base, "seed": 43},
        {"instance_id": 301, "rollout_id": 0, "valid": True, "success": True},
        {"instance_id": 301, "rollout_id": 0, "valid": True, "success": True},
    ])
    assert metrics["episodes_total"] == 4
    assert metrics["episodes_valid"] == 4
    assert metrics["episodes_successful"] == 4


def test_mcp_restart_fingerprint_includes_only_direct_stat_dependencies():
    direct = (
        "workbench/episode_validity.py",
        "workbench/experiments/evaluation_ledger.py",
        "workbench/artifacts/episodes.py",
    )
    assert all(service_source_path(path, "mcp") for path in direct)
    assert not service_source_path("workbench/artifacts/unrelated.py", "mcp")
    assert not service_source_path("workbench/experiments/unrelated.py", "mcp")
    assert not service_source_path("workbench/episode_validity_test.py", "mcp")


def test_mcp_restart_source_digest_pins_dependencies_and_ignores_unrelated(tmp_path):
    from unittest.mock import patch
    from workbench.mcp import git_reader, service_restart

    tracked = [
        "workbench/episode_validity.py",
        "workbench/experiments/evaluation_ledger.py",
        "workbench/artifacts/episodes.py",
        "workbench/mcp/server.py",
        "workbench/notifications.py",
        "workbench/artifacts/unrelated.py",
    ]
    for relative in tracked:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("value = 1\n")
    status = b"".join(f" M {path}\0".encode() for path in tracked)
    refs = {"head": "a" * 40, "origin_main_cached": "a" * 40,
            "refs_stable": True, "operation_markers": [], "conflicts": []}
    with patch.object(service_restart, "get_status", return_value=refs), \
         patch.object(git_reader, "_git", return_value=status):
        first = service_restart.source_check(tmp_path, "a" * 40, "mcp")
        paths = {row["path"] for row in first["dirty_runtime_files"]}
        assert paths == set(tracked[:4])
        (tmp_path / tracked[0]).write_text("value = 2\n")
        with pytest.raises(ValueError, match="changed since preview"):
            service_restart.require_same_source(tmp_path, "a" * 40, "mcp", first)
        fresh = service_restart.source_check(tmp_path, "a" * 40, "mcp")
        (tmp_path / tracked[-1]).write_text("value = 2\n")
        assert service_restart.source_check(tmp_path, "a" * 40, "mcp") == fresh
