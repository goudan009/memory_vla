import pytest

from workbench.mcp.workbench_client import _normalise_evaluation_job, _normalise_result


def _validity(total, valid, invalid, unknown):
    return dict(episodes_total=total, episodes_valid=valid,
                episodes_invalid=invalid, episodes_validity_unknown=unknown)


@pytest.mark.parametrize("catalog_only", [True, False])
def test_f751_shaped_evidence_overrules_nonempty_old_scores(catalog_only):
    row = dict(id="f7518606c5f6", state="complete", rollouts=10,
               catalog_only=catalog_only, recorded_episodes=10, completed_episodes=10,
               requested_episodes=10, evaluation_category="complete", valid_episodes=10,
               invalid_episodes=0, validity_unknown_episodes=0, success_rate=0.0,
               episode_validity=_validity(10, 0, 0, 10),
               native_metrics=[] if catalog_only else [
                   {"success": False}, {"valid": None, "success": True},
                   {"valid": 1, "success": True}, {"success": False},
               ] + [{"success": False}] * 6)
    listed, result = _normalise_evaluation_job(row), _normalise_result(row)
    assert listed["progress"]["completed_episodes"] == 10
    for payload in (listed, result):
        assert payload["evaluation_category"] == "unverified"
        assert payload["valid_episodes"] == 0
        assert payload["validity_unknown_episodes"] == 10
    assert result["metrics"]["success_rate"] is None
    assert result["research_denominator_eligible"] is False


@pytest.mark.parametrize("native_metrics", [[], [{"valid": True, "success": True}]])
def test_partial_catalog_uses_whole_job_validity_not_partial_outcomes(native_metrics):
    row = dict(state="paused", rollouts=10, catalog_only=True,
               completed_episodes=3, requested_episodes=10, valid_episodes=10,
               evaluation_category="complete", episode_validity=_validity(4, 3, 1, 0),
               native_metrics=native_metrics)
    listed, result = _normalise_evaluation_job(row), _normalise_result(row)
    assert listed["progress"] == dict(recorded_episodes=4, completed_episodes=3,
                                      requested_episodes=10)
    for payload in (listed, result):
        assert payload["evaluation_category"] == "partial"
        assert payload["valid_episodes"] == 3
        assert payload["invalid_episodes"] == 1
    assert result["metrics"]["success_rate"] is None


def test_complete_native_rows_keep_real_outcomes_and_q():
    row = dict(state="complete", rollouts=2, episode_validity=_validity(2, 2, 0, 0),
               native_metrics=[dict(valid=True, success=True, q_score=0.75),
                               dict(valid=True, success=False, q_score=0.25)])
    result = _normalise_result(row)
    assert result["metrics"]["episodes_successful"] == 1
    assert result["metrics"]["success_rate"] == 0.5
    assert result["metrics"]["mean_q_score"] == 0.5


@pytest.mark.parametrize("old_valid", [None, 0])
def test_no_denominator_never_renders_cached_zero_rate(old_valid):
    result = _normalise_result(dict(state="complete", catalog_only=True,
                                    native_metrics=[], valid_episodes=old_valid, success_rate=0.0))
    assert result["metrics"]["success_rate"] is None


def test_archived_without_engineering_exclusion_keeps_proven_zero_rate():
    row = dict(state="complete", evaluation_category="archived",
               evaluation_archive_reason="short_evaluation", rollouts=2,
               native_metrics=[dict(valid=True, success=False)] * 2)
    result = _normalise_result(row)
    assert result["evaluation_category"] == "archived"
    assert result["evaluation_archive_reason"] == "short_evaluation"
    assert result["metrics"]["success_rate"] == 0.0


def test_eval069_shaped_stage_keeps_archive_and_engineering_without_official_score():
    row = dict(id="eval069-fixture", state="complete", rollouts=2,
               evaluation_category="archived", evaluation_archive_reason="short_evaluation",
               stage_protocol="diagnostic-stage-v1", research_denominator_eligible=False,
               stage_summary=dict(recorded_units=2, planned_units=2, remaining_units=0),
               stage_metric_records=[dict(valid=True, sequence_success=False)] * 2)
    listed, result = _normalise_evaluation_job(row), _normalise_result(row)
    for payload in (listed, result):
        assert payload["evaluation_category"] == "archived"
        assert payload["evaluation_archive_reason"] == "short_evaluation"
        assert payload["research_denominator_eligible"] is False
        assert payload["valid_episodes"] == 2
    assert listed["progress"]["completed_episodes"] == 2
    assert result["metrics"]["episodes_successful"] == 0
    assert result["metrics"]["success_rate"] is None
