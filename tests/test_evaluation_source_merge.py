from workbench.experiments.evaluation_ledger import describe, merge_registered_sources
from workbench.mcp.workbench_client import _normalise_evaluation_job, _normalise_result


def test_explicit_engineering_identity_survives_detail_without_stage_family():
    row = {
        "id": "f327916b676e",
        "state": "complete",
        "engineering_only": True,
        "research_denominator_eligible": False,
        "rollouts": 10,
        "native_metrics": [{"valid": True, "success": False}],
        "result_ready": True,
    }

    result = describe(row)

    assert result["evaluation_category"] == "engineering"
    assert result["valid_episodes"] == 1


def test_same_strong_registration_is_folded_and_sources_are_retained():
    base = {
        "id": "6dad91c80e9a",
        "output": "/shared/eval001",
        "checkpoint_sha256": "a" * 64,
        "task_id": "make_microwave_popcorn",
        "version": "V_0_4",
        "seed": 42,
        "state": "failed",
        "result_ready": True,
        "native_metrics": [{"valid": True, "success": False}],
    }
    rows = [
        {**base, "registry_source": "local"},
        {**base, "registry_source": "a6000"},
    ]

    merged = merge_registered_sources(rows)

    assert len(merged) == 1
    assert merged[0]["sources"] == ["a6000", "local"]
    assert merged[0]["identity_ambiguous"] is False


def test_same_job_id_with_conflicting_output_or_checkpoint_stays_ambiguous():
    base = {
        "id": "6dad91c80e9a",
        "output": "/shared/eval001",
        "checkpoint_sha256": "a" * 64,
        "task_id": "make_microwave_popcorn",
        "version": "V_0_4",
        "registry_source": "local",
    }
    other = {**base, "output": "/other/eval001", "registry_source": "a6000"}

    merged = merge_registered_sources([base, other])

    assert len(merged) == 2
    assert all(row["identity_ambiguous"] is True for row in merged)


def test_same_job_id_output_with_different_seed_stays_ambiguous():
    base = {
        "id": "ordinary-append-job",
        "output": "/shared/eval001",
        "checkpoint_sha256": "a" * 64,
        "task_id": "make_microwave_popcorn",
        "version": "V_0_4",
        "seed": 28,
        "state": "complete",
        "result_ready": True,
        "native_metrics": [{"instance_id": 8180, "rollout_id": 0,
                             "seed": 28, "valid": True, "success": True}],
        "registry_source": "local",
    }
    other = {
        **base,
        "seed": 29,
        "registry_source": "a6000",
    }

    merged = merge_registered_sources([base, other])

    assert len(merged) == 2
    assert all(row["identity_ambiguous"] is True for row in merged)


def test_same_job_id_output_with_unknown_seed_stays_ambiguous():
    base = {
        "id": "legacy-job",
        "output": "/shared/eval001",
        "checkpoint_sha256": "b" * 64,
        "task_id": "make_microwave_popcorn",
        "version": "V_0_4",
        "state": "complete",
        "result_ready": True,
        "native_metrics": [{"instance_id": 8180, "rollout_id": 0,
                             "valid": True, "success": True}],
        "registry_source": "local",
    }
    other = {**base, "registry_source": "a6000"}

    merged = merge_registered_sources([base, other])

    assert len(merged) == 2
    assert all(row["identity_ambiguous"] is True for row in merged)


def test_missing_identity_never_deduplicates():
    row = {"id": "same", "registry_source": "local"}
    other = {**row, "registry_source": "a6000"}

    merged = merge_registered_sources([row, other])

    assert len(merged) == 2
    assert all(row["identity_ambiguous"] is True for row in merged)


def test_mcp_list_and_results_keep_source_and_ambiguity_fields():
    row = {
        "id": "6dad91c80e9a",
        "kind": "b1k2026_websocket",
        "state": "failed",
        "device": "local",
        "task_id": "make_microwave_popcorn",
        "version": "V_0_4",
        "output": "/shared/eval001",
        "checkpoint_sha256": "a" * 64,
        "sources": ["a6000", "local"],
        "identity_ambiguous": False,
    }

    listed = _normalise_evaluation_job(row)
    result = _normalise_result(row)

    assert listed["sources"] == result["sources"] == ["a6000", "local"]
    assert listed["identity_ambiguous"] is result["identity_ambiguous"] is False
    assert listed["version"] == result["version"] == "V_0_4"
