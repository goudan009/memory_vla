import json

import pytest

from benchmarks.b1k2026.evaluation.stage_artifacts import (
    PROTOCOL,
    read_stage_artifact,
    write_stage_artifact,
)
from benchmarks.b1k2026.evaluation.stage_job import execute_stage_plan
from benchmarks.b1k2026.evaluation.stage_runner import (
    TASK40_CONTINUOUS_BOUNDARY,
    run_stage_unit,
)
from test_b1k2026_stage_runner import NavigationWindowBackend, navigation_unit


def continuous_plan():
    unit = navigation_unit()
    unit.pop("navigation_observation_mode")
    unit.pop("engineering_only")
    unit["continuous_boundary_protocol"] = TASK40_CONTINUOUS_BOUNDARY
    unit.update(seed=42, attempt=1)
    return dict(
        protocol=PROTOCOL,
        units=[unit],
        selection=dict(execution="continuous", stage_ids=[s["stage_id"] for s in unit["stages"]]),
        continuous_boundary_protocol=TASK40_CONTINUOUS_BOUNDARY,
        research_denominator_eligible=False,
    )


def valid_continuous_record(plan):
    unit = plan["units"][0]
    record = run_stage_unit(
        unit,
        NavigationWindowBackend(gate=12, open_tick=12, angle=87.1),
        execution="continuous",
        budgets=unit["budgets"],
        hold_steps=unit["hold_steps"],
    )
    record.update(seed=unit["seed"], attempt=unit["attempt"], attempt_index=1)
    return record


def test_valid_v2_cannot_be_published_without_ordered_sequence(tmp_path):
    plan = continuous_plan()
    record = valid_continuous_record(plan)
    del record["continuous_boundary_observation"]["ordered_sequence"]

    with pytest.raises(ValueError, match="ordered-sequence"):
        write_stage_artifact(tmp_path, plan, [record])


@pytest.mark.parametrize(
    "mutate",
    [
        lambda row: row["continuous_boundary_observation"].__setitem__("ordered_sequence", {}),
        lambda row: row["continuous_boundary_observation"]["ordered_sequence"].__setitem__("success", True),
    ],
)
def test_valid_v2_rejects_malformed_or_contradictory_ordered_sequence(tmp_path, mutate):
    plan = continuous_plan()
    record = valid_continuous_record(plan)
    mutate(record)

    with pytest.raises(ValueError, match="ordered-sequence|ordered sequence"):
        write_stage_artifact(tmp_path, plan, [record])


def test_safe_resume_rejects_incomplete_v2_before_any_physical_execution(tmp_path):
    plan = continuous_plan()
    record = valid_continuous_record(plan)
    del record["continuous_boundary_observation"]["ordered_sequence"]
    (tmp_path / "stage_diagnostics.json").write_text(
        json.dumps(dict(protocol=PROTOCOL, plan=plan, records=[record])), encoding="utf-8"
    )
    starts = []

    with pytest.raises(ValueError, match="ordered-sequence"):
        execute_stage_plan(
            tmp_path,
            plan,
            NavigationWindowBackend(gate=12, open_tick=12, angle=87.1),
            initialize_unit=lambda unit: starts.append(unit["unit_id"]),
            finalize_unit=lambda unit: None,
        )

    assert starts == []


def test_zero_step_invalid_v2_remains_outside_ordered_denominator(tmp_path):
    plan = continuous_plan()
    unit = plan["units"][0]
    record = run_stage_unit(
        unit,
        NavigationWindowBackend(initial_open=True, angle=89.0),
        execution="continuous",
        budgets=unit["budgets"],
        hold_steps=unit["hold_steps"],
    )
    assert record["valid"] is False and record["steps"] == 0
    record.update(seed=unit["seed"], attempt=unit["attempt"], attempt_index=1)
    record["continuous_boundary_observation"].pop("ordered_sequence")

    summary = write_stage_artifact(tmp_path, plan, [record])
    reread = read_stage_artifact(tmp_path, plan)

    assert summary == reread
    assert summary["continuous_boundary"]["valid"] == 0
    assert summary["continuous_boundary"]["ordered_sequence_denominator"] == 0
