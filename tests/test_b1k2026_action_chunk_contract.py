import ast
from pathlib import Path
import pytest
from benchmarks.b1k2026.inference.action_chunk import ChunkCursor, execution_identity, validate_execution_steps


@pytest.mark.parametrize("steps",[1,4,8,16])
def test_exact_replan_schedule(steps):
    cursor = ChunkCursor(steps)
    replans = []
    for tick in range(4857):
        if cursor.needs_plan:
            replans.append(tick)
            cursor.planned()
        assert cursor.index == tick % steps
        cursor.advance()
    assert replans == list(range(0,4857,steps))


def test_reset_and_isolation():
    a, b = ChunkCursor(8), ChunkCursor(8)
    a.planned()
    a.advance()
    assert b.needs_plan
    with pytest.raises(RuntimeError):
        a.planned()
    a.reset()
    assert a.needs_plan
    with pytest.raises(RuntimeError):
        a.advance()
    a.planned()
    assert a.index == 0


@pytest.mark.parametrize("value",[0,17,True,8.0,"8",None])
def test_reject_bad_execution_steps(value):
    with pytest.raises(ValueError):
        validate_execution_steps(value)


def test_legacy_identity_and_chunk_do_not_mix():
    old = execution_identity({})
    assert old == execution_identity({"control_mode":"temporal_ensemble"})
    assert old != execution_identity({"control_mode":"receeding_horizon","execution_steps":8})
    assert execution_identity({"control_mode":"receeding_horizon","execution_steps":8}) != execution_identity({"control_mode":"receeding_horizon","execution_steps":4})


@pytest.mark.parametrize("path",[
    "benchmarks/b1k2026/inference/action_chunk.py",
    "benchmarks/b1k2026/inference/server.py",
    "benchmarks/b1k2026/inference/workbench.py",
    "benchmarks/b1k2026/evaluation/runner.py",
    "benchmarks/b1k2026/evaluation/workbench.py",
    "workbench/mcp/job_control.py",
])
def test_changed_source_parses(path):
    ast.parse(Path(path).read_text(encoding="utf8"))
