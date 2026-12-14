"""Simulator-independent stage execution protocol.

No Isaac imports, launch or fake physical success. A locally verified adapter
must implement restore, reset_policy, observe, infer_chunk, step, goal and
precondition. Each step is one actual control tick. Native task termination
must not be replaced with demonstration state teleportation.
"""
from collections import deque


class InvalidStageState(RuntimeError):
    """Backend detected an invalid snapshot, physics or policy transport."""


def run_stage_unit(unit, backend, *, execution, budgets, hold_steps=1):
    """Execute one resolved unit, returning a terminal diagnostic record.

    backend.restore(state_ref) performs validated restoration and stabilization;
    backend.reset_policy(prompt) resets only the independent session;
    backend.infer_chunk(observation,prompt) returns atomic actions;
    backend.step(action) -> bool (native terminated);
    backend.goal(goal_ref), backend.precondition(stage) -> bool.
    All backend infrastructure failures must be translated to InvalidStageState.
    Skill prompt changes require backend.change_prompt(prompt) to invalidate any
    server-side temporal action buffer, without resetting physical state.
    """
    if execution not in ("continuous","independent"):
        raise ValueError("invalid execution")
    if type(hold_steps) is not int or hold_steps<1:
        raise ValueError("positive goal stability ticks required")
    stages=unit["stages"]
    if not stages or (execution=="independent" and len(stages)!=1):
        raise ValueError("invalid unit stage count")
    if unit.get("missing") or not unit.get("state_ref"):
        raise ValueError("unresolved stage plan")
    ids=[s["occurrence_id"] for s in stages]
    if len(set(ids))!=len(ids) or set(budgets)!=set(ids):
        raise ValueError("explicit per-occurrence step budgets required")
    if any(type(budgets[i]) is not int or budgets[i]<hold_steps for i in ids):
        raise ValueError("invalid stage step budget")
    if any(not s.get("goal_ref") or not s.get("prompt") for s in stages):
        raise ValueError("unresolved stage goal or prompt")
    rows=[dict(stage_id=s["stage_id"],occurrence_id=s["occurrence_id"],
               status="not_reached",steps=0) for s in stages]
    result=dict(unit_id=unit["unit_id"],source_episode_id=unit["source_episode_id"],
        execution=execution,valid=True,stages=rows,steps=0,
        state_ref=unit["state_ref"])
    if unit.get("door_condition") is not None:
        result["door_condition"]=unit["door_condition"]
    buffer=deque()
    previous_prompt=None
    terminated=False
    try:
        backend.restore(unit["state_ref"])
        backend.reset_policy(stages[0]["prompt"])
        for stage,row in zip(stages,rows):
            if terminated:
                # A native early termination makes the remaining task fail.
                row.update(status="failed",reason="native_termination_before_stage")
                break
            if not backend.precondition(stage):
                if row is rows[0]:
                    raise InvalidStageState("snapshot precondition false")
                row.update(status="failed",reason="stage_precondition_false")
                break
            if backend.goal(stage["goal_ref"]):
                # Do not grant zero-step success caused by a bad initial
                # state or ambiguous simultaneously completed skill labels.
                raise InvalidStageState("stage goal already satisfied at entry")
            prompt=stage["prompt"]
            if previous_prompt is not None and prompt!=previous_prompt:
                buffer.clear()
                backend.change_prompt(prompt)
            previous_prompt=prompt
            required_hold = getattr(backend, "goal_hold_steps", lambda stage, default: default)(stage, hold_steps)
            if type(required_hold) is not int or not hold_steps <= required_hold <= budgets[row["occurrence_id"]]:
                raise InvalidStageState("stage goal hold exceeds available step budget")
            stable=0
            for _ in range(budgets[row["occurrence_id"]]):
                if not buffer:
                    chunk=backend.infer_chunk(backend.observe(),prompt)
                    buffer.extend(chunk)
                    if not buffer:
                        raise InvalidStageState("empty policy action chunk")
                terminated=backend.step(buffer.popleft())
                if type(terminated) is not bool:
                    raise InvalidStageState("invalid native termination result")
                row["steps"]+=1
                result["steps"]+=1
                stable=stable+1 if backend.goal(stage["goal_ref"]) else 0
                if stable>=required_hold:
                    row["status"]="success"
                    break
                if terminated:
                    row.update(status="failed",reason="native_termination")
                    break
            if row["status"]=="not_reached":
                row.update(status="failed",reason="stage_timeout")
            if row["status"]!="success":
                break
    except InvalidStageState as exc:
        result.update(valid=False,invalid_reason=str(exc))
    finally:
        buffer.clear()
    result["sequence_success"]=result["valid"] and all(r["status"]=="success" for r in rows)
    return result
