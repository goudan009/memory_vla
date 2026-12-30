"""Simulator-independent stage execution protocol.

No Isaac imports, launch or fake physical success. A locally verified adapter
must implement restore, reset_policy, observe, infer_chunk, step, goal and
precondition. Each step is one actual control tick. Native task termination
must not be replaced with demonstration state teleportation.
"""
from collections import deque


class InvalidStageState(RuntimeError):
    """Backend detected an invalid snapshot, physics or policy transport."""


BASE_POSE_CHECKPOINT = '7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6'
BASE_POSE_CAPTURE = '20261201-001920-c8eb0e81'
BASE_POSE_CONDITIONS = ((0., 0., 0.), (.1, 0., 0.), (-.1, 0., 0.),
                        (0., .1, 0.), (0., -.1, 0.), (0., 0., 5.), (0., 0., -5.))


def validate_stage_base_pose(value, *, execution, stage_ids):
    """One of seven predeclared base-local SE(2) conditions, not a policy input."""
    import math
    if value is None:
        return None
    keys = ('forward_m', 'left_m', 'yaw_deg')
    if (not isinstance(value, dict) or set(value) != set(keys)
            or any(type(value[k]) not in (int, float) or not math.isfinite(value[k]) for k in keys)
            or tuple(value[k] for k in keys) not in BASE_POSE_CONDITIONS
            or execution != 'independent' or list(stage_ids or []) != ['task040_8f4e844fcf43']):
        raise ValueError('stage_base_pose requires one declared independent Task40 door SE(2) condition')
    return {k: float(value[k]) for k in keys}


def validate_base_pose_request(request, *, execution, stage_ids):
    """Shared MCP/Workbench admission; no default request is changed."""
    if 'stage_base_pose' not in request:
        return None
    config = validate_stage_base_pose(request['stage_base_pose'], execution=execution, stage_ids=stage_ids)
    if (config is None or request.get('engineering_only') is not True
            or request.get('native_diagnostics') is not False
            or request.get('use_existing_policy') is not True
            or request.get('task') != 'make_microwave_popcorn'
            or request.get('capture_job_id') != BASE_POSE_CAPTURE
            or request.get('checkpoint_sha256') != BASE_POSE_CHECKPOINT
            or request.get('stage_budget_steps') != 858
            or type(request.get('rollouts')) is not int or not 1 <= request['rollouts'] <= 3
            or type(request.get('seed')) is not int or request['seed'] not in (42, 43, 44)
            or request['seed']+request['rollouts'] > 45
            or request.get('device', 'local') != 'local'
            or any(request.get(k) is not None for k in ('stage_gripper_intervention', 'action_mux',
                'execution_steps', 'door_condition', 'recovery_mode', 'benchmark_branch',
                'benchmark_commit', 'policy_endpoints', 'environment_gpus', 'environment_rollouts',
                'instances', 'paired_instance_seeds', 'local_full_three'))
            or request.get('diagnostic_capture')):
        raise ValueError('stage_base_pose requires frozen single-environment engineering-only door protocol')
    return config


def validate_stage_gripper_intervention(value):
    """Explicit, bounded engineering-only open-door intervention (never a policy feature)."""
    import math
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("stage_gripper_intervention must be an object")
    mode = value.get("mode")
    fields = {"mode", "hold_ticks"}
    if mode == "oracle_release":
        fields.add("release_angle_deg")
    elif mode != "empty_retry":
        raise ValueError("unknown stage gripper intervention mode")
    if set(value) != fields or type(value.get("hold_ticks")) is not int or not 1 <= value["hold_ticks"] <= 30:
        raise ValueError("stage gripper intervention requires explicit hold_ticks in 1..30")
    if mode == "oracle_release":
        angle = value["release_angle_deg"]
        if type(angle) not in (int, float) or not math.isfinite(angle) or not 20 <= angle <= 40:
            raise ValueError("oracle release requires an explicit angle in [20,40] degrees")
    return dict(value)


def validate_stage_gripper_scope(value, *, execution, stage_ids):
    config = validate_stage_gripper_intervention(value)
    if config is not None and (execution != "independent" or not isinstance(stage_ids, (list, tuple))
                               or list(stage_ids) != ["task040_8f4e844fcf43"]):
        raise ValueError("stage gripper intervention requires independent Task40 open-door")
    return config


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
    intervention = validate_stage_gripper_scope(unit.get("stage_gripper_intervention"),
        execution=execution, stage_ids=[s["stage_id"] for s in stages])
    if intervention is not None:
        result["stage_gripper_intervention"] = intervention
    base_pose = validate_stage_base_pose(unit.get('stage_base_pose'), execution=execution, stage_ids=[s['stage_id'] for s in stages])
    if base_pose is not None:
        if intervention is not None or unit.get('door_condition') is not None:
            raise ValueError('base pose cannot combine other interventions')
        result['stage_base_pose'] = base_pose
    buffer=deque()
    previous_prompt=None
    terminated=False
    try:
        configure_pose = getattr(backend, 'configure_base_pose', None)
        if base_pose is not None and not callable(configure_pose):
            raise InvalidStageState('backend does not support base pose intervention')
        if callable(configure_pose):
            configure_pose(base_pose)
        configure = getattr(backend, "configure_gripper_intervention", None)
        if intervention is not None and not callable(configure):
            raise InvalidStageState("backend does not support stage gripper intervention")
        if callable(configure):
            configure(intervention)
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
    if intervention is not None:
        # Registered terminal stage records (MCP artifact=stage_gripper_intervention)
        # retain the exact native-returned intervention receipts, no new file.
        result["stage_gripper_intervention_receipts"] = list(getattr(backend,"gripper_intervention_receipts",[]))
    if base_pose is not None:
        result['stage_base_pose_receipt'] = getattr(backend, 'base_pose_receipt', None)
        result['door_pose_outcome'] = dict(getattr(backend, 'door_pose_outcome', {}))
    result["sequence_success"]=result["valid"] and all(r["status"]=="success" for r in rows)
    return result
