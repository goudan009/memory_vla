"""Validated diagnostic artifact exchange; independent of official rollout JSON."""
import json
import copy
import os
import tempfile
from pathlib import Path
from benchmarks.b1k2026.stages.metrics import aggregate_stage_units

PROTOCOL="diagnostic-stage-v1"


def _validated(plan, records):
    if plan.get("protocol")!=PROTOCOL:
        raise ValueError("expected stage diagnostic plan")
    expected=plan["units"]
    if not isinstance(expected,list) or not expected:
        raise ValueError("empty diagnostic plan")
    by_id={u["unit_id"]:u for u in expected}
    if len(by_id)!=len(expected):
        raise ValueError("duplicate planned unit")
    if not isinstance(records,list):
        raise ValueError("terminal records must be a list")
    from .stage_runner import NAVIGATION_WINDOW, NAVIGATION_BUDGETS, validate_navigation_window
    mode=plan.get("navigation_observation_mode")
    if mode is not None:
        if (mode!=NAVIGATION_WINDOW or plan.get("engineering_only") is not True
                or plan.get("research_denominator_eligible") is not False or plan.get("environments")):
            raise ValueError("invalid navigation observation plan scope")
        for unit in expected:
            validate_navigation_window(mode,execution=unit["execution"],stage_ids=[s["stage_id"] for s in unit["stages"]])
            if (unit.get("navigation_observation_mode")!=mode or unit.get("engineering_only") is not True
                    or [unit["budgets"].get(s["occurrence_id"]) for s in unit["stages"]]!=list(NAVIGATION_BUDGETS)
                    or len(unit["budgets"])!=2):
                raise ValueError("navigation observation unit not frozen")
    elif any("navigation_observation_mode" in unit for unit in expected):
        raise ValueError("navigation observation unit requires frozen mode")
    for record in records:
        unit=by_id.get(record["unit_id"])
        if unit is None:
            raise ValueError("unplanned diagnostic unit")
        if record["source_episode_id"]!=unit["source_episode_id"] or record["state_ref"]!=unit["state_ref"]:
            raise ValueError("diagnostic state identity mismatch")
        if record.get("door_condition")!=unit.get("door_condition"):
            raise ValueError("diagnostic door intervention identity mismatch")
        if record.get("stage_gripper_intervention") != unit.get("stage_gripper_intervention"):
            raise ValueError("diagnostic gripper intervention identity mismatch")
        if record["execution"]!=unit["execution"]:
            raise ValueError("diagnostic execution identity mismatch")
        expected_video = unit.get('video_ref')
        if expected_video and record.get('attempt_index', 1) > 1:
            path = Path(expected_video)
            expected_video = str(path.with_name(path.stem+f"-retry{record['attempt_index']:03d}"+path.suffix))
        if record.get('video_ref') is not None and record['video_ref']!=expected_video:
            raise ValueError('diagnostic video identity mismatch')
        expected_stages=[(s["stage_id"],s["occurrence_id"]) for s in unit["stages"]]
        actual_stages=[(s["stage_id"],s["occurrence_id"]) for s in record["stages"]]
        if expected_stages!=actual_stages:
            raise ValueError("diagnostic stage sequence mismatch")
        if mode is not None:
            _validate_navigation_receipt(record,mode,sum(NAVIGATION_BUDGETS),unit.get("hold_steps"))
        elif any(k in record for k in ("navigation_observation_mode","navigation_observation","legacy_shadow")):
            raise ValueError("unexpected navigation observation receipt")
        history = record.get('invalid_attempt_history', [])
        if history:
            if any(r.get('valid') is not False or r.get('invalid_attempt_history') for r in history):
                raise ValueError('invalid diagnostic attempt history')
            for index, previous in enumerate(history, 1):
                if previous.get('attempt_index') != index or previous['unit_id'] != record['unit_id']:
                    raise ValueError('invalid diagnostic retry sequence')
                _validated(dict(plan, units=[unit]), [previous])
            if record.get('attempt_index') != len(history)+1:
                raise ValueError('invalid diagnostic retry cursor')
    if mode is not None:
        shadow=aggregate_stage_units([dict(r, valid=r["legacy_shadow"]["valid"]) for r in records])
        valid=sum(r["valid"] for r in records)
        summary=dict(protocol=PROTOCOL, navigation_observation_mode=mode,
            units=[dict(execution="continuous",planned=len(records),valid=valid,invalid=len(records)-valid,
                        success=0,success_rate=None)] if records else [],
            stages=[],transitions=[],legacy_shadow=shadow,
            navigation_observation=dict(eligible_valid=valid,planned_steps_per_unit=sum(NAVIGATION_BUDGETS),
                actual_steps=[r["navigation_observation"]["actual_steps"] for r in records if r["valid"]],
                completed_budget=sum(r["navigation_observation"]["completed_budget"] for r in records if r["valid"]),
                native_terminated=sum(r["navigation_observation"]["native_terminated"] for r in records if r["valid"]),
                research_denominator_eligible=False))
    else:
        summary=aggregate_stage_units(records)
    summary["planned_units"]=len(expected)
    summary["recorded_units"]=len(records)
    completed = sum(r['valid'] for r in records) if plan.get('valid_unit_budget') else len(records)
    summary["remaining_units"]=len(expected)-completed
    summary['invalid_attempts'] = sum(len(r.get('invalid_attempt_history', [])) + int(not r['valid']) for r in records)
    return summary


def _validate_navigation_receipt(record,mode,budget,hold_steps):
    import math
    physical=record.get("navigation_observation")
    shadow=record.get("legacy_shadow")
    steps=record.get("steps")
    if (record.get("navigation_observation_mode")!=mode or record.get("research_denominator_eligible") is not False
            or record.get("sequence_success") is not False or type(record.get("valid")) is not bool
            or not isinstance(physical,dict) or not isinstance(shadow,dict)
            or physical.get("mode")!=mode or physical.get("planned_steps")!=budget
            or physical.get("valid") is not record["valid"] or type(shadow.get("valid")) is not bool
            or type(steps) is not int or not 0<=steps<=budget
            or type(physical.get("actual_steps_known")) is not bool
            or physical.get("actual_steps")!=(steps if physical["actual_steps_known"] else None)
            or physical.get("observed_step_lower_bound")!=steps
            or type(physical.get("completed_budget")) is not bool or type(physical.get("native_terminated")) is not bool
            or type(shadow.get("steps")) is not int or not 0<=shadow["steps"]<=steps
            or physical.get("shadow_steps")!=shadow["steps"] or physical.get("tail_steps")!=steps-shadow["steps"]
            or physical.get("tail_steps_known") is not record["valid"]
            or any(type(r.get("steps")) is not int or r["steps"]<0 for r in record["stages"])
            or sum(r["steps"] for r in record["stages"])!=shadow["steps"]
            or shadow.get("sequence_success") is not (shadow["valid"] and all(r["status"]=="success" for r in record["stages"]))):
        raise ValueError("invalid navigation observation terminal identity")
    if physical["completed_budget"] is not (record["valid"] and steps==budget):
        raise ValueError("navigation observation budget evidence mismatch")
    if record["valid"] and (steps<1 or not physical["actual_steps_known"] or not (physical["completed_budget"] or physical["native_terminated"])):
        raise ValueError("incomplete navigation observation cannot be valid")
    if physical.get("stop_reason")!=("native_termination" if physical["native_terminated"] else "window_budget" if record["valid"] else "invalid"):
        raise ValueError("navigation observation stop reason mismatch")
    for key,first_field in (("strict_gate","first_pass_tick"),("native_open","first_true_tick"),
                            ("toggled_on","first_true_tick"),("raw_hinge_80","first_reached_tick")):
        value=physical.get(key)
        if (not isinstance(value,dict) or type(value.get("samples")) is not int
                or not 0<=value["samples"]<=steps+1 or value.get("expected_samples")!=steps+1
                or (value.get("ever") is not None and type(value["ever"]) is not bool)
                or value.get("ever") is False and value["samples"]!=steps+1):
            raise ValueError("navigation observation coverage mismatch")
        first=value.get(first_field)
        if (value["ever"] is True and (type(first) is not int or not 0<=first<=steps or not value["samples"])
                or value["ever"] is not True and first is not None):
            raise ValueError("navigation observation first event identity mismatch")
        if key=="strict_gate" and (type(hold_steps) is not int or hold_steps<1 or value.get("required_hold_ticks")!=hold_steps
                or first is not None and first<hold_steps):
            raise ValueError("navigation observation gate hold mismatch")
        if key in ("native_open","toggled_on") and value.get("final") is not None and type(value["final"]) is not bool:
            raise ValueError("navigation observation terminal truth mismatch")
        if key=="raw_hinge_80":
            for field in ("initial_deg","maximum_deg","final_deg"):
                v=value.get(field)
                if v is not None and (type(v) not in (int,float) or not math.isfinite(v)):
                    raise ValueError("navigation observation nonfinite angle")
            maximum=value.get("maximum_deg")
            if (value["samples"] and maximum is None or not value["samples"] and maximum is not None
                    or maximum is not None and (maximum>=80)!=(value["ever"] is True)
                    or maximum is not None and any(value.get(k) is not None and value[k]>maximum for k in ("initial_deg","final_deg"))):
                raise ValueError("navigation observation angle threshold mismatch")
    premature=physical.get("premature_toggle")
    if (not isinstance(premature,dict) or (premature.get("ever") is not None and type(premature["ever"]) is not bool)
            or (premature.get("ever") is True and (type(premature.get("first_tick")) is not int or not 1<=premature["first_tick"]<=steps))
            or premature.get("ever") is not True and premature.get("first_tick") is not None):
        raise ValueError("navigation observation premature toggle identity mismatch")
    gate=physical["strict_gate"]
    first_gate=gate["first_pass_tick"]
    def relative(t):
        if t is None:return None
        if first_gate is not None:
            return "before_observed_gate" if t<first_gate else "same_tick" if t==first_gate else "after_observed_gate"
        return "gate_not_observed_in_complete_window" if gate["samples"]==steps+1 else "gate_unknown"
    if (physical.get("native_open_relative_to_gate")!=relative(physical["native_open"]["first_true_tick"])
            or physical.get("raw_80_relative_to_gate")!=relative(physical["raw_hinge_80"]["first_reached_tick"])):
        raise ValueError("navigation observation event order mismatch")




def write_stage_artifact(output, plan, records):
    """Atomically replace one sidecar from the single owning job writer."""
    summary=_validated(plan,records)
    root=Path(output).resolve(strict=True)
    path=root/"stage_diagnostics.json"
    payload=dict(protocol=PROTOCOL,plan=plan,records=records,summary=summary)
    fd,name=tempfile.mkstemp(dir=root,prefix=".stage-diagnostics-",suffix=".pending")
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as stream:
            json.dump(payload,stream,ensure_ascii=False,allow_nan=False,indent=2)
            stream.write("\n")
        os.replace(name,path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    return summary


def read_stage_artifact(output, expected_plan, *, include_records=False):
    """Read only a bound diagnostic job; never trust a self-declared summary."""
    root=Path(output).resolve(strict=True)
    if expected_plan.get('environments'):
        records = []
        for child in expected_plan['environments']:
            directory = child['output']
            if Path(directory).name != directory or not directory.startswith('env'):
                raise ValueError('invalid diagnostic environment directory')
            folder = root/directory
            if not folder.exists():
                continue
            if folder.is_symlink():
                raise ValueError('invalid diagnostic environment path')
            payload = read_stage_artifact(folder, child['plan'], include_records=True)
            if payload is None:
                continue
            def scoped(row):
                row = copy.deepcopy(row)
                if row.get('video_ref'):
                    row['video_ref'] = directory+'/'+row['video_ref']
                row['invalid_attempt_history'] = [scoped(r) for r in row.get('invalid_attempt_history', [])]
                return row
            records.extend(scoped(r) for r in payload['records'])
        summary = _validated(expected_plan, records)
        return dict(summary=summary, records=records) if include_records else summary
    path=root/"stage_diagnostics.json"
    if not path.is_file():
        return None
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("invalid diagnostic artifact path")
    if path.stat().st_size>64*1024*1024:
        raise ValueError("diagnostic artifact too large")
    payload=json.loads(path.read_text(encoding="utf-8"))
    if payload.get("protocol")!=PROTOCOL or payload.get("plan")!=expected_plan:
        raise ValueError("diagnostic artifact plan mismatch")
    summary=_validated(expected_plan,payload["records"])
    return dict(summary=summary,records=payload['records']) if include_records else summary
