"""Validated diagnostic artifact exchange; independent of official rollout JSON."""
import json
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
    for record in records:
        unit=by_id.get(record["unit_id"])
        if unit is None:
            raise ValueError("unplanned diagnostic unit")
        if record["source_episode_id"]!=unit["source_episode_id"] or record["state_ref"]!=unit["state_ref"]:
            raise ValueError("diagnostic state identity mismatch")
        if record["execution"]!=unit["execution"]:
            raise ValueError("diagnostic execution identity mismatch")
        if record.get('video_ref') is not None and record['video_ref']!=unit.get('video_ref'):
            raise ValueError('diagnostic video identity mismatch')
        expected_stages=[(s["stage_id"],s["occurrence_id"]) for s in unit["stages"]]
        actual_stages=[(s["stage_id"],s["occurrence_id"]) for s in record["stages"]]
        if expected_stages!=actual_stages:
            raise ValueError("diagnostic stage sequence mismatch")
    summary=aggregate_stage_units(records)
    summary["planned_units"]=len(expected)
    summary["recorded_units"]=len(records)
    summary["remaining_units"]=len(expected)-len(records)
    return summary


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
