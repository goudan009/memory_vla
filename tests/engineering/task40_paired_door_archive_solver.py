
"""Offline CPU only; receives one verified archived door diagnostic, not a command."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,"/source")
from workbench.artifacts import paired_door_trace_summary as saved


def run():
    # Recheck immutable raw source and rated asset inside the sandbox.
    import numpy as np
    from scipy.spatial.transform import Rotation
    from benchmarks.b1k2026.evaluation.recovery_controller import R1Kinematics
    from workbench.artifacts import paired_door_focus_core as core

    folder=Path("/inputs")
    urdf=folder/"r1pro.urdf"
    trace=(folder/"trace.jsonl").read_bytes()
    if len(trace)>saved.MAX_BYTES or hashlib.sha256(trace).hexdigest()!=saved.TRACE_SHA:
        raise ValueError("trace identity")
    model=R1Kinematics(urdf)
    groups=saved.parse_bytes(trace)
    scoped={name:groups[name] for name in ("expert","primary","alternate")}
    if any(a["finger_targets"]!=b["finger_targets"] or b["finger_targets"]!=c["finger_targets"]
           for a,b,c in zip(scoped["expert"],scoped["primary"],scoped["alternate"])):
        raise ValueError("finger command mismatch")
    ticket=json.loads((folder/"receipt.json").read_bytes())
    d=ticket["terminal"]
    if ticket["job_id"]!=saved.FIXED_JOB or ticket["urdf_sha256"]!=saved.URDF_SHA             or d["trace_sha256"]!=saved.TRACE_SHA or d["pair"]["pull_window"]!=list(core.PULL):
        raise ValueError("receipt identity")
    rated=tuple(map(float,(*model.base_cap,*model.velocity)))
    for label in ("primary","alternate"):
        stats=saved._phase_numbers(scoped[label],scoped["expert"],core.PULL,rated)
        saved._receipt_matches(stats,d["results"][label])

    expert=np.asarray([r["q"] for r in scoped["expert"]],dtype=float)
    observed=np.asarray([r["tcp"] for r in scoped["expert"]],dtype=float)
    if np.max(np.abs(np.linalg.norm(observed[:,:,3:],axis=2)-1))>1.e-3:
        raise ValueError("invalid measured wrist orientation")
    measured=[(p[:,:3],Rotation.from_quat(p[:,3:]).as_matrix()) for p in observed]
    baseline=core.errors(model,expert,measured)
    data=dict(expert_fk_mm=[1.e3*x for x in baseline["per_hand_peak_m"]],
              expert_fk_rad=baseline["per_wrist_peak_rad"])
    if max(data["expert_fk_mm"])>15. or max(data["expert_fk_rad"])>.08:
        return dict(data,state="coordinate_mismatch")

    result=core.run_verified(model,scoped,d,job_id=saved.FIXED_JOB)
    if result.get("expert_fk_coordinate_gate") is not True:
        raise ValueError("coordinate gate changed")
    return dict(data,state=result["state"],focus=saved._public_focus(result,saved.CHANNELS))


def main():
    if len(sys.argv)!=1:
        return 2
    try:
        value=run()
    except ImportError:
        value=dict(state="numeric_runtime_unavailable")
    except (ValueError,KeyError,TypeError,OSError,RuntimeError,ArithmeticError):
        value=dict(state="numeric_screen_unavailable")
    (Path("/result")/"task40_archive_solver.json").write_text(
        json.dumps(value,allow_nan=False,sort_keys=True),encoding="utf8")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
