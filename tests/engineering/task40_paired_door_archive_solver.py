
"""Offline CPU only; receives one verified archived door diagnostic, not a command."""
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,"/source")
from workbench.artifacts import paired_door_trace_summary as saved



# Official asset source config 6326137, registered EEF links 645ea39.
# Corresponding USD fixed-joint table independently matched the published SHA.
EEF_TOPOLOGY="src/v2_1_groot_memoryvla/assets/r1pro.json"
EEF_USD_SHA="6029617cdd3aefce981428058a1c82cffe6af20ae61dc5be1da7334342c3bc52"
# Rotation of the EEF frame in the gripper frame; NOT a fitted alignment.
# The model already applies the exact official -60mm local-z position.
def _verified_eef_topology():
    from scipy.spatial.transform import Rotation
    value=json.loads((Path("/source")/EEF_TOPOLOGY).read_bytes())
    if value["provenance"]["sha256"]!=EEF_USD_SHA:
        raise ValueError("fixed EEF topology provenance changed")
    for arm in ("left","right"):
        a,b=arm+"_gripper_link",arm+"_eef_link"
        edges=[j for j in value["joints"] if j.get("child")==b]
        if len(edges)!=1:
            raise ValueError("fixed EEF topology has ambiguous child")
        j=edges[0]
        if (j["type"]!="PhysicsFixedJoint" or j["parent"]!=a or j["pos1"]!=[0,0,0]
                or j["quat0_xyzw"]!=[0,1,0,0] or j["quat1_xyzw"]!=[0,0,0,1]
                or not saved.vector(j["pos0"],3) or math.dist(j["pos0"],[0,0,-.06])>2.e-9):
            raise ValueError("fixed EEF transform differs from official source")
    return Rotation.from_quat([0.,1.,0.,0.]).as_matrix()


class _ArchiveEefView:
    def __init__(self,model,local_rotation):
        self.model=model
        self.local_rotation=local_rotation
        self.base_cap,self.velocity=model.base_cap,model.velocity
        self.lower,self.upper=model.lower,model.upper

    def fk(self,q):
        p,r,j=self.model.fk(q)
        # Fixed orientation only; geometric world Jacobian and positions unchanged.
        return p,r @ self.local_rotation,j


def _frame_summary(rows,model,local_rotation,pull):
    import numpy as np
    from scipy.spatial.transform import Rotation
    raw=np.asarray([r["tcp"] for r in rows],dtype=float)
    if len(raw)!=429 or np.max(np.abs(np.linalg.norm(raw[:,:,3:],axis=2)-1))>1.e-3:
        raise ValueError("incomplete archive EEF samples")
    target_p=raw[:,:,:3]
    target_r=Rotation.from_quat(raw[:,:,3:].reshape(-1,4)).as_matrix().reshape(429,2,3,3)
    geometry=[model.fk(row["q"]) for row in rows]
    native_p=np.array([x[0] for x in geometry])
    native_r=np.array([x[1] for x in geometry])
    corrected=native_r @ local_rotation
    angle=lambda R:Rotation.from_matrix((R @ target_r.swapaxes(-2,-1)).reshape(-1,3,3)).magnitude().reshape(429,2)
    before=angle(native_r)
    after=angle(corrected)
    delta=target_r @ corrected.swapaxes(-2,-1)
    common_rotation_lb=.5*Rotation.from_matrix(delta[:,0] @ delta[:,1].swapaxes(-2,-1)).magnitude()
    residual=1.e3*(target_p-native_p)
    common=.5*(residual[:,0,:]+residual[:,1,:])
    differential=.5*(residual[:,1,:]-residual[:,0,:])
    span=lambda xyz:np.linalg.norm(xyz[:,1,:]-xyz[:,0,:],axis=1)
    vectors=dict(common=np.linalg.norm(common,axis=1),vertical_common=np.abs(common[:,2]),
        horizontal_common=np.linalg.norm(common[:,:2],axis=1),differential=np.linalg.norm(differential,axis=1),
        separation_lower_bound=500.*np.abs(span(target_p)-span(native_p)))
    hands=np.linalg.norm(residual,axis=2)
    summary={}
    for scope,a,b in (("full",0,429),("pull",*pull)):
        out=dict(samples=b-a,
                 orientation_before_peak_rad=list(map(float,before[a:b].max(axis=0))),
                 orientation_after_peak_rad=list(map(float,after[a:b].max(axis=0))),
                 components_mm={k:dict(peak=float(x[a:b].max()),p95=float(np.quantile(x[a:b],.95)))
                              for k,x in vectors.items()})
        rotating=common_rotation_lb[a:b]
        out["common_rotation_lower_bound_rad"]=dict(peak=float(rotating.max()),
            p95=float(np.quantile(rotating,.95)),peak_tick=a+int(np.argmax(rotating)))
        out["hands"]={}
        for h,tag in enumerate(("left","right")):
            i=a+int(np.argmax(hands[a:b,h]))
            out["hands"][tag]=dict(peak_tick=i,peak_mm=float(hands[i,h]),
                components_at_peak_mm={k:float(x[i]) for k,x in vectors.items()})
        summary[scope]=out
    return summary


def run():
    # Recheck immutable raw source and rated asset inside the sandbox.
    # Force both numerical dependencies before touching the provenance inputs.
    import numpy
    import scipy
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

    rotation=_verified_eef_topology()
    frames={name:_frame_summary(rows,model,rotation,core.PULL) for name,rows in scoped.items()}
    actual=frames["expert"]["full"]
    data=dict(expert_fk_mm=[actual["hands"][side]["peak_mm"] for side in ("left","right")],
              expert_fk_rad=actual["orientation_after_peak_rad"],frame_diagnostics=frames,
              eef_transform_usd_sha256=EEF_USD_SHA)
    if max(data["expert_fk_mm"])>15. or max(data["expert_fk_rad"])>.08:
        return dict(data,state="coordinate_mismatch")
    model=_ArchiveEefView(model,rotation)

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
