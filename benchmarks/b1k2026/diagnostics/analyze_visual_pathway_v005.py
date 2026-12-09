"""Supplement v005 with native FK and exact per-site causal summaries.
CPU only; no new model forward, no simulator. Reuse verified v004 FK mapping.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .analyze_target_shift_v004 import load_npz, rotation
from .target_shift_service import CHECKPOINT, NAMES, sha_json, validate_bundle
from .visual_grounding_pair import fields
from .visual_pathway_v005 import SOURCE_RECEIPT
from benchmarks.b1k2026.kinematic_geometry_inputs import load_reference
from benchmarks.b1k2026.whole_body_fk_loss import WholeBodyFK

SITES=("backbone_all","backbone_image","backbone_nonimage","dit.00","dit.10","dit.21","dit.31")
NATURAL=("A","A_repeat","A_render","B_minus","B_plus")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def analyze(root,render_dir,reference):
    report=json.loads((root/"visual-pathway.json").read_text())
    receipt=json.loads((render_dir/"render-receipt.json").read_text())
    if (not report["valid"] or report["forward_calls"]!=12
        or report["checkpoint_sha256"]!=CHECKPOINT
        or report["source_receipt_sha256"]!=SOURCE_RECEIPT
        or sha_json(receipt)!=SOURCE_RECEIPT):
        raise ValueError("unexpected source run identity")
    if set(report["causal"])!=set(SITES):
        raise ValueError("unexpected patch sites")
    obs={n:load_npz(render_dir/(n+"_input.npz")) for n in NAMES}
    validate_bundle(obs,receipt)
    keys=[k for k in obs["A"] if k.endswith("::proprio")]
    if len(keys)!=1:raise ValueError("missing raw proprio")
    raw=torch.as_tensor(obs["A"][keys[0]],dtype=torch.float32)
    if raw.shape!=(1,61):raise ValueError("unexpected proprio layout")
    geometry=load_reference(reference)
    fk=WholeBodyFK(geometry,tcp_links=("left_gripper_link","right_gripper_link"),
                   tcp_offsets=[[0,0,-.06],[0,0,-.06]],dt=1/30,velocity_frame="body")
    if set(fk.needed_actions)!=set(range(23))-{14,22}:raise ValueError("FK mapping changed")
    current=torch.zeros((1,1,23))
    current[...,3:7]=raw[:,None,53:57]
    current[...,7:14]=raw[:,None,3:10]
    current[...,15:22]=raw[:,None,28:35]
    base=receipt["conditions"]["A"]["inventory"]["objects"]["robot_r1"]
    actual=receipt["initial_eef_world_m"]
    with torch.no_grad():
        initial=fk(current,raw).numpy()[0,0]
    err=np.linalg.norm(initial@rotation(base["quaternion"]).T+np.asarray(base["position"])
                       -np.array([actual["left"],actual["right"]]),axis=-1)
    if np.max(err)>.002:raise ValueError("initial native EEF/FK mismatch")
    eef={};evidence={};noise=None;chunks={}
    for name in (*NATURAL,*("patch-"+s for s in SITES)):
        d=root/name
        meta=json.loads((d/"receipt.json").read_text())
        if noise is None:noise=meta["noise"]
        expected="A" if name=="A_repeat" or name.startswith("patch-") else name
        if meta["input"]!=fields(obs[expected]) or meta["noise"]!=noise:
            raise ValueError("input/noise mismatch: "+name)
        if meta["intervention"]!=(name[6:] if name.startswith("patch-") else None):
            raise ValueError("intervention mismatch: "+name)
        p=d/"actions.npz";chunk=load_npz(p)["chunk"]
        if chunk.shape!=(1,16,23) or not np.isfinite(chunk).all():
            raise ValueError("invalid native action chunk")
        chunks[name]=chunk
        a=torch.as_tensor(chunk[:,:8].copy(),dtype=torch.float32)
        a[...,:3]=a[...,:3].clamp(-1,1)*torch.tensor([.75,.75,1.])
        with torch.no_grad():eef[name]=fk(a,raw).numpy()[0].astype(float)*1000
        evidence[name]={"actions_sha256":sha(p),"receipt_sha256":sha(d/"receipt.json")}
    if not np.array_equal(chunks["A"],chunks["A_repeat"]) or not np.array_equal(chunks["B_plus"],chunks["patch-backbone_all"]):
        raise ValueError("native repeat or full replacement parity failed")
    a=eef["A"];delta={n:v-a for n,v in eef.items()}
    gap=delta["B_plus"][:,1,1]
    floor=float(np.sqrt(np.mean(delta["A_render"][:,1,1]**2)))
    donor_rms=float(np.sqrt(np.mean(gap**2)))
    result={"protocol":"visual-pathway-v005-fk-v1","source_report_sha256":sha(root/"visual-pathway.json"),
            "checkpoint_sha256":CHECKPOINT,"source_receipt_sha256":SOURCE_RECEIPT,
            "geometry_reference":reference,"initial_fk_error_m":err.tolist(),
            "evidence":evidence,"native_forward_calls_added":0,
            "right_lateral_render_floor_rms_mm":floor,
            "right_lateral_donor_rms_mm":donor_rms,
            "natural_bilateral_right_lateral_mm":(eef["B_plus"][:,1,1]-eef["B_minus"][:,1,1]).tolist(),
            "rows":{}}
    for n,v in delta.items():
        g=v[:,1,1]
        result["rows"][n]={"right_lateral_mm":g.tolist(),"right_lateral_mean_mm":float(g.mean()),
            "right_lateral_final_mm":float(g[-1]),"right_lateral_rms_mm":float(np.sqrt(np.mean(g*g))),
            "right_xyz_mean_mm":v[:,1].mean(0).tolist(),
            "right_xyz_rms_mm":float(np.sqrt(np.mean(np.sum(v[:,1]**2,axis=-1)))),
            "donor_direction_projection":float(np.dot(g,gap)/np.dot(gap,gap)) if donor_rms>max(floor,1e-6) else None,
            "right_lateral_donor_error_rms_mm":float(np.sqrt(np.mean((g-gap)**2)))}
    result["causal_right_arm"]={s:report["causal"][s]["right_arm"] for s in SITES}
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True);p.add_argument("--render-dir",type=Path,required=True)
    p.add_argument("--v004-analysis",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    reference=json.loads(args.v004_analysis.read_text())["geometry_reference"]
    result=analyze(args.root,args.render_dir,reference)
    with args.output.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k not in ("evidence",)},allow_nan=False))
