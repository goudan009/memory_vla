"""Compute target-shift FK from actual decoded native chunks and certified render receipt.
Run only after copying exact remote evidence via Workbench artifact transfer.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .target_shift_service import CHECKPOINT, MODE, NAMES, sha_json, validate_bundle
from benchmarks.b1k2026.kinematic_geometry_inputs import load_reference
from benchmarks.b1k2026.whole_body_fk_loss import WholeBodyFK

def load_npz(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
def sha(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()
def rotation(q):
    x,y,z,w=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def analyze(render_dir,pairs,reference):
    receipt=json.loads((render_dir/"render-receipt.json").read_text())
    conditions={n:load_npz(render_dir/(n+"_input.npz")) for n in NAMES}
    validate_bundle(conditions,receipt)
    raw_keys=[k for k in conditions["A"] if k.endswith("::proprio")]
    if len(raw_keys)!=1:raise ValueError("missing exact raw61")
    raw=torch.as_tensor(conditions["A"][raw_keys[0]],dtype=torch.float32)
    if raw.shape!=(1,61):raise ValueError("raw61 layout changed")
    geometry=load_reference(reference)
    fk=WholeBodyFK(geometry,tcp_links=("left_gripper_link","right_gripper_link"),
        tcp_offsets=[[0,0,-.06],[0,0,-.06]],dt=1/30,velocity_frame="body")
    if set(fk.needed_actions)!=set(range(23))-{14,22}:raise ValueError("FK layout changed")
    current=torch.zeros((1,1,23))
    current[...,3:7]=raw[:,None,53:57]
    current[...,7:14]=raw[:,None,3:10]
    current[...,15:22]=raw[:,None,28:35]
    baseline=receipt["conditions"]["A"]
    robot_name=[k for k in baseline["inventory"]["objects"] if k=="robot_r1"]
    if len(robot_name)!=1:raise ValueError("native robot base not identified")
    base=baseline["inventory"]["objects"][robot_name[0]]
    r=rotation(base["quaternion"]);p=np.array(base["position"])
    initial=fk(current,raw).detach().numpy()[0,0]
    actual=receipt["initial_eef_world_m"]
    if set(actual)!={"left","right"}:raise ValueError("native EEF labels changed")
    err=np.linalg.norm(initial@r.T+p-np.array([actual["left"],actual["right"]]),axis=-1)
    if np.max(err)>.002:raise ValueError("native EEF/FK origin mismatch >2mm: "+str(err))
    output=dict(protocol=MODE,receipt_sha256=sha_json(receipt),checkpoint_sha256=CHECKPOINT,
                geometry_reference=reference,initial_fk_error_m=err.tolist(),seeds=[])
    for seed in (42,43):
        d=pairs/("seed%d"%seed);pair=json.loads((d/"pair.json").read_text())
        identity=pair["identity"]
        if identity["checkpoint_sha256"]!=CHECKPOINT or identity["receipt_sha256"]!=output["receipt_sha256"] or identity["seed"]!=seed:
            raise ValueError("pair identity differs from render receipt")
        eef={}
        for name in (*NAMES,"A_repeat"):
            e=pair["evidence"][name];path=d/(name+"_actions.npz")
            if e["actions_sha256"]!=sha(path) or e["noise"]!=pair["evidence"]["A"]["noise"]:
                raise ValueError("unbound action or noise")
            chunk=load_npz(path)["chunk"]
            if chunk.shape!=(1,16,23) or not np.isfinite(chunk).all():raise ValueError("bad decoded chunk")
            a=torch.as_tensor(chunk[:,:8].copy(),dtype=torch.float32)
            a[...,:3]=a[...,:3].clamp(-1,1)*torch.tensor([.75,.75,1.])
            eef[name]=fk(a,raw).detach().numpy()[0]
        delta={name:(eef[name]-eef["A"]).tolist() for name in eef if name!="A"}
        output["seeds"].append(dict(seed=seed,eef_initial_base_m={k:v.tolist() for k,v in eef.items()},
             delta_from_A_m=delta,render_repeat_right_lateral_m=(eef["A_render"][:,1,1]-eef["A"][:,1,1]).tolist(),
             right_lateral_gain=((eef["B_plus"][:,1,1]-eef["B_minus"][:,1,1])/.1).tolist(),
             left_lateral_gain=((eef["B_plus"][:,0,1]-eef["B_minus"][:,0,1])/.1).tolist(),
             repeat_floor_m=float(np.max(np.abs(eef["A_repeat"]-eef["A"])))))
    return output
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--render-dir",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True);p.add_argument("--geometry-reference",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    result=analyze(a.render_dir,a.pairs,json.loads(a.geometry_reference.read_text()))
    with a.output.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
