"""V0.0 real-render target displacement, paired native inference only."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .visual_grounding_pair import array, fields, require_visual_only, paired_forward, save_pair

MODE = "train009-target-shift-v004"
TAG = "__target_shift_v004__"
PREFIX = "__target_shift_rgb__"
CHECKPOINT = "2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8"
SNAPSHOT = "ad551385823c4331aa9758992dd5edfd3c0b93a6d1a1c3b770b5f44915c894c9"
CERTIFICATE = "299ffd7bc58bfd7105e56b60fe6ff52d4e0a42e4924ca011d12da2b8087e426e"
NAMES = ("A", "A_render", "B_minus", "B_plus")
OFFSETS = dict(A=0., A_render=0., B_minus=-.05, B_plus=.05)

def sha_json(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def lateral(quat):
    x,y,z,w = np.asarray(quat,dtype=float)
    if abs(x*x+y*y+z*z+w*w-1)>1e-4:
        raise ValueError("invalid base quaternion")
    direction=np.array([2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)])
    if abs(direction[2])>1e-3:
        raise ValueError("nonplanar base")
    direction[2]=0
    return direction/np.linalg.norm(direction)

def validate_bundle(conditions, receipt):
    if (receipt["protocol"]!=MODE or receipt["snapshot_sha256"]!=SNAPSHOT
            or receipt["certificate_sha256"]!=CERTIFICATE or receipt["source_episode_id"]!=8000
            or receipt["source_frame"]!=2012 or receipt["control_steps"]!=0
            or set(conditions)!=set(NAMES) or set(receipt["conditions"])!=set(NAMES)):
        raise ValueError("unregistered real-render bundle")
    baseline=receipt["conditions"]["A"]
    inventory=baseline["inventory"]
    bag=inventory["objects"]["popcorn_bag_73"]
    axis=lateral(baseline["robot_quaternion"])
    rgb=[k for k in conditions["A"] if k.endswith("::rgb")]
    if len(rgb)!=3:
        raise ValueError("expected three native RGB streams")
    for name in NAMES:
        obs=conditions[name]; row=receipt["conditions"][name]
        require_visual_only(conditions["A"],obs)
        if fields(obs)!=row["fields"]:
            raise ValueError("native observation receipt mismatch")
        other=row["inventory"]
        if set(inventory["objects"])!=set(other["objects"]) or inventory["robot_joints"]!=other["robot_joints"]:
            raise ValueError("robot or scene topology changed")
        for k,b in inventory["objects"].items():
            a=other["objects"][k]
            delta=np.asarray(a["position"])-b["position"]
            wanted=axis*OFFSETS[name] if k=="popcorn_bag_73" else np.zeros(3)
            if np.linalg.norm(delta-wanted)>1e-5:
                raise ValueError("unexpected position change: "+k)
            q=np.asarray(a["quaternion"]); q0=np.asarray(b["quaternion"])
            if min(np.linalg.norm(q-q0),np.linalg.norm(q+q0))>1e-5:
                raise ValueError("object rotation changed: "+k)
        if not row["target_visible"] or not row["table_support_checked"]:
            raise ValueError("target visibility/support not verified")
        if name.startswith("B_") and not any(fields(obs)[k]!=baseline["fields"][k] for k in rgb):
            raise ValueError("target moved but no changed RGB")
    return axis

def paired_shift(wrapper, conditions, seed):
    if type(seed) is not int or seed not in (42,43):
        raise ValueError("unregistered noise seed")
    # Reuse the tested native paired-forward implementation without changing
    # shared code or its A/B/C/D API. Persist only correct scientific names.
    aliases={"A":"A","B":"A_render","C":"B_minus","D":"B_plus","A_repeat":"A_repeat"}
    native=paired_forward(wrapper,{k:conditions[v] for k,v in aliases.items() if k!="A_repeat"},seed)
    return {aliases[k]:v for k,v in native.items()}

def install(wrapper, output, seen):
    original=wrapper.act
    def act(incoming):
        import torch
        obs=dict(incoming)
        header=array(obs.pop(TAG))
        if header.ndim!=1 or header.dtype!=np.uint8 or not 0<header.size<=1024*1024:
            raise ValueError("invalid bounded shift header")
        payload=json.loads(header.tobytes())
        seed=payload["seed"];receipt=payload["receipt"]
        if type(seed) is not int or seed not in (42,43) or seed in seen:
            raise ValueError("duplicate/unregistered target-shift seed")
        images={k:array(obs.pop(k)) for k in list(obs) if k.startswith(PREFIX)}
        rgb={k for k in obs if k.endswith("::rgb")}
        expected={PREFIX+n+"__"+k for n in NAMES[1:] for k in rgb}
        if set(images)!=expected:
            raise ValueError("incomplete paired real-render cameras")
        conditions={"A":obs}
        for name in NAMES[1:]:
            conditions[name]={k:images[PREFIX+name+"__"+k] if k in rgb else array(v).copy()
                              for k,v in obs.items()}
        axis=validate_bundle(conditions,receipt)
        seen.add(seed)
        wrapper.act=original
        try:
            rows=paired_shift(wrapper,conditions,seed)
        finally:
            wrapper.act=act
        result=save_pair(Path(output)/("seed%d"%seed),dict(protocol=MODE,
            checkpoint_sha256=CHECKPOINT,seed=seed,receipt_sha256=sha_json(receipt),
            axis_world=axis.tolist(),actual_offsets_m=OFFSETS),conditions,rows)
        print("TARGET_SHIFT_PAIR "+json.dumps(dict(seed=seed,
            receipt_sha256=sha_json(receipt),action_differences=result["action_differences"]),allow_nan=False),flush=True)
        return torch.from_numpy(rows["A"]["controller"])
    wrapper.act=act
