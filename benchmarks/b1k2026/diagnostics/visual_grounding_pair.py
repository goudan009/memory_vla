"""Frozen native V0.0 visual-input intervention; no training or simulation.
Caller must use the existing Workbench-authorized native wrapper and verified
observation/mask receipts. Never treat a painted/moved image as real sim motion.
"""
import copy
import hashlib
import json
import random
from pathlib import Path
from unittest.mock import patch
import numpy as np

TE_FIELDS=("batch_size","action_buffer","sequence_indices","sequence_lengths",
           "num_active_sequences","step_counter")
GROUPS={"base":(0,3),"torso":(3,7),"left_arm":(7,14),"left_gripper":(14,15),
        "right_arm":(15,22),"right_gripper":(22,23)}

def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def array(a):
    if hasattr(a,"detach"):
        a=a.detach().cpu()
        if str(a.dtype)=="torch.bfloat16":
            a=a.float()
        a=a.numpy()
    return np.asarray(a)

def fields(obs):
    return {k:dict(shape=list(array(v).shape),dtype=array(v).dtype.str,sha256=sha(array(v)))
            for k,v in sorted(obs.items())}

def require_visual_only(base,other):
    a,b=fields(base),fields(other)
    if set(a)!=set(b):
        raise ValueError("observation fields changed")
    for k in a:
        if a[k]["shape"]!=b[k]["shape"] or a[k]["dtype"]!=b[k]["dtype"]:
            raise ValueError("observation layout changed")
        if not k.endswith("::rgb") and a[k]!=b[k]:
            raise ValueError("nonvisual input changed: "+k)

def occlude_pair(obs,targets,backgrounds):
    """C/D use exactly the same RGB fill per camera and same pixel count.
    Background masks must be supplied and visually/semantically verified
    independent of the target. Reject overlapping masks. Preserve alpha.
    """
    rgb={k for k in obs if k.endswith("::rgb")}
    if set(targets)!=rgb or set(backgrounds)!=rgb or len(rgb)!=3:
        raise ValueError("need all three verified camera masks")
    c={k:array(v).copy() for k,v in obs.items()}
    d={k:array(v).copy() for k,v in obs.items()}
    counts={}
    for k in sorted(rgb):
        src=array(obs[k])
        im=src[0] if src.ndim==4 and src.shape[0]==1 else src
        if im.ndim!=3 or im.shape[-1] not in (3,4) or im.dtype!=np.uint8:
            raise ValueError("invalid original wire image")
        t,b=np.asarray(targets[k]),np.asarray(backgrounds[k])
        if t.dtype!=np.bool_ or b.dtype!=np.bool_ or t.shape!=im.shape[:2] or b.shape!=t.shape:
            raise ValueError("mask/RGB layout mismatch")
        if np.any(t&b) or t.sum()!=b.sum():
            raise ValueError("background must be disjoint and equal-area")
        fill=np.array([127,127,127],dtype=np.uint8)
        for condition,mask in ((c,t),(d,b)):
            dest=condition[k][0] if src.ndim==4 else condition[k]
            dest[mask,:3]=fill
        counts[k]=int(t.sum())
    if not sum(counts.values()):
        raise ValueError("no visible target in this anchor")
    require_visual_only(obs,c);require_visual_only(obs,d)
    return c,d,counts

def _rng():
    import torch
    return random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all()
def _restore(r):
    import torch
    random.setstate(r[0]);np.random.set_state(r[1]);torch.set_rng_state(r[2]);torch.cuda.set_rng_state_all(r[3])
def _seed(seed):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def paired_forward(wrapper,conditions,seed,*,grid_probe=False,act=None):
    """One isolated pre-TE state shared across all conditions.
    The native wrapper and its own output decoder remain unmodified;
    record decoded pre-TE chunks as well as returned controller actions.
    Caller must ensure a clean wrapper with actual native inference on each call.
    """
    import torch
    if grid_probe:
        if "A" not in conditions or len(conditions)!=28 or set(conditions)!={"A"}|{f"p{i:02d}" for i in range(27)}:
            raise ValueError("invalid bounded grid probe")
    elif set(conditions) not in ({"A","C"},{"A","C","D"},{"A","B","C","D"}):
        raise ValueError("invalid diagnostic condition set")
    if wrapper.policy.model.training:
        raise ValueError("model not in eval mode")
    base=conditions["A"]
    for obs in conditions.values():
        require_visual_only(base,obs)
    original_state={k:copy.deepcopy(getattr(wrapper,k)) for k in TE_FIELDS}
    rng_before=_rng()
    old_get=wrapper.policy.get_action
    old_randn,old_like=torch.randn,torch.randn_like
    action_keys=list(wrapper.robot["action"].modality_keys)
    rows={}
    try:
        for name,obs in [("A",base),("A_repeat",base),*[(k,v) for k,v in conditions.items() if k!="A"]]:
            for k,v in original_state.items():
                setattr(wrapper,k,copy.deepcopy(v))
            _seed(seed)
            chunks=[];noise=[]
            def get(*args,**kwargs):
                result=old_get(*args,**kwargs)
                chunk=np.concatenate([array(result[0][k]) for k in action_keys],axis=-1)
                if chunk.shape[-1]!=23 or not np.isfinite(chunk).all():
                    raise ValueError("native decoded 23D chunk missing")
                chunks.append(chunk.copy())
                return result
            def observe(fn):
                def f(*args,**kwargs):
                    value=fn(*args,**kwargs)
                    a=array(value)
                    noise.append(dict(shape=list(a.shape),dtype=str(value.dtype),sha256=sha(a)))
                    return value
                return f
            with patch.object(wrapper.policy,"get_action",side_effect=get),patch.object(torch,"randn",side_effect=observe(old_randn)),patch.object(torch,"randn_like",side_effect=observe(old_like)):
                action=array((act or wrapper.act)(copy.deepcopy(obs))).copy()
            if len(chunks)!=1 or not noise or action.shape[-1]!=23 or not np.isfinite(action).all():
                raise ValueError("expected exactly one actual native forward and captured noise")
            rows[name]=dict(input=fields(obs),chunk=chunks[0],controller=action,noise=noise)
        for k,v in rows.items():
            if v["noise"]!=rows["A"]["noise"]:
                raise ValueError("native random draws differ in "+k)
            if v["chunk"].shape!=rows["A"]["chunk"].shape:
                raise ValueError("native horizon changed")
        # Report numeric repeat floor; no rounding or invented threshold.
        return rows
    finally:
        for k,v in original_state.items():
            setattr(wrapper,k,v)
        _restore(rng_before)

def summarize(rows, *, prefix=8):
    """Group-specific physical decoded differences, never mix radians and
    gripper/base units. FK conversion is separate and must use the native
    controller scale/limits, actual geometry, and initial raw state.
    """
    if not 1<=prefix<=16:
        raise ValueError("invalid horizon")
    base=np.asarray(rows["A"]["chunk"])
    if base.ndim not in (2,3) or base.shape[-2]<prefix or base.shape[-1]!=23:
        raise ValueError("insufficient native horizon")
    output={}
    for name,row in rows.items():
        delta=np.asarray(row["chunk"])[...,:prefix,:]-base[...,:prefix,:]
        output[name]={group:dict(mae=float(np.abs(delta[...,lo:hi]).mean()),
                                 max_abs=float(np.abs(delta[...,lo:hi]).max()))
                      for group,(lo,hi) in GROUPS.items()}
    return output

def save_pair(output,identity,conditions,rows):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    for name,obs in conditions.items():
        np.savez_compressed(output/(name+"_input.npz"),**{k:array(v) for k,v in obs.items()})
    evidence={}
    for name,row in rows.items():
        path=output/(name+"_actions.npz")
        np.savez_compressed(path,chunk=row["chunk"],controller=row["controller"])
        evidence[name]=dict(input=row["input"],noise=row["noise"],
                            actions_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    result=dict(identity=identity,evidence=evidence,action_differences=summarize(rows))
    (output/"pair.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result
