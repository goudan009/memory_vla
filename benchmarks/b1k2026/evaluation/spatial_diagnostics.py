"""Opt-in observer for the trained V0.1 adapter; no checkpoint/source edits.

Only use in an isolated diagnostic inference process, one serialized decision
at a time. Reconstruct attention from actual Q/K and geometric logits, and
verify it against the actual context passed to the native fusion module.
Do not claim this is a pixel-level attribution or causal importance map.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import os
import tempfile

import numpy as np


def _numpy(t):
    return t.detach().float().cpu().numpy().copy()


@contextmanager
def capture_spatial(adapter, *, max_flow_steps=64):
    """Capture one actual prepare() and its FM correct() calls.

    Scoped hooks preserve returned tensors and never call original methods
    twice. Only the observer computation uses no_grad; no global RNG changes.
    An inactive row remains all-zero, not a uniform attention distribution.
    """
    import torch
    if adapter.training:
        raise ValueError("diagnostics require eval mode")
    if not 1<=max_flow_steps<=256:
        raise ValueError("bounded diagnostic steps required")
    if getattr(adapter,"_spatial_diagnostics_active",False):
        raise ValueError("nested/concurrent spatial capture")
    original_prepare,original_correct=adapter.prepare,adapter.correct
    previous={k:adapter.__dict__.get(k) for k in ("prepare","correct")}
    existed={k:k in adapter.__dict__ for k in previous}
    observed={}
    trace={"attention":None,"flow":[]}
    handles=[]
    def output_hook(name):
        def hook(module,args,out):
            observed[name]=out.detach()
        return hook
    def fusion_hook(module,args):
        observed["fusion"]=args[0].detach()
    def prepare(**kwargs):
        if trace["attention"] is not None:
            raise ValueError("capture one actual observation decision only")
        observed.clear()
        result=original_prepare(**kwargs)
        required={"q","k","v","geometry","fusion"}
        if not required<=set(observed):
            raise ValueError("native spatial projection/fusion hooks did not fire")
        with torch.no_grad():
            b,s=kwargs["image_mask"].shape
            n,h,w=adapter.n,adapter.heads,adapter.width
            dh=w//h
            q=observed["q"].reshape(b,n+1,h,dh).transpose(1,2)
            k=observed["k"].reshape(b,s,h,dh).transpose(1,2)
            v=observed["v"].reshape(b,s,h,dh).transpose(1,2)
            semantic=q.float()@k.float().transpose(-1,-2)/dh**.5
            bias=observed["geometry"].permute(0,3,1,2).float()
            bias=torch.cat((bias,torch.zeros_like(bias[:,:,:1])),dim=2)
            valid=kwargs["image_mask"] & kwargs["attention_mask"] & kwargs["ray_valid"]
            active=kwargs["body_valid"] & valid.any(dim=1)
            keep=(valid & active[:,None])[:,None,None]
            def weight(logits):
                logits=logits.masked_fill(~valid[:,None,None],float("-inf"))
                logits=torch.where(active[:,None,None,None],logits,torch.zeros_like(logits))
                a=logits.softmax(-1).to(v.dtype)
                return torch.where(keep,a,torch.zeros_like(a))
            native_weight=weight(semantic+bias)
            semantic_weight=weight(semantic)
            reconstructed=(native_weight@v).transpose(1,2).reshape(b,n+1,w)
            fusion=observed["fusion"]
            actual=torch.cat((fusion[:,:,w:2*w],fusion[:,:1,2*w:]),dim=1)
            err=(reconstructed.float()-actual.float()).abs()
            # This compares reconstructed context against a tensor used by the
            # actual native forward, rather than comparing two offline maps.
            if not torch.allclose(reconstructed.float(),actual.float(),rtol=1e-3,atol=1e-3):
                raise ValueError("attention reconstruction does not match native fusion context")
            trace["attention"]=dict(
                semantic_logits=_numpy(semantic),
                geometry_bias=_numpy(bias),
                semantic_weight=_numpy(semantic_weight),
                fused_weight=_numpy(native_weight),
                image_mask=kwargs["image_mask"].detach().cpu().numpy().copy(),
                valid=valid.detach().cpu().numpy().copy(),
                active=active.detach().cpu().numpy().copy(),
                action_to_node=adapter.action_to_node.detach().cpu().numpy().copy(),
                context_max_abs_error=float(err.max().item()))
        observed.clear()
        return result
    def correct(**kwargs):
        if trace["attention"] is None:
            raise ValueError("correction without captured observation")
        if len(trace["flow"])>=max_flow_steps:
            raise ValueError("diagnostic flow step budget exceeded")
        observed.pop("out",None)
        result=original_correct(**kwargs)
        with torch.no_grad():
            if "out" not in observed:
                raise ValueError("residual readout hook did not fire")
            a=adapter.a
            base=kwargs["base_velocity"][...,:a]
            active=kwargs["prepared"][2]
            delta=observed["out"].squeeze(-1)
            masked=torch.where(active[:,None,None],delta,torch.zeros_like(delta))
            corrected=result[...,:a]
            # Effective delta includes native rounding, not just ideal FP32 addition.
            effective=corrected.float()-base.float()
            if not torch.equal(result[...,a:],kwargs["base_velocity"][...,a:]):
                raise ValueError("padded action channels changed")
            trace["flow"].append(dict(time=_numpy(kwargs["flow_time"]),
                base_velocity=_numpy(base),delta=_numpy(masked),
                corrected_velocity=_numpy(corrected),effective_delta=_numpy(effective)))
        observed.pop("out",None)
        return result
    adapter._spatial_diagnostics_active=True
    try:
        for name in ("q","k","v","geometry","out"):
            handles.append(getattr(adapter,name).register_forward_hook(output_hook(name)))
        handles.append(adapter.fuse.register_forward_pre_hook(fusion_hook))
        adapter.prepare=prepare
        adapter.correct=correct
        yield trace
    finally:
        for handle in handles: handle.remove()
        for name in previous:
            if existed[name]: setattr(adapter,name,previous[name])
            elif name in adapter.__dict__: delattr(adapter,name)
        delattr(adapter,"_spatial_diagnostics_active")


@contextmanager
def capture_image_layout():
    """Observe actual pack_samples inputs without modifying native outputs.

    Must be scoped to the same isolated decision as capture_spatial. Capture
    original/augmented pixel transforms and actual image-token positions;
    no assumed camera ordering or hardcoded 8x8 grid.
    """
    from benchmarks.b1k2026 import kinematic_geometry_inputs as geo
    original=geo.pack_samples
    if getattr(original,"_diagnostic_wrapper",False):
        raise ValueError("nested image capture")
    captured=[]
    def wrapper(samples,grids,input_ids,attention_mask,image_token_id,merge_size,image_order):
        result=original(samples,grids,input_ids,attention_mask,image_token_id,merge_size,image_order)
        if captured:
            raise ValueError("capture only one actual collator decision")
        g=grids.detach().cpu().numpy()
        image=(input_ids.detach().cpu().numpy()==int(image_token_id))
        rv=result["ray_valid"].detach().cpu().numpy()
        m=int(merge_size)
        cursor=0
        for b,sample in enumerate(samples):
            positions=np.flatnonzero(image[b])
            offset=0;views=[]
            for name in image_order:
                t,h,w=map(int,g[cursor]);cursor+=1
                if t!=1 or h%m or w%m: raise ValueError("unsupported actual image grid")
                rows,cols=h//m,w//m
                ids=positions[offset:offset+rows*cols]
                offset+=rows*cols
                if len(ids)!=rows*cols: raise ValueError("token map length mismatch")
                view=sample["views"][name]
                views.append(dict(name=name,rows=rows,cols=cols,token_indices=ids.tolist(),
                    valid=rv[b,ids].tolist(),original_hw=list(view.original_hw),
                    augmented_hw=list(view.augmented_hw),
                    original_from_augmented=np.asarray(view.original_from_augmented).tolist(),
                    valid_domains=[dict(hw=list(hw),inverse=np.asarray(inv).tolist())
                                   for hw,inv in view.valid_domains]))
            if offset!=len(positions): raise ValueError("unused image tokens")
            captured.append(views)
        if cursor!=len(g): raise ValueError("unused grids")
        return result
    wrapper._diagnostic_wrapper=True
    geo.pack_samples=wrapper
    try:
        yield captured
    finally:
        geo.pack_samples=original


def pixel_token_map(view):
    """Map original pixel centres to merged visual cells using actual inverse.
    -1 for unseen/cropped/padded/invalid pixels. No interpolation.
    """
    h,w=map(int,view["original_hw"]);ha,wa=map(int,view["augmented_hw"])
    rows,cols=int(view["rows"]),int(view["cols"])
    if min(h,w,ha,wa,rows,cols)<=0 or h*w>16_000_000:
        raise ValueError("invalid diagnostic image dimensions")
    affine=np.asarray(view["original_from_augmented"],dtype=np.float64)
    if affine.shape!=(3,3) or not np.isfinite(affine).all() or not np.allclose(affine[2],[0,0,1]):
        raise ValueError("expected actual affine pixel map")
    yy,xx=np.indices((h,w),dtype=np.float64)
    uv=np.stack([xx,yy,np.ones_like(xx)],axis=-1)@np.linalg.inv(affine).T
    x,y=uv[...,0],uv[...,1]
    inside=(x>=-.5)&(x<wa-.5)&(y>=-.5)&(y<ha-.5)
    for domain in view["valid_domains"]:
        dh,dw=domain["hw"]
        xy=uv@np.asarray(domain["inverse"],dtype=np.float64).T
        inside&=(xy[...,0]>=-.5)&(xy[...,0]<dw-.5)&(xy[...,1]>=-.5)&(xy[...,1]<dh-.5)
    c=np.clip(np.floor((x+.5)*cols/wa).astype(int),0,cols-1)
    r=np.clip(np.floor((y+.5)*rows/ha).astype(int),0,rows-1)
    idx=r*cols+c
    valid=np.asarray(view["valid"],dtype=bool)
    token_ids=np.asarray(view["token_indices"],dtype=int)
    if valid.shape!=(rows*cols,) or token_ids.shape!=valid.shape or len(set(token_ids))!=len(token_ids) or np.any(token_ids<0):
        raise ValueError("invalid actual image-cell mapping")
    return np.where(inside & valid[idx],token_ids[idx],-1)


def camera_attention(sequence_weight,view,*,target_mask=None):
    """Raw cross-camera probability mass, piecewise-constant pixel map,
    and optional mask overlap. No per-image normalization in returned map.
    """
    a=np.asarray(sequence_weight,dtype=np.float64)
    if a.ndim!=1 or not np.isfinite(a).all() or np.any(a<0) or a.sum()>1.01:
        raise ValueError("expected one nonnegative attention row")
    tokens=np.asarray(view["token_indices"],dtype=int)
    valid=np.asarray(view["valid"],dtype=bool)
    if np.any(tokens>=len(a)): raise ValueError("token index out of range")
    mapping=pixel_token_map(view)
    visible=mapping>=0
    heat=np.zeros(mapping.shape,dtype=np.float32)
    heat[visible]=a[mapping[visible]]
    total=float(a[tokens[valid]].sum())
    summary=dict(camera_mass=total,visible_tokens=int(valid.sum()),
                 target_mass=None,target_enrichment_within_camera=None,target_visible=False if target_mask is not None else None)
    if target_mask is not None:
        mask=np.asarray(target_mask)
        if mask.dtype!=np.bool_ or mask.shape!=mapping.shape:
            raise ValueError("expected real binary mask aligned with original image")
        # Equal token-area baseline; pixels are used only to estimate each
        # cell's fraction of observed target, not to reweight attention.
        counts=np.bincount(mapping[visible],minlength=len(a))
        hits=np.bincount(mapping[visible & mask],minlength=len(a))
        usable=tokens[valid & (counts[tokens]>0)]
        fractions=hits[usable]/counts[usable] if len(usable) else np.array([])
        if len(fractions) and fractions.sum()>0:
            mass=float(a[usable]@fractions)
            visible_mass=float(a[usable].sum())
            summary.update(target_visible=True,target_mass=mass,
                target_enrichment_within_camera=(mass/visible_mass/float(fractions.mean()) if visible_mass>0 else None))
    return heat,visible,summary


def save_capture(output, trace, layouts, *, identity, node_names):
    """Atomic new per-decision artifact, no object arrays, no overwrite.
    Caller supplies actual checkpoint/connection/unit/decision identity and
    verified manifest node names, not fabricated labels.
    """
    if trace["attention"] is None or not trace["flow"]:
        raise ValueError("incomplete actual decision trace")
    required={"checkpoint_sha256","decision_id","observation_sha256"}
    # Native serving knows its real connection, not the simulator unit ID.
    # Keep that identity explicit; later bind via actual RGB/action hashes.
    if (not required<=set(identity) or any(not identity[k] for k in required)
            or not (identity.get("unit_id") or identity.get("connection_id"))):
        raise ValueError("missing decision identity")
    att=trace["attention"]
    if len(node_names)!=att["fused_weight"].shape[2] or len(layouts)!=att["fused_weight"].shape[0]:
        raise ValueError("node names or actual image layout mismatch")
    for i,views in enumerate(layouts):
        ids=[j for v in views for j in v["token_indices"]]
        if ids!=np.flatnonzero(att["image_mask"][i]).tolist():
            raise ValueError("captured collator and adapter image positions differ")
    arrays={k:v for k,v in att.items() if isinstance(v,np.ndarray)}
    for key in ("time","base_velocity","delta","corrected_velocity","effective_delta"):
        arrays["flow_"+key]=np.stack([r[key] for r in trace["flow"]])
    metadata=dict(schema="b1k2026-spatial-diagnostics-v1",identity=identity,
        node_names=list(node_names),layouts=layouts,context_max_abs_error=att["context_max_abs_error"],
        explanation="attention reconstructed from actual projections and verified against native fusion context; flow velocities are normalized, not physical joint speed")
    arrays["metadata_json"]=np.asarray(json.dumps(metadata,ensure_ascii=False,allow_nan=False))
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent,delete=False) as f:
        tmp=Path(f.name);np.savez_compressed(f,**arrays)
    try: os.link(tmp,output)
    finally: tmp.unlink(missing_ok=True)
    return hashlib.sha256(output.read_bytes()).hexdigest()
