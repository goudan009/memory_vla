"""Read-only target-mask statistics for bound V0.1 native captures.

No simulator imports, policy modifications, or guessed mask registration.
The caller must supply boolean instance masks from the identical observation
and original camera pixels, matched by the bound request receipt. No target
mask or privileged state is passed to the policy.
"""
import json
import numpy as np
from .spatial_diagnostics import pixel_token_map

def measure_capture(path, masks, queries, *, batch=0):
    """masks: {exact layout camera name: bool HxW}; queries: {group: node indices}.

    One record per group/head-average/camera/attention type, plus per-head
    records. The uniform reference is over usable image tokens in that view.
    Tied maxima use fractional hit rate; an inactive row is not uniform.
    """
    with np.load(path, allow_pickle=False) as f:
        meta=json.loads(str(f["metadata_json"].item()))
        names=meta["node_names"]
        layouts=meta["layouts"][batch]
        active=bool(f["active"][batch])
        weights={k:np.asarray(f[k][batch], dtype=np.float64)
                 for k in ("semantic_weight","fused_weight")}
    if set(masks)!=set(v["name"] for v in layouts):
        raise ValueError("mask/camera names differ")
    rows=[]
    for view in layouts:
        mask=np.asarray(masks[view["name"]])
        mapping=pixel_token_map(view)
        if mask.dtype!=np.bool_ or mask.shape!=mapping.shape:
            raise ValueError("mask must align with exact original observation")
        valid=mapping>=0
        length=weights["fused_weight"].shape[-1]
        counts=np.bincount(mapping[valid],minlength=length)
        hits=np.bincount(mapping[valid & mask],minlength=length)
        ids=np.flatnonzero(counts>0)
        fractions=hits[ids]/counts[ids]
        baseline=float(fractions.mean()) if len(ids) else None
        visible=bool(baseline and baseline>0)
        for group,node_ids in queries.items():
            idx=np.asarray(node_ids,dtype=int)
            if idx.ndim!=1 or not len(idx) or np.any(idx<0) or np.any(idx>=len(names)):
                raise ValueError("invalid verified node mapping")
            for kind,w in weights.items():
                if not np.isfinite(w).all() or np.any(w<0):
                    raise ValueError("invalid attention")
                heads=w[:,idx,:].mean(axis=1)
                for head,attention in [("mean",heads.mean(axis=0)),*enumerate(heads)]:
                    values=attention[ids]
                    camera_mass=float(values.sum())
                    row=dict(camera=view["name"],group=group,kind=kind,head=head,
                             active=active,target_visible=visible,
                             target_pixels=int(mask.sum()),target_usable_pixels=int((mask&valid).sum()),
                             uniform_target_mass=baseline,camera_mass=camera_mass,
                             target_mass=None,enrichment=None,peak_hit=None,entropy=None,
                             peak_target_fraction=None)
                    if active and camera_mass>0 and len(ids):
                        p=values/camera_mass
                        nz=p>0
                        row["entropy"]=float(-np.sum(p[nz]*np.log(p[nz]))/np.log(len(p))) if len(p)>1 else None
                        if visible:
                            mass=float(p@fractions)
                            maxima=np.isclose(p,p.max(),rtol=1e-7,atol=1e-12)
                            row.update(target_mass=mass,enrichment=mass/baseline,
                                       peak_hit=float((fractions[maxima]>0).mean()),
                                       peak_target_fraction=float(fractions[maxima].mean()))
                    rows.append(row)
    return dict(identity=meta["identity"],rows=rows)
