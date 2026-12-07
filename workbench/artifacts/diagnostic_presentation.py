"""CPU-only renderer for an already certified diagnostic capture.

Caller must establish the episode/tick/observation/action binding independently
(V112 historical certificate or decision_binding.validate_execution).
This code never certifies an arbitrary archive, never re-infers a policy,
and does not modify an existing manifest. It produces a presentation fragment
and PNG descriptors for a publisher to validate and atomically merge.
"""
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from benchmarks.b1k2026.evaluation.spatial_diagnostics import camera_attention
from benchmarks.b1k2026.evaluation.behavior_diagnostics import GROUPS

CAMERAS=("head","left_wrist","right_wrist")
QUERIES=("global","left_arm","right_arm","left_gripper","right_gripper")
MODES={"semantic":"semantic_weight","fused":"fused_weight"}


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rgb(a,hw):
    if a.ndim==4 and a.shape[0]==1:
        a=a[0]
    if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[-1] not in (3,4) or tuple(a.shape[:2])!=tuple(hw):
        raise ValueError("actual RGB/geometry image dimensions disagree")
    return np.ascontiguousarray(a[...,:3])


def _overlay(rgb,heat,visible,scale):
    # Piecewise-linear color ramp; one common scale for the entire decision.
    t=np.clip(heat/scale,0,1)
    colors=np.asarray([[52,100,180],[70,185,192],[251,200,62],[232,70,54]],dtype=float)
    ramp=np.linspace(0,1,len(colors))
    color=np.stack([np.interp(t,ramp,colors[:,i]) for i in range(3)],axis=-1)
    alpha=(.10+.64*t)*visible
    return np.rint(rgb*(1-alpha[...,None])+color*alpha[...,None]).astype(np.uint8)


def render_capture(capture_path,raw_path,output,*,control_tick,
                   capture_sha256,raw_sha256,camera_map,query_nodes):
    """camera_map[role] = {layout: actual metadata view name, raw: raw NPZ key}.
    query_nodes[role] = list of exact node_names from verified geometry schema.
    No inferred camera order or inferred node groups. One sample only.
    Destination is a new staging directory; all source files remain unchanged.
    """
    if type(control_tick) is not int or control_tick<0:
        raise ValueError("invalid measured control tick")
    if file_sha(capture_path)!=capture_sha256 or file_sha(raw_path)!=raw_sha256:
        raise ValueError("source archive digest mismatch")
    if set(camera_map)!=set(CAMERAS) or not query_nodes or not set(query_nodes)<=set(QUERIES):
        raise ValueError("invalid verified camera or query map")
    if len({v["layout"] for v in camera_map.values()})!=3 or len({v["raw"] for v in camera_map.values()})!=3:
        raise ValueError("camera mapping must be one-to-one")
    with np.load(capture_path,allow_pickle=False) as cap, np.load(raw_path,allow_pickle=False) as raw:
        meta=json.loads(str(cap["metadata_json"].item()))
        if meta.get("schema")!="b1k2026-spatial-diagnostics-v1" or len(meta["layouts"])!=1:
            raise ValueError("expected one actual spatial capture")
        nodes=meta["node_names"]; layouts={v["name"]:v for v in meta["layouts"][0]}
        if len(set(nodes))!=len(nodes):
            raise ValueError("duplicate node names")
        views={k:layouts[v["layout"]] for k,v in camera_map.items()}
        rgb={k:_rgb(raw[v["raw"]],views[k]["original_hw"]) for k,v in camera_map.items()}
        weights={mode:np.asarray(cap[key],dtype=np.float64) for mode,key in MODES.items()}
        if any(a.ndim!=4 or a.shape[0]!=1 or a.shape[2]!=len(nodes) or not np.isfinite(a).all() or np.any(a<0) for a in weights.values()):
            raise ValueError("invalid captured attention matrix")
        maps={}
        for role,names in query_nodes.items():
            if not names or len(set(names))!=len(names) or any(n not in nodes for n in names):
                raise ValueError("query nodes must exist in captured geometry schema")
            ix=[nodes.index(n) for n in names]
            for mode,a in weights.items():
                # Mean of actual attention heads and selected nodes.
                seq=np.take(a[0],ix,axis=1).mean(axis=(0,1))
                maps[role,mode]={k:camera_attention(seq,views[k]) for k in CAMERAS}
        scale=max(float(heat[valid].max()) if valid.any() else 0.
                  for m in maps.values() for heat,valid,_ in m.values())
        if scale<=0:
            raise ValueError("no active measured attention; do not draw heatmaps")
        network={}
        for kind,key in (("raw_delta","flow_delta"),("effective_delta","flow_effective_delta"),("native_velocity","flow_base_velocity")):
            arr=np.asarray(cap[key],dtype=np.float64)
            if arr.ndim!=4 or arr.shape[1]!=1 or arr.shape[-1]!=23 or not arr.size or not np.isfinite(arr).all():
                raise ValueError("expected actual FM step, batch, horizon, action channels")
            network[kind]={k:np.sqrt(np.mean(arr[...,lo:hi]**2,axis=(1,2,3))).tolist()
                           for k,(lo,hi) in GROUPS.items()}
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    frames=[]
    def write(name,array,label,kind="attention"):
        if not re.fullmatch(r"[a-z0-9_-]+",name):
            raise ValueError("unsafe diagnostic image name")
        name=f"tick{control_tick:06d}-{name}"
        file=name+".png"; path=output/file
        Image.fromarray(array,mode="RGB").save(path,format="PNG")
        frames.append(dict(id=name,kind=kind,control_tick=control_tick,label=label,file=file,sha256=file_sha(path)))
        return name
    original={k:write(k+"-original",rgb[k],k+" 原始图像") for k in CAMERAS}
    queries={}
    for (role,mode),m in maps.items():
        queries.setdefault(role,{})[mode]=dict(
            images={k:write(role+"-"+mode+"-"+k,_overlay(rgb[k],heat,valid,scale),role+" "+mode+" "+k)
                    for k,(heat,valid,_) in m.items()},
            camera_mass={k:info["camera_mass"] for k,(_,_,info) in m.items()},scale_max=scale)
    return frames,dict(control_tick=control_tick,original=original,queries=queries,network=network)


def publish_verified_capture(directory,row,*,control_tick,capture_path,raw_path,
                             capture_sha256,raw_sha256,camera_map,query_nodes):
    """Publish only after the caller independently verifies source binding.

    For historical V112, require an existing certified attention PNG at this
    same tick. The caller must match capture/raw hashes to the V112 verified
    receipt, actual wire observations and executed action. Do NOT use this
    function to certify a new historical tick. Existing manifests/PNGs stay
    readable throughout; the manifest replacement is atomic.
    """
    import os
    import tempfile
    from .episode_diagnostics import _terminal,_manifest,_presentation,MAX_FRAMES,MAX_MANIFEST
    binding=_terminal(directory,row)
    if binding is None:
        raise ValueError("registered valid terminal unit required")
    trace,stem,identity=binding
    parent,manifest=_manifest(trace,stem,identity)
    if manifest is None or not any(f["kind"]=="attention" and f["control_tick"]==control_tick for f in manifest["frames"]):
        raise ValueError("no already certified attention tick in this unit")
    if any(p["control_tick"]==control_tick for p in manifest.get("presentation",[])):
        raise ValueError("presentation already published at this tick")
    parent=Path(parent)
    manifest_path=parent/"manifest.json"
    original=manifest_path.read_bytes()
    created=[]
    with tempfile.TemporaryDirectory(dir=parent,prefix=".presentation-stage-") as td:
        staging=Path(td)/"render"
        frames,entry=render_capture(capture_path,raw_path,staging,
            control_tick=control_tick,capture_sha256=capture_sha256,raw_sha256=raw_sha256,
            camera_map=camera_map,query_nodes=query_nodes)
        merged=dict(manifest,frames=manifest["frames"]+frames,
            presentation=manifest.get("presentation",[])+[entry],
            presentation_sources=manifest.get("presentation_sources",[])+[
                dict(control_tick=control_tick,capture_sha256=capture_sha256,raw_sha256=raw_sha256,
                     camera_map=camera_map,query_nodes=query_nodes)])
        ids=[f["id"] for f in merged["frames"]]
        if len(ids)!=len(set(ids)) or len(ids)>MAX_FRAMES:
            raise ValueError("duplicate or excessive published frames")
        _presentation(merged,merged["frames"],row["steps"])
        payload=json.dumps(merged,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode("utf-8")
        if len(payload)>MAX_MANIFEST:
            raise ValueError("oversized presentation manifest")
        pending=Path(td)/"manifest.json";pending.write_bytes(payload)
        # Single authorized publisher per episode. Check concurrent changes
        # before adding artifacts and again immediately before replacing.
        if manifest_path.read_bytes()!=original:
            raise ValueError("manifest changed during rendering")
        try:
            for frame in frames:
                path=parent/frame["file"]
                os.link(staging/frame["file"],path)
                created.append(path)
            if manifest_path.read_bytes()!=original:
                raise ValueError("manifest changed during publication")
            os.replace(pending,manifest_path)
        except BaseException:
            # Prior manifest still points to its original files.
            for path in created:path.unlink(missing_ok=True)
            raise
    return dict(identity=identity,control_tick=control_tick,images=len(frames),
                manifest_sha256=file_sha(manifest_path))

def publish_presentation(manifest_path, capture_path, raw_path, *, certificate,
                         camera_map, query_nodes):
    """Publish only from a separately established actual episode certificate.

    The certificate is supplied by the verified rollout binding/publisher,
    never inferred from a filename. Required: identity (existing terminal
    manifest identity), control_tick, capture_sha256, raw_sha256,
    capture_identity (actual capture metadata identity), evidence_sha256,
    and evidence_path (hash-checked original binding audit).
    This is a presentation renderer, not a new historical certification.
    """
    import os
    import tempfile
    import shutil
    from .episode_diagnostics import _presentation, _manifest, _file, SCHEMA, MAX_MANIFEST
    manifest_path=Path(manifest_path)
    if manifest_path.name!="manifest.json" or manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("expected existing bound manifest")
    root=manifest_path.parent
    old_bytes=manifest_path.read_bytes()
    old_sha=hashlib.sha256(old_bytes).hexdigest()
    manifest=json.loads(old_bytes)
    if manifest.get("schema")!=SCHEMA or manifest.get("identity")!=certificate["identity"]:
        raise ValueError("certificate is not the existing terminal episode identity")
    evidence=Path(certificate["evidence_path"])
    if not evidence.is_file() or file_sha(evidence)!=certificate["evidence_sha256"]:
        raise ValueError("missing original binding evidence")
    tick=certificate["control_tick"]
    if not any(f["control_tick"]==tick and f["kind"]=="attention" for f in manifest["frames"]):
        raise ValueError("no already certified published decision at this tick")
    with np.load(capture_path,allow_pickle=False) as cap:
        meta=json.loads(str(cap["metadata_json"].item()))
    if meta.get("identity")!=certificate["capture_identity"]:
        raise ValueError("capture differs from certified original decision")
    if meta["identity"].get("checkpoint_sha256")!=manifest["identity"]["checkpoint_sha256"]:
        raise ValueError("capture checkpoint differs from terminal checkpoint")
    if any(v["control_tick"]==tick for v in manifest.get("presentation",[])):
        raise FileExistsError("structured presentation already published")
    # Verify the pre-existing files and retain every historical descriptor.
    for frame in manifest["frames"]:
        path=_file(root,frame["file"],8*1024*1024)
        if file_sha(path)!=frame["sha256"]:
            raise ValueError("existing published frame digest mismatch")
    staging=Path(tempfile.mkdtemp(prefix=".presentation-",dir=root.parent))
    created=[]
    pending=None
    try:
        frames,item=render_capture(capture_path,raw_path,staging/"images",control_tick=tick,
            capture_sha256=certificate["capture_sha256"],raw_sha256=certificate["raw_sha256"],
            camera_map=camera_map,query_nodes=query_nodes)
        combined=dict(manifest)
        combined["frames"]=[*manifest["frames"],*frames]
        combined["presentation"]=[*manifest.get("presentation",[]),item]
        combined["presentation_evidence"]=[*manifest.get("presentation_evidence",[]),dict(
            control_tick=tick,capture_sha256=certificate["capture_sha256"],raw_sha256=certificate["raw_sha256"],
            binding_evidence_sha256=certificate["evidence_sha256"],capture_identity=certificate["capture_identity"])]
        ids=[f["id"] for f in combined["frames"]]
        if len(ids)!=len(set(ids)):
            raise ValueError("duplicate frame identity")
        # Schema compatibility is checked by the same reader as production.
        from .episode_diagnostics import MAX_FRAMES
        if len(ids)>MAX_FRAMES:
            raise ValueError("presentation exceeds bounded frame registry")
        _presentation(combined,combined["frames"],max(tick+1,1))
        payload=json.dumps(combined,ensure_ascii=False,allow_nan=False,indent=2).encode("utf-8")
        if len(payload)>MAX_MANIFEST:
            raise ValueError("manifest too large")
        if file_sha(manifest_path)!=old_sha:
            raise ValueError("manifest changed during rendering")
        for frame in frames:
            dst=root/frame["file"]
            os.link(staging/"images"/frame["file"],dst)
            created.append(dst)
        with tempfile.NamedTemporaryFile(dir=root,delete=False) as handle:
            pending=Path(handle.name);handle.write(payload);handle.flush();os.fsync(handle.fileno())
        if file_sha(manifest_path)!=old_sha:
            raise ValueError("manifest changed during publication")
        # Preserve the old manifest verbatim, never overwrite prior evidence.
        backup=root/("manifest-before-presentation-"+old_sha+".json")
        if not backup.exists():
            os.link(manifest_path,backup)
        elif file_sha(backup)!=old_sha:
            raise ValueError("manifest backup mismatch")
        os.replace(pending,manifest_path);pending=None
        created.clear()
        return {"new_images":len(frames),"manifest_sha256":file_sha(manifest_path),"control_tick":tick}
    finally:
        if pending is not None: pending.unlink(missing_ok=True)
        for dst in created: dst.unlink(missing_ok=True)
        shutil.rmtree(staging,ignore_errors=True)


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--capture",required=True,type=Path)
    p.add_argument("--raw",required=True,type=Path)
    p.add_argument("--certificate",required=True,type=Path)
    p.add_argument("--mapping",required=True,type=Path)
    args=p.parse_args()
    mapping=json.loads(args.mapping.read_text())
    result=publish_presentation(args.manifest,args.capture,args.raw,
        certificate=json.loads(args.certificate.read_text()),
        camera_map=mapping["camera_map"],query_nodes=mapping["query_nodes"])
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    main()
