"""Publish the capped Task40 target-mask pilot into the existing episode registry.

CPU only. Revalidates actual wire RGB, same-render masks, executed action,
native capture and terminal identity. No historical replay or policy changes.
Use the existing registered directory, transferred archive, and unit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np

from .episode_diagnostics import (_terminal,_manifest,_presentation,_file,_json,
    SCHEMA,MAX_MANIFEST,MAX_FRAMES,MAX_PNG)
from .diagnostic_bound_publish import CAMERA_MAP,QUERY_NODES,_checked
from .diagnostic_presentation import render_capture,file_sha
from benchmarks.b1k2026.evaluation.decision_binding import fingerprint,validate_execution
from benchmarks.b1k2026.evaluation.target_attention_metrics import measure_capture

def publish(directory,archive,unit_id,*,verify_only=False):
    directory=Path(directory).resolve(strict=True)
    archive=Path(archive).resolve(strict=True)
    job=_json(_file(directory,"job.json",MAX_MANIFEST))
    if job.get("notes")!="TARGET_MASK_PILOT_V1":
        raise ValueError("not a registered target-mask pilot")
    from benchmarks.b1k2026.evaluation.stage_artifacts import read_stage_artifact
    plan=job["stage_plan"]
    artifact=read_stage_artifact(directory,plan,include_records=True)
    rows=[r for r in artifact["records"] if r.get("unit_id")==unit_id and r.get("valid") is True]
    if len(rows)!=1:raise ValueError("ambiguous terminal attempt")
    row=rows[0]
    trace,stem,identity=_terminal(directory,row)
    requests=[r for r in map(json.loads,trace.read_text().splitlines()) if r.get("event")=="decision_observation"]
    if not 1<=len(requests)<=10:raise ValueError("pilot sample count outside cap")
    ticks=[r["control_tick"] for r in requests]
    if ticks!=list(range(0,10*len(ticks),10)):raise ValueError("unexpected pilot sampling prefix")
    maskdir=trace.parent.parent/"target_mask_sidecars"
    if maskdir.is_symlink() or not maskdir.is_dir():raise ValueError("missing mask sidecars")
    found=[]
    for r in requests:
        req=r["request"];rid=req["request_id"];tick=r["control_tick"]
        if req["identity"]["control_tick"]!=tick:raise ValueError("request tick mismatch")
        receipt=_json(_file(maskdir,rid+".json",MAX_MANIFEST))
        if receipt!=r.get("target_mask_receipt") or receipt["request"]!=req or receipt["target"]!="popcorn_bag_73":
            raise ValueError("mask receipt is not exact independent trace evidence")
        masks_path=_checked(maskdir/(rid+".npz"),receipt["masks_sha256"])
        paths=[p for p in archive.glob("connection-*/"+rid) if p.is_dir() and not p.is_symlink() and not p.parent.is_symlink()]
        if len(paths)!=1:raise ValueError("missing/ambiguous capture directory")
        p=paths[0]
        if (p/"no_native_call.json").exists():
            if _json(_file(p,"no_native_call.json",MAX_MANIFEST)).get("request")!=req or (p/"complete.json").exists():
                raise ValueError("invalid no-native-call receipt")
            continue
        complete=_json(_file(p,"complete.json",MAX_MANIFEST))
        c=_json(_file(p,"call0.json",MAX_MANIFEST))
        if complete["request"]!=req or c["request"]!=req or c["native_call"]!=0 or c["connection_id"]!=p.parent.name or complete["connection_id"]!=p.parent.name or c["raw_sha256"]!=complete["raw_sha256"] or c["physical_chunks_sha256"]!=complete["physical_chunks_sha256"]:
            raise ValueError("capture receipt mismatch")
        raw=_checked(p/"raw_observation.npz",complete["raw_sha256"])
        cap=_checked(p/"call0.npz",c["capture_sha256"])
        chunks=_checked(p/"physical_chunks.npz",complete["physical_chunks_sha256"])
        ev=validate_execution(c,trace,row,job_id=job["job_id"],checkpoint_sha256=identity["checkpoint_sha256"],capture_path=cap)
        with np.load(raw,allow_pickle=False) as a:
            sig=fingerprint({k:a[k] for k in a.files})
        if any(req[k]!=sig[k] for k in ("fields","observation_sha256")):raise ValueError("wire mismatch")
        cam_records={v["wire_key"]:v for v in receipt["cameras"]}
        if len(cam_records)!=3:raise ValueError("ambiguous camera mask receipt")
        with np.load(masks_path,allow_pickle=False) as a:
            if set(a.files)!={v["raw"] for v in CAMERA_MAP.values()}:raise ValueError("mask camera mismatch")
            masks={}
            for role,v in CAMERA_MAP.items():
                k=v["raw"];m=a[k];rec=cam_records[k]
                if rec["rgb_fingerprint"]!=req["fields"][k] or m.dtype!=np.bool_ or int(m.sum())!=rec["target_pixels"]:
                    raise ValueError("mask receipt mismatch")
                masks[v["layout"]]=m.copy()
        with np.load(cap,allow_pickle=False) as a:
            meta=json.loads(str(a["metadata_json"].item()))
        nodes=meta["node_names"]
        queries={role:[nodes.index(n) for n in names] for role,names in QUERY_NODES.items()}
        metrics=measure_capture(cap,masks,queries)
        selected=[v for v in metrics["rows"] if v["head"]=="mean"]
        with np.load(chunks,allow_pickle=False) as ar:
            chunk=ar["call0"]
            if chunk.ndim==3 and chunk.shape[0]==1:chunk=chunk[0]
            if chunk.ndim!=2 or chunk.shape[1]!=23 or not 1<=len(chunk)<=256 or not np.isfinite(chunk).all():
                raise ValueError("invalid decoded chunk")
            chunk=chunk.tolist()
        found.append(dict(tick=tick,raw=raw,cap=cap,masks=masks,
            evidence=ev,raw_sha256=complete["raw_sha256"],mask_sha256=receipt["masks_sha256"],
            physical_chunks_sha256=complete["physical_chunks_sha256"],
            metrics=selected,chunk=chunk))
    if not found:raise ValueError("no fresh native pilot captures")
    if verify_only:return dict(identity=identity,ticks=[f["tick"] for f in found])
    parent=trace.parent.parent/"diagnostics"
    if parent.is_symlink():raise ValueError("symlink diagnostic parent")
    parent.mkdir(exist_ok=True)
    target=parent/stem
    # The pilot has not yet published a manifest. Never overwrite any bundle.
    if target.exists() or target.is_symlink():raise ValueError("existing bundle; explicit merge required")
    with tempfile.TemporaryDirectory(dir=parent,prefix=".target-publish-") as td:
        out=Path(td)/"bundle";out.mkdir()
        frames=[];presentation=[];sources=[];target_metrics=[]
        from PIL import Image
        for f in found:
            tick=f["tick"]
            folder=Path(td)/f"tick{tick:06d}"
            images,entry=render_capture(f["cap"],f["raw"],folder,control_tick=tick,
                capture_sha256=f["evidence"]["capture_sha256"],raw_sha256=f["raw_sha256"],
                camera_map=CAMERA_MAP,query_nodes=QUERY_NODES)
            for im in images:os.link(folder/im["file"],out/im["file"])
            frames.extend(images);presentation.append(entry)
            masks={}
            for role,v in CAMERA_MAP.items():
                name=f"tick{tick:06d}-{role}-target-mask";filename=name+".png"
                Image.fromarray(f["masks"][v["layout"]].astype(np.uint8)*255,mode="L").save(out/filename)
                # Existing endpoint accepts attention PNGs. Label the image as an
                # instance mask, not attention. Structured UI selects it explicitly.
                frames.append(dict(id=name,file=filename,kind="attention",control_tick=tick,label=role+" 实例真值掩码",sha256=file_sha(out/filename)))
                masks[role]=name
            source=dict(control_tick=tick,request_id=f["evidence"]["request_id"],
                observation_sha256=f["evidence"]["observation_sha256"],
                capture_sha256=f["evidence"]["capture_sha256"],raw_sha256=f["raw_sha256"],
                masks_sha256=f["mask_sha256"],physical_chunks_sha256=f["physical_chunks_sha256"],
                native_calls=[f["evidence"]],display_native_call=0)
            sources.append(source)
            target_metrics.append(dict(control_tick=tick,request_id=source["request_id"],masks=masks,rows=f["metrics"],decoded_chunk=f["chunk"]))
        if len(frames)>MAX_FRAMES or len({f["id"] for f in frames})!=len(frames):raise ValueError("invalid frame registry")
        extra=dict(schema="bound-target-attention-v1",identity=identity,samples=target_metrics,
            note="early capped structural-query observations; not native DiT or full episode coverage")
        extra_bytes=json.dumps(extra,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()
        if len(extra_bytes)>MAX_MANIFEST:raise ValueError("pilot extra too large")
        (out/"target_attention.json").write_bytes(extra_bytes)
        manifest=dict(schema=SCHEMA,identity=identity,control_hz=None,frames=frames,presentation=presentation,
            presentation_sources=sources,target_attention_sha256=hashlib.sha256(extra_bytes).hexdigest(),
            diagnostic_sampling=dict(scope="capped structural attention pilot",request_count=len(requests),captured_ticks=[f["tick"] for f in found]))
        _presentation(manifest,frames,row["steps"])
        payload=json.dumps(manifest,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()
        if len(payload)>MAX_MANIFEST:raise ValueError("manifest too large")
        (out/"manifest.json").write_bytes(payload)
        if file_sha(trace)!=identity["trace_sha256"] or target.exists():raise ValueError("terminal or destination changed")
        os.rename(out,target)
    _manifest(trace,stem,identity)
    return dict(identity=identity,ticks=[f["tick"] for f in found],images=len(frames),manifest=str(target/"manifest.json"))

def read_target(data,directory,row,*,terminal=_terminal):
    """Only expose the publisher's hash-bound registered bundle."""
    if not data.get("available") or data.get("scope")=="full_task":return data
    try:
        b=terminal(directory,row)
        if not b:return data
        trace,stem,identity=b
        if data.get("identity")!=identity:return data
        parent,manifest=_manifest(trace,stem,identity)
        if not manifest or not manifest.get("target_attention_sha256"):return data
        p=_file(parent,"target_attention.json",MAX_MANIFEST)
        if file_sha(p)!=manifest["target_attention_sha256"]:raise ValueError("target sidecar digest mismatch")
        a=_json(p)
        if a["schema"]!="bound-target-attention-v1" or a["identity"]!=identity:raise ValueError("target identity mismatch")
        sources={s["control_tick"]:s["request_id"] for s in manifest["presentation_sources"]}
        for s in a["samples"]:
            if sources.get(s["control_tick"])!=s["request_id"]:raise ValueError("target tick/request mismatch")
            for role,frame in s["masks"].items():
                if not any(f["id"]==frame and f["control_tick"]==s["control_tick"] for f in manifest["frames"]):raise ValueError("missing mask frame")
        data["target_attention"]=a["samples"]
    except (ValueError,KeyError,OSError,TypeError) as exc:data["target_attention_error"]=str(exc)
    return data

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--directory",required=True,type=Path)
    p.add_argument("--archive",required=True,type=Path)
    p.add_argument("--unit-id",required=True)
    p.add_argument("--verify-only",action="store_true")
    a=p.parse_args()
    print(json.dumps(publish(a.directory,a.archive,a.unit_id,verify_only=a.verify_only),ensure_ascii=False))
