"""Produce fixed Task40 Train002 gradient windows from mounted validation sources.

This helper is only appropriate inside the explicitly authorized offline sandbox.
It does not modify the dataset or overlay and does not start training/evaluation.
"""
import argparse
import tempfile
from types import SimpleNamespace
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path

TRAIN_MANIFEST_SHA = "535e06e685a67ce333e70eeacc9590d1ff70fae9842fa41c78eaa1654cc4cf13"


def digest(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
        return h.hexdigest()


def state_hash(state):
    if len(state) != 61 or not all(math.isfinite(x) for x in state):
        raise ValueError("invalid 61D physical state")
    return hashlib.sha256(struct.pack("<61f", *state)).hexdigest()


def load_physical(path, episode_ids):
    import pyarrow.dataset as ds
    data = ds.dataset(path / "data", format="parquet", exclude_invalid_files=True)
    required = ["episode_index", "frame_index", "timestamp", "observation.state"]
    if not set(required) <= set(data.schema.names):
        raise ValueError("physical alignment requires native episode/frame/timestamp/state columns")
    rows = {}
    pred = ds.field("episode_index").isin(sorted(episode_ids))
    for batch in data.to_batches(columns=required, filter=pred, batch_size=8192):
        for row in batch.to_pylist():
            key = int(row["episode_index"]), int(row["frame_index"])
            t = float(row["timestamp"])
            if key in rows or not math.isfinite(t):
                raise ValueError(f"duplicate key or invalid timestamp: {key}")
            rows[key] = t, state_hash(row["observation.state"])
    return rows


def pick_windows(aligned, lengths, count):
    """Two anchors per source episode maximum, round robin by frozen ID."""
    by_episode = {}
    for episode, length in sorted(lengths.items()):
        # Trainer supplies 16 action ticks and FK/LP future of 17 physical states.
        legal = [frame for frame in range(1, length - 16)
                 if all((episode, frame + delta) in aligned for delta in range(17))]
        if legal:
            pats = [legal[len(legal)//3], legal[2*len(legal)//3]]
            by_episode[episode] = list(dict.fromkeys(pats))
    windows = [(episode, frames[k]) for k in range(2)
               for episode, frames in by_episode.items() if k < len(frames)]
    if len(windows) < count:
        raise ValueError(f"only {len(windows)}/{count} deterministic fully aligned windows")
    return windows[:count]


def export(args):
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if digest(args.manifest) != TRAIN_MANIFEST_SHA:
        raise ValueError("wrong Train002 manifest")
    from benchmarks.b1k2026.v04_lookahead_overlay import verify_materialized
    overlay = verify_materialized(args.upstream, args.overlay)
    sys.path.insert(0, str(overlay))
    import torch
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
    from gr00t.data.types import EmbodimentTag
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    import inspect
    if any(overlay not in Path(inspect.getfile(obj)).resolve().parents
           for obj in (ShardedSingleStepDataset, Gr00tN1d7Processor)):
        raise ValueError("wrong native overlay imported")
    processor_dir = args.checkpoint if (args.checkpoint/"processor_config.json").is_file() else args.checkpoint/"processor"
    processor = Gr00tN1d7Processor.from_pretrained(processor_dir,
        local_files_only=True,
        transformers_loading_kwargs={"trust_remote_code": False, "local_files_only": True})
    processor.eval()
    if args.native.resolve() == args.qnext.resolve():
        raise ValueError("native and qnext must be separately verified inputs")
    dataset = ShardedSingleStepDataset(args.qnext, EmbodimentTag.NEW_EMBODIMENT,
        processor.modality_configs[EmbodimentTag.NEW_EMBODIMENT.value],
        video_backend=args.video_backend, allow_padding=False, decode_only_used_frames=True)
    dataset.processor = processor
    lookup = {}
    for i, row in enumerate(dataset.episode_loader.episodes_metadata):
        eid = int(row["episode_index"])
        if eid in lookup:
            raise ValueError(f"duplicate episode {eid}")
        lookup[eid] = i, int(row["length"])
    native, qnext = (load_physical(root, lookup) for root in (args.native, args.qnext))
    aligned = {k for k in native.keys() & qnext.keys()
               if native[k][1] == qnext[k][1] and abs(native[k][0]-qnext[k][0]) <= 1e-6}
    windows = pick_windows(aligned, {k:v[1] for k,v in lookup.items()},args.windows)
    args.output.mkdir(mode=0o700, parents=False, exist_ok=False)
    rows, batches = {}, []
    for episode, frame in windows:
        # Determine the exact video indices directly from native modality configuration.
        indices = {max(0,min(lookup[episode][1]-1,frame+d)) for d in dataset._video_delta_indices}
        frame_data = dataset.episode_loader.load_episode(lookup[episode][0],indices)
        if (int(frame_data.iloc[frame]["frame_index"]),int(frame_data.iloc[frame]["episode_index"])) != (frame,episode):
            raise ValueError("native loader changed episode/frame ordering")
        tensors = dict(processor.collator([dataset.get_datapoint(frame_data,frame)]))
        if "inputs" not in tensors:
            raise ValueError("collator missing native inputs")
        tensors["inputs"] = dict(tensors["inputs"])
        required = ("action", "action_mask", "v02_fk_raw", "v02_fk_valid", "v04_raw_future", "v04_future_valid")
        if any(k not in tensors["inputs"] for k in required):
            raise ValueError("native processor missing action/physical tensors; no fallback")
        future = tensors["inputs"]["v04_raw_future"]
        if tuple(future.shape) != (1,17,61) or not bool(tensors["inputs"]["v04_future_valid"][0]):
            raise ValueError("ineligible collated future")
        for offset, state in enumerate(future[0].float().tolist()):
            key = episode,frame+offset
            if state_hash(state) != qnext[key][1]:
                raise ValueError(f"collated physical observation mismatch {key}")
            rows[key] = dict(episode=key[0],frame=key[1],status="aligned",
                             qnext_raw_state_sha256=qnext[key][1])
        path = args.output / f"window_{episode}_{frame}.pt"
        torch.save(tensors, path)
        batches.append(dict(file=path.name,sha256=digest(path),episode=episode,frame=frame))
    (args.output/"alignment.json").write_text(json.dumps(dict(rows=list(rows.values())),allow_nan=False))
    (args.output/"batch-index.json").write_text(json.dumps(dict(
        manifest_sha256=TRAIN_MANIFEST_SHA,split="validation",windows=batches),allow_nan=False))


CKPT_SHA = "82d2ddc23d8da2e085100fc58dbd6c69b1726f73e6db66cd913da98153c20684"

def bootstrap(a, scratch):
    original=json.loads(a.spec.read_text())
    calibration_path=a.spec.parent/"v04_lookahead_calibration.json"
    calibration=json.loads(calibration_path.read_text())
    if calibration.get("spec")!=original or original.get("data_manifest_sha256")!=TRAIN_MANIFEST_SHA:
        raise ValueError("unmodified calibration receipt and runtime spec do not match")
    geom_source=a.spec.parent/"geometry-manifest.json"
    if digest(geom_source)!=original["geometry_reference"]["sha256"]:
        raise ValueError("wrong original geometry manifest")
    geom=json.loads(geom_source.read_text())
    for entry,name in ((geom["urdf"],"r1pro.urdf"),(geom["usd"],"r1pro.usd"),
                       (geom["evidence"]["camera_intrinsics"],"camera-intrinsics.json")):
        path=a.spec.parent/name
        if digest(path)!=entry["sha256"]:
            raise ValueError("geometry asset mismatch: "+name)
        entry["path"]=str(path)
    geom_path=scratch/"verified-remapped-geometry.json"
    geom_path.write_text(json.dumps(geom,allow_nan=False))
    relocated=dict(original, job_dir=str(scratch),
                   geometry_reference=dict(path=str(geom_path),sha256=digest(geom_path)))
    spec_path=scratch/"verified-remapped-runtime.json"
    spec_path.write_text(json.dumps(relocated,allow_nan=False))
    (scratch/"v04_lookahead_calibration.json").write_text(json.dumps(dict(calibration,spec=relocated),allow_nan=False))
    return spec_path


def measure(a):
    import torch
    from benchmarks.b1k2026.contracts import checkpoint_digest, inspect_inference_checkpoint
    from benchmarks.b1k2026 import v04_lookahead_runtime as rt
    from benchmarks.b1k2026.v04_lookahead import lookahead_loss
    from benchmarks.b1k2026.whole_body_fk_loss import fk_position_loss
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
    receipt = inspect_inference_checkpoint(a.checkpoint)
    if (receipt.get("run_id"),receipt.get("optimizer_step"),receipt.get("data_manifest_sha256")) != (
            "b1k2026__v0__v04__train002",20000,TRAIN_MANIFEST_SHA):
        raise ValueError("wrong published training identity")
    if checkpoint_digest(a.checkpoint) != CKPT_SHA:
        raise ValueError("checkpoint bytes differ")
    pinned_sources=receipt.get("adapter_source_sha256")
    bound_job=json.loads((a.spec.parent/"job.json").read_text())
    if not pinned_sources or bound_job.get("adapter_source_sha256")!=pinned_sources:
        raise ValueError("the published checkpoint and job source pins differ")
    repo=Path(__file__).resolve().parents[2]
    for rel,sha in pinned_sources.items():
        path=(repo/rel).resolve()
        if repo not in path.parents or not path.is_file() or digest(path)!=sha:
            raise ValueError("missing exact pinned training adapter source: "+rel)
    runtime=rt.initialize(bootstrap(a,a.output.parent),torch.device("cpu"))
    if runtime["weight"] is None or runtime["spec"]["data_manifest_sha256"]!=TRAIN_MANIFEST_SHA:
        raise ValueError("missing exact calibration")
    spec=runtime["spec"]
    model, loading=Gr00tN1d7.from_pretrained(str(a.checkpoint),local_files_only=True,
        output_loading_info=True,transformers_loading_kwargs={"trust_remote_code":False,"local_files_only":True})
    if any(loading.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
        raise ValueError("incomplete model load")
    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    model.action_head.training=True
    model.action_head.state_dropout_prob=0.
    final=model.action_head.action_decoder.layer2
    for p in (final.W,final.b):p.requires_grad_(True)
    rows=[]
    for entry in json.loads((a.output/"batch-index.json").read_text())["windows"]:
        path=a.output/entry["file"]
        if digest(path)!=entry["sha256"]:
            raise ValueError("prepared batch mutated")
        batch=torch.load(path,map_location="cpu",weights_only=True)
        calls=[]
        old=rt.training_loss
        def capture(native,pred,noisy,clean,t,mask,aux):
            calls.append((native,pred,noisy,clean,t,mask,aux))
            return native
        try:
            rt.training_loss=capture
            with torch.random.fork_rng(devices=[]),torch.enable_grad():
                torch.random.default_generator.manual_seed(42)
                model(inputs=batch["inputs"])
        finally:
            rt.training_loss=old
        if len(calls)!=1:
            raise ValueError("did not observe exact native action loss")
        fm,pred,noisy,clean,t,mask,aux=calls[0]
        raw,valid=aux["v02_fk_raw"],aux["v02_fk_valid"]
        future,fvalid=aux["v04_raw_future"],aux["v04_future_valid"]
        if pred.shape[0]!=1 or mask[:,16:].bool().any() or mask[...,23:].bool().any():
            raise ValueError("native mask changed")
        n,c,m=(x[:,:16,:23] for x in (noisy,clean,mask))
        def terms(x):
            p=x[:,:16,:23]
            fk=fk_position_loss(fk=runtime["fk"],prediction=p,noisy=n,clean=c,tau_data=t,
                action_mask=m,raw_state=raw,step_valid=valid,
                decode_physical=lambda z:runtime["decoder"](z,raw),horizon=8,reference_m=1.)
            lp,details=lookahead_loss(robot=runtime["robot"],decoder=runtime["decoder"],prediction=p,
                noisy=n,tau_data=t,action_mask=m,raw_state=raw,step_valid=valid,raw_future=future,
                future_valid=fvalid,horizon=8,lookahead=8,generator=torch.Generator().manual_seed(42),
                velocity_tolerance=spec["velocity_tolerance"])
            if details["eligible"]!=1:
                raise ValueError("not an eligible 17-state window")
            return fk,lp
        fk,lp=terms(pred)
        result={}
        gradients={}
        for k,loss,w in (("fm",fm,1.),("fk",fk,spec["fk_weight"]),("lp",lp,runtime["weight"])):
            gs=torch.autograd.grad(loss,(pred,final.W,final.b),retain_graph=True)
            if not all(g.isfinite().all() for g in gs):
                raise ValueError("nonfinite gradient")
            gradients[k]=tuple(g.detach().float()*w for g in gs)
            result[k]=dict(loss=float(loss.detach()),weight=w,gradient_norms=[float(g.detach().float().norm()) for g in gs])
            if k=="fm":continue
            direction=torch.randn(pred.shape,generator=torch.Generator().manual_seed(43))*mask.detach().float()
            direction/=direction.norm().clamp_min(1e-12)
            center=float(loss.detach())
            with torch.no_grad():
                result[k]["directional_autograd"]=float((gs[0].float()*direction).sum())
                result[k]["output_finite_difference"]=[]
                for h in (.01,.003,.001):
                    index=int(k=="lp")
                    plus=float(terms(pred.detach().float()+h*direction)[index])
                    minus=float(terms(pred.detach().float()-h*direction)[index])
                    result[k]["output_finite_difference"].append(
                        dict(step=h,central=(plus-minus)/(2*h),right=(plus-center)/h,left=(center-minus)/h))
        def cosine(g1,g2):
            a1,a2=g1.norm(),g2.norm()
            if not bool((a1>0)&(a2>0)):
                return None
            return float((g1/a1*g2/a2).sum().clamp(-1.,1.))
        aligned_gradient=dict(
            lp_vs_fk=[cosine(lp,fk) for lp,fk in zip(gradients["lp"],gradients["fk"])],
            lp_vs_base=[cosine(lp,fm+fk) for lp,fm,fk in zip(gradients["lp"],gradients["fm"],gradients["fk"])])
        rows.append(dict(episode=entry["episode"],frame=entry["frame"],stage=None,terms=result,
                         weighted_gradient_cosine=aligned_gradient))
    if len(rows)!=a.windows:
        raise ValueError("fewer genuine windows than requested")
    return dict(window_count=len(rows),checkpoint_sha256=CKPT_SHA,manifest_sha256=TRAIN_MANIFEST_SHA,
        gradient_norm_order=["action_output","action_decoder.layer2.W","action_decoder.layer2.b"],
        stage_certified=False,training=False,metric="offline_gradient_diagnostic",rows=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows",type=int,choices=(1,24),required=True)
    count=p.parse_args().windows
    root=Path("/inputs")
    target=Path(os.environ["MEMORY_VLA_RESULT_DIR"])/"train002_gradient_audit.json"
    with tempfile.TemporaryDirectory(prefix="train002-gradient-") as scratch:
        a=SimpleNamespace(windows=count,video_backend="torchcodec",output=Path(scratch)/"private",
            checkpoint=root/"train002/checkpoint",manifest=root/"train002/manifest.json",
            native=root/"task40/native",qnext=root/"task40/qnext",spec=root/"train002/spec.json",
            upstream=root/"gr00t/upstream",overlay=root/"gr00t/overlay")
        export(a)
        result=measure(a)
        with target.open("x",encoding="utf-8") as f:
            json.dump(result,f,allow_nan=False,indent=2)

if __name__=="__main__":
    main()
