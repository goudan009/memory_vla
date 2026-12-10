"""Summarize native L2 journals without reading image bytes into reports.

Usage: python -m benchmarks.b1k2026.evaluation.l2_checkpoint_audit
  --entry LABEL PATH_TO_NATIVE_JOURNAL [--entry LABEL PATH ...]
  --target bag --output PATH
Pairing metadata (seed/state_ref) must be read from the corresponding
evaluation, not inferred from the unit identifier. Pass --identities JSON
mapping labels to verified evaluation identity dictionaries when available.
"""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def target_evidence(sample, target):
    evidence = sample.get("target_masks") or {}
    if "candidates" in evidence:
        return evidence["candidates"].get(target) or {}
    return evidence


def measure(sample, target):
    capture = sample.get("capture") or {}
    evidence = target_evidence(sample, target)
    cameras = {c["name"]: c for c in capture.get("cameras", [])}
    for layer in capture.get("attention", []):
        for amap in layer.get("maps", []):
            name = amap.get("name")
            cam = cameras.get(name)
            if not cam:
                continue
            rows, cols = cam.get("rows"), cam.get("cols")
            w = amap.get("weights")
            if not isinstance(rows, int) or not isinstance(cols, int) or min(rows, cols) < 1:
                continue
            if not isinstance(w, list) or len(w) != rows*cols or not all(number(x) and x >= 0 for x in w):
                continue
            mass = sum(w)
            squares = sum(x*x for x in w)
            edge = [x for i,x in enumerate(w) if rows>2 and cols>2 and (i%cols in (0,cols-1) or i//cols in (0,rows-1))]
            mask = (evidence.get("cameras") or {}).get(cam.get("wire_key") or name)
            coverage = (mask or {}).get("token_target_coverage")
            metric = next((m for m in evidence.get("metrics", []) if m.get("camera")==name and m.get("layer")==layer.get("layer")), None)
            aligned = bool((mask or {}).get("alignment")) and isinstance(coverage,list) and len(coverage)==len(w) and all(number(x) and 0<=x<=1 for x in coverage)
            area = sum(coverage)/len(w) if aligned else None
            status = "missing_mask" if mask is None else "unaligned" if not aligned else "missing_metric" if metric is None else "not_visible" if metric.get("target_visible") is not True else "no_visual_mass" if mass<=1e-8 else "zero_target_area" if not area else "valid"
            target_mass = sum(x*y for x,y in zip(w,coverage)) if status=="valid" else None
            enrichment = target_mass/mass/area if target_mass is not None else None
            yield dict(layer=layer.get("layer"), camera=name, query_count=layer.get("query_count"),
                       target=evidence.get("target_key") or evidence.get("target"),
                       mass=mass, spread=mass*mass/(len(w)*squares) if mass>1e-8 and squares>0 else None,
                       edge_enrichment=sum(edge)/mass/(len(edge)/len(w)) if mass>1e-8 and edge else None,
                       target_area=area, target_mass=target_mass, enrichment=enrichment, status=status)


def summarize(journal, target, identity=None):
    capture = journal.get("native_capture", journal)
    jid = capture.get("identity") or {}
    identity = dict(identity or {})
    for key in ("checkpoint_sha256","unit_id","trace_sha256","attempt_index"):
        if key in jid and key in identity and jid[key] != identity[key]:
            raise ValueError(f"identity mismatch: {key}")
    # Journal identity is retained as evidence; state_ref/seed only from
    # evaluation metadata unless the journal genuinely includes them.
    identity = {**jid, **identity}
    samples = sorted(capture.get("samples", []),key=lambda x:x.get("control_tick",-1))
    groups=defaultdict(list)
    first=None
    for sample in samples:
        measured=list(measure(sample,target))
        tick=sample.get("control_tick")
        for row in measured:
            groups[(row["layer"],row["camera"],row["target"])].append(row)
        if tick==0 and first is None:
            first={"tick":0,"observation_sha256":sample.get("observation_sha256"),
                   "request_id":sample.get("request_id"),"metrics":measured}
    def med(records,key):
        a=[r[key] for r in records if number(r.get(key))]
        return median(a) if a else None
    stats=[]
    for (layer,camera,target_id),records in sorted(groups.items(),key=lambda kv: str(kv[0])):
        counts=defaultdict(int)
        for row in records:
            counts[row["status"]]+=1
        stats.append(dict(layer=layer,camera=camera,target=target_id,samples=len(records),
                          effective_n=counts.get("valid",0),status_counts=dict(counts),
                          **{k+"_median":med(records,k) for k in ("mass","spread","edge_enrichment","target_area","enrichment")}))
    return dict(identity=identity,samples=len(samples),first_decision=first,statistics=stats,
                vlm_recorded=any(str(x["layer"]).startswith("language.") for x in stats),
                geometry_status="requires_verified_same_frame_calibration_and_target_feature")


def compare(items):
    pairs=[]
    for i,a in enumerate(items):
        for b in items[i+1:]:
            x,y=a["identity"],b["identity"]
            same_state=bool(x.get("state_ref")) and x["state_ref"]==y.get("state_ref")
            same_seed=number(x.get("seed")) and x["seed"]==y.get("seed")
            f,g=a.get("first_decision") or {},b.get("first_decision") or {}
            same_obs=bool(f.get("observation_sha256")) and f["observation_sha256"]==g.get("observation_sha256")
            pairs.append(dict(a=a["label"],b=b["label"],same_state=same_state,same_seed=same_seed,
                              same_observation=same_obs,strict_first_decision=same_state and same_seed and same_obs))
    return pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--entry",nargs=2,action="append",required=True,metavar=("LABEL","JOURNAL"))
    p.add_argument("--identities",type=Path)
    p.add_argument("--target",default="bag")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    identities=json.loads(a.identities.read_text()) if a.identities else {}
    items=[]
    for label,path in a.entry:
        path=Path(path)
        if not path.is_file():
            items.append(dict(label=label,source=str(path),identity=identities.get(label,{}),status="missing_journal",samples=0,first_decision=None,statistics=[]))
            continue
        raw=path.read_bytes()
        summary=summarize(json.loads(raw),a.target,identities.get(label))
        items.append(dict(label=label,source=str(path),source_sha256=hashlib.sha256(raw).hexdigest(),status="available",**summary))
    report=dict(schema="l2-checkpoint-audit-v1",target=a.target,checkpoints=items,pairs=compare(items),
                interpretation="Only same observed input is a strict first-decision pair. Later trajectories are descriptive; attention is not causal attribution.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
