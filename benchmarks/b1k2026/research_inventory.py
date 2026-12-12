"""Reviewed baseline organization, not deletion authorization.

Exact run IDs are intentionally recorded; missing records stay unclassified.
Archive candidate means keep metadata, videos, metrics and identity, and review
dependencies before any physical transfer/deletion. Never alter live jobs.
"""
from pathlib import Path
import re

BASELINE = {
    "train001":("historical","首轮N1.7全任务基线；两A100 Batch64，6k",()),
    "train002":("historical","低学习率1e-5；四A100 Batch64，6k",()),
    "train004":("historical","固定1e-5与Cosine调度对照，6k",()),
    "train005":("historical","Stride8采样覆盖及阶段评估对照，6k",()),
    "train006":("stage_control","开门专项；12k及学习率修正阶段",(12000,)),
    "train007":("stage_control","末技能/开机专项；12k",(12000,)),
    "train008":("paired_control","抓袋专项；V0.1几何残差配对",(12000,20000)),
    "train009":("core_baseline","原全任务随机采样、旧相对动作基线",(20000,)),
    "train010":("core_baseline","绝对关节动作；6k原始训练、追加至20k",(6000,20000)),
    "train011":("core_baseline","相对Q01/Q99、无FK；V0.3原配方对照",(20000,)),
    "train012":("core_baseline","实测qnext动作标签、相对Q01/Q99、无FK；V0.2 Train001配对",(10000,15000,20000)),
}

def checkpoint_purpose(run_id,path,step):
    if not isinstance(run_id,str):
        return {}
    match=re.fullmatch(r"b1k2026__v0__v00__(train\d{3,})",run_id)
    if not match or match[1] not in BASELINE:
        return {}
    group,purpose,keep=BASELINE[match[1]]
    phase="continuation" if "continuations" in Path(path).parts else "base"
    # For Train006, preserve both distinct 12k lineages for review.
    retain=step in keep and (phase=="base" or match[1]=="train006")
    return {"purpose":purpose,"research_group":group,
            "retention":"keep" if retain else "archive_candidate",
            "recommended":retain and group in ("core_baseline","paired_control"),
            "cleanup_authorized":False}

def organize_baselines(training,evaluations,weights):
    groups={}
    for job in training:
        run=job.get("id","")
        match=re.fullmatch(r"b1k2026__v0__v00__(train\d{3,})(?:__(.*))?",run)
        if not match:
            continue
        key=match[1]
        group,purpose,keep=BASELINE.get(key,("unclassified","需核对实际训练配方",()))
        row=groups.setdefault(key,{"run":key,"group":group,"purpose":purpose,"keep_steps":list(keep),
                                    "training":[],"evaluations":[],"checkpoints":[]})
        row["training"].append({k:job.get(k) for k in ("id","state","progress","notes")})
    def match_path(path):
        if not isinstance(path,str):
            return None
        match=re.search(r"/Output/B1k2026/v0/v00/(train\d{3,})/",path)
        return groups.get(match[1]) if match else None
    for job in evaluations:
        row=match_path(job.get("checkpoint"))
        if row is not None:
            row["evaluations"].append({k:job.get(k) for k in ("id","state","checkpoint","notes")})
    for point in weights:
        row=match_path(point.get("path"))
        if row is not None:
            p={k:point.get(k) for k in ("path","run_id","optimizer_step","checkpoint_sha256")}
            p.update(checkpoint_purpose(p["run_id"],p["path"],p["optimizer_step"]))
            p["known_evaluation_references"]=[e["id"] for e in row["evaluations"] if e.get("checkpoint")==p["path"]]
            row["checkpoints"].append(p)
    return {"runs":list(groups.values()),"cleanup_authorized":False,
            "note":"Classification is a retention recommendation; exact dependency and storage preview required before physical cleanup. Preserve evaluation evidence."}
