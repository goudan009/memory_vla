"""Plan native source acquisitions, not derived training data.

Selection is fixed before physics results; the original registry's split is
never changed. Reuses the existing native readback/certification worker.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from benchmarks.b1k2026.stages.registry import StageRegistry

MODE = "control_scope_source"
GRASP = "task040_1967bff4ce71"


def registry_rows(payload):
    registry = StageRegistry(payload)
    if registry.task_id != 40 or GRASP not in registry.ids:
        raise ValueError("Task040 grasp registry required")
    by_split = {"train": [], "validation": []}
    for ep in payload["episodes"]:
        eid, split = ep["source_episode_id"], ep.get("split")
        if split not in by_split:
            raise ValueError("unknown original episode split")
        raw = ep["raw_hdf5"]
        if (not isinstance(raw["path"],str) or not Path(raw["path"]).is_absolute()
                or not re.fullmatch(r"[0-9a-f]{64}",raw["sha256"])
                or not re.fullmatch(r"demo_\d+",raw["group"])):
            raise ValueError("invalid audited raw source identity")
        occurrences = [o for o in ep["occurrences"] if o["stage_id"] == GRASP]
        if len(occurrences) != 1:
            continue
        by_split[split].append(dict(episode=eid,raw=raw,occurrence=occurrences[0],
                                    split=split,task_instance_id=ep["task_instance_id"]))
    a,b=({r["task_instance_id"] for r in by_split[k]} for k in ("train","validation"))
    if a & b:
        raise ValueError("source scene split overlap")
    return registry,by_split


def source_row(root, episode, split, *, verify_raw=True):
    from .manifest import digest
    path=Path(root)/"outputs/b1k2026_stage_registry/task040.json"
    _,rows=registry_rows(json.loads(path.read_text()))
    if type(episode) is not int or split not in rows:
        raise ValueError("explicit original source episode and split required")
    matches=[r for r in rows[split] if r["episode"]==episode]
    if len(matches)!=1:
        raise ValueError("source absent from requested original split or grasp stage")
    row=matches[0]
    if verify_raw and digest(row["raw"]["path"])!=row["raw"]["sha256"]:
        raise ValueError("audited raw source changed")
    return {k:row[k] for k in ("episode","raw","occurrence","split")}


def batch_plan(root, train_count=4, validation_count=2, seed=42):
    if any(type(n) is not int or not 1<=n<=50 for n in (train_count,validation_count)):
        raise ValueError("bounded source budgets required for both splits")
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError("invalid deterministic selection seed")
    path=Path(root)/"outputs/b1k2026_stage_registry/task040.json"
    registry,rows=registry_rows(json.loads(path.read_text()))
    scan_path=Path(root)/"outputs/b1k2026_control_scope/task040-scan-v001.json"
    scan=json.loads(scan_path.read_text())
    if (scan.get("registry_sha256")!=registry.sha256 or scan.get("task_id")!=40
            or scan.get("training_ready") is not False):
        raise ValueError("original data scan/registry identity changed")
    chosen=[]
    for split,count in (("train",train_count),("validation",validation_count)):
        # Exclude the already-certified development source, not failed cases.
        ordered=sorted((r for r in rows[split] if r["episode"]!=8000),
            key=lambda r:hashlib.sha256(f"{seed}:{split}:{r['episode']}".encode()).hexdigest())
        distinct,repeat,seen=[],[],set()
        for r in ordered:
            instance=r["task_instance_id"]
            (repeat if instance in seen else distinct).append(r)
            seen.add(instance)
        if len(ordered)<count:
            raise ValueError("insufficient registered source episodes")
        for r in (distinct+repeat)[:count]:
            chosen.append(dict(episode=r["episode"],split=split,task_instance_id=r["task_instance_id"],
                stage_id=GRASP,occurrence_id=r["occurrence"]["occurrence_id"],
                start=r["occurrence"]["start"],end=r["occurrence"]["end"],
                raw_sha256=r["raw"]["sha256"],status="awaiting_native_source",
                request=dict(kind="b1k2026_stage_restore",mode=MODE,episode=r["episode"],
                             split=split,seed=42,notes="Control-scope batch original expert source")))
    plan=dict(schema="control-scope-source-plan-v1",task_id=40,scope="right_only",
        registry_sha256=registry.sha256,manifest_sha256=scan["manifest_sha256"],
        selection_seed=seed,source_count=len(chosen),sources=chosen,training_ready=False,
        execution_verified=False,limitations=["source plan only; no physical validity claim",
            "validation sources never become training examples","GPU assigned only at native job preview"])
    return dict(plan,plan_sha256=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(",",":")).encode()).hexdigest())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--project",type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument("--train",type=int,default=4)
    p.add_argument("--validation",type=int,default=2)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    plan=batch_plan(a.project,a.train,a.validation,a.seed)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as f:json.dump(plan,f,ensure_ascii=False,indent=2)
    print(json.dumps(plan,ensure_ascii=False))


if __name__=="__main__":main()
