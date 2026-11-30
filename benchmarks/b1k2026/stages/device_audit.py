"""Verify a relocated native split against the original Task40 audit.

Run verify on the target host with its native Python. Publish the returned
receipt on the workbench host; it is a data-preview receipt, never an execution
capability. Do not rewrite the original registry or its provenance.
"""
import argparse
import hashlib
import json
from pathlib import Path
from .registry import StageRegistry
from .catalog import preview_from_audit


def sha(path):
    from benchmarks.b1k2026.data.manifest import digest
    return digest(Path(path))


def verify_device(registry_path,audit_path,manifest_path,native_report_path,device):
    import numpy as np
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    from benchmarks.b1k2026.data.manifest import verify_manifest
    payload=json.loads(Path(registry_path).read_text())
    registry=StageRegistry(payload)
    audit=json.loads(Path(audit_path).read_text())
    report=json.loads(Path(native_report_path).read_text())
    manifest=verify_manifest(manifest_path)
    manifest_sha=sha(manifest_path)
    if (audit["summary"]["registry_sha256"]!=registry.sha256 or
            report["registry_sha256"]!=registry.sha256 or
            report["data_manifest_sha256"]!=manifest_sha or
            report["upstream_revision"]!=manifest["upstream_revision"] or
            report["cpu_native_sharding_verified"] is not True or
            report["execution_verified"] is not False):
        raise ValueError("native report identity mismatch")
    offsets=report["action_offsets"]
    if offsets!=list(range(16)):
        raise ValueError("unexpected native action offsets")
    root=Path(__file__).resolve().parents[3]
    for name in ("benchmarks/b1k2026/training/stage_sampling.py",
                 "benchmarks/b1k2026/stages/planning.py",
                 "benchmarks/b1k2026/stages/registry.py",
                 "benchmarks/b1k2026/training/sampling.py"):
        if report["source_sha256"].get(name)!=sha(root/name):
            raise ValueError("native audit source changed: "+name)
    checks={r["source_episode_id"]:r for r in audit["episode_checks"]}
    episodes={r["source_episode_id"]:r for r in payload["episodes"]}
    if set(checks)!=set(episodes) or len(checks)!=len(audit["episode_checks"]):
        raise ValueError("incomplete original audit")
    splits={}
    videos={}
    for name in ("train","validation"):
        view=manifest["views"][name]
        if view["tasks"]!=[registry.task_id] or report["splits"][name]["full_task_order_shards_rng_exact"] is not True:
            raise ValueError("native split task or full path mismatch")
        if report["splits"][name]["episodes"]!=len(view["episodes"]):
            raise ValueError("native episode count mismatch")
        tables={}
        for relative in sorted(view["files"]):
            if not relative.startswith("data/") or not relative.endswith(".parquet"):
                continue
            table=pq.read_table(Path(view["path"])/relative,columns=["episode_index","frame_index","timestamp","action"])
            for eid in set(table["episode_index"].to_pylist()):
                if eid in tables:
                    raise ValueError("episode spans multiple files; explicit audit required")
                tables[eid]=table.filter(pc.equal(table["episode_index"],eid))
        if set(tables)!=set(view["episodes"]):
            raise ValueError("target physical split mismatch")
        rows=[]
        for eid in view["episodes"]:
            ep=episodes[eid]
            length=registry.lengths[eid]
            table=tables[eid]
            if ep["split"]!=name or len(table)!=length or table["frame_index"].to_pylist()!=list(range(length)):
                raise ValueError(f"target split/frame mismatch: {eid}")
            ts=np.asarray(table["timestamp"].to_pylist(),dtype=np.float64)
            if not np.isfinite(ts).all() or np.max(np.abs(ts-np.arange(length)/30))>1e-5:
                raise ValueError(f"target timestamp mismatch: {eid}")
            actions=np.asarray(table["action"].to_pylist(),dtype="<f4")
            if hashlib.sha256(actions.tobytes()).hexdigest()!=checks[eid]["action_sha256"]:
                raise ValueError(f"target action digest mismatch: {eid}")
            rows.append(dict(source_episode_id=eid,length=length,valid_length=max(0,length-15)))
        spans={row["episode_index"]:row["cameras"] for row in view["video_spans"]}
        if set(spans)!=set(view["episodes"]):
            raise ValueError("target video span coverage mismatch")
        for eid in view["episodes"]:
            if set(spans[eid])!=set(episodes[eid]["video_spans"]):
                raise ValueError("target camera mismatch")
            for camera,original in episodes[eid]["video_spans"].items():
                actual=spans[eid][camera]
                if (abs(float(actual["from_timestamp"])-original["start_seconds"])>1e-6 or
                    abs(float(actual["to_timestamp"])-original["end_seconds"])>1e-6):
                    raise ValueError("target video span mismatch")
                relative=original["path"]
                if relative not in view["videos"]:
                    raise ValueError("target video path mismatch")
                info=json.loads((Path(view["path"])/"meta/info.json").read_text())
                native_relative=info["video_path"].format(video_key=camera,
                    chunk_index=actual["chunk_index"],file_index=actual["file_index"])
                if native_relative!=relative:
                    raise ValueError("target video index mismatch")
        for relative,path in view["videos"].items():
            key=(relative,path)
            if key not in videos:
                videos[key]=sha(path)
            if videos[key]!=audit["video_files"][relative]["sha256"]:
                raise ValueError("target video digest mismatch")
        splits[name]=rows
    receipt=dict(schema_version=1,task_id=registry.task_id,device=device,
        registry_sha256=registry.sha256,data_manifest_sha256=manifest_sha,
        action_offsets=offsets,splits=splits,audit_sha256=sha(audit_path),
        native_report_sha256=sha(native_report_path),provenance="target_device_native_cpu_and_raw_action_video_audit",
        execution_verified=False)
    validate_counts(registry,audit,report,receipt)
    return receipt


def validate_counts(registry,audit,report,receipt):
    for name,split in report["splits"].items():
        cases=split["cases"]
        expected={(tuple([s]),stride) for s in registry.ids for stride in (1,2,4,8)}
        actual={(tuple(c["stage_ids"]),c["stride"]) for c in cases}
        if not expected<=actual or len(actual)!=len(cases):
            raise ValueError("missing or duplicate native sampling cases")
        for case in cases:
            count=preview_from_audit(registry,case["stage_ids"],receipt,receipt["device"],case["stride"])["splits"][name]["effective_anchors"]
            if count!=case["effective_anchors"]:
                raise ValueError("native target preview count mismatch")
    for stage in audit["summary"]["stages"]:
        p=preview_from_audit(registry,[stage["stage_id"]],receipt,receipt["device"],1)
        for name in ("train","validation"):
            if p["splits"][name]["effective_anchors"]!=stage[name]["windows"]:
                raise ValueError("original annotation count mismatch")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("registry","audit","manifest","native-report","output"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--device",choices=("a100","local","a6000"),required=True)
    a=p.parse_args()
    receipt=verify_device(a.registry,a.audit,a.manifest,a.native_report,a.device)
    with Path(a.output).open("x",encoding="utf-8") as stream:
        json.dump(receipt,stream,ensure_ascii=False,indent=2)
    print(json.dumps(dict(output=a.output,execution_verified=False)))


if __name__=="__main__":
    main()
