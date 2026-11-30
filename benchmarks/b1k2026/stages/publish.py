"""Publish the verified task audit into the read-only workbench catalog.

Run on the workbench host with existing registered resources. No training,
downloads or simulator launch. An audit is not a capability receipt.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from .registry import StageRegistry
from .catalog import preview_from_audit


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_catalog(registry_path, audit_path, manifest_path, *, device):
    registry_path,audit_path,manifest_path=map(Path,(registry_path,audit_path,manifest_path))
    payload=json.loads(registry_path.read_text())
    registry=StageRegistry(payload)
    provenance=payload["provenance"]
    audit=json.loads(audit_path.read_text())
    summary=audit["summary"]
    manifest=json.loads(manifest_path.read_text())
    manifest_sha=_sha(manifest_path)
    if (summary["registry_sha256"]!=registry.sha256 or
            summary["task_id"]!=registry.task_id or
            provenance["split_manifest_sha256"]!=manifest_sha):
        raise ValueError("registry/audit/native manifest identity mismatch")
    if manifest.get("benchmark")!="b1k2026" or manifest.get("schema")!="native-v3-split-v1":
        raise ValueError("native split manifest required")
    if provenance["mapping"]!="raw_frame_identity_no_crop_no_rescale":
        raise ValueError("unverified coordinate mapping")
    if summary["episodes"]!=len(registry.episodes) or summary["hdf5_action_matches"]!=len(registry.episodes):
        raise ValueError("incomplete raw episode audit")
    offsets=summary["window_policy"]["action_offsets"]
    if offsets!=list(range(16)):
        raise ValueError("expected audited native horizon 16")
    checks={r["source_episode_id"]:r for r in audit["episode_checks"]}
    if len(checks)!=len(audit["episode_checks"]) or set(checks)!=set(registry.episodes):
        raise ValueError("episode audit coverage mismatch")
    by_id={r["source_episode_id"]:r for r in payload["episodes"]}
    splits={}
    for name in ("train","validation"):
        view=manifest["views"][name]
        if view["tasks"]!=[registry.task_id]:
            raise ValueError("native view task mismatch")
        rows=[]
        for eid in view["episodes"]:
            ep=by_id[eid]
            length=registry.lengths[eid]
            if ep["split"]!=name or checks[eid]["frames"]!=length:
                raise ValueError("native audit split or length mismatch")
            rows.append(dict(source_episode_id=eid,length=length,valid_length=max(0,length-15)))
        splits[name]=rows
    sampling=dict(schema_version=1,task_id=registry.task_id,device=device,
        registry_sha256=registry.sha256,data_manifest_sha256=manifest_sha,
        action_offsets=offsets,splits=splits,
        audit_sha256=_sha(audit_path),provenance="audited_native_horizon_not_execution_receipt")
    # Recompute every stage's count independently and compare to the real audit.
    for stage in summary["stages"]:
        p=preview_from_audit(registry,[stage["stage_id"]],sampling,device,1)
        for name in splits:
            if p["splits"][name]["effective_anchors"]!=stage[name]["windows"]:
                raise ValueError("audit sampling count mismatch")
    return payload,sampling


def publish(registry_path,audit_path,manifest_path,destination,*,device,write=False):
    payload,sampling=build_catalog(registry_path,audit_path,manifest_path,device=device)
    root=Path(destination).resolve()
    task=payload["task_id"]
    values={f"task{task:03d}.json":payload,f"task{task:03d}.{device}.sampling.json":sampling}
    for name,value in values.items():
        target=root/name
        if target.is_symlink():
            raise ValueError("catalog destination cannot be a symlink")
        if target.exists() and json.loads(target.read_text())!=value:
            raise ValueError(f"refusing to overwrite different catalog artifact: {name}")
    if write:
        if not root.is_dir():
            raise ValueError("allocate catalog directory through workbench resource management first")
        for name,value in values.items():
            target=root/name
            if target.exists():
                continue
            fd,tmp=tempfile.mkstemp(dir=root,prefix=".stage-publish-")
            try:
                with os.fdopen(fd,"w",encoding="utf-8") as stream:
                    json.dump(value,stream,ensure_ascii=False,allow_nan=False)
                # Atomic no-clobber publish, even if another process races.
                os.link(tmp,target)
            finally:
                os.unlink(tmp)
    return dict(state="published" if write else "preview",registry_sha256=sampling["registry_sha256"],
                data_manifest_sha256=sampling["data_manifest_sha256"],files=[str(root/n) for n in values],
                execution_verified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("registry","audit","manifest","destination"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--device",choices=("a100","local","a6000"),required=True)
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    print(json.dumps(publish(a.registry,a.audit,a.manifest,a.destination,device=a.device,write=a.write),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
