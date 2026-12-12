"""Release only empty or provably never-started canonical native training slots.

Historical trained runs are deliberately not renumbered. Uses existing dispatch
lock and retains metadata/queue evidence in a persistent project archive.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re

from benchmarks.b1k2026.identity import parse_run_id, run_id
from benchmarks.b1k2026.artifact_paths import run_directory, find_run_directory


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def read_object(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("unsafe or missing metadata: "+str(path))
    data=json.loads(path.read_text())
    if not isinstance(data,dict):
        raise ValueError("invalid metadata object")
    return data


def inspect_slot(manager, run):
    ident=parse_run_id(run)
    if ident["preflight_id"] or run!=run_id(ident["train_number"],ident["model_version"]):
        raise ValueError("exact parent training identity required")
    project=manager.experiment_root
    target=run_directory(project,run)
    if not target.parent.is_dir() or target.parent.resolve()!=target.parent or target.is_symlink():
        raise ValueError("unsafe canonical training path")
    if not target.is_dir():
        raise ValueError("slot directory absent; inspect previous cleanup receipt")
    entries=sorted(target.iterdir())
    metadata={}
    state="empty"
    if entries:
        allowed={"job.json","run.json","data_manifest.json","status.json",".workbench-hidden.json"}
        if any(p.name not in allowed or p.is_symlink() or not p.is_file() for p in entries):
            raise ValueError("slot has worker evidence, weights or other artifacts; use historical cleanup")
        job=read_object(target/"job.json")
        info=read_object(target/"run.json")
        status=read_object(target/"status.json")
        if job.get("run_id")!=run or info.get("run_id")!=run:
            raise ValueError("training metadata identity mismatch")
        if status.get("state") not in ("cancelled","failed") or type(status.get("step")) is not int or status["step"]!=0 or status.get("pid"):
            raise ValueError("not a proven never-started terminal slot")
        state=status["state"]
        metadata={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in entries}
    try:
        other=find_run_directory(project,manager.training,run)
    except FileNotFoundError:
        other=None
    if other is not None and other!=target:
        raise ValueError("run also exists at a different artifact path")
    for p in target.parent.glob("preflight_evidence/"+run+"__preflight*.json"):
        raise ValueError("historical preflight evidence reserves this number")
    queue=manager.queue_root/"queues"/run
    # A child preflight's independent queue or legacy output is not an empty slot.
    if any(queue.parent.glob(run+"__preflight*")) or any(manager.training.glob(run+"__preflight*")):
        raise ValueError("child preflight queue or legacy artifact requires reconciliation")
    bindings=project/"outputs/workbench_agent_bindings"
    binding_hashes={}
    for p in sorted([*bindings.glob(run+".json"),*bindings.glob(run+"__preflight*.json")]):
        record=read_object(p)
        if record.get("run_id")!=p.stem:
            raise ValueError("remote binding identity mismatch")
        if p.stem==run and state=="empty" and record.get("status")!="submission_pending":
            raise ValueError("historical formal binding reserves the number")
        binding_hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    queue_files={}
    if queue.exists():
        if queue.is_symlink() or not queue.is_dir():
            raise ValueError("unsafe queue record")
        q=manager._queue_state(run)
        if not q or q.get("supervisor_alive") or q.get("status",q.get("state")) not in ("cancelled","failed","complete","completed","stopped"):
            raise ValueError("queue not confirmed terminal")
        if any(p.is_symlink() or not p.is_file() for p in queue.iterdir()):
            raise ValueError("unexpected queue artifacts")
        queue_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in queue.iterdir()}
    # Continuation ordinals and dependent native jobs must retain their IDs.
    for version in ("v00","v01","v02","v03"):
        base=project/"Output/B1k2026/v0"/version
        markers=[*base.glob("train*/job.json"),*base.glob("train*/preflight*/job.json"),*base.glob("train*/continuations/*/job.json")]
        for marker in markers:
            if marker.parent==target:
                continue
            record=read_object(marker)
            if (record.get("run_id")==run or
                run in (record.get("request",{}).get("depends_on") or []) or
                (version==ident["model_version"] and record.get("experiment_training_number")==ident["train_number"])):
                raise ValueError("identity retained by "+str(marker))
    # Verify that no owned process references the exact directory or queue.
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid():
            continue
        try:
            if (proc/"status").stat().st_uid!=os.getuid():
                continue
            cmd=(proc/"cmdline").read_bytes().replace(b"\\0",b" ")
            if str(target).encode()+b"/" in cmd or str(queue).encode()+b"/" in cmd:
                raise ValueError("live process references slot: "+proc.name)
            for fd in (proc/"fd").iterdir():
                try:
                    opened=fd.resolve(strict=True)
                except (FileNotFoundError,PermissionError,ProcessLookupError):
                    continue
                if opened==target or target in opened.parents or opened==queue or queue in opened.parents:
                    raise ValueError("live process has slot open: "+proc.name)
        except (FileNotFoundError,PermissionError,ProcessLookupError):
            continue
    plan={"run":run,"output":str(target),"slot_state":state,"metadata_sha256":metadata,
          "queue":str(queue),"queue_sha256":queue_files,"queue_exists":queue.exists(),
          "remote_binding_sha256":binding_hashes}
    return {**plan,"expected_cleanup_digest":digest(plan),"state":"preview"}


def release(manager, request):
    if set(request)-{"run","preview","expected_cleanup_digest"} or type(request.get("preview")) is not bool:
        raise ValueError("explicit slot preview or confirmation required")
    run=request["run"]
    with manager.lock, manager._dispatch_lock():
        plan=inspect_slot(manager,run)
        if request["preview"]:
            return plan
        if request.get("expected_cleanup_digest")!=plan["expected_cleanup_digest"]:
            raise ValueError("slot cleanup preview changed")
        target=Path(plan["output"])
        queue=Path(plan["queue"])
        archive=manager.experiment_root/"outputs/b1k2026_slot_release"/(run+"-"+plan["expected_cleanup_digest"][:16])
        if archive.exists() or archive.parent.is_symlink():
            raise ValueError("existing release archive; inspect before replay")
        archive.mkdir(parents=True)
        (archive/"plan.json").write_text(json.dumps(plan,indent=2))
        if plan["queue_exists"]:
            # Queue may live on a different disk; preserve its exact tiny
            # metadata before unlinking, never move a live supervisor.
            qarchive=archive/"queue"
            qarchive.mkdir()
            for name,sha in plan["queue_sha256"].items():
                raw=(queue/name).read_bytes()
                if hashlib.sha256(raw).hexdigest()!=sha:
                    raise ValueError("queue metadata changed")
                (qarchive/name).write_bytes(raw)
            for name in plan["queue_sha256"]:
                (queue/name).unlink()
            queue.rmdir()
        if plan["remote_binding_sha256"]:
            binding_archive=archive/"bindings"
            binding_archive.mkdir()
            for name,sha in plan["remote_binding_sha256"].items():
                p=manager.experiment_root/"outputs/workbench_agent_bindings"/name
                if hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
                    raise ValueError("remote binding changed")
                p.rename(binding_archive/name)
        if plan["metadata_sha256"]:
            target.rename(archive/"training")
        else:
            target.rmdir()
        receipt={**plan,"state":"released","archive":str(archive)}
        tmp=archive/"receipt.pending"
        tmp.write_text(json.dumps(receipt,indent=2))
        tmp.replace(archive/"receipt.json")
        return receipt
