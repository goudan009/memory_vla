"""Exact-token reconciliation of durable cleanup evidence; never delete on status."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
from benchmarks.b1k2026.identity import parse_run_id, run_id
from benchmarks.b1k2026.artifact_paths import run_directory
from benchmarks.b1k2026.training.slot_release import read_object


def atomic_json(path, value):
    tmp=path.with_name(path.name+".pending")
    with tmp.open("w") as stream:
        json.dump(value,stream,sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp,path)


def exact(run, token):
    ident=parse_run_id(run)
    if ident["preflight_id"] or run!=run_id(ident["train_number"],ident["model_version"]) or not re.fullmatch(r"[0-9a-f]{64}",str(token)):
        raise ValueError("exact parent run and full preview digest required")


def archive_dir(project, folder, run, token, length):
    path=project/"outputs"/folder/(run+"-"+token[:length])
    if path.resolve()!=path:
        raise ValueError("unsafe archive path")
    return path


def check_files(folder, expected):
    if not isinstance(expected,dict) or folder.is_symlink():
        return False
    for name,sha in expected.items():
        p=folder/name
        if Path(name).name!=name or p.is_symlink() or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
            return False
    return True


def status(manager, request):
    run,token,kind=request.get("run"),request.get("token"),request.get("kind")
    exact(run,token)
    if kind not in ("release","cleanup"):
        raise ValueError("unknown recovery kind")
    project=manager.experiment_root
    target=run_directory(project,run)
    folder="b1k2026_slot_release" if kind=="release" else "b1k2026_output_archive"
    archive=archive_dir(project,folder,run,token,16 if kind=="release" else 12)
    result=dict(run=run,token=token,kind=kind,archive=str(archive),target_exists=target.exists() or target.is_symlink())
    if not archive.is_dir():
        return dict(result,state="not_observed")
    receipt_path=archive/("receipt.json" if kind=="release" else "cleanup_receipt.json")
    intent_path=archive/("plan.json" if kind=="release" else "cleanup_intent.json")
    complete=receipt_path.is_file()
    if not complete and not intent_path.is_file():
        return dict(result,state="incomplete_archive")
    record=read_object(receipt_path if complete else intent_path)
    if record.get("run")!=run or record.get("expected_cleanup_digest")!=token:
        raise ValueError("archive identity mismatch")
    if kind=="release":
        if record.get("output")!=str(target):
            raise ValueError("archive target mismatch")
        if complete and record.get("state")!="released":
            raise ValueError("invalid release receipt")
        good=check_files(archive/"training",record.get("metadata_sha256",{})) and check_files(archive/"queue",record.get("queue_sha256",{})) and check_files(archive/"bindings",record.get("remote_binding_sha256",{}))
        queue=manager.queue_root/"queues"/run
        remaining=result["target_exists"] or queue.exists() or queue.is_symlink()
        # A new generation may legitimately reuse this ID after a successful
        # release. Never touch it on recovery of an older token.
        if not complete:
            bindings=project/"outputs/workbench_agent_bindings"
            remaining=remaining or any((bindings/n).exists() for n in record.get("remote_binding_sha256",{}))
        return dict(result,state="released" if complete and good else "release_verified_without_receipt" if good and not remaining else "incomplete",archive_verified=good,receipt_present=complete)
    targets=record.get("targets")
    if not isinstance(targets,list) or str(target) not in targets or any(not isinstance(p,str) or not Path(p).is_absolute() or not Path(p).is_relative_to(project) for p in targets):
        raise ValueError("invalid cleanup archive targets")
    if complete and record.get("state")!="deleted":
        raise ValueError("invalid cleanup receipt")
    evidence=Path(record.get("evidence_archive",""))
    good=evidence.parent==archive and evidence.is_file() and not evidence.is_symlink()
    if not complete and not re.fullmatch(r"[0-9a-f]{64}",str(record.get("evidence_sha256",""))):
        good=False
    if good and record.get("evidence_sha256"):
        with evidence.open("rb") as stream:
            h=hashlib.sha256()
            for block in iter(lambda:stream.read(1024*1024),b""):
                h.update(block)
        good=h.hexdigest()==record["evidence_sha256"]
    remaining=[p for p in targets if Path(p).exists() or Path(p).is_symlink()]
    return dict(result,state="deleted" if complete and good else "deletion_verified_without_receipt" if good and not remaining else "incomplete",archive_verified=good,receipt_present=complete,remaining_targets=remaining)
