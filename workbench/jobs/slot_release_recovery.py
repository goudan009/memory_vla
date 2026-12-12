"""Reconcile local bindings only after an exact native release is verified."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from benchmarks.b1k2026.training.cleanup_recovery import exact, atomic_json, check_files, read_object
from benchmarks.b1k2026.training.slot_release import digest


def local_archive(project,run,token):
    exact(run,token)
    path=project/"outputs/workbench_agent_bindings_archive"/(run+"-"+token[:16])
    if path.resolve()!=path:
        raise ValueError("unsafe binding archive")
    return path


def prepare(project,run,token,native,hashes):
    archive=local_archive(project,run,token)
    archive.mkdir(parents=True,exist_ok=True)
    journal={"run":run,"token":token,"native_token":native["expected_cleanup_digest"],"bindings":hashes}
    marker=archive/"release_intent.json"
    if marker.exists():
        if read_object(marker)!=journal:
            raise ValueError("existing release intent mismatch")
    else:
        if any(archive.iterdir()):
            raise ValueError("archive already contains historical release evidence")
        atomic_json(marker,journal)
    return archive


def inspect(project,manager,run,token):
    archive=local_archive(project,run,token)
    marker=archive/"release_intent.json"
    receipt=archive/"release_receipt.json"
    if marker.is_file():
        journal=read_object(marker)
        if journal.get("run")!=run or journal.get("token")!=token:
            raise ValueError("release journal identity mismatch")
    elif receipt.is_file():
        # Compatibility with completed releases before durable intent support.
        old=read_object(receipt)
        if old.get("run")!=run or old.get("expected_cleanup_digest")!=token:
            raise ValueError("release receipt identity mismatch")
        fields=("run","output","slot_state","metadata_sha256","queue","queue_sha256","queue_exists","remote_binding_sha256")
        native_token=digest({k:old[k] for k in fields})
        journal={"run":run,"token":token,"native_token":native_token,"bindings":old["bindings"]}
    else:
        return {"run":run,"token":token,"state":"not_observed","kind":"release"}
    native=manager.cleanup_recovery_status({"run":run,"token":journal["native_token"],"kind":"release"})
    hashes=journal["bindings"]
    local_verified=check_files(archive,hashes)
    completed=receipt.is_file() and local_verified and native["state"] in ("released","release_verified_without_receipt")
    return {"run":run,"token":token,"kind":"release","state":"released" if completed else "recoverable_bindings" if native["state"] in ("released","release_verified_without_receipt") and not native["target_exists"] else "incomplete",
        "native":native,"local_archive":str(archive),"local_archive_verified":local_verified,"journal":journal}


def finish(project,manager,run,token):
    observation=inspect(project,manager,run,token)
    if observation["state"]=="released":
        # If a prior receipt exists the transaction is complete, never touch
        # bindings belonging to a later use of the same number.
        return observation
    if observation["state"]!="recoverable_bindings":
        raise ValueError("native release not confirmed or slot already reused")
    archive=Path(observation["local_archive"])
    if not (archive/"release_intent.json").is_file():
        raise ValueError("no durable authorization for binding recovery")
    folder=project/"outputs/workbench_agent_bindings"
    hashes=observation["journal"]["bindings"]
    paths={p.name:p for p in [*folder.glob(run+".json"),*folder.glob(run+"__preflight*.json")]}
    if set(paths)-set(hashes):
        raise ValueError("new binding identity detected; no recovery mutation")
    for name,sha in hashes.items():
        if name in paths:
            if not check_files(folder,{name:sha}) or (archive/name).exists():
                raise ValueError("binding changed or duplicated")
        elif not check_files(archive,{name:sha}):
            raise ValueError("binding absent from live and archive")
    for name,p in paths.items():
        p.rename(archive/name)
    if not check_files(archive,hashes):
        raise ValueError("binding archive verification failed")
    # Publish before declaring completion. If publication fails, recovery
    # repeats only this publish step, not the remote release.
    with manager.lock:
        manager.ensure_source(metadata=True)
    receipt={"run":run,"state":"released","expected_cleanup_digest":token,
             "native_token":observation["journal"]["native_token"],
             "bindings":hashes,"binding_archive":str(archive),
             "native":observation["native"]}
    atomic_json(archive/"release_receipt.json",receipt)
    return receipt
