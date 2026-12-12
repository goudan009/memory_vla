import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
import pytest
from benchmarks.b1k2026.training.cleanup_recovery import status, atomic_json
from workbench.jobs.slot_release_recovery import prepare, inspect, finish

RUN="b1k2026__v0__v00__train013"
TOKEN="a"*64
NATIVE="b"*64

def setup_paths(tmp_path):
    project=tmp_path/"project"
    target=project/"Output/B1k2026/v0/v00/train013"
    target.parent.mkdir(parents=True)
    manager=SimpleNamespace(experiment_root=project,queue_root=project/"queues",lock=nullcontext())
    manager.cleanup_recovery_status=lambda req:status(manager,req)
    manager.ensure_source=lambda **kw:None
    return project,target,manager

def test_cleanup_crash_after_delete_vs_partial(tmp_path):
    project,target,manager=setup_paths(tmp_path)
    archive=project/"outputs/b1k2026_output_archive"/(RUN+"-"+TOKEN[:12])
    archive.mkdir(parents=True)
    evidence=archive/"evidence.zip"
    evidence.write_bytes(b"evidence")
    atomic_json(archive/"cleanup_intent.json",dict(run=RUN,expected_cleanup_digest=TOKEN,targets=[str(target)],evidence_archive=str(evidence),evidence_sha256=hashlib.sha256(b"evidence").hexdigest()))
    request=dict(run=RUN,token=TOKEN,kind="cleanup")
    assert status(manager,request)["state"]=="deletion_verified_without_receipt"
    target.mkdir()
    assert status(manager,request)["state"]=="incomplete"
    assert target.is_dir()
    target.rmdir()
    evidence.write_bytes(b"corrupt")
    assert status(manager,request)["state"]=="incomplete"

def test_binding_recover_after_remote_release_and_publish_failure(tmp_path):
    project,target,manager=setup_paths(tmp_path)
    folder=project/"outputs/workbench_agent_bindings"
    folder.mkdir(parents=True)
    p=folder/(RUN+".json")
    p.write_text("{}")
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()}
    local=prepare(project,RUN,TOKEN,{"expected_cleanup_digest":NATIVE},hashes)
    remote=project/"outputs/b1k2026_slot_release"/(RUN+"-"+NATIVE[:16])
    remote.mkdir(parents=True)
    atomic_json(remote/"receipt.json",dict(run=RUN,expected_cleanup_digest=NATIVE,output=str(target),state="released"))
    assert inspect(project,manager,RUN,TOKEN)["state"]=="recoverable_bindings"
    def fail(**kw):
        raise RuntimeError("simulated metadata publication failure")
    manager.ensure_source=fail
    with pytest.raises(RuntimeError,match="publication"):
        finish(project,manager,RUN,TOKEN)
    assert not p.exists()
    assert (local/p.name).is_file()
    assert inspect(project,manager,RUN,TOKEN)["state"]=="recoverable_bindings"
    manager.ensure_source=lambda **kw:None
    assert finish(project,manager,RUN,TOKEN)["state"]=="released"
    assert inspect(project,manager,RUN,TOKEN)["state"]=="released"
    # A later Train013 is never changed by replay of the old digest.
    target.mkdir()
    p.write_text("new generation")
    assert finish(project,manager,RUN,TOKEN)["state"]=="released"
    assert p.read_text()=="new generation"
    assert target.is_dir()

def test_unconfirmed_remote_never_mutates_local(tmp_path):
    project,target,manager=setup_paths(tmp_path)
    folder=project/"outputs/workbench_agent_bindings"
    folder.mkdir(parents=True)
    p=folder/(RUN+".json")
    p.write_text("{}")
    prepare(project,RUN,TOKEN,{"expected_cleanup_digest":NATIVE},{p.name:hashlib.sha256(p.read_bytes()).hexdigest()})
    with pytest.raises(ValueError,match="not confirmed"):
        finish(project,manager,RUN,TOKEN)
    assert p.is_file()

def test_slot_no_receipt_requires_all_archives(tmp_path):
    project,target,manager=setup_paths(tmp_path)
    archive=project/"outputs/b1k2026_slot_release"/(RUN+"-"+NATIVE[:16])
    archive.mkdir(parents=True)
    atomic_json(archive/"plan.json",dict(run=RUN,expected_cleanup_digest=NATIVE,output=str(target),metadata_sha256={"status.json":hashlib.sha256(b"ok").hexdigest()}))
    request=dict(run=RUN,token=NATIVE,kind="release")
    assert status(manager,request)["state"]=="incomplete"
    (archive/"training").mkdir()
    (archive/"training/status.json").write_bytes(b"ok")
    assert status(manager,request)["state"]=="release_verified_without_receipt"
    target.mkdir()
    assert status(manager,request)["state"]=="incomplete"
