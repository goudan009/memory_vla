import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from benchmarks.b1k2026.training.slot_release import release
from benchmarks.b1k2026.identity import allocate_train_number

RUN="b1k2026__v0__v00__train013"

def make_slot(tmp_path):
    root=tmp_path/"project"
    version=root/"Output/B1k2026/v0/v00"
    version.mkdir(parents=True)
    target=version/"train013"
    target.mkdir()
    manager=SimpleNamespace(experiment_root=root,training=root/"legacy",queue_root=root/"queue",lock=nullcontext(),_dispatch_lock=nullcontext)
    manager._queue_state=lambda run:None
    return manager,target

def apply(manager):
    p=release(manager,{"run":RUN,"preview":True})
    return release(manager,{"run":RUN,"preview":False,"expected_cleanup_digest":p["expected_cleanup_digest"]})

def test_empty_release(tmp_path):
    manager,target=make_slot(tmp_path)
    assert release(manager,{"run":RUN,"preview":True})["slot_state"]=="empty"
    assert target.exists()
    result=apply(manager)
    assert result["state"]=="released"
    assert not target.exists()
    assert (Path(result["archive"])/"receipt.json").is_file()

def test_cancelled_release_archives_metadata(tmp_path):
    manager,target=make_slot(tmp_path)
    for name,value in {"job.json":{"run_id":RUN},"run.json":{"run_id":RUN},"status.json":{"state":"cancelled","step":0}}.items():
        (target/name).write_text(json.dumps(value))
    result=apply(manager)
    assert not target.exists()
    assert (Path(result["archive"])/"training/status.json").is_file()

def test_trained_or_referenced_refused(tmp_path):
    manager,target=make_slot(tmp_path)
    (target/"step020000").mkdir()
    with pytest.raises(ValueError,match="artifacts"):
        apply(manager)
    (target/"step020000").rmdir()
    peer=target.parent/"train014"
    peer.mkdir()
    (peer/"job.json").write_text(json.dumps({"run_id":"other","request":{"depends_on":[RUN]}}))
    with pytest.raises(ValueError,match="identity retained"):
        apply(manager)
    assert target.exists()

def test_stale_preview_refused(tmp_path):
    manager,target=make_slot(tmp_path)
    p=release(manager,{"run":RUN,"preview":True})
    (target/"worker.json").write_text("{}")
    with pytest.raises(ValueError):
        release(manager,{"run":RUN,"preview":False,"expected_cleanup_digest":p["expected_cleanup_digest"]})
    assert target.exists()


def test_remote_binding_archive(tmp_path):
    manager,target=make_slot(tmp_path)
    folder=manager.experiment_root/"outputs/workbench_agent_bindings"
    folder.mkdir(parents=True)
    p=folder/(RUN+"__preflight001.json")
    p.write_text(json.dumps({"run_id":p.stem,"status":"submission_pending"}))
    assert allocate_train_number(target.parent)==1
    result=apply(manager)
    assert not p.exists()
    assert (Path(result["archive"])/"bindings"/p.name).is_file()
