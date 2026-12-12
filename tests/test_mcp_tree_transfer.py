import hashlib
from pathlib import Path
import pytest
from workbench.resources import tree_transfer as tree

def setup_transfer(tmp_path):
    a,b=tmp_path/"source",tmp_path/"target"
    a.mkdir();b.mkdir()
    def call(op,**kwargs):
        return tree.operate({"workspace_roots":[str(a),str(b)],"file_request":{"op":op,**kwargs}})
    return a,b,call

def begin(call,source,destination):
    req=dict(path=str(source),destination=str(destination),transaction_id="transfer-test-001")
    p=call("tree_copy",**req)
    return p,call("tree_copy",**req,preview=False,token=p["token"])

def finish(call,source,token):
    for _ in range(100):
        r=call("tree_continue",path=str(source),token=token,preview=False)
        if r["state"] in ("complete","incomplete"):
            return r
    raise AssertionError("transfer did not finish")

def test_multibatch_file_and_resume_tail(tmp_path,monkeypatch):
    a,b,call=setup_transfer(tmp_path)
    monkeypatch.setattr(tree,"BATCH",32*1024)
    monkeypatch.setattr(tree,"CHUNK",8*1024)
    source=a/"big.bin";target=b/"big.bin"
    with source.open("wb") as f:
        f.truncate(96*1024+17)
        f.seek(95*1024);f.write(b"end")
    p,r=begin(call,source,target)
    assert r["copied_bytes"]==tree.BATCH and not target.exists()
    # Simulate bytes written before the durable offset update.
    stage=b/(".mcp-stage-tree-"+p["token"])/"payload"
    with stage.open("ab") as f:f.write(b"uncommitted tail")
    r=finish(call,source,p["token"])
    assert r["state"]=="complete",r
    assert r["verified_bytes"]==source.stat().st_size
    assert hashlib.sha256(source.read_bytes()).digest()==hashlib.sha256(target.read_bytes()).digest()
    assert source.exists()

def test_nested_tree_and_empty_directory(tmp_path,monkeypatch):
    a,b,call=setup_transfer(tmp_path)
    monkeypatch.setattr(tree,"BATCH",5)
    monkeypatch.setattr(tree,"CHUNK",3)
    source=a/"data";source.mkdir()
    (source/"nested").mkdir();(source/"empty").mkdir()
    (source/"nested/x").write_bytes(b"123456789")
    (source/"zero").touch()
    p,r=begin(call,source,b/"data")
    assert r["copied_bytes"]==5
    assert finish(call,source,p["token"])["state"]=="complete"
    assert (b/"data/nested/x").read_bytes()==b"123456789"
    assert (b/"data/empty").is_dir() and (b/"data/zero").is_file()

def test_changed_source_and_destination_collision(tmp_path,monkeypatch):
    a,b,call=setup_transfer(tmp_path)
    monkeypatch.setattr(tree,"BATCH",3)
    src=a/"x";dst=b/"x";src.write_bytes(b"abcdefgh")
    p,r=begin(call,src,dst)
    src.write_bytes(b"changed!")
    r=finish(call,src,p["token"])
    assert r["state"]=="incomplete" and not dst.exists()
    dst.write_bytes(b"keep")
    r=finish(call,src,p["token"])
    assert r["state"]=="incomplete" and dst.read_bytes()==b"keep"

def test_recover_after_publish_before_receipt(tmp_path,monkeypatch):
    a,b,call=setup_transfer(tmp_path)
    src=a/"x";dst=b/"x";src.write_bytes(b"hello")
    p,r=begin(call,src,dst)
    t=p["token"]
    r=call("tree_continue",path=str(src),token=t,preview=False)
    assert r["phase"]=="publish"
    original=tree.no_replace
    def lost(source,target):
        original(source,target)
        raise OSError("simulated lost publication response")
    monkeypatch.setattr(tree,"no_replace",lost)
    r=call("tree_continue",path=str(src),token=t,preview=False)
    assert r["state"]=="incomplete" and dst.read_bytes()==b"hello"
    monkeypatch.setattr(tree,"no_replace",original)
    assert finish(call,src,t)["state"]=="complete"
    assert src.read_bytes()==b"hello"

def test_staged_child_changed_after_verify(tmp_path):
    a,b,call=setup_transfer(tmp_path)
    src=a/"data";src.mkdir();(src/"x").write_bytes(b"hello")
    p,r=begin(call,src,b/"data")
    t=p["token"]
    r=call("tree_continue",path=str(src),token=t,preview=False)
    assert r["phase"]=="publish"
    (b/(".mcp-stage-tree-"+t)/"payload/x").write_bytes(b"world")
    r=finish(call,src,t)
    assert r["state"]=="incomplete" and not (b/"data").exists()

def test_symlink_refused(tmp_path):
    a,b,call=setup_transfer(tmp_path)
    src=a/"data";src.mkdir();(src/"link").symlink_to(b)
    with pytest.raises(ValueError,match="linked"):
        begin(call,src,b/"data")


def test_independent_worker_completes(tmp_path):
    import time
    a,b,call=setup_transfer(tmp_path)
    source=a/"data";source.mkdir()
    (source/"a").write_bytes(b"worker acceptance")
    p,r=begin(call,source,b/"data")
    req={"workspace_roots":[str(a),str(b)],"worker_source":Path(tree.__file__).read_text(),
         "file_request":{"op":"tree_run","path":str(source),"token":p["token"],"preview":False}}
    r=tree.operate(req)
    assert r["worker_active"]
    for _ in range(80):
        r=call("tree_status",path=str(source),token=p["token"])
        if r["state"]=="complete" and not r["worker_active"]:
            break
        time.sleep(.05)
    assert r["state"]=="complete",r
    assert (b/"data/a").read_bytes()==b"worker acceptance"


def test_registered_resource_copy_never_writes_source(tmp_path):
    a,b=tmp_path/"workspace",tmp_path/"archive"
    a.mkdir();b.mkdir()
    src=tmp_path/"registered_dataset";src.mkdir()
    (src/"data.bin").write_bytes(b"dataset")
    registered={"id":"resource:example","path":str(src)}
    def call(op,**kwargs):
        return tree.operate({"workspace_roots":[str(a),str(b)],"registered_source":registered,
            "file_request":{"op":op,"path":str(src),"source_id":registered["id"],**kwargs}})
    p=call("tree_copy",destination=str(b/"dataset"),transaction_id="registered-copy-001")
    r=call("tree_copy",destination=str(b/"dataset"),transaction_id="registered-copy-001",preview=False,token=p["token"])
    for _ in range(10):
        r=call("tree_continue",preview=False,token=p["token"])
        if r["state"]=="complete":break
    assert r["state"]=="complete",r
    assert (b/"dataset/data.bin").read_bytes()==b"dataset"
    assert sorted(p.name for p in src.iterdir())==["data.bin"]
    assert (a/".mcp-journal").is_dir()
    attested=call("tree_attest",token=p["token"])
    assert attested["state"]=="attested"
    assert attested["source_id"]==registered["id"]
    (b/"dataset/data.bin").write_bytes(b"changed")
    with pytest.raises(ValueError,match="destination changed"):
        call("tree_attest",token=p["token"])
    with pytest.raises(ValueError,match="exact registered"):
        tree.operate({"workspace_roots":[str(a),str(b)],"registered_source":registered,
            "file_request":{"op":"tree_copy","path":str(src),"source_id":"wrong","destination":str(b/"other"),"transaction_id":"wrong-source-001"}})


def test_pause_resume_worker_and_rates(tmp_path,monkeypatch):
    import time
    a,b,call=setup_transfer(tmp_path)
    monkeypatch.setattr(tree,"BATCH",8)
    monkeypatch.setattr(tree,"CHUNK",4)
    source=a/"x";target=b/"x";source.write_bytes(b"0123456789"*10)
    p,r=begin(call,source,target)
    t=p["token"]
    assert r["copied_bytes"]==8 and r["copy_bytes_per_second"]>0
    assert r["phase_eta_seconds"]>=0 and r["eta_seconds"] is None
    paused=call("tree_pause",path=str(source),token=t,preview=False)
    assert paused["state"]=="paused" and not paused["worker_active"]
    assert paused["copied_bytes"]==8 and paused["eta_seconds"] is None
    assert call("tree_continue",path=str(source),token=t,preview=False)["state"]=="paused"
    assert not target.exists()
    request={"workspace_roots":[str(a),str(b)],"worker_source":Path(tree.__file__).read_text(),
        "file_request":{"op":"tree_resume","path":str(source),"token":t,"preview":False}}
    resumed=tree.operate(request)
    assert resumed["worker_active"]
    for _ in range(100):
        r=call("tree_status",path=str(source),token=t)
        if r["state"]=="complete" and not r["worker_active"]:
            break
        time.sleep(.05)
    assert r["state"]=="complete" and r["progress_percent"]==100
    assert r["eta_seconds"]==0 and r["verify_bytes_per_second"]>0
    assert target.read_bytes()==source.read_bytes()

def test_cancel_retains_staging_and_is_terminal(tmp_path,monkeypatch):
    a,b,call=setup_transfer(tmp_path)
    monkeypatch.setattr(tree,"BATCH",4)
    source=a/"x";target=b/"x";source.write_bytes(b"abcdefgh")
    p,r=begin(call,source,target)
    t=p["token"]
    r=call("tree_cancel",path=str(source),token=t,preview=False)
    assert r["state"]=="cancelled" and r["staging_retained"]
    assert not target.exists() and source.read_bytes()==b"abcdefgh"
    assert (b/(".mcp-stage-tree-"+t)/"payload").read_bytes()==b"abcd"
    assert call("tree_continue",path=str(source),token=t,preview=False)["state"]=="cancelled"
    assert call("tree_resume",path=str(source),token=t,preview=False)["state"]=="cancelled"

def test_pause_request_during_active_batch(tmp_path,monkeypatch):
    import fcntl
    a,b,call=setup_transfer(tmp_path)
    monkeypatch.setattr(tree,"BATCH",4)
    src=a/"x";dst=b/"x";src.write_bytes(b"abcdefgh")
    p,r=begin(call,src,dst)
    t=p["token"]
    record=tree.record_path(a,t)
    with record.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        r=call("tree_pause",path=str(src),token=t,preview=False)
        assert r["control_pending"] and r["state"]=="running"
    r=call("tree_continue",path=str(src),token=t,preview=False)
    assert r["state"]=="paused" and r["copied_bytes"]==4
    assert not dst.exists()

def test_cancel_after_publication_reconciles_not_undoes(tmp_path,monkeypatch):
    a,b,call=setup_transfer(tmp_path)
    src=a/"x";dst=b/"x";src.write_bytes(b"abc")
    p,r=begin(call,src,dst);t=p["token"]
    assert call("tree_continue",path=str(src),token=t,preview=False)["phase"]=="publish"
    original=tree.no_replace
    def lost(source,target):
        original(source,target)
        raise OSError("lost publication receipt")
    monkeypatch.setattr(tree,"no_replace",lost)
    assert call("tree_continue",path=str(src),token=t,preview=False)["state"]=="incomplete"
    monkeypatch.setattr(tree,"no_replace",original)
    r=call("tree_cancel",path=str(src),token=t,preview=False)
    assert r["state"]=="complete" and dst.read_bytes()==src.read_bytes()


def test_residue_report_keeps_cancelled_data(tmp_path,monkeypatch):
    a,b,call=setup_transfer(tmp_path)
    monkeypatch.setattr(tree,"BATCH",4)
    src=a/"x";dst=b/"x";src.write_bytes(b"abcdefgh")
    p,r=begin(call,src,dst)
    token=p["token"]
    call("tree_cancel",path=str(src),token=token,preview=False)
    result=call("tree_residue",path=str(src),token=token)
    assert result["transfer_state"]=="cancelled"
    assert result["logical_bytes"]==4 and result["file_count"]==1
    assert result["allocated_file_bytes"]>=4
    assert not result["cleanup_authorized"] and result["source_retained"]
    assert src.read_bytes()==b"abcdefgh" and not dst.exists()
