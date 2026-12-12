import base64
from pathlib import Path
import pytest
from workbench.resources.file_management import operate

def setup_roots(tmp_path):
    roots=[tmp_path/"project",tmp_path/"archive"]
    def call(op, **kwargs):
        return operate({"workspace_roots":[str(p) for p in roots],"file_request":{"op":op,**kwargs}})
    import uuid
    def apply(op, **kwargs):
        kwargs.setdefault("transaction_id",uuid.uuid4().hex)
        preview=call(op,**kwargs)
        result=call(op,**kwargs,preview=False,token=preview["token"])
        assert result["state"]=="complete", result
        return result
    return roots,call,apply

def test_write_read_copy_move_recycle(tmp_path):
    (a,b),call,apply=setup_roots(tmp_path)
    x=a/"folder"
    y=b/"folder"
    apply("mkdir",path=str(x))
    apply("mkdir",path=str(y))
    p=x/"source.txt"
    apply("write",path=str(p),text="hello 中文")
    page=call("read",path=str(p),offset=0,limit=5)
    assert base64.b64decode(page["base64"])==b"hello"
    assert page["next_offset"]==5
    q=y/"copy.txt"
    result=apply("copy",path=str(p),destination=str(q))
    assert result["destination_fingerprint"]["sha256"]==call("read",path=str(p))["sha256"]
    r=y/"moved.txt"
    moved=apply("move",path=str(p),destination=str(r))
    assert not p.exists() and r.read_text()=="hello 中文"
    apply("restore",path=str(p),trash_token=moved["token"])
    assert p.read_text()=="hello 中文"
    trash=apply("trash",path=str(p))
    assert not p.exists()
    apply("purge",path=str(p),trash_token=trash["token"])
    assert not (a/".mcp-trash"/trash["token"]).exists()

def test_idempotent_replay_and_stale_preview(tmp_path):
    (a,b),call,apply=setup_roots(tmp_path)
    apply("mkdir",path=str(a/"folder"))
    p=a/"folder"/"x"
    apply("write",path=str(p),text="one")
    preview=call("trash",path=str(p),transaction_id="stale-preview")
    p.write_text("two")
    with pytest.raises(ValueError,match="preview changed"):
        call("trash",path=str(p),preview=False,token=preview["token"],transaction_id="stale-preview")
    assert p.read_text()=="two"
    trash=apply("trash",path=str(p))
    p.write_text("new generation")
    old=call("trash",path=str(p),preview=False,token=trash["token"],transaction_id=trash["transaction_id"])
    assert old["state"]=="complete" and p.read_text()=="new generation"
    with pytest.raises(ValueError,match="already exists"):
        call("restore",path=str(p),trash_token=trash["token"],transaction_id="restore-check")

def test_scope_links_and_no_overwrite(tmp_path):
    (a,b),call,apply=setup_roots(tmp_path)
    apply("mkdir",path=str(a/"folder"))
    p=a/"folder"/"x"
    apply("write",path=str(p),text="one")
    outside=tmp_path/"outside"
    outside.write_text("protected")
    with pytest.raises(ValueError,match="outside"):
        call("trash",path=str(outside),transaction_id="outside-check")
    link=a/"folder"/"link"
    link.symlink_to(outside)
    with pytest.raises(ValueError,match="symlink"):
        call("read",path=str(link))
    with pytest.raises(ValueError,match="already exists"):
        call("write",path=str(p),text="replacement",transaction_id="overwrite-check")
    assert outside.read_text()=="protected"
    assert p.read_text()=="one"

def test_copy_failure_keeps_source_and_records_status(tmp_path,monkeypatch):
    (a,b),call,apply=setup_roots(tmp_path)
    apply("mkdir",path=str(a/"folder"))
    apply("mkdir",path=str(b/"folder"))
    p=a/"folder"/"x"
    q=b/"folder"/"y"
    apply("write",path=str(p),text="one")
    preview=call("move",path=str(p),destination=str(q),transaction_id="move-failure")
    def fail(*args,**kwargs):
        raise OSError("simulated copy failure")
    monkeypatch.setattr("workbench.resources.file_management.os.link",fail)
    result=call("move",path=str(p),destination=str(q),preview=False,token=preview["token"],transaction_id="move-failure")
    assert result["state"]=="incomplete"
    assert p.read_text()=="one" and not q.exists()
    assert call("status",path=str(p),token=preview["token"])["state"]=="incomplete"


def test_recreate_identical_file_has_new_transaction(tmp_path):
    (a,b),call,apply=setup_roots(tmp_path)
    apply("mkdir",path=str(a/"folder"))
    p=a/"folder"/"x"
    first=apply("write",path=str(p),text="same")
    apply("trash",path=str(p))
    second=apply("write",path=str(p),text="same")
    assert first["token"]!=second["token"] and p.read_text()=="same"


def test_edit_exact_hash_and_backup(tmp_path):
    (a,b),call,apply=setup_roots(tmp_path)
    apply("mkdir",path=str(a/"folder"))
    p=a/"folder"/"notes.txt"
    apply("write",path=str(p),text="old")
    old=call("read",path=str(p))["sha256"]
    with pytest.raises(ValueError,match="SHA-256"):
        call("edit",path=str(p),text="new",transaction_id="edit-wrong-001",expected_sha256="0"*64)
    r=apply("edit",path=str(p),text="new",expected_sha256=old)
    assert p.read_text()=="new"
    backup=a/".mcp-versions"/r["token"]
    assert backup.read_text()=="old"
    assert r["backup_fingerprint"]["sha256"]==old
    assert call("status",path=str(p),token=r["token"])["state"]=="complete"

def test_edit_stale_preview(tmp_path):
    (a,b),call,apply=setup_roots(tmp_path)
    apply("mkdir",path=str(a/"folder"))
    p=a/"folder"/"notes.txt"
    apply("write",path=str(p),text="old")
    req=dict(path=str(p),text="new",transaction_id="edit-stale-001",expected_sha256=call("read",path=str(p))["sha256"])
    preview=call("edit",**req)
    p.write_text("other writer")
    with pytest.raises(ValueError,match="SHA-256"):
        call("edit",**req,preview=False,token=preview["token"])
    assert p.read_text()=="other writer"

def test_edit_receipt_loss_after_replace(tmp_path,monkeypatch):
    from workbench.resources import file_management as m
    (a,b),call,apply=setup_roots(tmp_path)
    apply("mkdir",path=str(a/"folder"))
    p=a/"folder"/"notes.txt"
    apply("write",path=str(p),text="old")
    req=dict(path=str(p),text="new",transaction_id="edit-loss-001",expected_sha256=call("read",path=str(p))["sha256"])
    preview=call("edit",**req)
    original=m.atomic_json
    def fail(path,value):
        if value.get("op")=="edit" and value.get("state")=="complete":
            raise OSError("lost final receipt")
        return original(path,value)
    monkeypatch.setattr(m,"atomic_json",fail)
    with pytest.raises(OSError,match="lost final receipt"):
        call("edit",**req,preview=False,token=preview["token"])
    assert p.read_text()=="new"
    r=call("status",path=str(p),token=preview["token"])
    assert r["state"]=="complete" and r["reconciled"]
    p.write_text("later edit")
    assert call("status",path=str(p),token=preview["token"])["state"]=="conflict"
    assert p.read_text()=="later edit"


def test_version_restore_is_reversible_and_exact(tmp_path):
    (a,b),call,apply=setup_roots(tmp_path)
    apply("mkdir",path=str(a/"folder"))
    p=a/"folder"/"notes.txt"
    apply("write",path=str(p),text="first")
    first=call("read",path=str(p))["sha256"]
    edit=apply("edit",path=str(p),text="second",expected_sha256=first)
    second=call("read",path=str(p))["sha256"]
    versions=call("versions",path=str(p))
    assert versions["total"]==1
    assert call("version_read",path=str(p),version_token=edit["token"])["text"]=="first"
    r=apply("version_restore",path=str(p),version_token=edit["token"],expected_sha256=second)
    assert p.read_text()=="first"
    assert call("version_read",path=str(p),version_token=r["token"])["text"]=="second"
    assert call("versions",path=str(p))["total"]==2
    other=a/"folder"/"other.txt"
    apply("write",path=str(other),text="other")
    with pytest.raises(ValueError,match="does not belong"):
        call("version_read",path=str(other),version_token=edit["token"])
    assert call("version_read",path=str(p),version_token=edit["token"])["sha256"]==first

def test_version_restore_refuses_changed_backup_and_current(tmp_path):
    (a,b),call,apply=setup_roots(tmp_path)
    apply("mkdir",path=str(a/"folder"))
    p=a/"folder"/"notes.txt"
    apply("write",path=str(p),text="first")
    edit=apply("edit",path=str(p),text="second",expected_sha256=call("read",path=str(p))["sha256"])
    req=dict(path=str(p),version_token=edit["token"],expected_sha256=call("read",path=str(p))["sha256"],transaction_id="restore-stale-001")
    preview=call("version_restore",**req)
    p.write_text("third")
    with pytest.raises(ValueError,match="SHA-256"):
        call("version_restore",**req,preview=False,token=preview["token"])
    assert p.read_text()=="third"
    (a/".mcp-versions"/edit["token"]).write_text("tampered")
    with pytest.raises(ValueError,match="backup missing or changed"):
        call("version_read",path=str(p),version_token=edit["token"])
    assert call("versions",path=str(p))["unavailable_records"]==1
