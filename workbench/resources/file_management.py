"""Bounded, journaled file management inside explicitly owned file workspaces.

No shell execution, no access to datasets/checkpoints or project source.
This module is also executed as a standalone JSON RPC on registered hosts.
"""
from __future__ import annotations
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import fcntl

MAX_FILE=64*1024*1024
MAX_WRITE=32768
MAX_PAGE=32768
INTERNAL={".mcp-journal",".mcp-trash",".mcp-versions",".workbench-transfers"}
OPS={"mkdir","write","edit","version_restore","copy","move","trash","restore","purge"}


def hash_json(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()


def atomic_json(path,value):
    tmp=path.with_name(path.name+".pending")
    with tmp.open("w",encoding="utf-8") as stream:
        json.dump(value,stream,sort_keys=True,ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp,path)


def exists(path):
    return os.path.lexists(path)


def safe_root(path):
    p=Path(path)
    if not p.is_absolute() or p.resolve()!=p or (exists(p) and not p.is_dir()):
        raise ValueError("unsafe workspace root")
    return p


def scoped(roots,raw,allow_root=False):
    if not isinstance(raw,str) or not raw.startswith("/") or "\x00" in raw or len(raw)>1024:
        raise ValueError("absolute workspace path required")
    p=Path(raw)
    if ".." in p.parts or p.resolve()!=p:
        raise ValueError("symlinks and traversal are not allowed")
    root=next((r for r in roots if p.is_relative_to(r)),None)
    if root is None or (p==root and not allow_root):
        raise ValueError("path outside mutable file workspace")
    if any(x in INTERNAL or x.startswith((".mcp-",".workbench-")) for x in p.relative_to(root).parts):
        raise ValueError("internal path is reserved")
    return root,p


def fingerprint(p):
    if not exists(p):
        return None
    st=p.lstat()
    if stat.S_ISLNK(st.st_mode):
        raise ValueError("symlink not allowed")
    info=dict(dev=st.st_dev,ino=st.st_ino,size=st.st_size,mtime_ns=st.st_mtime_ns,ctime_ns=st.st_ctime_ns)
    if stat.S_ISDIR(st.st_mode):
        if any(p.iterdir()):
            raise ValueError("only empty directories supported by file mutations")
        return dict(info,kind="directory")
    if not stat.S_ISREG(st.st_mode) or st.st_nlink!=1 or st.st_size>MAX_FILE:
        raise ValueError("only unlinked regular files up to 64 MiB supported")
    h=hashlib.sha256()
    with p.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    end=p.lstat()
    if (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)!=(end.st_dev,end.st_ino,end.st_size,end.st_mtime_ns,end.st_ctime_ns):
        raise ValueError("file changed while reading")
    return dict(info,kind="file",sha256=h.hexdigest())


def internal(root,name):
    p=root/name
    if p.resolve()!=p or (exists(p) and not p.is_dir()):
        raise ValueError("unsafe internal directory")
    return p


def receipt_path(root,token):
    if not isinstance(token,str) or not re.fullmatch(r"[0-9a-f]{64}",token):
        raise ValueError("full transaction token required")
    return internal(root,".mcp-journal")/(token+".json")


def load(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("transaction record unavailable")
    return json.loads(path.read_text())


def same_bytes(a,b):
    return a is not None and b is not None and a.get("kind")==b.get("kind")=="file" and a["size"]==b["size"] and a["sha256"]==b["sha256"]


def version_data(root,p,token):
    old=load(receipt_path(root,token))
    if old.get("op") not in ("edit","version_restore") or old.get("path")!=str(p) or old.get("token")!=token:
        raise ValueError("version does not belong to this file")
    # A backup is usable even if an edit was interrupted after preparation.
    expected=old.get("backup_fingerprint")
    if not isinstance(expected,dict):
        raise ValueError("version backup is not verified")
    saved=internal(root,".mcp-versions")/token
    if fingerprint(saved)!=expected or expected.get("sha256")!=(old.get("before") or {}).get("sha256"):
        raise ValueError("version backup missing or changed")
    if expected["size"]>MAX_WRITE:
        raise ValueError("version exceeds editable size")
    raw=saved.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected["sha256"] or b"\x00" in raw:
        raise ValueError("version content changed or invalid")
    return old,raw.decode("utf-8")


def plan(roots,req):
    op=req["op"]
    root,p=scoped(roots,req.get("path"))
    if not p.parent.is_dir() and not (op=="mkdir" and p.parent==root):
        raise ValueError("parent directory does not exist")
    before=fingerprint(p)
    generation=req.get("transaction_id")
    if not isinstance(generation,str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,100}",generation):
        raise ValueError("stable unique transaction_id required")
    result=dict(op=op,path=str(p),root=str(root),before=before,transaction_id=generation)
    if op in ("mkdir","write"):
        if before is not None:
            raise ValueError("destination already exists; no overwrite")
        if op=="write":
            content=req.get("text")
            if not isinstance(content,str) or len(content.encode())>MAX_WRITE:
                raise ValueError("UTF-8 text up to 32 KiB required")
            result["content_sha256"]=hashlib.sha256(content.encode()).hexdigest()
    elif op in ("edit","version_restore"):
        if not before or before["kind"]!="file" or before["size"]>MAX_WRITE:
            raise ValueError("existing small regular UTF-8 file required")
        if p.lstat().st_uid!=os.getuid():
            raise ValueError("file must belong to the service user")
        if op=="version_restore":
            old,content=version_data(root,p,req.get("version_token"))
            result["version_token"]=old["token"]
        else:
            content=req.get("text")
        if not isinstance(content,str) or len(content.encode())>MAX_WRITE or "\x00" in content:
            raise ValueError("UTF-8 text up to 32 KiB required")
        if req.get("expected_sha256")!=before["sha256"]:
            raise ValueError("expected current content SHA-256 required")
        raw=p.read_bytes()
        if b"\x00" in raw:
            raise ValueError("binary file not editable")
        raw.decode("utf-8")
        if fingerprint(p)!=before:
            raise ValueError("file changed during preview")
        result.update(content_sha256=hashlib.sha256(content.encode()).hexdigest(),mode=stat.S_IMODE(p.stat().st_mode)&0o777)
    elif op in ("copy","move"):
        if not before or before["kind"]!="file":
            raise ValueError("regular source file required")
        dstroot,dst=scoped(roots,req.get("destination"))
        if not dst.parent.is_dir() or exists(dst):
            raise ValueError("destination parent missing or target exists")
        result.update(destination=str(dst),destination_root=str(dstroot))
    elif op=="trash":
        if before is None:
            raise ValueError("source absent")
    elif op in ("restore","purge"):
        if before is not None and op=="restore":
            raise ValueError("original path already exists")
        old=load(receipt_path(root,req.get("trash_token")))
        if old.get("state")!="complete" or old.get("op") not in ("trash","move") or old.get("path")!=str(p):
            raise ValueError("trash receipt does not match source")
        trash=internal(root,".mcp-trash")/req["trash_token"]
        saved=fingerprint(trash)
        if saved is None or saved!=old.get("trash_fingerprint"):
            raise ValueError("trash object changed or absent")
        result.update(trash_token=req["trash_token"],trash_fingerprint=saved)
    else:
        raise ValueError("unsupported file operation")
    return result


def publish_file(p,destination,expected):
    # Publish without overwriting, even if another writer wins the race.
    stage=destination.parent/(".mcp-stage-"+expected["token"])
    if exists(stage):
        raise ValueError("staging file exists; inspect transaction")
    try:
        with stage.open("xb") as out:
            if p is None:
                out.write(expected["text"].encode())
            else:
                with p.open("rb") as src:
                    shutil.copyfileobj(src,out,1024*1024)
            out.flush()
            os.fsync(out.fileno())
        actual=fingerprint(stage)
        if actual["sha256"]!=expected["sha256"]:
            raise ValueError("copy verification failed")
        if p is not None and fingerprint(p)!=expected["source"]:
            raise ValueError("source changed while copying")
        os.link(stage,destination)
    finally:
        if stage.is_file() and not stage.is_symlink():
            stage.unlink()
    return fingerprint(destination)


def sync_directory(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def edit_file(root,p,record,result,content):
    # Back up original bytes before replacement; journal the exact staged
    # inode so a lost response is distinguishable from a later file edit.
    versions=internal(root,".mcp-versions")
    versions.mkdir(mode=0o700,exist_ok=True)
    backup=versions/result["token"]
    if fingerprint(p)!=result["before"] or exists(backup):
        raise ValueError("original changed or backup already exists")
    raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=result["before"]["sha256"]:
        raise ValueError("original content changed")
    with backup.open("xb") as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    backup.chmod(0o600)
    sync_directory(versions)
    result["backup_fingerprint"]=fingerprint(backup)
    stage=p.parent/(".mcp-stage-"+result["token"])
    with stage.open("xb") as f:
        f.write(content.encode());f.flush();os.fsync(f.fileno())
    stage.chmod(result["mode"])
    result["staged_fingerprint"]=fingerprint(stage)
    if result["staged_fingerprint"]["sha256"]!=result["content_sha256"]:
        raise ValueError("edited staging verification failed")
    result["state"]="prepared"
    atomic_json(record,result)
    sync_directory(record.parent)
    if fingerprint(p)!=result["before"]:
        raise ValueError("original changed before replacement")
    os.replace(stage,p)
    sync_directory(p.parent)
    result["destination_fingerprint"]=fingerprint(p)
    if not same_bytes(result["destination_fingerprint"],result["staged_fingerprint"]):
        raise ValueError("edited file verification failed")


def edit_status(root,p,result):
    if result.get("op") not in ("edit","version_restore") or result.get("state")=="complete":
        return result
    stage=result.get("staged_fingerprint")
    backup=result.get("backup_fingerprint")
    if stage is None or backup is None:
        return result
    saved=internal(root,".mcp-versions")/result["token"]
    if fingerprint(saved)!=backup:
        return dict(result,state="conflict",error="original backup missing or changed")
    current=fingerprint(p)
    staged_path=p.parent/(".mcp-stage-"+result["token"])
    if (not exists(staged_path) and current and same_bytes(current,stage)
            and (current["dev"],current["ino"])==(stage["dev"],stage["ino"])):
        return dict(result,state="complete",destination_fingerprint=current,reconciled=True)
    if current==result["before"] and fingerprint(staged_path)==stage:
        return dict(result,state="prepared",note="Original unchanged; explicit new recovery required")
    return dict(result,state="conflict",error="current file or staging changed")


def recycle(root,p,token,before):
    if fingerprint(p)!=before:
        raise ValueError("source changed before recycle")
    trash=internal(root,".mcp-trash")
    trash.mkdir(exist_ok=True)
    target=trash/token
    if exists(target):
        raise ValueError("trash token already exists")
    p.rename(target)
    return fingerprint(target)


def transact(roots,req):
    op=req["op"]
    root,p=scoped(roots,req.get("path"))
    if req.get("preview",True):
        item=plan(roots,req)
        return dict(state="preview",token=hash_json(item),plan=item)
    token=req.get("token")
    record=receipt_path(root,token)
    root.mkdir(exist_ok=True)
    journal=internal(root,".mcp-journal")
    journal.mkdir(exist_ok=True)
    with (journal/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if record.exists():
            old=load(record)
            if old.get("token")!=token or old.get("op")!=op or old.get("path")!=str(p) or old.get("transaction_id")!=req.get("transaction_id"):
                raise ValueError("transaction identity mismatch")
            return edit_status(root,p,old)
        item=plan(roots,req)
        if hash_json(item)!=token:
            raise ValueError("file operation preview changed")
        result=dict(item,token=token,state="in_progress")
        atomic_json(record,result)
        try:
            if op=="mkdir":
                p.mkdir()
                result["created"]=str(p)
            elif op=="write":
                result["destination_fingerprint"]=publish_file(None,p,dict(token=token,text=req["text"],sha256=item["content_sha256"]))
            elif op in ("edit","version_restore"):
                content=req["text"] if op=="edit" else version_data(root,p,item["version_token"])[1]
                edit_file(root,p,record,result,content)
            elif op in ("copy","move"):
                dst=Path(item["destination"])
                result["destination_fingerprint"]=publish_file(p,dst,dict(token=token,source=item["before"],sha256=item["before"]["sha256"]))
                result["state"]="copied"
                atomic_json(record,result)
                if op=="move":
                    result["trash_fingerprint"]=recycle(root,p,token,item["before"])
            elif op=="trash":
                result["trash_fingerprint"]=recycle(root,p,token,item["before"])
            elif op=="restore":
                saved=internal(root,".mcp-trash")/item["trash_token"]
                if fingerprint(saved)!=item["trash_fingerprint"] or exists(p):
                    raise ValueError("restore changed")
                saved.rename(p)
            elif op=="purge":
                saved=internal(root,".mcp-trash")/item["trash_token"]
                if fingerprint(saved)!=item["trash_fingerprint"]:
                    raise ValueError("recycle object changed")
                if saved.is_dir():
                    saved.rmdir()
                else:
                    saved.unlink()
            result["state"]="complete"
        except (OSError,ValueError) as exc:
            result.update(state="incomplete",error=str(exc)[:1000])
        atomic_json(record,result)
        return result


def operate(request):
    roots=[safe_root(r) for r in request["workspace_roots"]]
    req=request["file_request"]
    if not isinstance(req,dict) or set(req)-{"op","path","destination","text","preview","token","trash_token","offset","limit","transaction_id","expected_sha256","version_token"}:
        raise ValueError("invalid file request fields")
    op=req.get("op")
    if op=="roots":
        return dict(state="ok",roots=[dict(path=str(r),exists=r.is_dir(),device=r.parent.stat().st_dev if r.parent.is_dir() else None) for r in roots])
    root,p=scoped(roots,req.get("path"),allow_root=op=="list")
    if op=="list":
        if not p.is_dir():
            raise ValueError("directory absent")
        rows=[]
        for child in sorted(p.iterdir()):
            if child.name in INTERNAL or child.name.startswith((".mcp-",".workbench-")):
                continue
            st=child.lstat()
            rows.append(dict(name=child.name,path=str(child),size=st.st_size,is_symlink=child.is_symlink(),kind="directory" if stat.S_ISDIR(st.st_mode) else "file"))
        offset=req.get("offset",0)
        limit=req.get("limit",50)
        if type(offset) is not int or offset<0 or type(limit) is not int or not 1<=limit<=100:
            raise ValueError("invalid directory page")
        return dict(state="ok",path=str(p),entries=rows[offset:offset+limit],total=len(rows))
    if op=="versions":
        journal=internal(root,".mcp-journal")
        offset,limit=req.get("offset",0),req.get("limit",50)
        if type(offset) is not int or offset<0 or type(limit) is not int or not 1<=limit<=100:
            raise ValueError("invalid version page")
        rows=[]
        errors=0
        for record in sorted(journal.glob("*.json")):
            if not re.fullmatch(r"[0-9a-f]{64}",record.stem):
                continue
            try:
                old=load(record)
                if old.get("path")!=str(p) or old.get("op") not in ("edit","version_restore"):
                    continue
                backup=old.get("backup_fingerprint")
                if not backup:
                    continue
                version_data(root,p,record.stem)
                rows.append(dict(version_token=record.stem,sha256=backup["sha256"],size=backup["size"],
                                 original_operation=old["op"],state=old["state"],recorded_at=record.stat().st_mtime))
            except (OSError,ValueError,KeyError,TypeError):
                errors+=1
        rows.sort(key=lambda row:(row["recorded_at"],row["version_token"]),reverse=True)
        return dict(state="ok",path=str(p),entries=rows[offset:offset+limit],total=len(rows),unavailable_records=errors)
    if op=="version_read":
        old,content=version_data(root,p,req.get("version_token"))
        return dict(state="ok",path=str(p),version_token=old["token"],sha256=old["backup_fingerprint"]["sha256"],
                    size=old["backup_fingerprint"]["size"],text=content)
    if op=="read":
        before=fingerprint(p)
        if not before or before["kind"]!="file":
            raise ValueError("regular file required")
        offset=req.get("offset",0)
        limit=req.get("limit",MAX_PAGE)
        if type(offset) is not int or not 0<=offset<=before["size"] or type(limit) is not int or not 1<=limit<=MAX_PAGE:
            raise ValueError("invalid byte range")
        with p.open("rb") as stream:
            stream.seek(offset)
            data=stream.read(limit)
        if fingerprint(p)!=before:
            raise ValueError("file changed during read")
        return dict(state="ok",path=str(p),sha256=before["sha256"],size=before["size"],offset=offset,
                    next_offset=offset+len(data) if offset+len(data)<before["size"] else None,
                    base64=base64.b64encode(data).decode(),text=data.decode("utf-8",errors="replace"))
    if op=="status":
        token=req.get("token")
        value=load(receipt_path(root,token))
        if value.get("path")!=str(p) or value.get("token")!=token:
            raise ValueError("transaction identity mismatch")
        return edit_status(root,p,value)
    if op not in OPS or type(req.get("preview",True)) is not bool:
        raise ValueError("unsupported file operation")
    return transact(roots,req)


if __name__=="__main__":
    try:
        print(json.dumps(operate(json.load(sys.stdin)),ensure_ascii=False))
    except (OSError,ValueError,KeyError,TypeError) as error:
        print(json.dumps({"error":str(error)},ensure_ascii=False))
