"""Resumable, verified same-host copy of regular files/directories.

Source remains intact. A transaction advances in bounded byte batches and
publishes atomically without replacement. No arbitrary commands or deletion.
"""
from __future__ import annotations
import ctypes
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import time

BATCH=32*1024*1024
CHUNK=4*1024*1024
MAX_ENTRIES=20000

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()

def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()

def atomic(path,value):
    tmp=path.with_suffix(".pending")
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(value,f,ensure_ascii=False,sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)
    fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def present(p):
    return os.path.lexists(p)

def safe(raw,roots):
    if not isinstance(raw,str) or not raw.startswith("/") or len(raw)>1024:
        raise ValueError("absolute managed path required")
    p=Path(raw)
    if ".." in p.parts or p.resolve()!=p:
        raise ValueError("symbolic links or traversal not allowed")
    root=next((r for r in roots if p!=r and p.is_relative_to(r)),None)
    if root is None:
        raise ValueError("path outside managed workspaces")
    if any(n.startswith((".mcp-",".workbench-")) for n in p.relative_to(root).parts):
        raise ValueError("internal path reserved")
    return root,p

def stamp(p):
    s=p.lstat()
    if stat.S_ISDIR(s.st_mode):
        kind="dir"
    elif stat.S_ISREG(s.st_mode) and s.st_nlink==1:
        kind="file"
    else:
        raise ValueError("nonregular or linked resource: "+str(p))
    return dict(kind=kind,dev=s.st_dev,ino=s.st_ino,size=s.st_size,mtime=s.st_mtime_ns,ctime=s.st_ctime_ns,mode=stat.S_IMODE(s.st_mode)&0o777,uid=s.st_uid)

def inventory(source):
    top=stamp(source)
    rows=[]
    def visit(p,rel):
        if len(rows)>=MAX_ENTRIES:
            raise ValueError("manifest exceeds entry limit")
        item=stamp(p)
        if item["dev"]!=top["dev"]:
            raise ValueError("nested mount is not a portable resource")
        rows.append(dict(path=rel,**item))
        if item["kind"]=="dir":
            for child in sorted(p.iterdir()):
                if child.name.startswith((".mcp-",".workbench-")):
                    raise ValueError("internal directory in resource")
                visit(child,child.relative_to(source).as_posix())
            if stamp(p)!=item:
                raise ValueError("directory changed during inventory")
    visit(source,".")
    return rows

def select_source(roots,req,registered):
    if not req.get("source_id"):
        return safe(req.get("path"),roots)
    if not isinstance(registered,dict) or registered.get("id")!=req["source_id"] or registered.get("path")!=req.get("path"):
        raise ValueError("exact registered read-only resource required")
    source=Path(registered["path"])
    if not source.is_absolute() or source.resolve()!=source or not source.is_dir() or source.lstat().st_uid!=os.getuid():
        raise ValueError("registered source must be a real directory owned by service user")
    # Keep journals outside the resource. Never write to a dataset/weight tree.
    if source==roots[0] or source in roots[0].parents:
        raise ValueError("source overlaps journal workspace")
    return roots[0],source

def make_plan(roots,req,registered=None):
    root,source=select_source(roots,req,registered)
    _,target=safe(req.get("destination"),roots)
    tid=req.get("transaction_id")
    if not isinstance(tid,str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,100}",tid):
        raise ValueError("unique transaction_id required")
    if not source.exists() or not target.parent.is_dir() or present(target):
        raise ValueError("source absent, destination parent absent or target exists")
    if source==target or source in target.parents or target in source.parents:
        raise ValueError("overlapping resources")
    rows=inventory(source)
    if req.get("source_id") and any(r["uid"]!=os.getuid() for r in rows):
        raise ValueError("registered resource contains files owned by another user")
    total=sum(r["size"] for r in rows if r["kind"]=="file")
    if shutil.disk_usage(target.parent).free<total:
        raise ValueError("insufficient destination capacity")
    return dict(source=str(source),target=str(target),root=str(root),transaction_id=tid,
                rows=rows,total_bytes=total,file_count=sum(r["kind"]=="file" for r in rows),source_id=req.get("source_id"))

def summary(state):
    plan=state["plan"]
    copied=state.get("copied_bytes",0)
    verified=state.get("verified_bytes",0)
    total=plan["total_bytes"]
    copy_seconds=state.get("copy_seconds",0)
    verify_seconds=state.get("verify_seconds",0)
    copy_measured=state.get("copy_measured_bytes",0)
    verify_measured=state.get("verify_measured_bytes",0)
    copy_rate=copy_measured/copy_seconds if copy_seconds>0 and copy_measured else None
    verify_rate=verify_measured/verify_seconds if verify_seconds>0 and verify_measured else None
    phase=state.get("phase")
    phase_eta=((total-copied)/copy_rate if copy_rate else None) if phase=="copy" else (
        (total-verified)/verify_rate if verify_rate else None) if phase=="verify" else None
    eta=None
    if state["state"]=="running":
        if phase=="copy" and copy_rate and verify_rate:
            eta=(total-copied)/copy_rate+(total-verified)/verify_rate
        elif phase=="verify" and verify_rate:
            eta=(total-verified)/verify_rate
    if state["state"]=="complete":
        eta=0
    return dict(state=state["state"],token=state["token"],source=plan["source"],destination=plan["target"],
                total_bytes=plan["total_bytes"],file_count=plan["file_count"],
                copied_bytes=state.get("copied_bytes",0),verified_bytes=state.get("verified_bytes",0),
                file_index=state.get("index",0),offset=state.get("offset",0),
                phase=state.get("phase"),error=state.get("error"),source_retained=True,
                content_manifest_sha256=state.get("content_manifest_sha256"),
                copy_bytes_per_second=copy_rate,verify_bytes_per_second=verify_rate,
                copy_active_seconds=copy_seconds,verify_active_seconds=verify_seconds,
                progress_percent=round(100*(copied+verified)/(2*total),4) if total else (100 if state["state"]=="complete" else 0),
                phase_eta_seconds=round(phase_eta,2) if phase_eta is not None and state["state"]=="running" else None,
                eta_seconds=round(eta,2) if eta is not None else None,
                updated_at=state.get("updated_at"))

def record_path(root,token):
    if not isinstance(token,str) or not re.fullmatch(r"[0-9a-f]{64}",token):
        raise ValueError("full transaction token required")
    folder=root/".mcp-journal"
    if folder.resolve()!=folder:
        raise ValueError("unsafe journal directory")
    return folder/("tree-"+token+".json")

def save_state(path,state):
    # Immutable inventory is stored once, not rewritten with each chunk.
    state["updated_at"]=time.time()
    atomic(path,{k:v for k,v in state.items() if k!="plan"})

def load(path,token,source):
    manifest=path.with_suffix(".plan.json")
    if path.is_symlink() or not path.is_file() or manifest.is_symlink() or not manifest.is_file():
        raise ValueError("transfer journal absent")
    state=json.loads(path.read_text())
    state["plan"]=json.loads(manifest.read_text())
    if state.get("token")!=token or state["plan"]["source"]!=str(source) or digest(state["plan"])!=token:
        raise ValueError("journal identity mismatch")
    return state

def no_replace(source,target):
    # Linux renameat2, no fall back to replacing rename.
    libc=ctypes.CDLL(None,use_errno=True)
    fn=libc.renameat2
    fn.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
    if fn(-100,os.fsencode(source),-100,os.fsencode(target),1):
        code=ctypes.get_errno()
        raise OSError(code,os.strerror(code))
    fd=os.open(target.parent,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def item_path(base,row):
    p=base/row["path"]
    if p.resolve()!=p:
        raise ValueError("resource path changed to symlink")
    return p

def source_stamp(row):
    return {k:v for k,v in row.items() if k!="path"}

def control_path(record):
    p=record.with_suffix(".control.json")
    if p.is_symlink():
        raise ValueError("unsafe transfer control")
    return p

def desired(record):
    p=control_path(record)
    if not p.exists():
        return "run"
    data=json.loads(p.read_text())
    if data.get("token")!=record.stem.removeprefix("tree-") or data.get("desired") not in ("run","pause","cancel"):
        raise ValueError("invalid transfer control identity")
    return data["desired"]

def acknowledge_control(state,record):
    if state["state"] in ("complete","cancelled"):
        return True
    # Once a destination was published, reconcile the receipt instead of
    # pretending that a late cancel could undo publication.
    if state["phase"]=="publish":
        target=Path(state["plan"]["target"])
        stage=target.parent/(".mcp-stage-tree-"+state["token"])/"payload"
        if present(target) and not present(stage):
            return False
    command=desired(record)
    if command in ("pause","cancel"):
        state.update(state="paused" if command=="pause" else "cancelled")
        save_state(record,state)
        return True
    return state["state"]=="paused"

def residue(state,record):
    plan=state["plan"]
    target=Path(plan["target"])
    stage=target.parent/(".mcp-stage-tree-"+state["token"])
    if stage.resolve()!=stage or target.parent.resolve()!=target.parent:
        raise ValueError("unsafe staging path")
    busy=worker_active(record)
    logical=allocated=count=0
    errors=0
    if present(stage):
        if not stage.is_dir() or stage.is_symlink():
            raise ValueError("staging root is not a directory")
        device=stage.stat().st_dev
        for base,dirs,files in os.walk(stage,followlinks=False):
            for name in dirs+files:
                p=Path(base)/name
                try:
                    info=p.lstat()
                    if info.st_dev!=device or stat.S_ISLNK(info.st_mode):
                        errors+=1
                        if name in dirs:dirs.remove(name)
                        continue
                    if stat.S_ISREG(info.st_mode):
                        count+=1
                        logical+=info.st_size
                        allocated+=info.st_blocks*512
                    elif not stat.S_ISDIR(info.st_mode):
                        errors+=1
                except OSError:
                    errors+=1
    active_after=worker_active(record)
    return dict(state="ok",token=state["token"],transfer_state=state["state"],source=plan["source"],
                destination=plan["target"],stage_exists=present(stage),logical_bytes=logical,
                allocated_file_bytes=allocated,file_count=count,read_errors=errors,
                worker_active=busy or active_after,stable_observation=not (busy or active_after or errors),
                cleanup_authorized=False,source_retained=True)

def observed(state,record):
    active=worker_active(record)
    command=desired(record)
    value=dict(summary(state),worker_active=active,desired=command,
               staging_retained=state["state"]!="complete")
    if state["state"] not in ("complete","cancelled","paused") and command!="run":
        value["control_pending"]=True
    if not active and state["state"]=="running":
        value["awaiting_worker"]=True
        value["eta_seconds"]=None
    return value

def transfer_control(request,record,source,op):
    # A tiny per-transaction control lease serializes conflicting commands.
    # It never locks GPU or unrelated transfers.
    lock_path=record.with_suffix(".control.lock")
    if lock_path.is_symlink():
        raise ValueError("unsafe control lock")
    with lock_path.open("a") as ctl:
        fcntl.flock(ctl,fcntl.LOCK_EX)
        state=load(record,request["file_request"]["token"],source)
        if state["state"] in ("complete","cancelled"):
            return observed(state,record)
        command=desired(record)
        if op=="tree_resume":
            if worker_active(record):
                raise ValueError("wait for worker to stop before resuming")
            if command=="cancel":
                raise ValueError("cancelled transfer cannot resume")
        else:
            wanted="pause" if op=="tree_pause" else "cancel"
            if command=="cancel":
                wanted="cancel"
            atomic(control_path(record),{"token":state["token"],"desired":wanted})
        batch_path=record.with_suffix(".lock")
        if batch_path.is_symlink():
            raise ValueError("unsafe batch lock")
        with batch_path.open("a") as batch:
            try: fcntl.flock(batch,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                if op=="tree_resume":
                    raise ValueError("transfer batch still active")
                return observed(load(record,state["token"],source),record)
            state=load(record,state["token"],source)
            if op=="tree_resume":
                if state["state"] in ("complete","cancelled") or desired(record)=="cancel":
                    return observed(state,record)
                atomic(control_path(record),{"token":state["token"],"desired":"run"})
                state.update(state="running")
                state.pop("error",None)
                save_state(record,state)
            elif not acknowledge_control(state,record):
                # A publish may have succeeded before its receipt was lost.
                if state["phase"]=="publish":
                    advance(state,record)
        if op=="tree_resume":
            return launch_worker(request,record,state)
        return observed(state,record)

def advance(state,record):
    plan=state["plan"]
    source,target=Path(plan["source"]),Path(plan["target"])
    stage=target.parent/(".mcp-stage-tree-"+state["token"])
    payload=stage/"payload"
    if stage.resolve()!=stage or target.parent.resolve()!=target.parent:
        raise ValueError("unsafe staging path")
    rows=plan["rows"]
    files=[r for r in rows if r["kind"]=="file"]
    if acknowledge_control(state,record):
        return state
    if state["phase"]=="publish":
        expected=state["publish_identity"]
        if not present(payload) and present(target):
            observed=stamp(target)
            if (observed["dev"],observed["ino"])!=(expected["dev"],expected["ino"]):
                raise ValueError("published destination identity mismatch")
            # Rename can alter root ctime, but never the child identities.
            actual=inventory(target)
            verified=state["verified_inventory"]
            if len(actual)!=len(verified) or any(
                    {k:v for k,v in a.items() if not (a["path"]=="." and k=="ctime")} !=
                    {k:v for k,v in b.items() if not (b["path"]=="." and k=="ctime")}
                    for a,b in zip(actual,verified)):
                raise ValueError("published tree changed before receipt recovery")
        elif present(payload) and not present(target):
            if stamp(payload)!=expected or inventory(payload)!=state["verified_inventory"]:
                raise ValueError("staged publication identity changed")
            if inventory(source)!=rows:
                raise ValueError("source changed before publication")
            no_replace(payload,target)
        else:
            raise ValueError("publication state ambiguous; no overwrite")
        state.update(state="complete",phase="complete")
        save_state(record,state)
        return state
    if present(target):
        raise ValueError("destination occupied; no overwrite")
    if state["phase"]=="allocate":
        stage.mkdir(mode=0o700,exist_ok=True)
        for row in rows:
            if row["kind"]=="dir":
                item_path(payload,row).mkdir(exist_ok=True)
        state.update(phase="copy",state="running")
        save_state(record,state)
    if not stage.is_dir() or stage.is_symlink():
        raise ValueError("staging directory missing")
    budget=BATCH
    # Each committed chunk is fsynced before progress is recorded. A crash
    # between write and commit leaves a tail that is truncated on the next step.
    while budget>0 and state["index"]<len(files):
        if acknowledge_control(state,record):
            return state
        started=time.monotonic()
        row=files[state["index"]]
        src=item_path(source,row)
        dst=item_path(payload,row)
        if stamp(src)!=source_stamp(row):
            raise ValueError("source changed: "+row["path"])
        off=state["offset"]
        amount=min(CHUNK,budget,row["size"]-off)
        if amount<0:
            raise ValueError("invalid journal offset")
        if state["phase"]=="copy":
            if not present(dst):
                if off:
                    raise ValueError("staged prefix missing")
                with dst.open("xb"):
                    pass
            info=stamp(dst)
            if info["kind"]!="file" or info["size"]<off:
                raise ValueError("staged prefix truncated")
            with src.open("rb") as inp,dst.open("r+b") as out:
                inp.seek(off)
                data=inp.read(amount)
                if len(data)!=amount:
                    raise ValueError("short source read")
                out.seek(off)
                out.write(data)
                out.truncate(off+amount)
                out.flush()
                os.fsync(out.fileno())
            state["copied_bytes"]+=amount
        elif state["phase"]=="verify":
            current=stamp(dst)
            if current["size"]!=row["size"]:
                raise ValueError("staged size mismatch")
            previous=state.get("verify_stamp")
            if off and current!=previous:
                raise ValueError("staged file changed during verification")
            state["verify_stamp"]=current
            with src.open("rb") as inp,dst.open("rb") as out:
                inp.seek(off);out.seek(off)
                a,b=inp.read(amount),out.read(amount)
            if len(a)!=amount or a!=b:
                raise ValueError("staged content mismatch")
            if stamp(dst)!=current:
                raise ValueError("staged file changed during verification")
            state["content_chain"]=digest([state["content_chain"],row["path"],off,amount,hashlib.sha256(a).hexdigest()])
            state["verified_bytes"]+=amount
        else:
            raise ValueError("invalid transfer phase")
        if stamp(src)!=source_stamp(row):
            raise ValueError("source changed during transfer")
        state["offset"]+=amount
        budget-=amount
        if state["offset"]==row["size"]:
            if state["phase"]=="copy":
                dst.chmod(row["mode"])
            else:
                state["verified_files"][row["path"]]=stamp(dst)
                state.pop("verify_stamp",None)
            state["index"]+=1
            state["offset"]=0
        timing_key="copy_seconds" if state["phase"]=="copy" else "verify_seconds"
        measured_key="copy_measured_bytes" if state["phase"]=="copy" else "verify_measured_bytes"
        state[timing_key]=state.get(timing_key,0)+max(0,time.monotonic()-started)
        state[measured_key]=state.get(measured_key,0)+amount
        save_state(record,state)
    if state["index"]==len(files):
        if state["phase"]=="copy":
            state.update(phase="verify",index=0,offset=0)
        else:
            if inventory(source)!=rows:
                raise ValueError("source inventory changed")
            actual=inventory(payload)
            if {r["path"]:r["kind"] for r in actual}!={r["path"]:r["kind"] for r in rows}:
                raise ValueError("staged tree layout changed")
            for row in actual:
                if row["kind"]=="file" and source_stamp(row)!=state["verified_files"].get(row["path"]):
                    raise ValueError("staged file changed after verification")
            state.update(phase="publish",publish_identity=stamp(payload),verified_inventory=actual,
                         content_manifest_sha256=state["content_chain"])
        save_state(record,state)
    return state

def worker_active(record):
    lock_path=record.with_suffix(".worker.lock")
    if not lock_path.exists():
        return False
    if lock_path.is_symlink():
        raise ValueError("unsafe worker lock")
    with lock_path.open("r") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False

def launch_worker(request,record,state):
    if state["state"] in ("complete","cancelled","paused") or desired(record)!="run":
        return observed(state,record)
    code=request.get("worker_source")
    if not isinstance(code,str) or not code:
        raise ValueError("registered worker source unavailable")
    lock_path=record.with_suffix(".worker.lock")
    if lock_path.is_symlink():
        raise ValueError("unsafe worker lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(summary(state),worker_active=True)
        # The source is supplied by StorageService from its own committed
        # module, never from the caller. Only this exact transaction is run.
        worker_request={"workspace_roots":request["workspace_roots"],"registered_source":request.get("registered_source"),"file_request":{
            "op":"tree_continue","path":state["plan"]["source"],"token":state["token"],"preview":False,
            "source_id":state["plan"].get("source_id")}}
        args=[sys.executable,"-c",code,"--worker",json.dumps(worker_request),str(lock.fileno())]
        log_path=record.with_suffix(".worker.log")
        if log_path.is_symlink():
            raise ValueError("unsafe worker log")
        with log_path.open("a") as log:
            child=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                start_new_session=True,pass_fds=(lock.fileno(),))
        return dict(summary(state),worker_active=True,worker_pid=child.pid)

def worker(request,fd):
    # Keep the inherited lease for the entire independent worker lifetime.
    os.fstat(fd)
    while True:
        row=operate(request)
        print(json.dumps(row),flush=True)
        if row["state"] in ("complete","incomplete","paused","cancelled"):
            return
        if row["state"]=="busy":
            time.sleep(0.25)

def operate(request):
    roots=[Path(x) for x in request["workspace_roots"]]
    if any(not p.is_absolute() or p.resolve()!=p for p in roots):
        raise ValueError("unsafe workspace root")
    req=request["file_request"]
    if not isinstance(req,dict) or set(req)-{"op","path","destination","transaction_id","token","preview","source_id"}:
        raise ValueError("invalid transfer request")
    op=req.get("op")
    registered=request.get("registered_source")
    root,source=select_source(roots,req,registered)
    if op=="tree_copy" and req.get("preview",True) is True:
        plan=make_plan(roots,req,registered)
        return dict(state="preview",token=digest(plan),source=plan["source"],destination=plan["target"],total_bytes=plan["total_bytes"],file_count=plan["file_count"],source_retained=True)
    token=req.get("token")
    record=record_path(root,token)
    if op=="tree_attest":
        state=load(record,token,source)
        plan=state["plan"]
        if not req.get("source_id") or plan.get("source_id")!=req["source_id"]:
            raise ValueError("registered source identity differs from transfer")
        if state["state"]!="complete" or worker_active(record):
            raise ValueError("transfer not complete or worker still active")
        if state["verified_bytes"]!=plan["total_bytes"] or not state.get("content_manifest_sha256"):
            raise ValueError("transfer verification absent")
        if inventory(source)!=plan["rows"]:
            raise ValueError("source changed after copy")
        _,target=safe(plan["target"],roots)
        actual=inventory(target)
        verified=state["verified_inventory"]
        # Rename modifies root ctime. All remaining metadata must still match
        # the byte-verified staging tree, including child file identities.
        if len(actual)!=len(verified) or any(
                {k:v for k,v in a.items() if not (a["path"]=="." and k=="ctime")} !=
                {k:v for k,v in b.items() if not (b["path"]=="." and k=="ctime")}
                for a,b in zip(actual,verified)):
            raise ValueError("destination changed after verification")
        return dict(summary(state),state="attested",source_id=plan["source_id"],
                    source_inventory_sha256=digest(plan["rows"]),
                    destination_inventory_sha256=digest(actual))
    if op=="tree_status":
        return observed(load(record,token,source),record)
    if op=="tree_residue":
        return residue(load(record,token,source),record)
    if op in ("tree_pause","tree_cancel","tree_resume"):
        if req.get("preview") is not False:
            raise ValueError("explicit transfer control required")
        return transfer_control(request,record,source,op)
    if op=="tree_run":
        if req.get("preview") is not False:
            raise ValueError("explicit continuation required")
        return launch_worker(request,record,load(record,token,source))
    if op not in ("tree_copy","tree_continue") or req.get("preview") is not False:
        raise ValueError("explicit transfer commit or continuation required")
    root.mkdir(exist_ok=True)
    record.parent.mkdir(exist_ok=True)
    lock_path=record.with_suffix(".lock")
    if lock_path.is_symlink():
        raise ValueError("unsafe lock")
    with lock_path.open("a") as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return dict(state="busy",token=token,source=str(source))
        if record.exists():
            state=load(record,token,source)
            if op=="tree_copy":
                return summary(state)
            if state["state"] in ("complete","paused","cancelled"):
                return summary(state)
        else:
            if op!="tree_copy":
                raise ValueError("no committed transfer")
            plan=make_plan(roots,req,registered)
            if digest(plan)!=token:
                raise ValueError("transfer preview changed")
            stage=Path(plan["target"]).parent/(".mcp-stage-tree-"+token)
            if present(stage):
                raise ValueError("unexpected staging directory")
            state=dict(token=token,plan=plan,state="running",phase="allocate",index=0,offset=0,copied_bytes=0,verified_bytes=0,content_chain=digest([]),verified_files={})
            manifest=record.with_suffix(".plan.json")
            if present(manifest):
                if manifest.is_symlink() or json.loads(manifest.read_text())!=plan:
                    raise ValueError("immutable transfer manifest conflict")
            else:
                atomic(manifest,plan)
            save_state(record,state)
        try:
            state.pop("error",None)
            if state["state"]!="complete":
                state["state"]="running"
            advance(state,record)
        except (OSError,ValueError) as exc:
            state.update(state="incomplete",error=str(exc)[:1000])
            save_state(record,state)
        return summary(state)

if __name__=="__main__":
    try:
        if len(sys.argv)==4 and sys.argv[1]=="--worker":
            worker(json.loads(sys.argv[2]),int(sys.argv[3]))
        else:
            print(json.dumps(operate(json.load(sys.stdin)),ensure_ascii=False))
    except (OSError,ValueError,KeyError,TypeError) as error:
        print(json.dumps({"error":str(error)},ensure_ascii=False))
