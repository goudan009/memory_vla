"""Read-only path reference audit. Absence of evidence is not deletion authority."""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import stat
import sys

TERMINAL={"complete","completed","failed","cancelled","paused","stopped","interrupted","deleted","exited"}
# Only inspect structured path values, not logs, secrets or full process args.
def matches(value,target):
    if not isinstance(value,str) or not value.startswith("/") or "\x00" in value:
        return False
    p=Path(value)
    if ".." in p.parts:
        return False
    return p==target or target in p.parents

def references(value,target,field="",depth=0):
    if depth>24:
        return []
    if isinstance(value,dict):
        return [r for k,v in value.items() if isinstance(k,str) and k not in ("log","log_tail","stdout","stderr","notes","error")
                for r in references(v,target,field+"."+k if field else k,depth+1)]
    if isinstance(value,list):
        return [r for i,v in enumerate(value) for r in references(v,target,f"{field}[{i}]",depth+1)]
    return [field] if matches(value,target) else []

def report_processes(target,proc=Path("/proc")):
    hits=[];errors=0;checked=0
    for p in proc.iterdir():
        if not p.name.isdecimal() or int(p.name)==os.getpid():
            continue
        try:
            if p.stat().st_uid!=os.getuid():
                continue
            checked+=1
            evidence=set()
            for arg in (p/"cmdline").read_bytes().split(b"\0"):
                text=arg.decode("utf-8",errors="replace")
                if matches(text,target) or ("=" in text and matches(text.split("=",1)[1],target)):
                    evidence.add("argument")
            for name in ("cwd","exe"):
                try:
                    value=os.readlink(p/name)
                    if matches(value,target):evidence.add(name)
                except FileNotFoundError: pass
                except PermissionError: errors+=1
            try:
                for fd in (p/"fd").iterdir():
                    try:
                        if matches(os.readlink(fd).removesuffix(" (deleted)"),target):
                            evidence.add("open_file")
                    except FileNotFoundError:pass
                    except PermissionError:errors+=1
            except FileNotFoundError:pass
            except PermissionError:errors+=1
            if evidence:
                hits.append(dict(pid=int(p.name),evidence=sorted(evidence)))
        except (FileNotFoundError,ProcessLookupError):pass
        except (OSError,ValueError):errors+=1
    return dict(owned_processes_checked=checked,process_references=hits,process_read_errors=errors)

def audit(request):
    path=Path(request["path"])
    if not path.is_absolute() or path.resolve()!=path or not path.exists():
        raise ValueError("exact existing registered real resource required")
    project=Path(request["project"])
    training=Path(request["training"])
    markers=[]
    for root in (project/"Output/B1k2026/v0",):
        for version in ("v00","v01","v02","v03"):
            base=root/version
            markers.extend(base.glob("train*/job.json"))
            markers.extend(base.glob("train*/preflight*/job.json"))
            markers.extend(base.glob("train*/continuations/*/job.json"))
    markers.extend(training.glob("*/job.json"))
    hits=[];errors=[];checked=0
    for marker in sorted(set(markers)):
        try:
            if marker.resolve()!=marker or marker.stat().st_size>16*1024*1024:
                raise ValueError("unsafe or oversized metadata")
            plan=json.loads(marker.read_text())
            status_path=marker.parent/"status.json"
            state=json.loads(status_path.read_text()).get("state","unknown") if status_path.is_file() and not status_path.is_symlink() else "unknown"
            checked+=1
            fields=references(plan,path)
            if fields:
                hits.append(dict(run_id=plan.get("run_id",marker.parent.name),state=state,
                                 classification="historical" if state in TERMINAL else "potentially_active",fields=fields[:32]))
        except (OSError,ValueError,TypeError) as exc:
            errors.append(dict(record=marker.name,reason=type(exc).__name__))
    observed=report_processes(path)
    return dict(state="ok",path=str(path),training_records_checked=checked,training_references=hits[:100],
                training_reference_count=len(hits),metadata_errors=errors[:20],metadata_error_count=len(errors),
                **observed,coverage="owned processes and native training metadata only",cleanup_authorized=False)

if __name__=="__main__":
    try:print(json.dumps(audit(json.load(sys.stdin))))
    except (OSError,ValueError,KeyError,TypeError) as exc:print(json.dumps({"error":str(exc)}))
