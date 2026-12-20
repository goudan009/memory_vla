"""Exact Issue #76 diagnostic bridge; no arbitrary paths, script or commands.

The normal registered native job lifecycle owns receipts. It freezes an
audited source subset from the installed commit into its own run directory.
Isaac state, appdata, and writes remain inside this engineering job.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import signal
import subprocess
import sys
import tarfile

from . import task40_load_readback as probe
from .task40_load_operator import OFFICIAL, resolve_receipt

GATEWAY="benchmarks.b1k2026.simulation.task40_load_gateway"
SCOPE=("benchmarks/b1k2026","workbench","evaluation/scripts","evaluation/V_1_2/runtime_compat","src","train")
# Only relevant source packages; no model weights, old runs, assets, or reports.
EXCLUDED=("outputs","Output","reports","checkpoints")
MAX_SOURCE_BYTES=1024*1024*120


def git(*args,timeout=45):
    return subprocess.check_output(["git","-C",str(OFFICIAL),*args],timeout=timeout)


def source_identity(commit=None):
    commit=git("rev-parse","HEAD").decode().strip() if commit is None else commit
    import re
    probe.require(re.fullmatch("[a-z0-9]{40}",commit) is not None and
                  git("rev-parse","HEAD").decode().strip()==commit,
                  "currently installed code revision changed after native preview")
    # git archive reads immutable tracked objects, never the live dirty tree.
    listing=git("ls-tree","-r","-z",commit,"--",*SCOPE).decode().rstrip("\0").split("\0")
    paths=[]
    for line in listing:
        info,_,name=line.partition("\t")
        if info.split()[0] in ("100644","100755") and Path(name).suffix in (".py",".json",".yaml",".yml",".toml"):
            paths.append(name)
    probe.require(len(paths)>15,"native source tree is incomplete")
    archive=git("archive","--format=tar",commit,"--",*paths)
    probe.require(0<len(archive)<=MAX_SOURCE_BYTES,"invalid isolated source cap")
    manifest=read_archive(archive)
    probe.require(probe.SOURCE in manifest and
        all(manifest.get(p)==probe.sha(OFFICIAL/p) for p in (
            probe.SOURCE,"benchmarks/b1k2026/simulation/task40_load_gateway.py",
            "benchmarks/b1k2026/simulation/task40_load_mass.py")),
        "isolated launcher must execute the reviewed installed code")
    return dict(execution_commit=commit,gateway_source_sha256=hashlib.sha256(probe.blob(manifest)).hexdigest(),
                gateway_receipts_root=str(OFFICIAL/"outputs/benchmarks/web")),archive


def read_archive(payload,output=None):
    result={}
    with tarfile.open(fileobj=io.BytesIO(payload),mode="r:") as tar:
        for m in tar:
            path=Path(m.name)
            probe.require(not path.is_absolute() and ".." not in path.parts and not any(x in EXCLUDED for x in path.parts)
                          and any(m.name==p or p.startswith(m.name+"/") or m.name.startswith(p+"/") for p in SCOPE),
                          "unexpected archived source path")
            if m.isdir():
                continue
            probe.require(m.isfile() and m.name not in result,"archive contains non-regular or duplicate source")
            body=tar.extractfile(m).read()
            result[m.name]=hashlib.sha256(body).hexdigest()
            if output is not None:
                p=output/path
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open("xb") as f:
                    f.write(body)
    return result


def prepare(manager,request, *, identity_only=False):
    probe.require(Path(manager.root).resolve()==OFFICIAL,"not the registered native bridge")
    probe.spec_request(request)
    ident,_=source_identity()
    cert=resolve_receipt()
    checkout=dict(identity=ident,certificate=cert)
    report=(probe.prepare(manager,request,gateway=checkout,identity_only=True) if identity_only
            else probe.prepare(manager,request,gateway=checkout))
    stage=report["stages"][0]
    stage["argv"]= ["python3","-m",GATEWAY,"--run","{run}"]
    report["source_files"] += ["benchmarks/b1k2026/simulation/task40_load_gateway.py",
                               "benchmarks/b1k2026/simulation/task40_load_mass.py"]
    return report


def relay(run):
    read=probe.read_receipt
    import re
    approved=OFFICIAL/"outputs/benchmarks/web"
    probe.require(run.resolve()==run and run.parent==approved and
                  re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}",run.name) and
                  not (run/"load-readback.json").exists(),
                  "native gateway must own a fresh registered benchmark run")
    state,plan,spec=map(read,[run/"state.json",run/"plan.json",run/"load-readback-spec.json"])
    probe.require(state.get("status")=="running" and plan.get("id")==run.name and
                  len(plan.get("stages",[]))==1 and plan["stages"][0]["spec"]==spec,
                  "registered benchmark plan and gate receipt changed")
    req=probe.request_from_spec(spec)
    probe.preview_binding(req,spec)
    ident,archive=source_identity(spec["execution_commit"])
    probe.require(all(spec[k]==v for k,v in ident.items()),"archived worker changed after submit")
    _,uuid=probe.gpu_identity(spec["gpu"],allow_idle_blender=spec.get(probe.SHARE_FIELD,False),
                             allow_a3_concurrency=spec.get(probe.CONCURRENCY_FIELD,False))
    probe.require(uuid==spec["gpu_uuid"],"registered simulation GPU changed")
    work=run/"isolated-source"
    work.mkdir(mode=0o700,exist_ok=False)
    probe.require(hashlib.sha256(probe.blob(read_archive(archive,work))).hexdigest()==ident["gateway_source_sha256"],
                  "isolated source content mismatch")
    childrun=work/"outputs/benchmarks/web"/run.name
    childrun.mkdir(parents=True,exist_ok=False)
    probe.receipt(childrun/"load-readback-spec.json",spec)
    child=subprocess.Popen([sys.executable,"-m","benchmarks.b1k2026.simulation.task40_load_readback",
         "--spec",str(childrun/"load-readback-spec.json"),
         "--output",str(childrun/"load-readback.json")],cwd=work)
    def terminate(*_):
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=35)
    signal.signal(signal.SIGTERM,terminate)
    signal.signal(signal.SIGINT,terminate)
    status=child.wait()
    report=childrun/"load-readback.json"
    if report.is_file() and not report.is_symlink():
        evidence=read(report)
        trace=childrun/"load-readback-trace.jsonl"
        if trace.is_file() and not trace.is_symlink():
            probe.require(evidence.get("trace",{}).get("sha256")==probe.sha(trace),
                          "isolated trace bytes changed")
            trace.rename(run/trace.name)
        report.rename(run/report.name)
    return status


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True,type=Path)
    args=p.parse_args()
    expect=args.run/"load-readback.json"
    try:
        return relay(args.run)
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
        # Leave a useful terminal receipt only inside the known run.
        if (args.run.parent==OFFICIAL/"outputs/benchmarks/web" and args.run.resolve()==args.run
                and args.run.is_dir() and not expect.exists() and not expect.is_symlink()):
            probe.receipt(expect,dict(passed=False,error=dict(type=type(exc).__name__,message=str(exc)[:300])))
        return 1

if __name__=="__main__":
    raise SystemExit(main())


def trace_page(root,job_id,offset,limit):
    read=probe.read_receipt
    import re
    probe.require(re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}",job_id) and
                  type(offset) is int and offset>=0 and type(limit) is int and 1<=limit<=50,
                  "native A3 trace needs exact job and 1–50 rows")
    root=Path(root).resolve()
    run=root/"outputs/benchmarks/web"/job_id
    probe.require(run.is_dir() and run.resolve()==run,"native A3 receipt missing")
    plan=read(run/"plan.json")
    state=read(run/"state.json")
    probe.require(plan.get("id")==job_id and plan.get("config",{}).get("mode")==probe.MODE and
        state.get("status") in ("complete","stopped","failed","interrupted"),
        "A3 trace is not an immutable terminal receipt")
    report=read(run/"load-readback.json")
    trace=report.get("trace",{})
    f=run/"load-readback-trace.jsonl"
    probe.require(trace.get("file")==f.name and f.resolve()==f and f.is_file() and
                  f.stat().st_size==trace.get("size") and f.stat().st_size<=24*1024*1024 and
                  probe.sha(f)==trace.get("sha256"),
                  "native A3 trace integrity cannot be verified")
    rows=[]; total=0
    with f.open("r") as reader:
        for i,line in enumerate(reader):
            total=i+1
            if offset<=i<offset+limit:
                row=json.loads(line)
                probe.require(row.get("tick")==i+1,"native A3 trace index mismatch")
                rows.append(row)
    return dict(available=True,offset=offset,total=total,next_offset=offset+len(rows) if offset+len(rows)<total else None,
                items=rows,sha256=trace["sha256"],receipt_sha256=probe.sha(run/"load-readback.json"))
