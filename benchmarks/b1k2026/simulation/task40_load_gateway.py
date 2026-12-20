"""Exact Issue #76 diagnostic bridge; no arbitrary paths, script or commands.

The normal registered native job lifecycle owns receipts. It freezes an
audited source subset from the installed commit into its own run directory.
Isaac state, appdata, and writes remain inside this engineering job.
"""
import argparse
import hashlib
import io
import json
import re
import shlex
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


def warm_trace(run, report, unit):
    trace=report.get("traces",{}).get(unit,{})
    path=run/unit/"load-readback-trace.jsonl"
    probe.require(path.resolve()==path and path.is_file() and path.name==trace.get("file")
                  and 0<path.stat().st_size==trace.get("size")<=32*1024*1024
                  and probe.sha(path)==trace.get("sha256"),"native same-scene trace integrity failed")
    return path,trace


def cold_reference(job_id,spec):
    probe.require(isinstance(job_id,str) and re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}",job_id),
                  "exact independent cold reference job required")
    run=OFFICIAL/"outputs/benchmarks/web"/job_id
    plan,state,report=map(probe.read_receipt,(run/"plan.json",run/"state.json",run/"same-scene-aa.json"))
    old=plan.get("config",{})
    probe.require(plan.get("id")==job_id and old.get("mode")==probe.WARM_AA_MODE and old.get("repeat")==1
                  and old.get("execution_commit")==spec.get("execution_commit") and state.get("status")=="complete"
                  and report.get("passed") is True and report.get("startups")==["cold"]
                  and report.get("registered_units")==list(probe._AA_UNITS[:1])
                  and report.get("formal_or_mass_trial") is False and report.get("protocol_sha256")==probe.warm_protocol(spec),
                  "independent cold reference does not match the native protocol")
    path,trace=warm_trace(run,report,probe._AA_UNITS[0])
    return dict(job_id=job_id,report_sha256=probe.sha(run/"same-scene-aa.json"),
                trace_sha256=trace["sha256"],worker_pid=report["worker_pid"],
                worker_start_ticks=report["worker_start_ticks"]),path


def prepare(manager,request, *, identity_only=False):
    probe.require(Path(manager.root).resolve()==OFFICIAL,"not the registered native bridge")
    warm=request.get("mode")==probe.WARM_AA_MODE
    native=probe.warm_readback_request(request) if warm else probe.spec_request(request)
    if warm:
        probe.require(not identity_only and ((request["repeat"]==1)!=("cold_job" in request)),
                      "register a single cold reference before the paired warm validation")
    ident,_=source_identity()
    checkout=dict(identity=ident,certificate=resolve_receipt())
    report=probe.prepare(manager,native,gateway=checkout,identity_only=identity_only)
    if warm:
        cold=cold_reference(request["cold_job"],report["stages"][0]["spec"])[0] if "cold_job" in request else None
        report=probe.bind_warm_plan(report,OFFICIAL,request,ident["execution_commit"],independent_cold=cold)
    stage=report["stages"][0]
    stage["argv"]=["python3","-m",GATEWAY,"--run","{run}"]
    if warm:
        report["commands"]=[shlex.join(stage["argv"])]
    report["source_files"] += ["benchmarks/b1k2026/simulation/task40_load_gateway.py",
                               "benchmarks/b1k2026/simulation/task40_load_mass.py"]
    return report


def relay(run):
    read=probe.read_receipt
    approved=OFFICIAL/"outputs/benchmarks/web"
    probe.require(run.resolve()==run and run.parent==approved and
                  re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}",run.name),
                  "native gateway must own a fresh registered benchmark run")
    state,plan,spec=map(read,(run/"state.json",run/"plan.json",run/"load-readback-spec.json"))
    config=plan.get("config",{})
    warm=config.get("mode")==probe.WARM_AA_MODE
    report_name="same-scene-aa.json" if warm else "load-readback.json"
    probe.require(state.get("status")=="running" and plan.get("id")==run.name
                  and not (run/report_name).exists() and not (run/report_name).is_symlink()
                  and len(plan.get("stages",[]))==1 and plan["stages"][0]["spec"]==spec
                  and plan["stages"][0]["report"]==report_name,"registered benchmark plan and gate receipt changed")
    req=probe.request_from_spec(spec)
    probe.preview_binding(req,spec)
    if warm:
        request={k:config[k] for k in ("kind","mode","notes","gpu","repeat","opt_in_same_scene_reuse","cold_job") if k in config}
        probe.require(probe.warm_readback_request(request)==req and req["phase"]=="readback_only"
                      and config["native_readback_spec"]==spec and config["execution_commit"]==spec["execution_commit"]
                      and config["units"]==list(probe._batch_units(config["repeat"]))
                      and ((config["repeat"]==1)==(config["independent_cold"] is None)==("cold_job" not in config))
                      and (config["repeat"]==1 or config["independent_cold"]==cold_reference(config["cold_job"],spec)[0]),
                      "registered warm plan no longer matches its frozen scope")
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
    report=childrun/report_name
    if warm:
        probe.receipt(childrun/"plan.json",plan)
        probe.receipt(childrun/"state.json",state)
        argv=[sys.executable,*probe.warm_argv(childrun/"plan.json",report)[1:]]
    else:
        childspec=childrun/"load-readback-spec.json"
        probe.receipt(childspec,spec)
        argv=[sys.executable,"-m","benchmarks.b1k2026.simulation.task40_load_readback",
              "--spec",str(childspec),"--output",str(report)]
    child=subprocess.Popen(argv,cwd=work)
    def terminate(*_):
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=35)
    signal.signal(signal.SIGTERM,terminate)
    signal.signal(signal.SIGINT,terminate)
    status=child.wait()
    if report.is_file() and not report.is_symlink():
        evidence=read(report)
        if warm:
            if status!=0 or evidence.get("passed") is not True:
                probe.receipt(run/report.name,dict(evidence,passed=False))
                return status or 1
            for unit in config["units"]:
                warm_trace(childrun,evidence,unit)
                (childrun/unit).rename(run/unit)
        else:
            trace=childrun/"load-readback-trace.jsonl"
            if trace.is_file() and not trace.is_symlink():
                probe.require(evidence.get("trace",{}).get("sha256")==probe.sha(trace),
                              "isolated trace bytes changed")
                trace.rename(run/trace.name)
        report.rename(run/report.name)
    elif warm:
        probe.receipt(run/report_name,dict(passed=False,returncode=status,
                      error="isolated same-scene worker stopped before verified receipt; see native log"))
        return 1
    return status


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True,type=Path)
    run=p.parse_args().run
    try:
        return relay(run)
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError,TypeError,KeyError) as exc:
        if run.parent==OFFICIAL/"outputs/benchmarks/web" and run.resolve()==run and run.is_dir():
            try:
                warm=probe.read_receipt(run/"plan.json").get("config",{}).get("mode")==probe.WARM_AA_MODE
                expect=run/("same-scene-aa.json" if warm else "load-readback.json")
                if not expect.exists() and not expect.is_symlink():
                    probe.receipt(expect,dict(passed=False,error=dict(type=type(exc).__name__,message=str(exc)[:300])))
            except (OSError,ValueError):
                pass
        return 1

if __name__=="__main__":
    raise SystemExit(main())


def trace_page(root,job_id,offset,limit, *, unit=None):
    read=probe.read_receipt
    probe.require(re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}",job_id) and
                  type(offset) is int and offset>=0 and type(limit) is int and 1<=limit<=50,
                  "native trace needs exact job and 1–50 rows")
    root=Path(root).resolve()
    run=root/"outputs/benchmarks/web"/job_id
    probe.require(run.is_dir() and run.resolve()==run,"native receipt missing")
    plan,state=map(read,(run/"plan.json",run/"state.json"))
    config=plan.get("config",{})
    probe.require(plan.get("id")==job_id,"native trace is not bound to this job")
    if config.get("mode")==probe.WARM_AA_MODE:
        probe.require(state.get("status")=="complete" and isinstance(unit,str)
                      and unit in probe._batch_units(config.get("repeat")),"exact completed same-scene unit required")
        report_path=run/"same-scene-aa.json"
        report=read(report_path)
        probe.require(report.get("passed") is True and unit in report.get("registered_units",[]),
                      "same-scene trace is not a verified terminal receipt")
        f,trace=warm_trace(run,report,unit)
    else:
        probe.require(unit in (None,"") and config.get("mode")==probe.MODE
                      and state.get("status") in ("complete","stopped","failed","interrupted"),
                      "A3 trace is not an immutable terminal receipt")
        report_path=run/"load-readback.json"
        trace=read(report_path).get("trace",{})
        f=run/"load-readback-trace.jsonl"
        probe.require(trace.get("file")==f.name and f.resolve()==f and f.is_file() and
                      f.stat().st_size==trace.get("size") and f.stat().st_size<=24*1024*1024 and
                      probe.sha(f)==trace.get("sha256"),"native A3 trace integrity cannot be verified")
    rows=[]; total=0
    with f.open("r") as reader:
        for i,line in enumerate(reader):
            total=i+1
            if offset<=i<offset+limit:
                row=json.loads(line)
                probe.require(row.get("tick")==i+1,"native A3 trace index mismatch")
                rows.append(row)
    return dict(available=True,offset=offset,total=total,next_offset=offset+len(rows) if offset+len(rows)<total else None,
                items=rows,sha256=trace["sha256"],receipt_sha256=probe.sha(report_path))
