"""Owner-operated native A3 launcher, independent of production Workbench.

Uses the already validated native BenchmarkManager on its own managed worktree.
No network listener, production service restart, certificate catalog mutation, or
installation. This is a CLI for the registered simulator host, not an HTTP route.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from . import task40_load_readback as probe

OFFICIAL = Path("/nvme3/projects/memory_vla")


def verify_checkout(expected):
    def git(*argv):
        return subprocess.check_output(["git","-C",str(probe.ROOT),*argv],text=True,timeout=10).strip()
    require=probe.require
    require(probe.ROOT!=OFFICIAL and
            not probe.ROOT.is_relative_to(OFFICIAL) and
            probe.ROOT.parent!=Path("/tmp"),
            "use a managed detached worktree outside production and ephemeral shared /tmp")
    require(re.fullmatch("[a-f0-9]{40}",expected) and git("rev-parse","HEAD")==expected,
            "isolated checkout commit changed")
    require(not git("status","--porcelain","--untracked-files=no"),
            "isolated checkout has modified tracked code")
    require(probe.ROOT.resolve()==probe.ROOT and
            (probe.ROOT/"outputs/benchmarks/web").resolve().is_relative_to(probe.ROOT),
            "outputs must stay inside isolated checkout")


def resolve_receipt():
    read=probe.read_receipt
    cert=probe.FRESH_CERT
    root=OFFICIAL/"outputs/benchmarks/web"/cert
    require=probe.require
    require(root.resolve()==root,"unsafe root for approved certification receipt")
    state,report=read(root/"state.json"),read(root/"restore.json")
    require(state.get("status")=="complete" and report.get("passed") is True and
            probe.STAGE in report.get("certified_stage_ids",[]),
            "approved certification has not passed the physical grab occurrence")
    d=report.get("bundle_sha256")
    require(probe.certificate_allowed(cert,d) and probe.sha(root/"stage_bundle.json")==d,
            "approved bundle binding changed")
    return cert,d


def request_ok(gpu, mass=None, pair=None, positive_job=None, positive_sha=None):
    fields=(mass,pair,positive_job,positive_sha)
    probe.require(all(x is None for x in fields) or all(x is not None for x in fields),
                  "mass, repeat and verified positive job/SHA must be supplied together")
    trial=mass is not None
    request=dict(kind=probe.KIND,mode=probe.MODE,gpu=gpu,
        notes="Issue #76 A3: isolated native measurement positive, no mass change",
        episode=8180,seed=42,max_steps=probe.MASS_MAX_STEPS if trial else probe.MAX_STEPS,phase="mass_only" if trial else "readback_only")
    if trial:
        request.update(notes="Issue #76 A3: isolated mass at fixed native hold onset",mass_scale=mass,
                       pair=pair,positive_job=positive_job,positive_sha256=positive_sha)
    return probe.spec_request(request)


def preview(manager, request, expected):
    cert,d=resolve_receipt()
    os.environ.update(TASK40_LOAD_READONLY_PROJECT=str(OFFICIAL),
                      TASK40_LOAD_CERTIFICATE=cert,TASK40_LOAD_CERTIFICATE_SHA256=d)
    plan=manager.prepare(request)
    spec=plan["stages"][0]["spec"]
    binding=probe.preview_binding(request,spec)
    digest=hashlib.sha256(probe.blob(dict(commit=expected,spec_sha256=binding))).hexdigest()
    return plan,digest,cert,d


def _receipt(report, digest, cert, certificate_sha256):
    return dict(ready=report["ready"],preview_sha256=digest,certificate_job=cert,
        certificate_sha256=certificate_sha256,gpu=report["gpu"]["index"],
        available_mib=report["gpu"]["free_mb"],required_mib=report["required_free_mb"],
        research_denominator_eligible=False)


def main():
    from workbench.jobs.benchmarks import BenchmarkManager
    parser=argparse.ArgumentParser()
    parser.add_argument("--expected-commit",required=True)
    parser.add_argument("--gpu",type=int,choices=(0,1),required=True)
    parser.add_argument("--submit-preview")
    parser.add_argument("--mass",type=float,choices=probe.SCALES)
    parser.add_argument("--pair",type=int,choices=(1,2,3))
    parser.add_argument("--positive-job")
    parser.add_argument("--positive-sha256")
    a=parser.parse_args()
    verify_checkout(a.expected_commit)
    manager=BenchmarkManager(probe.ROOT)
    request=request_ok(a.gpu,a.mass,a.pair,a.positive_job,a.positive_sha256)
    if a.submit_preview is None:
        print(json.dumps(_receipt(*preview(manager,request,a.expected_commit))))
        return
    # An explicit authorization channel and GPU allocation must already exist.
    # The isolation-only lock prevents a duplicate of this experiment, not a
    # lock over independent Workbench or unrelated GPU consumers.
    manager.output.mkdir(parents=True,exist_ok=True)
    with (manager.output/".task40-a3.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify_checkout(a.expected_commit)
        plan,digest,cert,d=preview(manager,request,a.expected_commit)
        probe.require(plan["ready"] and a.submit_preview==digest,
                      "approved complete native preview required again")
        result=manager.start(request)
        print(json.dumps(dict(_receipt(plan,digest,cert,d),job_id=result["job"]["id"],
                              accepted_state=result["job"]["status"])))

if __name__=="__main__":
    main()
