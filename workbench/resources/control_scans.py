"""Read-only registered candidate reports. Never authorizes training."""
import hashlib
import json
from pathlib import Path
import re

NAME = re.compile(r"task([0-9]{3})-scan-v([0-9]{3,6})\.json")
SCHEMA = "physical23-candidate-scan-v1"

def scan_catalog(project, task_id=40, report_id=None):
    if type(task_id) is not int or not 0 <= task_id < 100:
        raise ValueError("invalid task")
    recordings=recording_catalog(project,task_id)
    root=Path(project).resolve()/"outputs"/"b1k2026_control_scope"
    if root.is_symlink():
        raise ValueError("invalid scan report root")
    files={}
    if root.is_dir():
        for path in root.iterdir():
            match=NAME.fullmatch(path.name)
            if match and int(match[1])==task_id and path.is_file() and not path.is_symlink():
                files[path.stem]=path
    ids=sorted(files,key=lambda k:int(k.rsplit("v",1)[1]),reverse=True)
    if report_id is not None and report_id not in files:
        raise ValueError("unknown registered scan report")
    if not ids:
        return dict(available=False,task_id=task_id,reports=[],training_ready=False,
                    execution_verified=False,reason="尚无已保存的真实数据扫描报告",
                    recording_catalog=recordings)
    selected=report_id or ids[0]
    path=files[selected]
    if path.stat().st_size>32*1024*1024:
        raise ValueError("scan report exceeds size limit")
    raw=path.read_bytes()
    report=json.loads(raw)
    if (report.get("schema")!=SCHEMA or report.get("task_id")!=task_id
            or report.get("training_ready") is not False or report.get("execution_verified") is not False):
        raise ValueError("invalid candidate scan identity")
    return dict(available=True,task_id=task_id,report_id=selected,reports=ids,
                report_sha256=hashlib.sha256(raw).hexdigest(),recording_catalog=recordings,
                **({"gripper_timing":report["gripper_timing"]} if "gripper_timing" in report else {}),
                **{k:report[k] for k in ("source_episodes","registry_sha256","manifest_sha256",
                    "scanner_sha256","scope_sha256","thresholds","threshold_units","stage_options",
                    "scopes","native_horizon","summary","training_ready","execution_verified","limitations")})

JOB = re.compile(r"\d{8}-\d{6}-[a-f0-9]{8}")
CERT = "control-scope-recording-certificate.json"

def recording_catalog(project, task_id):
    """Compact certificate inventory, not a dataset manifest or a training gate.

    Deliberately does not rehash every frame on a resource page request.
    The offline audit is the authority for the recorded frame hashes.
    """
    root = Path(project).resolve()/"outputs/benchmarks/web"
    rows, rejected = [], 0
    if task_id != 40 or not root.is_dir() or root.resolve() != root:
        return dict(certified=0,rejected=0,recordings=[],training_ready=False)
    for directory in sorted(root.iterdir(),reverse=True):
        if not JOB.fullmatch(directory.name) or not directory.is_dir() or directory.is_symlink():
            continue
        cert_path = directory/CERT
        if not cert_path.exists() and not cert_path.is_symlink():
            continue
        try:
            files = [cert_path,directory/"control-scope.json",directory/"control-scope-spec.json"]
            if any(p.is_symlink() or not p.is_file() or p.stat().st_size>2*1024*1024 for p in files):
                raise ValueError("invalid certificate artifacts")
            raw,report_raw,spec_raw = (p.read_bytes() for p in files)
            c,report,spec = (json.loads(v) for v in (raw,report_raw,spec_raw))
            n=c["frame_count"]
            if (c["schema"]!="control-scope-recording-certificate-v1" or c["job_id"]!=directory.name
                    or c["scope"]!="right_only" or type(n) is not int or not 16<=n<=1200
                    or c["source_episode_id"]!=8000 or c["action_dim"]!=23 or c["state_dim"]!=61
                    or c["native_horizon"]!=16 or c["windows"]!=n-15
                    or c["recording_verified"] is not True or c["execution_verified"] is not True
                    or c["training_ready"] is not False or c["report_sha256"]!=hashlib.sha256(report_raw).hexdigest()
                    or c["spec_sha256"]!=hashlib.sha256(spec_raw).hexdigest()
                    or report.get("spec")!=spec or report.get("protocol")!="control_scope_replay"
                    or report.get("actual_control_actions")!=n
                    or any(report.get(k) is not True for k in ("valid","passed","success","execution_verified"))
                    or report.get("training_ready") is not False
                    or report.get("trace_sha256")!=c["trace_sha256"] or report.get("video_sha256")!=c["video_sha256"]
                    or len(c["frames"])!=n or len(c["camera_shapes"])!=3):
                raise ValueError("certificate identity mismatch")
            rows.append(dict(job_id=directory.name,scope=c["scope"],source_episode_id=c["source_episode_id"],
                frame_count=n,windows=c["windows"],camera_shapes=c["camera_shapes"],
                certificate_sha256=hashlib.sha256(raw).hexdigest(),
                initial_clearance_m=report["initial_clearance_m"],
                max_base_drift_m=report["max_base_drift_m"],
                max_frozen_joint_drift_rad=report["max_frozen_joint_drift_rad"],
                recording_verified=True,training_ready=False))
        except (OSError,ValueError,KeyError,TypeError,AttributeError):
            rejected += 1
    return dict(certified=len(rows),rejected=rejected,recordings=rows,training_ready=False)
