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
                    execution_verified=False,reason="尚无已保存的真实数据扫描报告")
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
                report_sha256=hashlib.sha256(raw).hexdigest(),
                **{k:report[k] for k in ("source_episodes","registry_sha256","manifest_sha256",
                    "scanner_sha256","scope_sha256","thresholds","threshold_units","stage_options",
                    "scopes","native_horizon","summary","training_ready","execution_verified","limitations")})
