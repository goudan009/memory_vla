"""Optional A6000 execution for native B1K-2026 evaluation jobs.

The controller keeps canonical output identity and persistent receipts. The
A6000 only executes one complete job in an immutable source/runtime snapshot;
verified results are returned through the existing TransferService.
"""

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import threading
import time
import uuid

from benchmarks.b1k2026.evaluation.workbench import (
    B1K2026EvaluationMixin,
    v12_artifacts,
)


TERMINAL_DEVICE_STATES = frozenset(
    ("complete", "failed", "paused", "interrupted", "cancelled")
)
ACTIVE_RECORD_STATES = frozenset(
    ("starting", "running", "stopping", "syncing", "unknown")
)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


class A6000NativeEvaluationManager(B1K2026EvaluationMixin):
    """Native complete-job evaluation on the optional RTX 6000 Ada host."""

    complete_three_environment_evaluation = True

    @staticmethod
    def _engineering_smoke_identity(request):
        smoke = request.get("engineering_smoke", False)
        engineering_id = request.get("engineering_id")
        if type(smoke) is not bool:
            raise ValueError("engineering_smoke must be a boolean")
        if smoke:
            if not re.fullmatch(r"eng[0-9]{3,}", engineering_id or ""):
                raise ValueError(
                    "engineering smoke requires an independent engineering_id"
                )
            return smoke, engineering_id
        if engineering_id:
            raise ValueError("engineering_id requires engineering_smoke=true")
        return smoke, None

    def __init__(self, root, device, transfers, base_manager, policy_resolver=None):
        self.root = Path(root).resolve()
        self.device = device
        self.host = device["host"]
        self.device_id = "a6000"
        self.settings = device["b1k2026"]
        self.project = Path(self.settings["project"])
        self.source_root = Path(self.settings["source_root"])
        self.python = Path(self.settings["python"])
        self.isaac = Path(self.settings["isaac"])
        self.assets = Path(self.settings["assets"])
        self.runtime_receipt = Path(self.settings["runtime_receipt"])
        self.local_receipt = Path(self.settings["local_receipt"])
        self.deployments = Path(self.settings["deployments"])
        self.staging = Path(self.settings["staging"])
        self.bind_host = self.settings["inference_host"]
        self.transfers = transfers
        self.base_manager = base_manager
        self.policy_resolver = policy_resolver
        self.record_root = self.root / "outputs/shared/a6000_evaluation"
        self.lock = threading.RLock()
        self.error = None
        self._probe_cache = None
        self._probe_at = 0.0
        self.records = {}
        if self.record_root.is_dir():
            for path in sorted(self.record_root.glob("*.json")):
                try:
                    record = json.loads(path.read_text())
                    if record["id"] != path.stem:
                        continue
                    self.records[record["id"]] = record
                except (OSError, ValueError, KeyError, TypeError):
                    continue

    def _save(self, record):
        _atomic_json(self.record_root / (record["id"] + ".json"), record)
        self.records[record["id"]] = record

    def _update(self, key, **values):
        record = dict(self.records[key])
        record.update(values, updated_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        self._save(record)
        return record

    def _ssh(self, command, code=None, timeout=30):
        completed = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                self.host,
                command,
            ],
            input=code,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        if completed.returncode:
            try:
                error = json.loads(completed.stdout)["error"]
            except (ValueError, KeyError, TypeError):
                error = completed.stderr or completed.stdout
            raise ValueError(
                (error or "A6000 SSH command failed")[-3000:]
            )
        return completed.stdout

    def _remote_json(self, code, payload=None, timeout=30):
        if payload is not None:
            code = "payload = " + repr(payload) + "\n" + code
        completed = self._ssh("python3 -", code, timeout=timeout)
        lines = [line for line in completed.splitlines() if line.strip()]
        if not lines:
            raise ValueError("A6000 SSH command returned no receipt")
        try:
            return json.loads(lines[-1])
        except ValueError as error:
            raise ValueError("A6000 SSH receipt is not JSON") from error

    def runtime_status(self, *, force=False):
        now = time.monotonic()
        if not force and self._probe_cache is not None and now - self._probe_at < 10:
            return copy.deepcopy(self._probe_cache)
        code = r'''
import hashlib,json,os,subprocess
from pathlib import Path
settings=payload
result={"online":True,"checked_at":__import__("time").time(),"host":settings["host"]}
try:
    raw=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name,driver_version,memory.total,memory.used,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True,timeout=8)
    fields=[x.strip() for x in raw.strip().split(",")]
    result["gpu"]={"index":int(fields[0]),"uuid":fields[1],"name":fields[2],"driver_version":fields[3],
                   "total_mib":float(fields[4]),"used_mib":float(fields[5]),"free_mib":float(fields[6]),
                   "utilization":float(fields[7])}
    apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,process_name,used_memory","--format=csv,noheader,nounits"],text=True,timeout=8)
    result["compute_processes"]=[line.strip() for line in apps.splitlines() if line.strip()]
except Exception as error:
    result["gpu_error"]=type(error).__name__+": "+str(error)[:1000]
receipt=Path(settings["runtime_receipt"])
result["paths"]={name:Path(settings[name]).exists() for name in ("source_root","python","isaac","assets")}
result["receipt_exists"]=receipt.is_file()
if receipt.is_file():
    raw=receipt.read_bytes()
    result["receipt_sha256"]=hashlib.sha256(raw).hexdigest()
    try: result["receipt"]=json.loads(raw)
    except Exception as error: result["receipt_error"]=type(error).__name__+": "+str(error)
try:
    own=subprocess.check_output(["pgrep","-u",str(os.getuid()),"-af","a6000_worker.py"],text=True,timeout=5)
    result["worker_processes"]=[line.strip() for line in own.splitlines() if line.strip()]
except subprocess.CalledProcessError:
    result["worker_processes"]=[]
except Exception as error:
    result["worker_probe_error"]=type(error).__name__+": "+str(error)[:500]
print(json.dumps(result))
'''
        try:
            remote = self._remote_json(
                code,
                {
                    "host": self.host,
                    "runtime_receipt": str(self.runtime_receipt),
                    "source_root": str(self.source_root),
                    "python": str(self.python),
                    "isaac": str(self.isaac),
                    "assets": str(self.assets),
                },
                timeout=15,
            )
        except Exception as error:
            remote = {
                "online": False,
                "checked_at": time.time(),
                "error_type": type(error).__name__,
                "error": str(error)[:1500],
            }
        receipt = remote.get("receipt") or {}
        local_receipt = None
        local_receipt_sha = None
        if self.local_receipt.is_file():
            try:
                local_receipt = json.loads(self.local_receipt.read_text())
                local_receipt_sha = _sha256(self.local_receipt)
            except (OSError, ValueError):
                local_receipt = None
        receipt_matches = (
            isinstance(receipt, dict)
            and receipt.get("schema") == "b1k2026-a6000-runtime-v1"
            and receipt.get("state") == "accepted"
            and local_receipt == receipt
            and remote.get("receipt_sha256") == local_receipt_sha
            and all(
                (receipt.get("paths") or {}).get(name) == str(path)
                for name, path in (
                    ("source_root", self.source_root),
                    ("python", self.python),
                    ("isaac", self.isaac),
                    ("assets", self.assets),
                )
            )
            and isinstance(receipt.get("checks"), dict)
            and receipt["checks"]
            and all(value is True for value in receipt["checks"].values())
        )
        remote["receipt_matches_local"] = receipt_matches
        remote["ready"] = bool(
            remote.get("online")
            and receipt_matches
            and remote.get("gpu", {}).get("free_mib", 0) > 1024
        )
        remote["active_workers"] = len(remote.get("worker_processes") or [])
        self._probe_cache = remote
        self._probe_at = now
        return copy.deepcopy(remote)

    @staticmethod
    def required_free_mib(environments):
        if environments not in (1, 2, 3):
            raise ValueError("A6000 supports one to three evaluation environments")
        return {1: 10, 2: 24, 3: 45}[environments] * 1024

    def capacity(self, environments=1, *, force=False):
        status = self.runtime_status(force=force)
        required = self.required_free_mib(environments)
        with self.lock:
            local_active = [
                row
                for row in self.records.values()
                if row.get("state") in ACTIVE_RECORD_STATES
            ]
        available = (
            status.get("ready")
            and not local_active
            and not status.get("active_workers")
            and status.get("gpu", {}).get("free_mib", 0) >= required
        )
        return {
            "available": bool(available),
            "device": "a6000",
            "environments": environments,
            "required_free_mib": required,
            "free_mib": status.get("gpu", {}).get("free_mib"),
            "runtime": status,
        }

    def select_environments(self, episodes, *, require_dual=False):
        if type(episodes) is not int or episodes <= 0:
            return None
        minimum = 2 if require_dual else 1
        for environments in (3, 2, 1):
            if environments < minimum or episodes < environments:
                continue
            if environments == 2 and episodes % 2:
                continue
            if self.capacity(environments).get("available"):
                return environments
        return None

    def _require_ready(self, environments):
        capacity = self.capacity(environments, force=True)
        if not capacity["runtime"].get("online"):
            raise ValueError("A6000 当前离线；可选评估已快速跳过")
        if not capacity["runtime"].get("receipt_matches_local"):
            raise ValueError("A6000 B1K2026 环境验收 receipt 缺失、变化或未通过")
        if not capacity["runtime"].get("ready"):
            raise ValueError("A6000 B1K2026 环境未通过验收")
        if capacity["runtime"].get("active_workers"):
            raise ValueError("A6000 上已有活动 B1K2026 评估，拒绝重复提交")
        if not capacity["available"]:
            raise ValueError(
                "A6000 显存不足："
                f"需要 {capacity['required_free_mib']} MiB，"
                f"当前 {capacity['free_mib']} MiB"
            )
        return capacity

    def options(self):
        value = copy.deepcopy(self.base_manager.options())
        status = self.runtime_status()
        gpu = status.get("gpu") if isinstance(status.get("gpu"), dict) else None
        value["gpus"] = (
            [
                {
                    "index": int(gpu["index"]),
                    "uuid": gpu.get("uuid"),
                    "name": gpu.get("name"),
                    "free_mb": int(float(gpu["free_mib"])),
                    "total_mb": int(float(gpu["total_mib"])),
                }
            ]
            if gpu
            else []
        )
        value["gpu_error"] = None if gpu else status.get("gpu_error")
        value.update(
            device="a6000",
            ready=bool(status.get("ready")),
            device_status=status,
            b1k2026_device={
                "optional": True,
                "online": status.get("online", False),
                "accepted": status.get("receipt_matches_local", False),
                "free_mib": status.get("gpu", {}).get("free_mib"),
                "required_free_mib": {
                    "single": self.required_free_mib(1),
                    "dual": self.required_free_mib(2),
                    "triple": self.required_free_mib(3),
                },
            },
            reason=(
                None
                if status.get("ready")
                else "A6000 离线或 B1K2026 环境验收未通过；不影响 4090/A100"
            ),
        )
        return value

    def _evaluation_consumers_for_capacity(self):
        return list(self.base_manager.snapshot()) + self.snapshot()

    def _working_source_manifest(self):
        from benchmarks.b1k2026.training.source_sync import file_manifest

        paths = []
        for root in (
            self.root / "benchmarks/b1k2026",
            self.root / "src/v1_2_groot_baseline",
        ):
            for path in root.rglob("*"):
                if (
                    path.is_file()
                    and not path.is_symlink()
                    and path.suffix in (".py", ".json", ".yaml", ".yml", ".txt")
                    and "__pycache__" not in path.parts
                ):
                    paths.append(path)
        paths.extend(
            [
                self.root / "benchmarks/__init__.py",
                self.root / "workbench/__init__.py",
                self.root / "train/run_identity.py",
                self.root / "evaluation/scripts/run_v12_b1k2026.py",
                self.root / "evaluation/scripts/groot_live_preview.py",
            ]
        )
        manifest = file_manifest(self.root, paths)
        manifest["source_commit"] = subprocess.check_output(
            ["git", "-C", str(self.root), "rev-parse", "HEAD"],
            text=True,
            timeout=15,
        ).strip()
        manifest["source_policy"] = "working-tree-evaluation-v1"
        return manifest

    def _publish_source(self):
        from benchmarks.b1k2026.training.source_sync import publish

        manifest = self._working_source_manifest()
        path = publish(self, manifest, self.deployments)
        return dict(
            path=path,
            digest=manifest["digest"],
            source_commit=manifest["source_commit"],
            file_count=len(manifest["files"]),
            source_policy=manifest["source_policy"],
        )

    def _environment(self, source):
        source_root = str(Path(source["path"]))
        paths = [
            source_root,
            str(self.source_root / "OmniGibson"),
            str(self.source_root),
            str(self.source_root / "bddl3"),
            str(self.source_root / "joylo"),
        ]
        return {
            "PYTHONPATH": os.pathsep.join(paths),
            "OMNIGIBSON_DATA_PATH": str(self.assets / "data"),
            "B1K2026_ASSETS_DATA": str(self.assets / "data"),
            "B1K2026_ISAAC_PATH": str(self.isaac),
            "B1K2026_ISAAC_APP_ROOT": str(self.project / "runtime/isaac_app_v2"),
            "B1K2026_EVAL_COMPAT_PATHS": os.pathsep.join(self.settings["compat_paths"]),
            "OMNIGIBSON_NO_OMNI_LOGS": "True",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "ACCEPT_EULA": "YES",
            "OMNI_KIT_ACCEPT_EULA": "YES",
            "CUDA_VISIBLE_DEVICES": "0",
            "CUDA_CACHE_PATH": str(self.project / "cache/cuda"),
            "XDG_CACHE_HOME": str(self.project / "cache/xdg"),
            "NUMBA_CACHE_DIR": str(self.project / "cache/numba"),
            "MPLCONFIGDIR": str(self.project / "cache/matplotlib"),
            "LD_LIBRARY_PATH": os.pathsep.join(
                [str(self.python.parent.parent / "lib"), str(self.isaac / "kit")]
            ),
        }

    def _remote_plan(self, plan, source, job_id):
        remote_output = self.staging / job_id
        behavior_root = str(self.source_root)
        controller_source = Path(source["path"])
        python = str(self.python)
        canonical = plan["output"]
        remote = copy.deepcopy(plan)
        remote["output"] = canonical
        remote["remote_staging_output"] = str(remote_output)
        remote["execution_device"] = "a6000"
        remote["device"] = "a6000"
        remote["source_snapshot"] = source

        def update_eval(eval_spec, output):
            result = copy.deepcopy(eval_spec)
            result["output"] = str(output)
            result["owner_output"] = str(output)
            result["cwd"] = behavior_root
            argv = list(result["argv"])
            argv[0] = python
            for flag, value in (
                ("--output-dir", str(output)),
                ("--host", self.bind_host),
            ):
                if flag in argv:
                    argv[argv.index(flag) + 1] = value
            result["argv"] = argv
            result.setdefault("env", {})["CUDA_VISIBLE_DEVICES"] = "0"
            return result

        children = remote.get("parallel_environments")
        if children:
            converted = []
            for index, child in enumerate(children):
                item = copy.deepcopy(child)
                child_output = remote_output / f"env{index + 1:02d}"
                item["output"] = str(child_output)
                item["eval_spec"] = update_eval(item["eval_spec"], child_output)
                converted.append(item)
            remote["parallel_environments"] = converted
            argv = [
                python,
                "-u",
                str(controller_source / "evaluation/scripts/run_v12_b1k2026.py"),
                "--parallel-specs",
                json.dumps(converted, ensure_ascii=False),
                "--output",
                str(remote_output),
            ]
        else:
            remote["evaluator"] = update_eval(remote["evaluator"], remote_output)
            argv = [
                python,
                "-u",
                str(controller_source / "evaluation/scripts/run_v12_b1k2026.py"),
                "--serve-spec",
                json.dumps(remote["policy_identity"], ensure_ascii=False),
                "--eval-spec",
                json.dumps(remote["evaluator"], ensure_ascii=False),
                "--output",
                str(remote_output),
            ]
        job = dict(remote)
        job["job_id"] = job_id
        job["started_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        checkpoint = (job.get("policy_identity") or {}).get("checkpoint") or {}
        training = (job.get("policy_identity") or {}).get("training_identity") or {}
        task_name = next(
            (
                name
                for name, task_id in self._task_ids().items()
                if task_id == job.get("task_id")
            ),
            str(job.get("task_id")),
        )
        evaluation_record = {
            "schema": "b1k2026-evaluation-v1",
            "benchmark": "b1k2026",
            "run_id": training.get("run_id"),
            "checkpoint_id": (
                f"{training['run_id']}__step{training['optimizer_step']:06d}"
                if training.get("run_id") and type(training.get("optimizer_step")) is int
                else "official-sha256:" + str(job.get("checkpoint_sha256"))
            ),
            "checkpoint_path": checkpoint.get("path"),
            "checkpoint_sha256": job.get("checkpoint_sha256"),
            "task_id": job.get("task_id"),
            "task": task_name,
            "protocol": job.get("protocol"),
            "training_data_manifest_sha256": training.get("data_manifest_sha256"),
            "evaluation_data": job.get("evaluation_data"),
            "instance": job.get("instance"),
            "attempt": job.get("attempt"),
            "seed": job.get("seed"),
            "workbench_job_id": job_id,
            "state": "running",
            "metrics": None,
            "artifacts": [],
            "engineering_smoke": job.get("engineering_smoke", False),
            "engineering_id": job.get("engineering_id"),
            "research_denominator_eligible": job.get(
                "research_denominator_eligible", True
            ),
            "execution_device": "a6000",
        }
        return remote, job, evaluation_record, argv, remote_output

    @staticmethod
    def _task_ids():
        from benchmarks.b1k2026.evaluation.workbench import B1K2026_TASK_IDS

        return B1K2026_TASK_IDS

    def _write_remote_spec(self, spec_path, spec):
        code = r'''
import json,os
from pathlib import Path
path=Path(payload["path"])
path.parent.mkdir(parents=True,exist_ok=True)
tmp=path.with_suffix(path.suffix+".pending")
tmp.write_text(json.dumps(payload["value"],ensure_ascii=False,indent=2)+"\n")
tmp.replace(path)
print(json.dumps({"path":str(path),"bytes":path.stat().st_size}))
'''
        return self._remote_json(
            code, {"path": str(spec_path), "value": spec}, timeout=30
        )

    def _launch_remote_worker(self, source, spec_path, log_path):
        code = r'''
import json,os,subprocess,time
from pathlib import Path
source=Path(payload["source"])
spec=Path(payload["spec"])
log=Path(payload["log"])
log.parent.mkdir(parents=True,exist_ok=True)
cmd=[str(Path(payload["python"])),"-u",str(source/"benchmarks/b1k2026/evaluation/a6000_worker.py"),"--spec",str(spec)]
stream=log.open("ab")
proc=subprocess.Popen(cmd,cwd=str(source),env={**os.environ,**payload["environment"]},
    stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
fields=(Path("/proc")/str(proc.pid)/"stat").read_text().rsplit(")",1)[1].split()
print(json.dumps({"pid":proc.pid,"start_ticks":fields[19],"source":str(source),"log":str(log)}))
'''
        return self._remote_json(
            code,
            {
                "source": source,
                "spec": str(spec_path),
                "log": str(log_path),
                "python": str(self.python),
                "environment": self._environment({"path": source}),
            },
            timeout=30,
        )

    def prepare(self, request):
        if not isinstance(request, dict):
            raise ValueError("A6000 evaluation request must be a JSON object")
        if request.get("task40_wb_avoidance","off") != "off":
            raise ValueError("whole-body avoidance is a local 4090 evaluation-client setting")
        if request.get("method_family") == "ACT":
            raise ValueError("A6000 native adapter does not execute ACT jobs")
        if request.get("stage_selection"):
            raise ValueError("A6000 first native adapter accepts complete jobs, not stage splits")
        smoke, engineering_id = self._engineering_smoke_identity(request)
        if smoke:
            from workbench.experiments.engineering_catalog import engineering_catalog

            engineering_catalog(self.root, engineering_id)
        endpoints = request.get("policy_endpoints")
        environments = len(endpoints) if isinstance(endpoints, list) else 1
        if environments not in (1, 2, 3):
            raise ValueError("A6000 supports one to three evaluation environments")
        self._require_ready(environments)
        prepared = self._v12_prepare(request)
        plan = prepared["plan"]
        plan.update(
            device="a6000",
            execution_device="a6000",
            gpu_index=0,
            gpus=[0],
            optional_device=True,
            runtime_receipt=str(self.local_receipt),
            runtime_receipt_sha256=_sha256(self.local_receipt),
            engineering_smoke=smoke,
            engineering_id=engineering_id,
            research_denominator_eligible=not smoke,
            category="engineering_smoke" if smoke else plan.get("category"),
        )
        prepared["command"] = shlex.join(prepared["argv"])
        prepared["plan"] = plan
        return prepared

    evaluation_registration_supported = True

    def start(self, request, *, registration=None):
        with self.lock:
            prepared = self.prepare(request)
            plan = prepared["plan"]
            output = Path(plan["output"])
            if output.exists():
                if not output.is_dir() or any(output.iterdir()):
                    raise ValueError("A6000 canonical evaluation output already exists")
            job_id = str(plan.get("resume_job_id") or uuid.uuid4().hex[:12])
            if job_id in self.records and self.records[job_id].get("state") in ACTIVE_RECORD_STATES:
                raise ValueError("A6000 evaluation job is already active")
            launch = lambda: self._start_prepared(request, plan, output, job_id)
            if registration is not None:
                return registration.submit(plan, job_id, launch)
            return launch()

    def registered_evaluation_receipt(self, context):
        """Only a persisted positive remote worker receipt counts as dispatch."""
        from workbench.jobs.evaluation_registration import matching_native_plan
        if context.get('device') != 'a6000':
            return None
        expected = context.get('expected_evaluation_id')
        with self.lock:
            record = self.records.get(expected)
            if (not record or record.get('id') != expected
                    or type(record.get('remote_pid')) is not int or record['remote_pid'] <= 0
                    or not str(record.get('remote_start_ticks', '')).isdigit()):
                return None
            if not matching_native_plan(context, record.get('plan') or {}, record.get('artifact_path')):
                return None
            return self._status(record)

    def _start_prepared(self, request, plan, output, job_id):
        if not output.exists():
            output.mkdir(parents=True, exist_ok=False)
        source = self._publish_source()
        remote_plan, job, evaluation_record, argv, remote_output = self._remote_plan(
            plan, source, job_id
        )
        if remote_output.exists():
            raise ValueError("A6000 staging output already exists")
        spec_path = self.staging / ".requests" / f"{job_id}.json"
        log_path = self.staging / ".logs" / f"{job_id}.log"
        record = {
            "id": job_id,
            "state": "starting",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "request": copy.deepcopy(request),
            "plan": remote_plan,
            "canonical_output": str(output),
            "artifact_path": output.relative_to(self.root).as_posix(),
            "remote_output": str(remote_output),
            "remote_spec": str(spec_path),
            "remote_log": str(log_path),
            "command": shlex.join(argv),
            "source_snapshot": source,
            "runtime": self.runtime_status(force=True),
        }
        self._save(record)
        spec = {
            "job": job,
            "evaluation_record": evaluation_record,
            "argv": argv,
            "cwd": str(self.source_root),
            "output": str(remote_output),
            "environment": self._environment(source),
            "source_snapshot": source["path"],
            "source_digest": source["digest"],
        }
        try:
            self._write_remote_spec(spec_path, spec)
            launched = self._launch_remote_worker(source["path"], spec_path, log_path)
        except Exception:
            self._update(
                job_id,
                state="unknown",
                error_phase="remote_launch",
                message="A6000 worker 启动结果未知；保留请求和产物，等待重连核对",
            )
            raise
        record = self._update(
            job_id,
            state="running",
            launched_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            remote_pid=launched["pid"],
            remote_start_ticks=launched["start_ticks"],
        )
        return self._status(record)

    def _remote_worker_state(self, record):
        code = r'''
import json,os
from pathlib import Path
output=Path(payload["output"])
pid=payload.get("pid")
ticks=payload.get("ticks")
result={"output_exists":output.is_dir()}
path=output/"a6000_worker.json"
if path.is_file():
    try:
        result["worker"]=json.loads(path.read_text())
    except Exception as error:
        result["worker_error"]=type(error).__name__+": "+str(error)
worker=result.get("worker") or {}
pid=pid or worker.get("pid")
ticks=ticks or worker.get("start_ticks")
result["pid"]=pid
result["expected_start_ticks"]=ticks
proc=Path("/proc")/str(pid) if pid else None
if proc and proc.is_dir():
    try:
        fields=(proc/"stat").read_text().rsplit(")",1)[1].split()
        result["alive"]=fields[0]!="Z"
        result["start_ticks"]=fields[19]
    except Exception:
        result["alive"]=False
else:
    result["alive"]=False
result["ticks_match"]=bool(ticks and result.get("start_ticks")==ticks)
print(json.dumps(result))
'''
        return self._remote_json(
            code,
            {
                "output": record["remote_output"],
                "pid": record.get("remote_pid"),
                "ticks": record.get("remote_start_ticks"),
            },
            timeout=15,
        )

    def _begin_sync(self, key):
        record = self.records[key]
        target = Path(record["canonical_output"])
        if target.exists():
            if not target.is_dir() or any(target.iterdir()):
                raise ValueError("canonical A6000 output changed before result sync")
            target.rmdir()
        preview = self.transfers.register_remote_evaluation(
            "a6000", record["remote_output"], str(target)
        )
        registered = self.transfers.register_remote_evaluation(
            "a6000",
            record["remote_output"],
            str(target),
            expected_identity=preview["identity"],
        )
        transfer = self.transfers.request(
            "preview", recipe_id=registered["recipe_id"]
        )
        started = self.transfers.request(
            "start",
            recipe_id=registered["recipe_id"],
            expected_job_id=transfer["job_id"],
        )
        return self._update(
            key,
            state="syncing",
            transfer_recipe_id=registered["recipe_id"],
            transfer_job_id=transfer["job_id"],
            transfer_identity=transfer["job_id"],
            transfer=started,
        )

    def _reconcile(self, key):
        record = self.records[key]
        state = record.get("state")
        if state in TERMINAL_DEVICE_STATES and state != "unknown":
            return record
        if state == "syncing":
            status = self.transfers.request(
                "status", recipe_id=record["transfer_recipe_id"]
            )
            if status.get("status") == "complete":
                evaluation = {}
                try:
                    evaluation = json.loads(
                        (Path(record["canonical_output"]) / "evaluation.json").read_text()
                    )
                except (OSError, ValueError):
                    pass
                final = evaluation.get("state")
                if final not in ("complete", "failed", "paused"):
                    return self._update(
                        key,
                        state="unknown",
                        transfer=status,
                        sync_error="canonical evaluation.json is missing or invalid",
                        message="A6000 结果已传输但终态回执缺失；保留远端 staging，等待重连核对",
                    )
                return self._update(
                    key,
                    state=final,
                    synced_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                    transfer=status,
                    sync_error=None,
                )
            if status.get("status") in ("failed", "interrupted"):
                return self._update(
                    key,
                    state="unknown",
                    sync_error=status.get("error") or status.get("status"),
                    message="A6000 结果同步中断；保留远端 staging，重连后核对",
                )
            return record
        try:
            observed = self._remote_worker_state(record)
        except Exception as error:
            return self._update(
                key,
                state="unknown",
                error_type=type(error).__name__,
                error=str(error)[:2000],
                message="A6000 状态未知；保留进程和产物，不记为模型失败",
            )
        worker = observed.get("worker") or {}
        worker_state = worker.get("state")
        if observed.get("alive") and observed.get("ticks_match"):
            recovered = {}
            if record.get("remote_pid") != observed.get("pid"):
                recovered.update(
                    remote_pid=observed.get("pid"),
                    remote_start_ticks=observed.get("start_ticks"),
                )
            return self._update(
                key,
                state="stopping" if state == "stopping" else "running",
                last_observed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                artifact_count=worker.get("artifact_count"),
                **recovered,
            )
        if worker_state in ("complete", "failed", "paused"):
            try:
                return self._begin_sync(key)
            except Exception as error:
                return self._update(
                    key,
                    state="unknown",
                    error_type=type(error).__name__,
                    sync_error=str(error)[:2000],
                    message="A6000 worker 已终态但结果同步未建立；保留远端 staging，不记为模型失败",
                )
        return self._update(
            key,
            state="unknown",
            last_observed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            message="A6000 worker 已不在且没有终态回执；等待重连核对，不记为模型失败",
        )

    def snapshot(self):
        with self.lock:
            keys = [
                key
                for key, record in self.records.items()
                if record.get("state") not in TERMINAL_DEVICE_STATES
            ]
        for key in keys:
            try:
                self._reconcile(key)
            except Exception as error:
                self.error = f"{type(error).__name__}: {error}"[:1500]
        with self.lock:
            return [
                self._status(record)
                for record in sorted(
                    self.records.values(), key=lambda value: value.get("created_at", "")
                )
            ]

    def snapshot_native(self, catalog=False):
        return self.snapshot()

    def snapshot_for(self, run, *, kind=None):
        """Observe only the registered remote job, without probing unrelated workers."""
        with self.lock:
            record = self.records.get(run)
            if record is None or (kind is not None and (record.get("plan") or {}).get("kind") != kind):
                return None
            active = record.get("state") not in TERMINAL_DEVICE_STATES
        if active:
            try:
                self._reconcile(run)
            except Exception as error:
                self.error = f"{type(error).__name__}: {error}"[:1500]
        with self.lock:
            record = self.records.get(run)
            return self._status(record) if record is not None else None

    def _status(self, record):
        plan = copy.deepcopy(record.get("plan") or {})
        output = Path(record.get("canonical_output") or "")
        evaluation = {}
        if output.is_dir() and (output / "evaluation.json").is_file():
            try:
                evaluation = json.loads((output / "evaluation.json").read_text())
            except (OSError, ValueError):
                evaluation = {}
        state = record.get("state")
        if state == "unknown":
            state = "unknown"
        native_json = []
        videos = []
        if output.is_dir():
            native_json = sorted(output.glob("json/*.json"))
            native_json.extend(sorted(output.glob("env*/json/*.json")))
            videos = [path for path in output.glob("videos/*") if path.is_file()]
            videos.extend(
                path for path in output.glob("env*/videos/*") if path.is_file()
            )
        metrics = evaluation.get("metrics")
        if not isinstance(metrics, list):
            metrics = []
        training_identity = (plan.get("policy_identity") or {}).get(
            "training_identity"
        ) or {}
        status_reference = (
            output.relative_to(self.root).as_posix()
            if output.is_relative_to(self.root)
            else output.name
        )
        status = {
            "id": record["id"],
            "pid": record.get("remote_pid"),
            "process_start": record.get("remote_start_ticks"),
            "state": state,
            "device": "a6000",
            "started_at": record.get("launched_at") or record.get("created_at"),
            "output": str(output),
            "folder": (
                output.relative_to(self.root).as_posix()
                if output.is_relative_to(self.root)
                else None
            ),
            "artifact_path": record.get("artifact_path"),
            "result_ready": bool(native_json),
            "command": record.get("command"),
            "log": record.get("remote_log"),
            "log_tail": "",
            "task_id": plan.get("task_id"),
            "gpus": [0],
            "gpu_index": 0,
            "version": plan.get("version"),
            "group": plan.get("group"),
            "kind": plan.get("kind"),
            "seed": plan.get("seed"),
            "benchmark": "b1k2026",
            "policy_identity": plan.get("policy_identity"),
            "policy_identities": plan.get("policy_identities"),
            "parallel_environments": plan.get("parallel_environments"),
            "policy_host": (plan.get("policy_identity") or {}).get("host"),
            "policy_port": (plan.get("policy_identity") or {}).get("port"),
            "environment_count": len(
                plan.get("parallel_environments")
                or [plan.get("policy_identity") or {}]
            ),
            "native_results": [
                path.relative_to(output).as_posix() for path in native_json
            ],
            "videos": [path.relative_to(output).as_posix() for path in videos],
            "native_metrics": metrics,
            "native_episode_keys": evaluation.get("native_episode_keys") or [],
            "artifacts": (
                v12_artifacts(output, artifact_reference=status_reference)
                if output.is_dir() and (output / "job.json").is_file()
                else []
            ),
            "management": {
                "append": False,
                "delete": state in TERMINAL_DEVICE_STATES,
                "pause": state in ("starting", "running", "stopping"),
                "resume": False,
            },
            "execution_device": "a6000",
            "optional_device": True,
            "source_snapshot": record.get("source_snapshot"),
            "transfer": record.get("transfer"),
            "message": record.get("message"),
            "error": record.get("error") or record.get("sync_error"),
            "engineering_smoke": plan.get("engineering_smoke", False),
            "engineering_id": plan.get("engineering_id"),
            "research_denominator_eligible": plan.get(
                "research_denominator_eligible", True
            ),
            "checkpoint_sha256": plan.get("checkpoint_sha256"),
            "rollouts": plan.get("rollouts"),
            "instance": plan.get("instance"),
            "attempt": plan.get("attempt"),
            "protocol": plan.get("protocol"),
            "language": plan.get("language"),
            "notes": plan.get("notes"),
            "display_version": plan.get("display_version"),
            "method_family": plan.get("method_family"),
            "evaluation_protocol": plan.get("evaluation_protocol"),
            "checkpoint": (
                ((plan.get("policy_identity") or {}).get("checkpoint") or {}).get("path")
                if isinstance((plan.get("policy_identity") or {}).get("checkpoint"), dict)
                else (plan.get("policy_identity") or {}).get("checkpoint")
            ),
            "run_id": training_identity.get("run_id"),
            "optimizer_step": training_identity.get("optimizer_step"),
            "_run_id": training_identity.get("run_id"),
            "_optimizer_step": training_identity.get("optimizer_step"),
        }
        status["artifacts"] = (
            v12_artifacts(output, artifact_reference=status_reference)
            if output.is_dir() and (output / "job.json").is_file()
            else []
        )
        return status

    def owns_run(self, reference):
        try:
            path, plan = self.native_run(reference)
        except (OSError, ValueError, KeyError, TypeError):
            return False
        return plan.get("execution_device") == "a6000"

    def native_run(self, reference):
        path, plan = super().native_run(reference)
        if plan.get("execution_device") != "a6000":
            raise ValueError("native evaluation does not belong to A6000")
        return path, plan

    def pause(self, request):
        path, plan = self.native_run(request.get("run"))
        record = next(
            (
                row
                for row in self.records.values()
                if Path(row.get("canonical_output", "")) == path
            ),
            None,
        )
        if record is None:
            raise ValueError("A6000 evaluation receipt is unavailable")
        pid = record.get("remote_pid")
        ticks = record.get("remote_start_ticks")
        if not pid or not ticks:
            raise ValueError("A6000 worker identity is unavailable")
        code = r'''
import json,os,signal
from pathlib import Path
pid=payload["pid"]
ticks=payload["ticks"]
proc=Path("/proc")/str(pid)
fields=(proc/"stat").read_text().rsplit(")",1)[1].split()
if fields[0]=="Z" or fields[19]!=ticks:
    raise ValueError("A6000 worker identity changed")
os.kill(pid,signal.SIGINT)
print(json.dumps({"pid":pid,"start_ticks":ticks,"signal":"SIGINT"}))
'''
        observed = self._remote_json(
            code, {"pid": pid, "ticks": ticks}, timeout=15
        )
        self._update(
            record["id"], state="stopping", message="已向 A6000 原生评估发送暂停信号"
        )
        return {
            "state": "stopping",
            "message": "正在暂停 A6000 评估；已完成回合保留",
            **observed,
        }

    def finish(self, request):
        return self.pause(request)

    def delete(self, request):
        allowed = {"run", "preview", "confirm", "expected_output", "expected_cleanup_digest"}
        if not isinstance(request, dict) or set(request) - allowed:
            raise ValueError("A6000 evaluation delete parameters are invalid")
        output, plan = self.native_run(request.get("run"))
        record = next(
            (
                row
                for row in self.records.values()
                if Path(row.get("canonical_output", "")) == output
            ),
            None,
        )
        if record is None or record.get("state") not in TERMINAL_DEVICE_STATES:
            raise ValueError("A6000 evaluation is not terminal")
        entries = []
        for path in sorted(output.rglob("*")):
            if path.is_symlink():
                raise ValueError("evaluation contains a symbolic link")
            stat = path.stat()
            entries.append(
                (
                    path.relative_to(output).as_posix(),
                    stat.st_ino,
                    stat.st_size,
                    stat.st_mtime_ns,
                )
            )
        digest = hashlib.sha256(json.dumps(entries).encode()).hexdigest()
        preview = {
            "state": "preview",
            "run": request["run"],
            "expected_output": str(output),
            "expected_cleanup_digest": digest,
            "recoverable": False,
        }
        if request.get("preview") is True:
            return preview
        if (
            request.get("confirm") is not True
            or request.get("expected_output") != str(output)
            or request.get("expected_cleanup_digest") != digest
        ):
            raise ValueError("A6000 evaluation delete preview no longer matches")
        shutil.rmtree(output)
        self._update(record["id"], state="cancelled", message="已删除本地 canonical 评估")
        return {"state": "deleted", "run": request["run"]}

    def resume(self, request):
        raise ValueError(
            "A6000 第一版只提交完整 job；离线后的部分结果续跑需先核对远端进程与逐回合产物"
        )

    def close(self):
        return None
