"""Remote A100 execution adapter for the official LeRobot ACT trainer.

This module runs only on the configured A100 host. The shared 8765 process
uses the existing SSH transport to dispatch a small JSON action here; the
policy, trainer and normalization code remain the upstream LeRobot
implementation.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import time
from urllib.request import urlopen


STEP_PATTERN = re.compile(r"^\d+$")
RUN_PATTERN = re.compile(r"^b1k2026__act__task40__engineering\d{3,}$")
LIVE_STATES = {"starting", "training", "stopping"}
TERMINAL_STATES = {
    "cancelled",
    "complete",
    "completed",
    "exited",
    "failed",
    "interrupted",
    "paused",
    "stopped",
}
METRICS_PATTERN = re.compile(
    r"(?P<key>step|loss|grdn|lr|updt_s|data_s|smp/s|mem_gb|epch):"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?:[KMBTQ])?)"
)


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    pending.replace(path)


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _process_ticks(pid: int) -> int | None:
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[19]) if fields[0] != "Z" else None
    except (OSError, IndexError, ValueError):
        return None


def _large_number(value: str) -> float:
    suffixes = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000, "T": 1e12, "Q": 1e15}
    return float(value[:-1]) * suffixes[value[-1]] if value[-1] in suffixes else float(value)


def _metrics(log: Path) -> list[dict]:
    if not log.is_file():
        return []
    rows = []
    for line in log.read_text(errors="replace").splitlines():
        if "step:" not in line or "loss:" not in line:
            continue
        values = {
            match.group("key"): _large_number(match.group("value"))
            for match in METRICS_PATTERN.finditer(line)
        }
        if "step" not in values or "loss" not in values:
            continue
        row = {
            "step": int(values["step"]),
            "loss": values["loss"],
            "lr": values.get("lr"),
            "gradient_norm": values.get("grdn"),
            "step_seconds": (
                values.get("updt_s", 0.0) + values.get("data_s", 0.0)
                if "updt_s" in values or "data_s" in values
                else None
            ),
            "samples_per_second": values.get("smp/s"),
            "peak_allocated_gib": values.get("mem_gb"),
            "epoch": values.get("epch"),
        }
        rows.append({key: value for key, value in row.items() if value is not None})
    return rows


def _checkpoint_manifest(checkpoint: Path, policy: Path) -> dict:
    manifest = checkpoint / "checkpoint_manifest.json"
    files = []
    for path in sorted(policy.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        stat = path.stat()
        files.append(
            {
                "path": str(path.relative_to(policy)),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    if not files:
        raise ValueError(f"ACT checkpoint policy is empty: {policy}")
    expected = [(row["path"], row["size"], row["mtime_ns"]) for row in files]
    existing = _read_json(manifest)
    if isinstance(existing, dict):
        previous = [
            (row.get("path"), row.get("size"), row.get("mtime_ns"))
            for row in existing.get("files", [])
            if isinstance(row, dict)
        ]
        if previous == expected and isinstance(existing.get("checkpoint_sha256"), str):
            return existing
    receipt = []
    digest = hashlib.sha256()
    for row in files:
        item = dict(row, sha256=_sha256(policy / row["path"]))
        receipt.append(item)
        digest.update(
            f"{item['path']}\0{item['size']}\0{item['sha256']}\n".encode("utf-8")
        )
    value = {
        "schema": "b1k2026-act-checkpoint-v1",
        "method_family": "ACT",
        "step": int(checkpoint.name),
        "checkpoint_sha256": digest.hexdigest(),
        "files": receipt,
        "excludes": ["training_state"],
    }
    _atomic_json(manifest, value)
    return value


def _checkpoint_rows(run_root: Path) -> list[dict]:
    rows = []
    for path in sorted((run_root / "checkpoints").glob("*")):
        if not path.is_dir() or path.is_symlink() or not STEP_PATTERN.fullmatch(path.name):
            continue
        policy = path / "pretrained_model"
        state = path / "training_state"
        if not policy.is_dir() or not state.is_dir():
            continue
        manifest = _checkpoint_manifest(path, policy)
        rows.append(
            {
                "path": str(policy),
                "checkpoint": str(path),
                "step": int(path.name),
                "sha": manifest["checkpoint_sha256"],
                "checkpoint_sha256": manifest["checkpoint_sha256"],
                "manifest": str(path / "checkpoint_manifest.json"),
                "tasks": [40],
                "language_mode": "none",
                "version": "ACT",
                "method_family": "ACT",
                "run_id": run_root.name,
                "complete": True,
                "state": "complete",
            }
        )
    return sorted(rows, key=lambda row: row["step"])


def _gpus() -> list[dict]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    rows = []
    for line in result.stdout.strip().splitlines():
        index, uuid, name, total, used, utilization = [part.strip() for part in line.split(",")]
        rows.append(
            {
                "index": int(index),
                "uuid": uuid,
                "name": name,
                "total_mb": float(total),
                "used_mb": float(used),
                "utilization": float(utilization),
            }
        )
    return rows


def _environment(settings: dict) -> dict:
    result = subprocess.run(
        [
            settings["python"],
            "-c",
            (
                "import importlib.util as u,json,lerobot,torch,pyarrow,accelerate,av,msgpack;"
                "print(json.dumps({'version':lerobot.__version__,"
                "'module':lerobot.__file__,'cuda':torch.cuda.is_available(),"
                "'torch':torch.__version__,'modules':{"
                "'websockets':u.find_spec('websockets') is not None,"
                "'torchcodec':u.find_spec('torchcodec') is not None}}))"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode:
        raise ValueError((result.stderr or result.stdout).strip()[-2000:])
    return json.loads(result.stdout.strip().splitlines()[-1])


def _source_identity(settings: dict) -> dict:
    head = subprocess.run(
        ["git", "-C", settings["lerobot_source"], "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    dirty = subprocess.run(
        ["git", "-C", settings["lerobot_source"], "status", "--porcelain"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    return {
        "path": settings["lerobot_source"],
        "head": head.stdout.strip() if head.returncode == 0 else None,
        "dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
        "dirty_entries": len(dirty.stdout.splitlines()) if dirty.returncode == 0 else None,
    }


def _inspect_view(settings: dict) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [settings["source_root"], env.get("PYTHONPATH", "")]
    ).strip(os.pathsep)
    result = subprocess.run(
        [
            settings["python"],
            "-m",
            "benchmarks.b1k2026.data.act_view",
            "--inspect-only",
            "--output-root",
            settings["dataset_root"],
        ],
        cwd=settings["source_root"],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode:
        raise ValueError((result.stderr or result.stdout).strip()[-4000:])
    return json.loads(result.stdout)


def _status(settings: dict) -> dict:
    environment = _environment(settings)
    view = _inspect_view(settings)
    return {
        "gpus": _gpus(),
        "environment": environment,
        "source": _source_identity(settings),
        "adapter_source": {
            "path": settings["source_root"],
            "commit": settings["source_commit"],
            "digest": settings["source_digest"],
            "policy": settings["source_policy"],
        },
        "view": view,
    }


@contextmanager
def _record_lock(settings: dict):
    root = Path(settings["project"]) / "outputs/shared/web_launch/act"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".allocation.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield root


def _record_dir(settings: dict, kind: str) -> Path:
    return Path(settings["project"]) / f"outputs/shared/web_launch/act/{kind}"


def _stored_jobs(settings: dict) -> list[dict]:
    rows = []
    for path in sorted(_record_dir(settings, "training").glob("*.json")):
        value = _read_json(path)
        if isinstance(value, dict) and value.get("method_family") == "ACT":
            rows.append(value)
    return rows


def _with_lifecycle_controls(job: dict) -> dict:
    """Publish the shared training-control contract from the native state."""

    state = job.get("state") or job.get("status")
    terminal = state in TERMINAL_STATES
    job.update(
        can_stop=not terminal,
        can_cancel=not terminal,
        can_delete=terminal,
        can_delete_files=terminal,
        can_delete_checkpoint=terminal,
        delete_requires_preview=True,
        delete_block_reason=(
            "" if terminal else (
                "ACT 训练仍在运行，请先停止后再删除"
                if state in LIVE_STATES
                else "ACT 训练状态尚未确认结束，暂不可删除"
            )
        ),
        resume={
            "available": False,
            "reason": "ACT 严格续训尚未验收",
        },
    )
    return job


def _refresh_job(settings: dict, job: dict) -> dict:
    pid = job.get("pid")
    ticks = _process_ticks(pid) if type(pid) is int and pid>0 else None
    recorded_ticks=job.get("process_start")
    identity_known=type(pid) is int and pid>0 and type(recorded_ticks) is int and recorded_ticks>0
    worker_alive=(ticks==recorded_ticks) if identity_known else None
    job["worker_alive"]=worker_alive
    if job.get("state") in {"starting", "training"} and worker_alive is False:
        final = Path(job["output"]) / "checkpoints" / f"{int(job['config']['steps']):06d}"
        if (final / "pretrained_model").is_dir() and (final / "training_state").is_dir():
            job.update(state="complete", status="complete")
        else:
            log = Path(job.get("log", ""))
            text = log.read_text(errors="replace") if log.is_file() else ""
            state = "failed" if "Traceback (most recent call last)" in text else "stopped"
            job.update(state=state, status=state)
    metrics = _metrics(Path(job.get("log", "")))
    if job.get("state")=="starting" and worker_alive is True and metrics and metrics[-1]["step"]>0:
        job.update(state="training",status="training")
    _with_lifecycle_controls(job)
    if metrics:
        job["step"] = metrics[-1]["step"]
        job["last"] = metrics[-1]
        step_seconds = metrics[-1].get("step_seconds")
        remaining = max(0, int(job["config"]["steps"]) - int(job["step"]))
        job["progress"] = {
            "step": job["step"],
            "max_steps": int(job["config"]["steps"]),
            "eta_seconds": remaining * step_seconds if step_seconds else None,
            "worker_alive":worker_alive,
        }
    output = Path(job.get("output", ""))
    if output.is_dir() and not output.is_symlink():
        _atomic_json(output / "job.json", job)
    _atomic_json(_record_dir(settings, "training") / f"{job['run']}.json", job)
    return job


def _detail(settings: dict, run: str) -> dict:
    job = next(
        (
            row
            for row in _stored_jobs(settings)
            if row.get("run") == run
        ),
        None,
    )
    if job is None:
        raise ValueError("找不到 ACT 训练记录")
    job = _refresh_job(settings, job)
    metrics = _metrics(Path(job["log"]))
    checkpoints = _checkpoint_rows(Path(job["output"]))
    recent = [row["step_seconds"] for row in metrics[-50:] if row.get("step_seconds")]
    average = sum(recent) / len(recent) if recent else None
    remaining = max(0, int(job["config"]["steps"]) - int(job.get("step", 0)))
    log = Path(job["log"])
    tail = ""
    if log.is_file():
        with log.open("rb") as stream:
            stream.seek(max(0, stream.seek(0, 2) - 128 * 1024))
            tail = stream.read().decode(errors="replace")
    return {
        "job": job,
        "configuration": {
            "method_family": "ACT",
            "optimizer_steps": job["config"]["steps"],
            "tasks": [40],
            "batch": {
                "microbatch": job["config"]["batch_size"],
                "effective": job["config"]["batch_size"],
            },
            "request": {
                "finetune": {"learning_rate": job["config"]["learning_rate"]},
                "base_checkpoint": "from_scratch",
                "gpus": [job["config"]["gpu_index"]],
                "seed": job["config"]["seed"],
            },
        },
        "metrics": metrics,
        "checkpoint_index": checkpoints[-1] if checkpoints else None,
        "checkpoints": checkpoints,
        "timing": {
            "last_step_seconds": metrics[-1].get("step_seconds") if metrics else None,
            "recent_mean_step_seconds": average,
            "recent_samples": len(recent),
            "remaining_steps": remaining,
            "eta_seconds": remaining * average if average else None,
        },
        "log": tail,
        "validation_capabilities": {"available": False},
        "validation_jobs": [],
        "validation": [],
    }


def _start_training(settings: dict, plan: dict) -> dict:
    run = plan["run_id"]
    output = Path(plan["output"])
    if output.exists():
        raise ValueError("ACT run already exists")
    with _record_lock(settings):
        marker = _record_dir(settings, "training") / f"{run}.json"
        if marker.exists():
            raise ValueError("ACT run ID 已存在")
        output.parent.mkdir(parents=True, exist_ok=True)
        log = _record_dir(settings, "training") / f"{run}.train.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES=str(plan["config"]["gpu_index"]),
            PYTHONPATH=os.pathsep.join(
                [str(Path(settings["lerobot_source"]) / "src"), env.get("PYTHONPATH", "")]
            ).strip(os.pathsep),
            HF_HUB_OFFLINE="1",
            WANDB_MODE="offline",
            TOKENIZERS_PARALLELISM="false",
        )
        with log.open("ab") as stream:
            process = subprocess.Popen(
                plan["argv"],
                cwd=settings["lerobot_source"],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        job = {
            "id": run.removeprefix("b1k2026__act__task40__"),
            "run": run,
            "run_id": run,
            "benchmark": "b1k2026",
            "method_family": "ACT",
            "version": "ACT",
            "category": "act_engineering",
            "formal_training": False,
            "state": "starting",
            "status": "starting",
            "step": 0,
            "max_steps": plan["config"]["steps"],
            "device": "a100",
            "device_id": "a100",
            "device_label": settings["label"],
            "gpus": [plan["config"]["gpu_index"]],
            "gpu_index": plan["config"]["gpu_index"],
            "output": plan["output"],
            "log": str(log),
            "pid": process.pid,
            "process_start": _process_ticks(process.pid),
            "created_epoch": time.time(),
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "notes": plan["config"]["notes"],
            "config": plan["config"],
            "argv": plan["argv"],
            "adapter_source": plan["config"]["adapter_source"],
        }
        _atomic_json(marker, job)
    return job


def _stop(settings: dict, payload: dict, *, cancelled: bool) -> dict:
    run = payload.get("run") or payload.get("run_id")
    job = _detail(settings, run)["job"]
    pid = job.get("pid")
    if isinstance(pid, int) and _process_ticks(pid) == job.get("process_start"):
        os.killpg(pid, signal.SIGTERM)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and _process_ticks(pid) is not None:
            time.sleep(0.1)
        if _process_ticks(pid) is not None:
            os.killpg(pid, signal.SIGKILL)
    state = "cancelled" if cancelled else "stopped"
    job.update(state=state, status=state)
    _atomic_json(_record_dir(settings, "training") / f"{run}.json", job)
    return job


def _delete_training(settings: dict, payload: dict, *, checkpoint: bool) -> dict:
    run = payload.get("run") or payload.get("run_id")
    if not isinstance(run, str) or not RUN_PATTERN.fullmatch(run):
        raise ValueError("ACT run ID 不正确")
    job = _detail(settings, run)["job"]
    if job.get("state") in LIVE_STATES:
        raise ValueError("ACT 训练仍在运行，请先停止后再删除")
    root = Path(job["output"]).resolve()
    expected = (Path(settings["run_root"]) / run).resolve()
    if root != expected:
        raise ValueError("ACT 训练输出路径与 run 身份不一致")
    if checkpoint:
        target = Path(str(payload.get("checkpoint", ""))).resolve()
        allowed = (root / "checkpoints").resolve()
        if target.name == "pretrained_model" and target.parent.parent == allowed:
            target = target.parent
        if (
            not target.is_dir()
            or not target.is_relative_to(allowed)
            or target.parent != allowed
            or not (target / "pretrained_model").is_dir()
            or not (target / "training_state").is_dir()
        ):
            raise ValueError("只能删除该 ACT run 下的完整 step checkpoint")
        if payload.get("preview") is True:
            return {"state": "preview", "checkpoint": str(target), "recoverable": False}
        if payload.get("confirm") is not True:
            raise ValueError("删除 checkpoint 需要确认")
        shutil.rmtree(target)
        return {"state": "deleted", "checkpoint": str(target)}
    delete_files = payload.get("delete_files") is True
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ValueError("ACT 训练路径不是可删除的普通目录")
    if payload.get("preview") is True:
        return {
            "state": "preview",
            "run": run,
            "output": str(root),
            "output_exists": root.is_dir(),
            "delete_files": delete_files,
            "files_preserved": not delete_files,
            "recoverable": False,
        }
    if payload.get("confirm") is not True:
        raise ValueError("删除训练记录需要确认")
    if delete_files and root.is_dir():
        shutil.rmtree(root)
    marker = _record_dir(settings, "training") / f"{run}.json"
    marker.unlink(missing_ok=True)
    return {
        "state": "deleted",
        "run": run,
        "output": str(root),
        "delete_files": delete_files,
        "files_preserved": not delete_files,
    }


def _inference_jobs(settings: dict) -> list[dict]:
    rows = []
    for path in sorted(_record_dir(settings, "inference").glob("*.json")):
        value = _read_json(path)
        if isinstance(value, dict) and value.get("method_family") == "ACT":
            pid = value.get("pid")
            ticks = _process_ticks(pid) if isinstance(pid, int) else None
            if ticks is None or ticks != value.get("start_ticks"):
                if value.get("state") == "stopping":
                    value["state"] = "stopped"
                elif value.get("state") not in ("stopped", "failed"):
                    value["state"] = "failed"
            elif value.get("state") != "stopping":
                try:
                    with urlopen(f"http://127.0.0.1:{value['port']}/healthz", timeout=0.5) as response:
                        value["state"] = "ready" if response.status == 200 else "loading"
                except OSError:
                    value["state"] = "loading"
            log = Path(value.get("log", ""))
            if log.is_file():
                with log.open("rb") as stream:
                    stream.seek(max(0, stream.seek(0, 2) - 12000))
                    value["log_tail"] = stream.read().decode(errors="replace")
            _atomic_json(path, value)
            rows.append(value)
    return rows


def _inference_start(settings: dict, payload: dict) -> dict:
    serve = dict(payload["serve_spec"])
    port = int(serve["port"])
    with _record_lock(settings):
        existing = [row for row in _inference_jobs(settings)
                    if row.get("port") == port and row.get("state") in ("loading", "ready", "stopping")]
        if existing:
            if (len(existing) == 1 and existing[0].get("state") in ("ready", "loading")
                    and existing[0].get("serve_spec") == serve):
                return dict(existing[0], reused=True)
            raise ValueError("端口已有身份不一致的 ACT 推理服务")
        with socket.socket() as probe:
            try:
                probe.bind(("0.0.0.0", port))
            except OSError as error:
                raise ValueError(f"推理端口 {port} 已占用") from error
        argv = list(payload["argv"])
        log = _record_dir(settings, "inference") / f"act-policy-{port}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(payload["env"])
        with log.open("ab") as stream:
            process = subprocess.Popen(
                argv,
                cwd=payload["cwd"],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        job = dict(
            payload,
            pid=process.pid,
            start_ticks=_process_ticks(process.pid),
            state="loading",
            benchmark="b1k2026",
            method_family="ACT",
            version="ACT",
            device="a100",
            device_id="a100",
            log=str(log),
            created_epoch=time.time(),
            started_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        marker = _record_dir(settings, "inference") / f"port-{port}-{process.pid}.json"
        job["_record"] = str(marker)
        _atomic_json(marker, job)
    return job


def _inference_stop(settings: dict, payload: dict) -> dict:
    with _record_lock(settings):
        rows = _inference_jobs(settings)
        matches = [
            row
            for row in rows
            if all(row.get(key) == value for key, value in payload.items())
        ]
        if len(matches) != 1 or _process_ticks(int(payload["pid"])) != payload["start_ticks"]:
            raise ValueError("ACT 推理进程身份已变化，请刷新列表")
        os.killpg(int(payload["pid"]), signal.SIGTERM)
        matches[0]["state"] = "stopping"
        marker = Path(matches[0]["_record"])
        _atomic_json(marker, matches[0])
        return matches[0]


def dispatch(action: str, payload: dict, settings: dict) -> dict:
    """Run one action on the A100 and return a JSON-compatible receipt."""

    if action == "status":
        return _status(settings)
    if action == "inspect":
        return _inspect_view(settings)
    if action == "jobs":
        return {"jobs": [_refresh_job(settings, row) for row in _stored_jobs(settings)]}
    if action == "detail":
        return _detail(settings, payload.get("run") or payload.get("run_id"))
    if action == "start":
        return _start_training(settings, payload)
    if action == "stop":
        return _stop(settings, payload, cancelled=False)
    if action == "cancel":
        return _stop(settings, payload, cancelled=True)
    if action == "delete_checkpoint":
        return _delete_training(settings, payload, checkpoint=True)
    if action == "delete":
        return _delete_training(settings, payload, checkpoint=False)
    if action == "inference_jobs":
        return {"jobs": _inference_jobs(settings)}
    if action == "checkpoints":
        rows = []
        for job in _stored_jobs(settings):
            try:
                for checkpoint in _checkpoint_rows(Path(job["output"])):
                    rows.append(
                        dict(
                            checkpoint,
                            model_role="act",
                            label=(
                                f"{job['run'].rsplit('__', 1)[-1]}"
                                f" / Step {checkpoint['step']}"
                            ),
                            notes=job.get("notes"),
                        )
                    )
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return {"checkpoints": rows}
    if action == "inference_start":
        return _inference_start(settings, payload)
    if action == "inference_stop":
        return _inference_stop(settings, payload)
    if action == "inference_resolve":
        port = int(payload["port"])
        matches = [
            row for row in _inference_jobs(settings)
            if row.get("port") == port and row.get("state") == "ready"
        ]
        if not matches:
            return {}
        if len(matches) != 1:
            raise ValueError("端口存在多个 ACT 推理记录，无法确认身份")
        return matches[0]
    if action == "inference_verify":
        rows = _inference_jobs(settings)
        matches = [
            row
            for row in rows
            if row.get("pid") == payload.get("pid")
            and row.get("start_ticks") == payload.get("start_ticks")
            and row.get("port") == payload.get("port")
        ]
        if len(matches) != 1 or _process_ticks(int(payload["pid"])) != payload["start_ticks"]:
            raise ValueError("ACT 远端推理进程身份已变化")
        job = matches[0]
        if job.get("checkpoint_sha256") != payload.get("checkpoint_sha256"):
            raise ValueError("ACT 远端推理 checkpoint 已变化")
        checkpoint_value = job.get("checkpoint")
        checkpoint = checkpoint_value.get("path") if isinstance(checkpoint_value, dict) else checkpoint_value
        serve = job.get("serve_spec") or {}
        if serve.get("checkpoint") != {"path": checkpoint} or serve.get("checkpoint_sha256") != payload.get("checkpoint_sha256"):
            raise ValueError("ACT 远端推理服务身份不一致")
        if checkpoint != payload.get("checkpoint"):
            raise ValueError("ACT 远端推理 checkpoint 路径已变化")
        if not Path(checkpoint).is_dir():
            raise ValueError("ACT 远端推理 checkpoint 已不存在")
        return {"verified": True, "pid": job["pid"], "start_ticks": job["start_ticks"]}
    raise ValueError(f"未知 ACT 远端操作：{action}")
