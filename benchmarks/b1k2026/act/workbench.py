"""Shared-Workbench lifecycle adapter for the pinned official ACT trainer.

This module only launches the upstream ``lerobot-train`` entry point and maps
its real logs/checkpoints into the fields already consumed by the training
dashboard.  It does not implement a policy, optimizer, normalization pipeline,
or training loop.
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
import subprocess
import threading
import time
from typing import Any

from benchmarks.b1k2026.act import (
    CHUNK_SIZE,
    LEROBOT_REVISION,
    LEROBOT_VERSION,
    LEROBOT_TAG,
    METHOD_FAMILY,
    N_ACTION_STEPS,
    VERSION,
)
from benchmarks.b1k2026.data.act_view import ACTION_SEMANTICS_EVIDENCE, inspect_view

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LEROBOT_SOURCE = PROJECT_ROOT / "outputs/act-workbench-integration/lerobot-v0.5.2"
DEFAULT_LEROBOT_PYTHON = DEFAULT_LEROBOT_SOURCE / ".venv-act/bin/python"
DEFAULT_DATASET_ROOT = (
    PROJECT_ROOT / "outputs/act-workbench-integration/dataset-native-state-v2"
)
DEFAULT_RUN_ROOT = (
    PROJECT_ROOT
    / "Output/B1k2026/engineering/act-workbench-integration/runs"
)
RUN_PATTERN = re.compile(r"^b1k2026__act__task40__engineering\d{3,}$")
STEP_PATTERN = re.compile(r"^(\d+)$")
ACT_EVAL_RELATIVE = re.compile(
    r"^Output/B1k2026/engineering/act-workbench-integration/runs/"
    r"b1k2026__act__task40__engineering\d{3,}/evaluations/"
    r"step\d{6,}/task\d{3,}/eval\d{3,}$"
)
METRICS_PATTERN = re.compile(
    r"(?P<key>step|loss|grdn|lr|updt_s|data_s|smp/s|mem_gb|epch):"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?:[KMBTQ])?)"
)
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    pending.replace(path)


def _large_number(value: str) -> float:
    suffixes = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000, "T": 1e12, "Q": 1e15}
    return float(value[:-1]) * suffixes[value[-1]] if value[-1] in suffixes else float(value)


def parse_metrics_line(line: str) -> dict[str, float] | None:
    """Parse one upstream ``MetricsTracker`` log line.

    LeRobot logs window averages such as
    ``step:1K ... loss:0.123 grdn:1.2 lr:1.0e-05 updt_s:0.2 ...``.
    Values remain window averages; they are not presented as per-step samples.
    """

    if "step:" not in line or "loss:" not in line:
        return None
    values = {
        match.group("key"): _large_number(match.group("value"))
        for match in METRICS_PATTERN.finditer(line)
    }
    if "step" not in values or "loss" not in values:
        return None
    return {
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


def checkpoint_rows(run_root: Path) -> list[dict[str, Any]]:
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
                "version": VERSION,
                "method_family": METHOD_FAMILY,
                "run_id": run_root.name,
                "complete": True,
                "state": "complete",
            }
        )
    return sorted(rows, key=lambda row: row["step"])


def checkpoint_identity(checkpoint: str | Path) -> dict[str, Any]:
    """Resolve one complete managed ACT checkpoint without trusting labels."""

    path = Path(checkpoint).resolve(strict=True)
    if path.name == "pretrained_model":
        checkpoint = path.parent
    else:
        checkpoint = path
        path = checkpoint / "pretrained_model"
    step_name = checkpoint.name
    run_root = checkpoint.parent.parent
    if (
        checkpoint.parent.name != "checkpoints"
        or not STEP_PATTERN.fullmatch(step_name)
        or not RUN_PATTERN.fullmatch(run_root.name)
        or not path.is_dir()
        or not (checkpoint / "training_state").is_dir()
    ):
        raise ValueError("ACT checkpoint must be a complete managed checkpoints/<step>")
    row = next(
        (item for item in checkpoint_rows(run_root) if Path(item["checkpoint"]).resolve() == checkpoint),
        None,
    )
    if row is None:
        raise ValueError("ACT checkpoint is incomplete or not published")
    return dict(
        complete=True,
        benchmark="b1k2026",
        version=VERSION,
        method_family=METHOD_FAMILY,
        method="act",
        run_id=run_root.name,
        optimizer_step=int(step_name),
        checkpoint_sha256=row["checkpoint_sha256"],
        checkpoint={"path": str(path)},
        tasks=[40],
        language_mode="none",
        action_semantics="native_dataset_action_v1",
        action_semantics_verified=True,
        action_semantics_evidence=ACTION_SEMANTICS_EVIDENCE,
    )


def is_act_evaluation_directory(root: str | Path, output: str | Path) -> bool:
    root = Path(root).resolve()
    output = Path(output).resolve()
    if not output.is_relative_to(root):
        return False
    return bool(ACT_EVAL_RELATIVE.fullmatch(output.relative_to(root).as_posix()))


def next_act_evaluation_directory(checkpoint: str | Path, task_id: int) -> Path:
    """Allocate ``evaluations/stepNNNNNN/taskNNN/evalNNN`` for one ACT weight."""

    identity = checkpoint_identity(checkpoint)
    checkpoint_path = Path(identity["checkpoint"]["path"]).resolve()
    step_path = checkpoint_path.parent if checkpoint_path.name == "pretrained_model" else checkpoint_path
    run_root = step_path.parent.parent
    root = run_root / "evaluations" / f"step{identity['optimizer_step']:06d}" / f"task{task_id:03d}"
    used = {
        int(path.name.removeprefix("eval"))
        for path in root.glob("eval[0-9][0-9][0-9]*")
        if path.is_dir() and any(path.iterdir())
    }
    ordinal = 1
    while ordinal in used:
        ordinal += 1
    return root / f"eval{ordinal:03d}"


def _checkpoint_manifest(checkpoint: Path, policy: Path) -> dict[str, Any]:
    """Hash loadable policy/processor files; exclude optimizer training state."""

    manifest_path = checkpoint / "checkpoint_manifest.json"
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
    if manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = None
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
        item = dict(row, sha256=sha256(policy / row["path"]))
        receipt.append(item)
        digest.update(
            f"{item['path']}\0{item['size']}\0{item['sha256']}\n".encode("utf-8")
        )
    value = {
        "schema": "b1k2026-act-checkpoint-v1",
        "method_family": METHOD_FAMILY,
        "step": int(checkpoint.name),
        "checkpoint_sha256": digest.hexdigest(),
        "files": receipt,
        "excludes": ["training_state"],
    }
    _atomic_json(manifest_path, value)
    return value


class ACTTrainingManager:
    """ACT family on the existing ``/api/training`` routes."""

    method_family = METHOD_FAMILY
    version = VERSION
    host = "127.0.0.1"
    bind_host = "127.0.0.1"
    device_id = "local"
    label = "4090 · ACT 工程"
    error = None

    def __init__(
        self,
        root: str | Path,
        *,
        lerobot_source: str | Path | None = None,
        python: str | Path | None = None,
        dataset_root: str | Path | None = None,
        run_root: str | Path | None = None,
    ):
        self.root = Path(root).resolve()
        self.lerobot_source = Path(
            lerobot_source or os.environ.get("B1K2026_ACT_LEROBOT_SOURCE", DEFAULT_LEROBOT_SOURCE)
        ).resolve()
        self.python = Path(
            python or os.environ.get("B1K2026_ACT_PYTHON", DEFAULT_LEROBOT_PYTHON)
        ).resolve()
        self.dataset_root = Path(
            dataset_root or os.environ.get("B1K2026_ACT_DATASET_ROOT", DEFAULT_DATASET_ROOT)
        ).resolve()
        self.run_root = Path(
            run_root or os.environ.get("B1K2026_ACT_RUN_ROOT", DEFAULT_RUN_ROOT)
        ).resolve()
        self.record = self.root / "outputs/shared/web_launch/act_training_jobs.json"
        self.lock = threading.RLock()
        self.closed = threading.Event()
        self.processes: dict[int, subprocess.Popen] = {}
        self._environment_cache: tuple[float, tuple[Any, ...], tuple[bool, str | None]] | None = None

    @contextmanager
    def _allocation_lock(self):
        self.run_root.mkdir(parents=True, exist_ok=True)
        with (self.run_root / ".allocation.lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def _receipt(self) -> str:
        receipt = self.lerobot_source.parent / "lerobot-v0.5.2.REVISION"
        return receipt.read_text(encoding="utf-8").strip() if receipt.is_file() else ""

    def _view(self) -> dict[str, Any]:
        # The shared 8765 service intentionally uses the system Python, which
        # does not carry LeRobot's pyarrow dependency. Run the cross-check in
        # the pinned ACT environment so the web process consumes a real
        # receipt instead of trusting the manifest or treating pyarrow as a
        # web-server dependency.
        manifest = self.dataset_root / "act_view_manifest.json"
        cache_path = self.dataset_root / ".act_view_inspection.json"
        fingerprint = [
            str(manifest),
            manifest.stat().st_mtime_ns if manifest.is_file() else None,
            manifest.stat().st_size if manifest.is_file() else None,
            *[
                [str(path), path.stat().st_mtime_ns, path.stat().st_size]
                for split in ("train", "validation")
                for path in sorted((self.dataset_root / split).rglob("*.parquet"))
            ],
        ]
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached = None
        if (
            isinstance(cached, dict)
            and cached.get("fingerprint") == fingerprint
            and isinstance(cached.get("inspection"), dict)
        ):
            return cached["inspection"]
        if self.python.is_file():
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join(
                [str(self.root), env.get("PYTHONPATH", "")]
            ).strip(os.pathsep)
            output = subprocess.check_output(
                [
                    str(self.python),
                    "-m",
                    "benchmarks.b1k2026.data.act_view",
                    "--inspect-only",
                    "--output-root",
                    str(self.dataset_root),
                ],
                cwd=self.root,
                env=env,
                text=True,
                timeout=120,
                stderr=subprocess.STDOUT,
            )
            value = json.loads(output)
            if not isinstance(value, dict):
                raise ValueError("ACT 数据检查未返回 JSON 对象")
            _atomic_json(
                cache_path,
                {"schema": "b1k2026-act-view-inspection-cache-v1",
                 "fingerprint": fingerprint, "inspection": value},
            )
            return value
        return inspect_view(self.dataset_root)

    def _environment_ready(self) -> tuple[bool, str | None]:
        receipt = self._receipt()
        python_stat = self.python.stat() if self.python.is_file() else None
        key = (
            receipt,
            python_stat.st_mtime_ns if python_stat else None,
            python_stat.st_size if python_stat else None,
        )
        if self._environment_cache is not None:
            checked, cached_key, cached_value = self._environment_cache
            if cached_key == key and time.monotonic() - checked < 30:
                return cached_value
        if python_stat is None:
            value = (False, f"ACT 独立 Python 环境尚未完成：{self.python}")
            self._environment_cache = (time.monotonic(), key, value)
            return value
        try:
            value = subprocess.check_output(
                [
                    str(self.python),
                    "-c",
                    "import json,lerobot,torch,pyarrow,accelerate,av,websockets,msgpack;"
                    "print(json.dumps({'version':lerobot.__version__,'cuda':torch.cuda.is_available()}))",
                ],
                text=True,
                timeout=60,
                stderr=subprocess.STDOUT,
            )
            status = json.loads(value.strip().splitlines()[-1])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
            result = (False, f"ACT 独立环境不可导入：{error}")
            self._environment_cache = (time.monotonic(), key, result)
            return result
        if status.get("version") != LEROBOT_VERSION:
            result = (False, f"LeRobot 版本不一致：{status.get('version')}")
            self._environment_cache = (time.monotonic(), key, result)
            return result
        if status.get("cuda") is not True:
            result = (False, "ACT 独立环境无法访问 CUDA")
            self._environment_cache = (time.monotonic(), key, result)
            return result
        result = (True, None)
        self._environment_cache = (time.monotonic(), key, result)
        return result

    def _gpus(self) -> list[dict[str, Any]]:
        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        rows = []
        for line in output.strip().splitlines():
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

    def _jobs(self) -> list[dict[str, Any]]:
        return [
            self._refresh(job)
            for job in self._stored_jobs()
            if job.get("method_family") == METHOD_FAMILY
        ]

    def _stored_jobs(self) -> list[dict[str, Any]]:
        """Load durable jobs without depending on LeRobot's output directory."""

        jobs: dict[str, dict[str, Any]] = {}
        try:
            value = json.loads(self.record.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            value = []
        if isinstance(value, list):
            for job in value:
                if isinstance(job, dict) and isinstance(job.get("run"), str):
                    jobs[job["run"]] = job
        if self.run_root.is_dir():
            for marker in sorted(self.run_root.glob("*/job.json")):
                if marker.parent.is_symlink():
                    continue
                try:
                    job = json.loads(marker.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if (
                    isinstance(job, dict)
                    and job.get("method_family") == METHOD_FAMILY
                    and isinstance(job.get("run"), str)
                    and job["run"] not in jobs
                ):
                    jobs[job["run"]] = job
        return list(jobs.values())

    def _job(self, run: str) -> dict[str, Any]:
        job = next((row for row in self._stored_jobs() if row.get("run") == run), None)
        if job is None:
            raise ValueError("找不到 ACT 训练记录")
        return job

    def _final_checkpoint_exists(self, job: dict[str, Any]) -> bool:
        steps = int(job.get("config", {}).get("steps", job.get("max_steps", 0)))
        identifier = f"{steps:0{max(6, len(str(steps)))}d}"
        checkpoint = Path(job.get("output", "")) / "checkpoints" / identifier
        return (
            (checkpoint / "pretrained_model").is_dir()
            and (checkpoint / "training_state").is_dir()
        )

    def _refresh(self, job: dict[str, Any]) -> dict[str, Any]:
        pid = job.get("pid")
        process = self.processes.get(pid) if isinstance(pid, int) else None
        if process is not None:
            code = process.poll()
            if code is not None:
                job["state"] = "complete" if code == 0 else "failed"
                job["exit_code"] = code
        elif job.get("state") in {"starting", "training"}:
            if (
                not pid
                or self._process_start(pid) is None
                or self._process_start(pid) != job.get("process_start")
            ):
                log = Path(job.get("log", ""))
                text = log.read_text(errors="replace") if log.is_file() else ""
                if self._final_checkpoint_exists(job):
                    job["state"] = "complete"
                    job["status"] = "complete"
                elif "Traceback (most recent call last)" in text:
                    job["state"] = "failed"
                    job["status"] = "failed"
                else:
                    job["state"] = "stopped"
                    job["status"] = "stopped"
        metrics = self._metrics(job)
        if metrics:
            job["step"] = metrics[-1]["step"]
            job["last"] = metrics[-1]
            started = job.get("created_epoch")
            elapsed = max(0.0, time.time() - started) if started else None
            step_seconds = metrics[-1].get("step_seconds")
            remaining = max(0, int(job["config"]["steps"]) - int(job["step"]))
            job["progress"] = {
                "step": job["step"],
                "max_steps": int(job["config"]["steps"]),
                "eta_seconds": remaining * step_seconds if step_seconds else None,
                "elapsed_seconds": elapsed,
            }
        if job["state"] in {"complete", "failed", "stopped"}:
            job["updated_at"] = job.get("updated_at") or time.strftime("%Y-%m-%d %H:%M:%S")
        return job

    def _metrics(self, job: dict[str, Any]) -> list[dict[str, Any]]:
        log = Path(job.get("log", ""))
        if not log.is_file():
            return []
        rows = []
        for line in log.read_text(errors="replace").splitlines():
            parsed = parse_metrics_line(line)
            if parsed is not None:
                rows.append({key: value for key, value in parsed.items() if value is not None})
        return rows

    def _save(self, job: dict[str, Any]) -> None:
        with self.lock:
            jobs = {
                row["run"]: row
                for row in self._stored_jobs()
                if isinstance(row.get("run"), str)
            }
            jobs[job["run"]] = job
            _atomic_json(self.record, list(jobs.values()))
            output = Path(job.get("output", ""))
            if output.is_dir() and not output.is_symlink():
                _atomic_json(output / "job.json", job)

    def _forget(self, run: str) -> None:
        """Remove one terminal run from the durable workbench registry."""

        with self.lock:
            jobs = [
                row
                for row in self._stored_jobs()
                if row.get("run") != run
            ]
            _atomic_json(self.record, jobs)

    def _watch_process(self, process: subprocess.Popen, job: dict[str, Any]) -> None:
        code = process.wait()
        with self.lock:
            current = self._job(job["run"])
            if current.get("state") in {"starting", "training"}:
                current["state"] = "complete" if code == 0 else "failed"
                current["status"] = current["state"]
            current["exit_code"] = code
            current["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self._save(current)

    def options(self) -> dict[str, Any]:
        ready, reason = self._environment_ready()
        try:
            view = self._view()["summary"]
            dataset = {
                "task": 40,
                "task_name": "make_microwave_popcorn",
                "path": str(self.dataset_root / "train"),
                "ready": True,
                "can_prepare": False,
                "data_manifest": str(self.dataset_root / "act_view_manifest.json"),
                "train_episodes": view["train"]["episodes"],
                "validation_episodes": view["validation"]["episodes"],
                "fps": view["train"]["fps"],
                "action_shape": view["train"]["action_shape"],
                "state_shape": view["train"]["state_shape"],
            }
        except (OSError, ValueError, ImportError, subprocess.SubprocessError) as view_error:
            dataset = {
                "task": 40,
                "task_name": "make_microwave_popcorn",
                "path": str(self.dataset_root / "train"),
                "ready": False,
                "can_prepare": False,
                "error": str(view_error),
            }
        return {
            "benchmark": "b1k2026",
            "method_family": METHOD_FAMILY,
            "version": VERSION,
            "device_id": self.device_id,
            "device_label": self.label,
            "reason": reason or "固定官方 LeRobot ACT；仅 Task40 工程训练，不计入 V0 科研",
            "python_path": str(self.python),
            "upstream": str(self.lerobot_source),
            "lerobot": {
                "tag": LEROBOT_TAG,
                "revision": LEROBOT_REVISION,
                "source": str(self.lerobot_source),
                "python": str(self.python),
                "ready": ready,
            },
            "model_versions": {
                VERSION: {
                    "backend": "act",
                    "benchmark": "b1k2026",
                    "prefix": "ACT",
                    "description": "官方 LeRobot ACT · 独立工程",
                    "launch_ready": ready,
                    "reason": reason or "官方 lerobot-train、ACTPolicy、preprocess/postprocess 已固定",
                }
            },
            "registered_model_versions": {
                VERSION: {
                    "backend": "act",
                    "benchmark": "b1k2026",
                    "prefix": "ACT",
                    "description": "官方 LeRobot ACT · 独立工程",
                    "launch_ready": ready,
                    "reason": reason or "官方 lerobot-train、ACTPolicy、preprocess/postprocess 已固定",
                }
            },
            "datasets": [dataset],
            "checkpoints": [{"path": "from_scratch", "label": "从头训练 ACT（ImageNet ResNet18）"}],
            "gpus": self._gpus(),
            "single_gpu": True,
            "queue_capabilities": {
                "enqueue": False,
                "resume": False,
                "cancel": True,
                "auto_resume_preflight": False,
                "cleanup_preflight": False,
                "strict_budget": False,
            },
            "parameter_contract": {
                "fixed": {
                    "policy": "act",
                    "chunk_size": CHUNK_SIZE,
                    "n_action_steps": N_ACTION_STEPS,
                    "temporal_ensemble_coeff": None,
                    "vision_backbone": "resnet18",
                    "pretrained_backbone_weights": "ResNet18_Weights.IMAGENET1K_V1",
                    "image_transform": "Resize((224, 224))",
                    "language_input": False,
                },
                "editable": ["steps", "batch_size", "learning_rate", "save_freq", "log_freq", "seed"],
                "data": "Task40 180/20，原生 23D action，25D 薄状态，三相机",
            },
        }

    def _next_run(self) -> str:
        numbers = {
            int(path.name.rsplit("engineering", 1)[1])
            for path in self.run_root.glob("b1k2026__act__task40__engineering*")
            if path.is_dir() and RUN_PATTERN.fullmatch(path.name)
        }
        for job in self._stored_jobs():
            run = job.get("run")
            if (
                isinstance(run, str)
                and RUN_PATTERN.fullmatch(run)
                and job.get("method_family") == METHOD_FAMILY
            ):
                numbers.add(int(run.rsplit("engineering", 1)[1]))
        return f"b1k2026__act__task40__engineering{max(numbers, default=0) + 1:03d}"

    @staticmethod
    def _number(request: dict[str, Any], name: str, *, minimum: int, maximum: int) -> int:
        value = request.get(name)
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"ACT {name} must be an integer in [{minimum}, {maximum}]")
        return value

    def _validated(self, request: dict[str, Any], *, allocate: bool) -> dict[str, Any]:
        allowed = {
            "method_family",
            "version",
            "benchmark",
            "task",
            "dataset",
            "checkpoint",
            "steps",
            "batch_size",
            "learning_rate",
            "save_freq",
            "log_freq",
            "seed",
            "gpu_index",
            "notes",
            "initiator",
            "enqueue",
            "agent_plan",
            "run_id",
        }
        unknown = set(request) - allowed
        if unknown:
            raise ValueError("ACT 不支持的训练参数：" + ", ".join(sorted(unknown)))
        if request.get("method_family") != METHOD_FAMILY:
            raise ValueError("ACT 训练必须显式指定 method_family=ACT")
        if request.get("version") not in (None, VERSION):
            raise ValueError("ACT family 不能伪装为 GR00T/V0 版本")
        if request.get("benchmark") != "b1k2026":
            raise ValueError("ACT 当前只接入 B1K-2026")
        if request.get("task") != 40:
            raise ValueError("ACT 首个适配仅开放 Task40")
        if request.get("dataset") not in (None, str(self.dataset_root / "train"), str(self.dataset_root)):
            raise ValueError("ACT 必须使用已核验的 Task40 非破坏性数据视图")
        if request.get("checkpoint") not in (None, "", "from_scratch"):
            raise ValueError("ACT 当前固定从头训练，不接受伪装成预训练权重的路径")
        if request.get("gpu_index") is None or type(request.get("gpu_index")) is not int:
            raise ValueError("请选择 ACT 训练 GPU")
        gpu_index = int(request["gpu_index"])
        if not any(row["index"] == gpu_index for row in self._gpus()):
            raise ValueError("所选 GPU 不存在")
        steps = self._number(request, "steps", minimum=1, maximum=1_000_000)
        batch_size = self._number(request, "batch_size", minimum=1, maximum=1024)
        save_freq = self._number(request, "save_freq", minimum=1, maximum=steps + 1)
        log_freq = self._number(request, "log_freq", minimum=1, maximum=max(1, steps))
        seed = self._number(request, "seed", minimum=0, maximum=2**32 - 1)
        learning_rate = request.get("learning_rate")
        if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)):
            raise ValueError("ACT learning_rate 必须为数值")
        if not 0 < float(learning_rate) < 1:
            raise ValueError("ACT learning_rate 必须在 (0, 1) 内")
        notes = request.get("notes")
        if not isinstance(notes, str) or not notes.strip() or len(notes.strip()) > 200:
            raise ValueError("请填写 1–200 字的 ACT 训练备注")
        if request.get("enqueue") not in (None, False):
            raise ValueError("ACT 工程队列尚未验收；避免伪报排队")
        requested_run = request.get("run_id")
        if requested_run is not None:
            if not isinstance(requested_run, str) or not RUN_PATTERN.fullmatch(requested_run):
                raise ValueError("ACT run_id 格式不正确")
        ready, reason = self._environment_ready()
        if not ready:
            raise ValueError(reason)
        with self._allocation_lock():
            if allocate:
                if requested_run:
                    run = requested_run
                    if (self.run_root / run).exists() or any(
                        job.get("run") == run for job in self._stored_jobs()
                    ):
                        raise ValueError("ACT run_id 已存在；请重新检查配置分配新编号")
                else:
                    run = self._next_run()
            else:
                run = requested_run or self._next_run()
        output = self.run_root / run
        if allocate and output.exists():
            raise ValueError("ACT 输出目录已存在；请重新读取后分配")
        config = {
            "method_family": METHOD_FAMILY,
            "version": VERSION,
            "benchmark": "b1k2026",
            "task": 40,
            "run_id": run,
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": float(learning_rate),
            "save_freq": save_freq,
            "log_freq": log_freq,
            "seed": seed,
            "gpu_index": gpu_index,
            "notes": notes.strip(),
            "checkpoint": "from_scratch",
            "chunk_size": CHUNK_SIZE,
            "n_action_steps": N_ACTION_STEPS,
            "temporal_ensemble_coeff": None,
            "vision_backbone": "resnet18",
            "pretrained_backbone_weights": "ResNet18_Weights.IMAGENET1K_V1",
            "image_transform": {
                "type": "Resize",
                "size": [224, 224],
            },
            "language_input": False,
            "action_semantics": "native_dataset_action_v1",
            "action_semantics_verified": True,
            "action_semantics_evidence": ACTION_SEMANTICS_EVIDENCE,
            "relative_absolute_actions_available": False,
            "dataset_root": str(self.dataset_root / "train"),
            "dataset_manifest": str(self.dataset_root / "act_view_manifest.json"),
            "lerobot": {
                "tag": LEROBOT_TAG,
                "revision": LEROBOT_REVISION,
                "source": str(self.lerobot_source),
                "python": str(self.python),
            },
        }
        return {
            "ready": True,
            "run_id": run,
            "output": str(output),
            "config": config,
            "category": "act_engineering",
            "formal_training": False,
        }

    def _argv(self, plan: dict[str, Any]) -> list[str]:
        config = plan["config"]
        return [
            str(self.python),
            "-m",
            "lerobot.scripts.lerobot_train",
            f"--dataset.repo_id=b1k2026/task40",
            f"--dataset.root={config['dataset_root']}",
            "--policy.type=act",
            "--policy.device=cuda",
            f"--policy.chunk_size={CHUNK_SIZE}",
            f"--policy.n_action_steps={N_ACTION_STEPS}",
            "--policy.temporal_ensemble_coeff=null",
            "--policy.vision_backbone=resnet18",
            "--policy.pretrained_backbone_weights=ResNet18_Weights.IMAGENET1K_V1",
            f"--policy.optimizer_lr={config['learning_rate']}",
            f"--policy.optimizer_lr_backbone={config['learning_rate']}",
            "--policy.push_to_hub=false",
            "--dataset.video_backend=pyav",
            "--dataset.image_transforms.enable=true",
            "--dataset.image_transforms.max_num_transforms=1",
            '--dataset.image_transforms.tfs={"resize":{"weight":1.0,"type":"Resize","kwargs":{"size":[224,224]}}}',
            f"--output_dir={plan['output']}",
            f"--job_name={config['run_id']}",
            f"--steps={config['steps']}",
            f"--batch_size={config['batch_size']}",
            f"--save_freq={config['save_freq']}",
            f"--log_freq={config['log_freq']}",
            "--eval_steps=0",
            "--env_eval_freq=0",
            f"--seed={config['seed']}",
            "--wandb.enable=false",
            "--num_workers=0",
        ]

    def prepare(self, request: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            plan = self._validated(dict(request), allocate=False)
            plan.update(
                dry_run=True,
                argv=self._argv(plan),
                command=" ".join(self._argv(plan)),
                data=self._view(),
            )
            return plan

    def start(self, request: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            plan = self._validated(dict(request), allocate=True)
            output = Path(plan["output"])
            if output.exists():
                raise ValueError("ACT run already exists")
            # Upstream LeRobot rejects an existing output directory. Keep the
            # workbench registry and launch log outside it until the official
            # trainer creates the run directory.
            output.parent.mkdir(parents=True, exist_ok=True)
            log = self.record.parent / f"{plan['run_id']}.train.log"
            argv = self._argv(plan)
            env = os.environ.copy()
            env.update(
                CUDA_VISIBLE_DEVICES=str(plan["config"]["gpu_index"]),
                PYTHONPATH=str(self.lerobot_source / "src"),
                HF_HUB_OFFLINE="1",
                WANDB_MODE="offline",
                TOKENIZERS_PARALLELISM="false",
            )
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("ab") as stream:
                process = subprocess.Popen(
                    argv,
                    cwd=self.lerobot_source,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            job = {
                "id": plan["run_id"].removeprefix("b1k2026__act__task40__"),
                "run": plan["run_id"],
                "run_id": plan["run_id"],
                "benchmark": "b1k2026",
                "method_family": METHOD_FAMILY,
                "version": VERSION,
                "category": "act_engineering",
                "formal_training": False,
                "state": "starting",
                "status": "starting",
                "step": 0,
                "max_steps": plan["config"]["steps"],
                "gpus": [plan["config"]["gpu_index"]],
                "gpu_index": plan["config"]["gpu_index"],
                "output": plan["output"],
                "log": str(log),
                "pid": process.pid,
                "process_start": self._process_start(process.pid),
                "created_epoch": time.time(),
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "notes": plan["config"]["notes"],
                "config": plan["config"],
                "argv": argv,
            }
            self.processes[process.pid] = process
            self._save(job)
            threading.Thread(
                target=self._watch_process,
                args=(process, job),
                name=f"act-train-{job['id']}",
                daemon=True,
            ).start()
            return dict(plan, job=job, state="starting", status="starting")

    @staticmethod
    def _process_start(pid: int) -> int | None:
        try:
            fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
            return int(fields[19]) if fields[0] != "Z" else None
        except (OSError, IndexError, ValueError):
            return None

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            jobs = []
            for job in self._jobs():
                if job.get("state") == "starting":
                    metrics = self._metrics(job)
                    if metrics:
                        job["state"] = "training"
                        job["status"] = "training"
                self._save(job)
                jobs.append(job)
            return {"jobs": sorted(jobs, key=lambda row: row["started_at"], reverse=True)}

    def detail(self, request: dict[str, Any]) -> dict[str, Any]:
        run = request.get("run") or request.get("run_id")
        if not isinstance(run, str) or not RUN_PATTERN.fullmatch(run):
            raise ValueError("ACT run ID 不正确")
        job = self._refresh(self._job(run))
        metrics = self._metrics(job)
        checkpoints = checkpoint_rows(Path(job["output"]))
        recent = [row["step_seconds"] for row in metrics[-50:] if row.get("step_seconds")]
        remaining = max(0, int(job["config"]["steps"]) - int(job.get("step", 0)))
        average = sum(recent) / len(recent) if recent else None
        log = Path(job["log"])
        log_tail = ""
        if log.is_file():
            with log.open("rb") as stream:
                stream.seek(max(0, stream.seek(0, 2) - 128 * 1024))
                log_tail = stream.read().decode(errors="replace")
        return {
            "job": job,
            "configuration": {
                "method_family": METHOD_FAMILY,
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
            "log": log_tail,
            "validation_capabilities": {"available": False},
            "validation_jobs": [],
            "validation": [],
        }

    def stop(self, request: dict[str, Any]):
        with self.lock:
            run = request.get("run") or request.get("run_id")
            job = self._job(str(run))
            pid = job.get("pid")
            process = self.processes.get(pid) if isinstance(pid, int) else None
            if isinstance(pid, int) and self._process_start(pid) == job.get("process_start"):
                os.killpg(pid, signal.SIGTERM)
                if process is not None:
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(pid, signal.SIGKILL)
                        process.wait(timeout=10)
                else:
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline and Path(f"/proc/{pid}").is_dir():
                        time.sleep(0.1)
                    if Path(f"/proc/{pid}").is_dir():
                        os.killpg(pid, signal.SIGKILL)
            job["state"] = "stopped"
            job["status"] = "stopped"
            self._save(job)
            return job

    pause = stop

    def cancel(self, request: dict[str, Any]):
        job = self.stop(request)
        job["state"] = "cancelled"
        job["status"] = "cancelled"
        self._save(job)
        return job

    def resume(self, request: dict[str, Any]):
        raise ValueError("ACT 严格续训尚未验收；本轮不伪造恢复能力")

    def prepare_dataset(self, request: dict[str, Any]):
        raise ValueError("ACT 数据视图是只读已生成产物，不在训练页重新生成")

    def validation_preview(self, request: dict[str, Any]):
        raise ValueError("ACT held-out validation 尚未接入共享验证入口")

    validation_start = validation_preview
    validation_stop = validation_preview

    def delete_checkpoint(self, request: dict[str, Any]):
        run = request.get("run")
        checkpoint = request.get("checkpoint")
        if not isinstance(run, str) or not RUN_PATTERN.fullmatch(run):
            raise ValueError("ACT run ID 不正确")
        root = self.run_root / run
        job = self._refresh(self._job(run))
        if job.get("state") in {"starting", "training"}:
            raise ValueError("ACT 训练仍在运行，不能删除其 checkpoint")
        target = Path(str(checkpoint)).resolve()
        allowed = (root / "checkpoints").resolve()
        if target.name == "pretrained_model" and target.parent.parent == allowed:
            target = target.parent
        if not target.is_dir() or not target.is_relative_to(allowed) or target.parent != allowed:
            raise ValueError("只能删除该 ACT run 下的完整 step checkpoint")
        if not (target / "pretrained_model").is_dir() or not (target / "training_state").is_dir():
            raise ValueError("只能删除模型与训练状态均完整的 ACT checkpoint")
        if request.get("preview") is True:
            return {"state": "preview", "checkpoint": str(target), "recoverable": False}
        if request.get("confirm") is not True:
            raise ValueError("删除 checkpoint 需要确认")
        shutil.rmtree(target)
        return {"state": "deleted", "checkpoint": str(target)}

    def delete(self, request: dict[str, Any]):
        run = request.get("run")
        if not isinstance(run, str) or not RUN_PATTERN.fullmatch(run):
            raise ValueError("ACT run ID 不正确")
        root = self.run_root / run
        job = self._refresh(self._job(run))
        if job.get("state") in {"starting", "training"}:
            raise ValueError("ACT 训练仍在运行，请先停止后再删除")
        if root.is_symlink() or (root.exists() and not root.is_dir()):
            raise ValueError("ACT 训练路径不是可删除的普通目录")
        if request.get("preview") is True:
            return {
                "state": "preview",
                "run": run,
                "output": str(root),
                "output_exists": root.is_dir(),
                "recoverable": False,
            }
        if request.get("confirm") is not True:
            raise ValueError("删除训练记录需要确认")
        if root.is_dir():
            shutil.rmtree(root)
        self.processes.pop(job.get("pid"), None)
        self._forget(run)
        return {"state": "deleted", "run": run}

    def sync_state(self):
        return {"state": "not_applicable", "method_family": METHOD_FAMILY}

    def evidence(self, request: dict[str, Any]):
        raise ValueError("ACT evidence ZIP 尚未接入")

    def close(self):
        self.closed.set()

