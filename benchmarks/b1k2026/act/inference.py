"""Shared-Workbench lifecycle for the pinned official ACT policy server."""
from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time
from urllib.request import urlopen

from benchmarks.b1k2026.act import METHOD_FAMILY, VERSION
from benchmarks.b1k2026.act.workbench import (
    ACTTrainingManager,
    DEFAULT_LEROBOT_PYTHON,
    DEFAULT_LEROBOT_SOURCE,
    checkpoint_identity,
    checkpoint_rows,
)


def process_ticks(pid: int) -> int | None:
    """Return Linux process start ticks, or ``None`` for exited/zombie PIDs."""

    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[19]) if fields[0] != "Z" else None
    except (OSError, IndexError, ValueError):
        return None


class ACTInferenceManager:
    bind_host = host = "127.0.0.1"

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.run_root = (
            self.root / "Output/B1k2026/engineering/act-workbench-integration/runs"
        )
        self.record = self.root / "outputs/shared/web_launch/act_inference_jobs.json"
        self.lock = threading.RLock()
        self.jobs = self._load()
        self.processes = {}

    def _load(self) -> list[dict]:
        try:
            value = json.loads(self.record.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return value if isinstance(value, list) else []

    def _save(self) -> None:
        self.record.parent.mkdir(parents=True, exist_ok=True)
        pending = self.record.with_suffix(".pending")
        pending.write_text(json.dumps(self.jobs, ensure_ascii=False, indent=2), encoding="utf-8")
        pending.replace(self.record)

    @staticmethod
    def _gpus() -> list[dict]:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        rows = []
        for line in output.strip().splitlines():
            index, name, total, used, utilization = [part.strip() for part in line.split(",")]
            rows.append(
                {
                    "index": int(index),
                    "name": name,
                    "total_mb": float(total),
                    "used_mb": float(used),
                    "utilization": float(utilization),
                }
            )
        return rows

    def _checkpoints(self) -> list[dict]:
        rows = []
        training = ACTTrainingManager(self.root, run_root=self.run_root)
        for job in training._jobs():
            try:
                for checkpoint in checkpoint_rows(Path(job["output"])):
                    rows.append(
                        dict(
                            checkpoint,
                            path=checkpoint["path"],
                            model_role="act",
                            method_family=METHOD_FAMILY,
                            version=VERSION,
                            tasks=[40],
                            run_id=job["run"],
                            label=f"{job['run'].rsplit('__', 1)[-1]} / Step {checkpoint['step']}",
                            notes=job.get("notes"),
                        )
                    )
            except (KeyError, OSError, ValueError, TypeError):
                continue
        return sorted(rows, key=lambda row: (row["run_id"], row["step"]), reverse=True)

    def options(self) -> dict:
        return {
            "benchmark": "b1k2026",
            "method_family": METHOD_FAMILY,
            "host": self.bind_host,
            "gpus": self._gpus(),
            "source_dir": str(DEFAULT_LEROBOT_SOURCE),
            "python_path": str(DEFAULT_LEROBOT_PYTHON),
            "session_isolation": "connection-v1",
            "max_envs_per_service": 4,
            "checkpoints": self._checkpoints(),
            "parameter_contract": {
                "chunk_size": 50,
                "n_action_steps": 8,
                "temporal_ensemble": False,
                "action_dim": 23,
                "language_input": False,
            },
        }

    @staticmethod
    def _checkpoint_policy(checkpoint: str | Path) -> Path:
        path = Path(checkpoint).resolve(strict=True)
        if path.name == "pretrained_model":
            policy = path
        else:
            raise ValueError("请选择 ACT 训练产生的 pretrained_model checkpoint")
        return policy

    def _identity(self, checkpoint: Path) -> dict:
        return checkpoint_identity(checkpoint)

    def _check_port(self, port: int) -> None:
        try:
            with socket.socket() as probe:
                probe.bind((self.bind_host, port))
        except OSError as error:
            if error.errno == errno.EADDRINUSE:
                raise ValueError(f"推理端口 {self.bind_host}:{port} 已占用") from error
            raise

    def prepare(self, request: dict, *, check_port: bool = True) -> dict:
        allowed = {"checkpoint", "gpu_index", "port", "task", "lifecycle", "method_family", "benchmark"}
        unknown = set(request) - allowed
        if unknown:
            raise ValueError("不支持的 ACT 推理参数：" + ", ".join(sorted(unknown)))
        if request.get("method_family") != METHOD_FAMILY:
            raise ValueError("ACT 推理必须显式指定 method_family=ACT")
        if request.get("benchmark", "b1k2026") != "b1k2026" or request.get("task", 40) != 40:
            raise ValueError("ACT 当前只接入 B1K-2026 Task40")
        lifecycle = request.get("lifecycle", "persistent")
        if lifecycle not in ("temporary", "persistent"):
            raise ValueError("推理生命周期须为 temporary 或 persistent")
        checkpoint = self._checkpoint_policy(request.get("checkpoint", ""))
        identity = self._identity(checkpoint)
        gpu_index = request.get("gpu_index")
        port = request.get("port")
        if type(gpu_index) is not int or not any(row["index"] == gpu_index for row in self._gpus()):
            raise ValueError("请选择有效的 ACT 推理 GPU")
        if type(port) is not int or not 1024 <= port <= 65535:
            raise ValueError("ACT 推理端口必须为 1024–65535")
        if check_port:
            self._check_port(port)
        python = DEFAULT_LEROBOT_PYTHON
        if not python.is_file():
            raise ValueError("ACT 独立 Python 环境尚未就绪")
        argv = [
            str(python),
            "-m",
            "benchmarks.b1k2026.act.server",
            "--checkpoint",
            str(checkpoint),
            "--host",
            self.bind_host,
            "--port",
            str(port),
            "--device",
            "cuda",
        ]
        log = self.record.parent / f"act-policy-{port}.log"
        serve = {
            "version": VERSION,
            "display_version": "ACT",
            "benchmark": "b1k2026",
            "method_family": METHOD_FAMILY,
            "protocol": "b1k2026_websocket",
            "method": "act",
            "task_name": "make_microwave_popcorn",
            "checkpoint": {"path": str(checkpoint)},
            "checkpoint_sha256": identity["checkpoint_sha256"],
            "training_identity": identity,
            "host": self.bind_host,
            "port": port,
            "gpu_index": gpu_index,
            "argv": argv,
            "cwd": str(self.root),
            "env": {
                "CUDA_VISIBLE_DEVICES": str(gpu_index),
                "PYTHONPATH": os.pathsep.join(
                    [str(self.root), str(DEFAULT_LEROBOT_SOURCE / "src")]
                ),
                "HF_HUB_OFFLINE": "1",
            },
            "health_path": "/healthz",
            "session_isolation": "connection-v1",
            "max_envs_per_service": 4,
            "control_mode": "act_chunk_none_temporal_ensemble_off",
            "rtc": False,
            "language": {"mode": "none", "text_prompt": ""},
            "source": {
                "implementation": "huggingface/lerobot",
                "revision": "python-package:lerobot==0.5.2",
            },
        }
        return {
            "command": " ".join(argv),
            "argv": argv,
            "serve_spec": serve,
            "host": self.bind_host,
            "port": port,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": identity["checkpoint_sha256"],
            "gpu_index": gpu_index,
            "lifecycle": lifecycle,
            "log": str(log),
        }

    def start(self, request: dict, *, evaluation=None) -> dict:
        with self.lock:
            prepared = self.prepare(request, check_port=evaluation is None)
            if evaluation is not None:
                service = prepared["serve_spec"]
                if (
                    service["checkpoint_sha256"] != evaluation.get("checkpoint_sha256")
                    or evaluation.get("method_family") != METHOD_FAMILY
                ):
                    raise ValueError("ACT 推理与评估 checkpoint 身份不一致")
                existing = self._reusable(prepared)
                if existing is not None:
                    return existing
                self._check_port(prepared["port"])
            Path(prepared["log"]).parent.mkdir(parents=True, exist_ok=True)
            with Path(prepared["log"]).open("ab") as stream:
                process = subprocess.Popen(
                    prepared["argv"],
                    cwd=prepared["serve_spec"]["cwd"],
                    env={**os.environ, **prepared["serve_spec"]["env"]},
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            serve = prepared["serve_spec"]
            job = dict(
                prepared,
                pid=process.pid,
                start_ticks=process_ticks(process.pid),
                state="loading",
                benchmark="b1k2026",
                method_family=METHOD_FAMILY,
                version=VERSION,
                method="act",
                task_name=serve["task_name"],
                checkpoint_sha256=serve["checkpoint_sha256"],
                training_identity=serve["training_identity"],
                serve_spec=serve,
                created_epoch=time.time(),
                started_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                evaluation_owned=evaluation is not None and prepared["lifecycle"] == "temporary",
            )
            self.processes[process.pid] = process
            self.jobs.append(job)
            self._save()
            return job

    def start_for_evaluation(self, payload: dict) -> dict:
        return self.start(payload["request"], evaluation=payload["evaluation"])

    def _reusable(self, prepared: dict) -> dict | None:
        candidates = [
            job
            for job in self.snapshot()["jobs"]
            if job.get("port") == prepared["port"] and job.get("state") in ("ready", "loading")
        ]
        if not candidates:
            return None
        if len(candidates) != 1 or candidates[0].get("serve_spec") != prepared["serve_spec"]:
            raise ValueError("端口已有身份不一致的 ACT 推理服务")
        return dict(candidates[0], reused=True)

    def snapshot(self) -> dict:
        with self.lock:
            for job in self.jobs:
                ticks = process_ticks(job.get("pid", 0))
                if ticks is None or ticks != job.get("start_ticks"):
                    if job.get("state") != "stopping":
                        job["state"] = "failed"
                    else:
                        job["state"] = "stopped"
                    continue
                if job.get("state") != "stopping":
                    try:
                        with urlopen(
                            f"http://{self.bind_host}:{job['port']}/healthz", timeout=0.5
                        ) as response:
                            job["state"] = "ready" if response.status == 200 else "loading"
                    except OSError:
                        job["state"] = "loading"
                if Path(job["log"]).is_file():
                    with Path(job["log"]).open("rb") as stream:
                        stream.seek(max(0, stream.seek(0, 2) - 12000))
                        job["log_tail"] = stream.read().decode(errors="replace")
            self._save()
            return {"jobs": list(reversed(self.jobs))}

    def resolve(self, host: str, port: int) -> dict | None:
        if host != self.bind_host:
            return None
        matches = [
            job for job in self.snapshot()["jobs"] if job.get("port") == port and job.get("state") == "ready"
        ]
        if not matches:
            return None
        if len(matches) != 1:
            raise ValueError("端口存在多个 ACT 推理记录，无法确认身份")
        job = matches[0]
        return dict(
            job["serve_spec"],
            serve_spec=job["serve_spec"],
            state="ready",
            pid=job["pid"],
            start_ticks=job["start_ticks"],
            host=self.bind_host,
            port=port,
            binding="observed_process",
        )

    def stop(self, request: dict) -> dict:
        if set(request) != {"pid", "start_ticks", "port", "checkpoint"}:
            raise ValueError("请从 ACT 服务列表选择要关闭的推理进程")
        with self.lock:
            matches = [
                job
                for job in self.jobs
                if all(job.get(key) == value for key, value in request.items())
            ]
            if len(matches) != 1 or process_ticks(request["pid"]) != request["start_ticks"]:
                raise ValueError("ACT 推理进程身份已变化，请刷新列表")
            os.killpg(request["pid"], signal.SIGTERM)
            matches[0]["state"] = "stopping"
            self._save()
            return matches[0]
