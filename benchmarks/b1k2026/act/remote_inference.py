"""Remote A100 ACT policy service on the shared Workbench API."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import subprocess

from benchmarks.b1k2026.act import (
    CHUNK_SIZE,
    LEROBOT_REVISION,
    LEROBOT_VERSION,
    METHOD_FAMILY,
    N_ACTION_STEPS,
    VERSION,
)


class RemoteACTInferenceManager:
    """Manage official ACT WebSocket services running on the A100."""

    auto_source_sync = False

    def __init__(self, training):
        self.training = training
        self.root = training.root
        self.host = training.host
        self.bind_host = training.bind_host
        self.lock = training.lock

    def _call(self, action: str, payload: dict | None = None, *, timeout: int = 180):
        return self.training._remote(action, payload, timeout=timeout)

    def _checkpoints(self) -> list[dict]:
        return list(self._call("checkpoints", timeout=300).get("checkpoints") or [])

    def options(self) -> dict:
        status = self.training._status()
        source = status.get("adapter_source")
        if not source:
            execution = self.training._execution_source()
            source = {
                "path": execution["source_root"],
                "commit": execution["source_commit"],
                "digest": execution["source_digest"],
                "policy": execution["source_policy"],
            }
        modules = (status.get("environment") or {}).get("modules") or {}
        ready = modules.get("websockets") is True
        reason = None if ready else "A100 ACT Python 缺少 websockets；未安装依赖，推理服务暂不可启动"
        return {
            "benchmark": "b1k2026",
            "device": "a100",
            "method_family": METHOD_FAMILY,
            "ready": ready,
            "reason": reason,
            "host": self.bind_host,
            "gpus": status.get("gpus") or [],
            "source_dir": source["path"],
            "source_adapter": source,
            "python_path": self.training.python,
            "lerobot": {
                "version": LEROBOT_VERSION,
                "revision": LEROBOT_REVISION,
                "source": self.training.lerobot_source,
                "python": self.training.python,
                "source_identity": status.get("source"),
            },
            "session_isolation": "connection-v1",
            "max_envs_per_service": 4,
            "checkpoints": self._checkpoints(),
            "parameter_contract": {
                "chunk_size": CHUNK_SIZE,
                "n_action_steps": N_ACTION_STEPS,
                "temporal_ensemble": False,
                "action_dim": 23,
                "language_input": False,
                "device": "a100",
            },
        }

    def _checkpoint(self, checkpoint: str) -> dict:
        requested = str(Path(checkpoint))
        matches = [row for row in self._checkpoints() if row.get("path") == requested]
        if len(matches) != 1:
            raise ValueError("请选择 ACT 训练产生的完整 pretrained_model checkpoint")
        return matches[0]

    def prepare(self, request: dict, *, check_port: bool = True) -> dict:
        allowed = {
            "checkpoint",
            "gpu_index",
            "port",
            "task",
            "lifecycle",
            "method_family",
            "benchmark",
        }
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
        source = self.training._execution_source(refresh=True)
        checkpoint = self._checkpoint(request.get("checkpoint", ""))
        gpu_index = request.get("gpu_index")
        status = self.training._status(source=source)
        modules = (status.get("environment") or {}).get("modules") or {}
        if modules.get("websockets") is not True:
            raise ValueError(
                "A100 ACT Python 缺少 websockets；请先补齐已核验运行依赖，"
                "本轮不会自动安装"
            )
        if type(gpu_index) is not int or not any(
            row.get("index") == gpu_index for row in status.get("gpus", [])
        ):
            raise ValueError("请选择有效的 A100 推理 GPU")
        port = request.get("port")
        if type(port) is not int or not 1024 <= port <= 65535:
            raise ValueError("ACT 推理端口必须为 1024–65535")
        serve = {
            "version": VERSION,
            "display_version": "ACT",
            "benchmark": "b1k2026",
            "device": "a100",
            "method_family": METHOD_FAMILY,
            "protocol": "b1k2026_websocket",
            "method": "act",
            "task_name": "make_microwave_popcorn",
            "checkpoint": {"path": checkpoint["path"]},
            "checkpoint_sha256": checkpoint["checkpoint_sha256"],
            "training_identity": {
                "complete": True,
                "benchmark": "b1k2026",
                "version": VERSION,
                "method_family": METHOD_FAMILY,
                "method": "act",
                "run_id": checkpoint["run_id"],
                "optimizer_step": checkpoint["step"],
                "checkpoint_sha256": checkpoint["checkpoint_sha256"],
                "checkpoint": {"path": checkpoint["path"]},
                "tasks": [40],
                "language_mode": "none",
                "action_semantics": "native_dataset_action_v1",
                "action_semantics_verified": True,
            },
            "host": self.bind_host,
            "port": port,
            "gpu_index": gpu_index,
            "server_host": "0.0.0.0",
            "health_path": "/healthz",
            "session_isolation": "connection-v1",
            "max_envs_per_service": 4,
            "control_mode": "act_chunk_none_temporal_ensemble_off",
            "rtc": False,
            "language": {"mode": "none", "text_prompt": ""},
            "source": {
                "implementation": "huggingface/lerobot",
                "version": LEROBOT_VERSION,
                "revision": LEROBOT_REVISION,
                "path": self.training.lerobot_source,
                "python": self.training.python,
            },
            "adapter_source": source["source_root"],
            "source_adapter": {
                "path": source["source_root"],
                "commit": source["source_commit"],
                "digest": source["source_digest"],
                "policy": source["source_policy"],
            },
            "external_verifier": {
                "kind": "act",
                "ssh_host": self.host,
                "project": source["source_root"],
                "source_root": source["source_root"],
                "source_commit": source["source_commit"],
                "source_digest": source["source_digest"],
                "python": self.training.python,
            },
        }
        argv = [
            self.training.python,
            "-m",
            "benchmarks.b1k2026.act.server",
            "--checkpoint",
            checkpoint["path"],
            "--host",
            serve["server_host"],
            "--port",
            str(port),
            "--device",
            "cuda",
        ]
        env = {
            "CUDA_VISIBLE_DEVICES": str(gpu_index),
            "PYTHONPATH": os.pathsep.join(
                [source["source_root"], f"{self.training.lerobot_source}/src"]
            ),
            "HF_HUB_OFFLINE": "1",
        }
        return {
            "command": " ".join(argv),
            "argv": argv,
            "serve_spec": serve,
            "host": self.bind_host,
            "port": port,
            "checkpoint": checkpoint["path"],
            "checkpoint_sha256": checkpoint["checkpoint_sha256"],
            "gpu_index": gpu_index,
            "lifecycle": lifecycle,
            "cwd": source["source_root"],
            "env": env,
            "device": "a100",
        }

    def start(self, request: dict, *, evaluation=None) -> dict:
        with self.lock:
            prepared = self.prepare(request)
            if evaluation is not None and (
                prepared["checkpoint_sha256"] != evaluation.get("checkpoint_sha256")
                or evaluation.get("method_family") != METHOD_FAMILY
            ):
                raise ValueError("ACT 推理与评估 checkpoint 身份不一致")
            return self._call("inference_start", prepared, timeout=300)

    def start_for_evaluation(self, payload: dict) -> dict:
        return self.start(payload["request"], evaluation=payload["evaluation"])

    def snapshot(self) -> dict:
        return self._call("inference_jobs")

    def resolve(self, host: str, port: int) -> dict | None:
        if host != self.bind_host:
            return None
        value = self._call("inference_resolve", {"port": int(port)})
        if not value:
            return None
        serve_spec = dict(value["serve_spec"])
        serve = dict(serve_spec)
        serve.update(
            serve_spec=serve_spec,
            state="ready",
            pid=value["pid"],
            start_ticks=value["start_ticks"],
            host=self.bind_host,
            port=int(port),
            binding="observed_remote_process",
            external_process={
                "pid": value["pid"],
                "start_ticks": value["start_ticks"],
                "port": int(port),
            },
            external_verifier={
                "kind": "act",
                "ssh_host": self.host,
                "project": (
                    (serve_spec.get("source_adapter") or {}).get("path")
                    or serve_spec.get("adapter_source")
                ),
                "source_root": (
                    (serve_spec.get("source_adapter") or {}).get("path")
                    or serve_spec.get("adapter_source")
                ),
                "source_commit": (
                    (serve_spec.get("source_adapter") or {}).get("commit")
                ),
                "source_digest": (
                    (serve_spec.get("source_adapter") or {}).get("digest")
                ),
                "python": self.training.python,
            },
        )
        return serve

    def verify(self, serve: dict) -> dict:
        external = serve.get("external_process") or {}
        result = self._call(
            "inference_verify",
            {
                "pid": external.get("pid"),
                "start_ticks": external.get("start_ticks"),
                "port": external.get("port"),
                "checkpoint": (serve.get("checkpoint") or {}).get("path"),
                "checkpoint_sha256": serve.get("checkpoint_sha256"),
            },
            timeout=300,
        )
        if result.get("verified") is not True:
            raise ValueError("ACT 远端推理身份复核未通过")
        return result

    def stop(self, request: dict) -> dict:
        if set(request) != {"pid", "start_ticks", "port", "checkpoint"}:
            raise ValueError("请从 ACT 服务列表选择要关闭的推理进程")
        return self._call("inference_stop", request, timeout=300)


def verify_remote_act_policy(serve: dict) -> None:
    """Verify the A100 process and checkpoint identity without reading weights."""

    verifier = serve.get("external_verifier") or {}
    external = serve.get("external_process") or {}
    if verifier.get("kind") != "act":
        raise ValueError("ACT 远端推理缺少身份复核配置")
    settings = {
        "project": verifier.get("project"),
        "source_root": verifier.get("source_root") or verifier["project"],
        "source_commit": verifier.get("source_commit"),
        "source_digest": verifier.get("source_digest"),
        "source_policy": "git-commit-v1",
        "lerobot_source": (serve.get("source") or {}).get("path"),
        "python": verifier["python"],
        "dataset_root": "",
        "run_root": "",
        "label": "A100",
        "host": verifier["ssh_host"],
        "bind_host": verifier["ssh_host"].split("@")[-1],
    }
    payload = {
        "pid": external.get("pid"),
        "start_ticks": external.get("start_ticks"),
        "port": external.get("port"),
        "checkpoint": (serve.get("checkpoint") or {}).get("path"),
        "checkpoint_sha256": serve.get("checkpoint_sha256"),
    }
    code = (
        "import json\n"
        "from benchmarks.b1k2026.act.remote import dispatch\n"
        f"print(json.dumps(dispatch('inference_verify', {payload!r}, {settings!r})))\n"
    )
    command = (
        "cd "
        + shlex.quote(settings["source_root"])
        + " && PYTHONPATH="
        + shlex.quote(settings["source_root"])
        + " "
        + shlex.quote(settings["python"])
        + " -"
    )
    result = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            verifier["ssh_host"],
            command,
        ],
        input=code,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode:
        raise ValueError((result.stderr or result.stdout).strip()[-2000:])
    value = json.loads(result.stdout)
    if value.get("verified") is not True:
        raise ValueError("ACT 远端推理身份复核未通过")
