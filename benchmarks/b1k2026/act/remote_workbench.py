"""Workbench ACT manager backed by the existing A100 SSH transport."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import threading
import time

from benchmarks.b1k2026.act import (
    CHUNK_SIZE,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_VIDEO_BACKEND,
    LEROBOT_REVISION,
    LEROBOT_VERSION,
    METHOD_FAMILY,
    N_ACTION_STEPS,
    VERSION,
)
from benchmarks.b1k2026.data.act_view import (
    ACTION_SEMANTICS,
    ACTION_SEMANTICS_EVIDENCE,
    IMAGE_STATS_SOURCE,
)
from workbench.jobs.training import TrainingManager


DEFAULT_A100_PROJECT = "/nvme3/projects/memory_vla"
DEFAULT_A100_LEROBOT_SOURCE = "/home/1024201092WYH/train/lerobot_ws/lerobot"
DEFAULT_A100_PYTHON = "/nvme3/conda/envs/lerobot-vla-training/bin/python"
DEFAULT_A100_DATASET_ROOT = "/nvme2/memory_vla/act-smoke-a100-20261210-02/data-view"
DEFAULT_RUN_ROOT = (
    "/nvme3/projects/memory_vla/"
    "Output/B1k2026/engineering/act-workbench-integration/runs"
)
RUN_PATTERN = re.compile(r"^b1k2026__act__task40__engineering\d{3,}$")


class RemoteACTTrainingManager:
    """ACT family on the shared training routes, executed only on A100."""

    method_family = METHOD_FAMILY
    version = VERSION
    device_id = "a100"
    error = None

    def __init__(
        self,
        root: str | Path,
        device: dict,
        *,
        source_manager=None,
        project: str | None = None,
        lerobot_source: str | None = None,
        python: str | None = None,
        dataset_root: str | None = None,
        run_root: str | None = None,
    ):
        self.root = Path(root).resolve()
        self.device = device
        self.source_manager = source_manager
        self.host = device["host"]
        self.bind_host = self.host.split("@")[-1]
        self.label = f"{device.get('label', 'A100')} · ACT 工程"
        b1k = device.get("b1k2026") or {}
        act = b1k.get("act") or {}
        self.project = str(project or act.get("project") or b1k.get("project") or DEFAULT_A100_PROJECT)
        self.lerobot_source = str(
            lerobot_source
            or act.get("lerobot_source")
            or os.environ.get("B1K2026_ACT_LEROBOT_SOURCE")
            or DEFAULT_A100_LEROBOT_SOURCE
        )
        self.python = str(
            python
            or act.get("python")
            or os.environ.get("B1K2026_ACT_PYTHON")
            or DEFAULT_A100_PYTHON
        )
        self.dataset_root = str(
            dataset_root
            or act.get("dataset_root")
            or os.environ.get("B1K2026_ACT_DATASET_ROOT")
            or DEFAULT_A100_DATASET_ROOT
        )
        self.run_root = str(
            run_root
            or act.get("run_root")
            or os.environ.get("B1K2026_ACT_RUN_ROOT")
            or DEFAULT_RUN_ROOT
        )
        self.lock = threading.RLock()
        self.closed = threading.Event()
        self._status_cache: tuple[float, dict] | None = None

    def _ssh(self, command, code=None, timeout=30):
        return TrainingManager._ssh(self, command, code=code, timeout=timeout)

    @property
    def source_root(self) -> str:
        return self._execution_source()["source_root"]

    def _execution_source(self, *, refresh: bool = False) -> dict:
        """Return the immutable, Git-committed ACT execution snapshot.

        ``project`` remains the writable A100 record/artifact root. Code is
        imported only from the snapshot published by the shared N1.7 source
        manager; the mutable live project is never an execution fallback.
        """

        manager = self.source_manager
        if manager is None:
            raise ValueError("ACT 未绑定 N1.7 Git 源码快照管理器，禁止从可写工作目录执行")
        if refresh:
            with manager.lock:
                state = manager.ensure_source(metadata=False)
        else:
            state = manager.sync_state()
        digest = state.get("digest")
        commit = state.get("source_commit")
        expected = Path(manager.live).parent / "b1k2026_snapshots" / str(digest)
        current = Path(manager.current_source()).resolve()
        if (
            state.get("state") != "synced"
            or state.get("source_policy") != "git-commit-v1"
            or not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            or not isinstance(commit, str)
            or re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", commit) is None
        ):
            raise ValueError("ACT 需要已发布的 Git 提交源码快照")
        if (
            Path(str(state.get("source_snapshot", ""))).resolve() != expected.resolve()
            or current != expected.resolve()
        ):
            raise ValueError("ACT 源码快照身份或路径不一致")
        return {
            "source_root": str(current),
            "source_commit": commit,
            "source_digest": digest,
            "source_policy": "git-commit-v1",
        }

    def _settings(self, source: dict | None = None) -> dict:
        source = source or self._execution_source()
        return {
            "project": self.project,
            **source,
            "lerobot_source": self.lerobot_source,
            "python": self.python,
            "dataset_root": self.dataset_root,
            "run_root": self.run_root,
            "label": self.label,
            "host": self.host,
            "bind_host": self.bind_host,
        }

    def _remote(
        self,
        action: str,
        payload: dict | None = None,
        *,
        timeout: int = 180,
        source: dict | None = None,
    ):
        settings = self._settings(source)
        source_root = settings["source_root"]
        command = (
            "cd "
            + shlex.quote(source_root)
            + " && PYTHONPATH="
            + shlex.quote(source_root)
            + " "
            + shlex.quote(self.python)
            + " -"
        )
        code = (
            "import json\n"
            "from benchmarks.b1k2026.act.remote import dispatch\n"
            f"print(json.dumps(dispatch({action!r}, {payload or {}!r}, {settings!r}),"
            " ensure_ascii=False))\n"
        )
        return json.loads(self._ssh(command, code=code, timeout=timeout))

    def _status(
        self,
        *,
        force: bool = False,
        source: dict | None = None,
    ) -> dict:
        source = source or self._execution_source()
        if (
            not force
            and self._status_cache is not None
            and time.monotonic() - self._status_cache[0] < 15
            and self._status_cache[1].get("adapter_source", {}).get("digest")
            == source["source_digest"]
        ):
            return self._status_cache[1]
        value = self._remote("status", timeout=240, source=source)
        self._status_cache = (time.monotonic(), value)
        return value

    def _next_run(self) -> str:
        numbers = set()
        for row in self._remote("jobs").get("jobs", []):
            run = row.get("run")
            if isinstance(run, str) and RUN_PATTERN.fullmatch(run):
                numbers.add(int(run.rsplit("engineering", 1)[1]))
        return f"b1k2026__act__task40__engineering{max(numbers, default=0) + 1:03d}"

    @staticmethod
    def _number(request: dict, name: str, *, minimum: int, maximum: int) -> int:
        value = request.get(name)
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"ACT {name} must be an integer in [{minimum}, {maximum}]")
        return value

    def _validated(
        self,
        request: dict,
        *,
        allocate: bool,
        source: dict,
    ) -> dict:
        allowed = {
            "method_family",
            "version",
            "benchmark",
            "device",
            "task",
            "dataset",
            "checkpoint",
            "steps",
            "batch_size",
            "num_workers",
            "video_backend",
            "precision",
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
        if request.get("device") not in (None, "", "a100"):
            raise ValueError("ACT 训练和推理仅允许 A100")
        if request.get("task") != 40:
            raise ValueError("ACT 首个适配仅开放 Task40")
        if request.get("dataset") not in (
            None,
            f"{self.dataset_root}/train",
            self.dataset_root,
        ):
            raise ValueError("ACT 必须使用已核验的 A100 Task40 非破坏性数据视图")
        if request.get("checkpoint") not in (None, "", "from_scratch"):
            raise ValueError("ACT 当前固定从头训练，不接受伪装成预训练权重的路径")
        status = self._status(force=True, source=source)
        gpu_index = request.get("gpu_index")
        if type(gpu_index) is not int or not any(
            row.get("index") == gpu_index for row in status.get("gpus", [])
        ):
            raise ValueError("请选择有效的 A100 GPU")
        steps = self._number(request, "steps", minimum=1, maximum=1_000_000)
        batch_size = self._number(
            request, "batch_size", minimum=1, maximum=1024
        ) if "batch_size" in request else DEFAULT_BATCH_SIZE
        num_workers = self._number(
            request, "num_workers", minimum=0, maximum=64
        ) if "num_workers" in request else DEFAULT_NUM_WORKERS
        video_backend = request.get("video_backend", DEFAULT_VIDEO_BACKEND)
        if video_backend not in ("torchcodec", "pyav"):
            raise ValueError("ACT video_backend 必须为 torchcodec 或 pyav")
        precision = request.get("precision", "fp32")
        if str(precision).lower() not in ("fp32", "float32"):
            raise ValueError("ACT 当前以 FP32 验收；precision 只接受 fp32")
        save_freq = self._number(
            request, "save_freq", minimum=1, maximum=steps + 1
        ) if "save_freq" in request else min(steps, 1000)
        log_freq = self._number(
            request, "log_freq", minimum=1, maximum=max(1, steps)
        ) if "log_freq" in request else 1
        seed = self._number(
            request, "seed", minimum=0, maximum=2**32 - 1
        ) if "seed" in request else 42
        learning_rate = request.get("learning_rate", 1e-5)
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
        if requested_run is not None and (
            not isinstance(requested_run, str) or not RUN_PATTERN.fullmatch(requested_run)
        ):
            raise ValueError("ACT run_id 格式不正确")
        run = requested_run or self._next_run()
        output = f"{self.run_root}/{run}"
        environment = status.get("environment") or {}
        if environment.get("version") != LEROBOT_VERSION:
            raise ValueError(f"LeRobot 版本不一致：{environment.get('version')}")
        if environment.get("cuda") is not True:
            raise ValueError("A100 ACT 环境无法访问 CUDA")
        config = {
            "method_family": METHOD_FAMILY,
            "version": VERSION,
            "benchmark": "b1k2026",
            "task": 40,
            "run_id": run,
            "steps": steps,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "video_backend": video_backend,
            "precision": "fp32",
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
            "image_transform": {"type": "Resize", "size": [224, 224]},
            "language_input": False,
            "action_semantics": ACTION_SEMANTICS,
            "action_semantics_verified": True,
            "action_semantics_evidence": ACTION_SEMANTICS_EVIDENCE,
            "image_statistics_source": IMAGE_STATS_SOURCE,
            "dataset_root": f"{self.dataset_root}/train",
            "dataset_manifest": f"{self.dataset_root}/act_view_manifest.json",
            "lerobot": {
                "version": LEROBOT_VERSION,
                "revision": LEROBOT_REVISION,
                "source": self.lerobot_source,
                "python": self.python,
                "source_identity": status.get("source"),
            },
            "adapter_source": status.get("adapter_source") or source,
            "device": "a100",
        }
        return {
            "ready": True,
            "run_id": run,
            "output": output,
            "config": config,
            "category": "act_engineering",
            "formal_training": False,
            "data": status.get("view"),
        }

    def _argv(self, plan: dict) -> list[str]:
        config = plan["config"]
        return [
            self.python,
            "-m",
            "lerobot.scripts.lerobot_train",
            "--dataset.repo_id=b1k2026/task40",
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
            "--policy.use_amp=false",
            f"--dataset.video_backend={config['video_backend']}",
            "--dataset.use_imagenet_stats=true",
            "--dataset.image_transforms.enable=true",
            "--dataset.image_transforms.max_num_transforms=1",
            '--dataset.image_transforms.tfs={"resize":{"weight":1.0,"type":"Resize","kwargs":{"size":[224,224]}}}',
            f"--output_dir={plan['output']}",
            f"--job_name={config['run_id']}",
            f"--steps={config['steps']}",
            f"--batch_size={config['batch_size']}",
            f"--save_freq={config['save_freq']}",
            f"--log_freq={config['log_freq']}",
            "--eval_freq=0",
            f"--seed={config['seed']}",
            "--wandb.enable=false",
            f"--num_workers={config['num_workers']}",
        ]

    def prepare(self, request: dict) -> dict:
        with self.lock:
            source = self._execution_source(refresh=True)
            plan = self._validated(dict(request), allocate=False, source=source)
            plan.update(
                dry_run=True,
                argv=self._argv(plan),
                command=shlex.join(self._argv(plan)),
            )
            return plan

    def start(self, request: dict) -> dict:
        with self.lock:
            source = self._execution_source(refresh=True)
            plan = self._validated(dict(request), allocate=True, source=source)
            plan["argv"] = self._argv(plan)
            plan["command"] = shlex.join(plan["argv"])
            job = self._remote("start", plan, timeout=300, source=source)
            return dict(plan, job=job, state=job.get("state"), status=job.get("status"))

    def options(self) -> dict:
        ready, reason, status = False, None, {}
        try:
            status = self._status()
            ready = True
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            reason = str(error)
        view = (status.get("view") or {}).get("summary") or {}
        train = view.get("train") or {}
        validation = view.get("validation") or {}
        dataset = {
            "task": 40,
            "task_name": "make_microwave_popcorn",
            "path": f"{self.dataset_root}/train",
            "ready": bool(train),
            "can_prepare": False,
            "data_manifest": f"{self.dataset_root}/act_view_manifest.json",
            "train_episodes": train.get("episodes"),
            "validation_episodes": validation.get("episodes"),
            "fps": train.get("fps"),
            "action_shape": train.get("action_shape"),
            "state_shape": train.get("state_shape"),
            "image_statistics_source": IMAGE_STATS_SOURCE,
        }
        if reason:
            dataset["error"] = reason
        entry = {
            "backend": "act",
            "benchmark": "b1k2026",
            "prefix": "ACT",
            "description": "A100 · 官方 LeRobot 0.5.2 ACT 工程",
            "launch_ready": ready,
            "reason": reason or "A100 官方 lerobot-train/ACTPolicy 0.5.2",
        }
        return {
            "benchmark": "b1k2026",
            "method_family": METHOD_FAMILY,
            "version": VERSION,
            "device_id": "a100",
            "device_label": self.label,
            "reason": reason or "ACT 仅在 A100 执行，不计入 V0 科研训练",
            "python_path": self.python,
            "upstream": self.lerobot_source,
            "adapter_source": status.get("adapter_source"),
            "lerobot": {
                "version": LEROBOT_VERSION,
                "revision": LEROBOT_REVISION,
                "source": self.lerobot_source,
                "python": self.python,
                "source_identity": status.get("source"),
                "environment": status.get("environment"),
                "ready": ready,
            },
            "model_versions": {VERSION: entry},
            "registered_model_versions": {VERSION: dict(entry)},
            "datasets": [dataset],
            "checkpoints": [
                {"path": "from_scratch", "label": "从头训练 ACT（ImageNet ResNet18）"}
            ],
            "gpus": status.get("gpus") or [],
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
                    "precision": "fp32",
                    "device": "a100",
                    "language_input": False,
                },
                "editable": [
                    "steps",
                    "batch_size",
                    "num_workers",
                    "video_backend",
                    "learning_rate",
                    "save_freq",
                    "log_freq",
                    "seed",
                    "gpu_index",
                ],
                "defaults": {
                    "batch_size": DEFAULT_BATCH_SIZE,
                    "num_workers": DEFAULT_NUM_WORKERS,
                    "video_backend": DEFAULT_VIDEO_BACKEND,
                    "precision": "fp32",
                },
                "data": "Task40 180/20，原生 23D action，25D 薄状态，三相机",
            },
        }

    def snapshot(self) -> dict:
        return self._remote("jobs")

    def detail(self, request: dict) -> dict:
        return self._remote("detail", request)

    def stop(self, request: dict) -> dict:
        return self._remote("stop", request)

    pause = stop

    def cancel(self, request: dict) -> dict:
        return self._remote("cancel", request)

    def delete_checkpoint(self, request: dict) -> dict:
        return self._remote("delete_checkpoint", request, timeout=300)

    def delete(self, request: dict) -> dict:
        return self._remote("delete", request, timeout=300)

    def resume(self, request: dict):
        raise ValueError("ACT 严格续训尚未验收；本轮不伪造恢复能力")

    def prepare_dataset(self, request: dict):
        raise ValueError("ACT 数据视图是只读已验收产物，不在训练页重新生成")

    def validation_preview(self, request: dict):
        raise ValueError("ACT held-out validation 尚未接入共享验证入口")

    validation_start = validation_preview
    validation_stop = validation_preview

    def sync_state(self):
        try:
            source = self._execution_source()
        except (OSError, ValueError) as error:
            return {
                "state": "unavailable",
                "method_family": METHOD_FAMILY,
                "device": "a100",
                "host": self.host,
                "error": str(error),
            }
        return {
            "state": "synced",
            "method_family": METHOD_FAMILY,
            "device": "a100",
            "host": self.host,
            "snapshot": source["source_root"],
            "digest": source["source_digest"],
            "source_commit": source["source_commit"],
            "source_policy": source["source_policy"],
        }

    def evidence(self, request: dict):
        raise ValueError("ACT evidence ZIP 尚未接入")

    def close(self):
        self.closed.set()
