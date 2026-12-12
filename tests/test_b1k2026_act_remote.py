import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from benchmarks.b1k2026.act import remote as act_remote
from benchmarks.b1k2026.act.remote_inference import RemoteACTInferenceManager
from benchmarks.b1k2026.act.remote_workbench import RemoteACTTrainingManager


DEVICE = {
    "label": "A100",
    "host": "172.28.62.17",
    "b1k2026": {
        "project": "/nvme3/projects/memory_vla",
    },
}


def status():
    return {
        "gpus": [
            {
                "index": 1,
                "uuid": "GPU-a100-1",
                "name": "A100",
                "total_mb": 81920,
                "used_mb": 1024,
                "utilization": 3,
            }
        ],
        "environment": {
            "version": "0.5.2",
            "module": "/home/example/lerobot/src/lerobot/__init__.py",
            "cuda": True,
            "torch": "2.10.0+cu128",
            "modules": {"websockets": True, "torchcodec": True},
        },
        "source": {
            "path": "/home/example/lerobot",
            "head": "507083249f9715b2ad3893fbe9757903055aa644",
            "dirty": True,
            "dirty_entries": 2,
        },
        "view": {
            "summary": {
                "train": {
                    "episodes": 180,
                    "frames": 583195,
                    "fps": 30,
                    "action_shape": [23],
                    "state_shape": [25],
                    "cameras": [
                        "observation.images.head",
                        "observation.images.left_wrist",
                        "observation.images.right_wrist",
                    ],
                },
                "validation": {
                    "episodes": 20,
                    "frames": 64360,
                    "fps": 30,
                    "action_shape": [23],
                    "state_shape": [25],
                    "cameras": [
                        "observation.images.head",
                        "observation.images.left_wrist",
                        "observation.images.right_wrist",
                    ],
                },
            }
        },
    }


CHECKPOINT = {
    "path": (
        "/nvme3/projects/memory_vla/Output/B1k2026/engineering/"
        "act-workbench-integration/runs/"
        "b1k2026__act__task40__engineering001/checkpoints/000010/"
        "pretrained_model"
    ),
    "checkpoint": (
        "/nvme3/projects/memory_vla/Output/B1k2026/engineering/"
        "act-workbench-integration/runs/"
        "b1k2026__act__task40__engineering001/checkpoints/000010"
    ),
    "step": 10,
    "sha": "a" * 64,
    "checkpoint_sha256": "a" * 64,
    "run_id": "b1k2026__act__task40__engineering001",
    "tasks": [40],
    "language_mode": "none",
    "version": "ACT",
    "method_family": "ACT",
    "complete": True,
    "state": "complete",
}


class SourceManager:
    def __init__(self, root):
        self.live = Path(root) / "deployments/b1k2026_live"
        self.digest = "b" * 64
        self.commit = "c" * 40
        self.snapshot = self.live.parent / "b1k2026_snapshots" / self.digest
        self.snapshot.mkdir(parents=True)
        self.lock = threading.RLock()
        self.ensure_calls = 0

    def state(self):
        return {
            "state": "synced",
            "digest": self.digest,
            "source_snapshot": str(self.snapshot),
            "live_source": str(self.snapshot),
            "source_commit": self.commit,
            "source_policy": "git-commit-v1",
        }

    def sync_state(self):
        return self.state()

    def ensure_source(self, *, metadata=False):
        self.ensure_calls += 1
        return self.state()

    def current_source(self):
        return str(self.snapshot)


def remote_manager(temporary):
    return RemoteACTTrainingManager(
        temporary,
        DEVICE,
        source_manager=SourceManager(temporary),
    )


class RemoteACTTrainingManagerTest(unittest.TestCase):
    def test_execution_requires_git_snapshot_manager(self):
        with tempfile.TemporaryDirectory() as temporary:
            manager = RemoteACTTrainingManager(temporary, DEVICE)
            with self.assertRaisesRegex(ValueError, "Git 源码快照"):
                manager.prepare(
                    {
                        "method_family": "ACT",
                        "benchmark": "b1k2026",
                        "task": 40,
                        "steps": 10,
                        "gpu_index": 1,
                        "notes": "验证禁止可写目录执行",
                    }
                )

    def test_project_and_execution_source_are_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            manager = remote_manager(temporary)
            manager._remote = mock.Mock(
                side_effect=lambda action, payload=None, timeout=180, **kwargs: (
                    status() if action == "status" else {"jobs": []}
                )
            )
            plan = manager.prepare(
                {
                    "method_family": "ACT",
                    "benchmark": "b1k2026",
                    "task": 40,
                    "steps": 10,
                    "gpu_index": 1,
                    "notes": "验证源码快照执行边界",
                }
            )
            source = manager._execution_source()
            self.assertNotEqual(plan["config"]["adapter_source"]["source_root"], manager.project)
            self.assertEqual(
                plan["config"]["adapter_source"]["source_root"],
                source["source_root"],
            )
            self.assertEqual(plan["config"]["adapter_source"]["source_digest"], "b" * 64)
            self.assertGreaterEqual(manager.source_manager.ensure_calls, 1)
            settings = manager._settings(source)
            self.assertEqual(settings["project"], manager.project)
            self.assertEqual(settings["source_root"], source["source_root"])
            self.assertEqual(manager.source_root, source["source_root"])

    def test_mutable_live_fallback_is_not_executable(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = SourceManager(temporary)
            source.current_source = lambda: str(source.live)
            manager = RemoteACTTrainingManager(
                temporary,
                DEVICE,
                source_manager=source,
            )
            with self.assertRaisesRegex(ValueError, "身份或路径不一致"):
                manager._execution_source()

    def test_published_snapshot_is_validated_on_remote_host(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = SourceManager(temporary)
            source.snapshot.rmdir()
            manager = RemoteACTTrainingManager(
                temporary,
                DEVICE,
                source_manager=source,
            )
            value = manager._execution_source()
            self.assertEqual(value["source_root"], str(source.snapshot))

    def test_prepare_uses_a100_defaults_and_remote_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            manager = remote_manager(temporary)
            manager._remote = mock.Mock(
                side_effect=lambda action, payload=None, timeout=180, **kwargs: (
                    status()
                    if action == "status"
                    else {"jobs": []}
                    if action == "jobs"
                    else {}
                )
            )
            request = {
                "method_family": "ACT",
                "version": "ACT",
                "benchmark": "b1k2026",
                "device": "a100",
                "task": 40,
                "dataset": f"{manager.dataset_root}/train",
                "checkpoint": "from_scratch",
                "steps": 10,
                "gpu_index": 1,
                "notes": "A100 官方 ACT 工程验证",
            }
            plan = manager.prepare(request)
            self.assertEqual(plan["config"]["batch_size"], 16)
            self.assertEqual(plan["config"]["num_workers"], 4)
            self.assertEqual(plan["config"]["video_backend"], "torchcodec")
            self.assertEqual(plan["config"]["precision"], "fp32")
            self.assertEqual(plan["config"]["device"], "a100")
            self.assertEqual(plan["config"]["lerobot"]["version"], "0.5.2")
            self.assertEqual(plan["data"]["summary"]["train"]["episodes"], 180)
            self.assertTrue(plan["output"].startswith(manager.run_root))
            self.assertIn("--policy.use_amp=false", plan["argv"])
            self.assertIn("--dataset.video_backend=torchcodec", plan["argv"])
            self.assertIn("--dataset.use_imagenet_stats=true", plan["argv"])
            self.assertIn("--eval_freq=0", plan["argv"])
            self.assertNotIn("--eval_steps=0", plan["argv"])
            self.assertNotIn("--env_eval_freq=0", plan["argv"])
            self.assertIn("--num_workers=4", plan["argv"])

    def test_rejects_non_a100_device_and_unverified_precision(self):
        with tempfile.TemporaryDirectory() as temporary:
            manager = remote_manager(temporary)
            manager._remote = mock.Mock(return_value=status())
            base = {
                "method_family": "ACT",
                "benchmark": "b1k2026",
                "task": 40,
                "steps": 10,
                "gpu_index": 1,
                "notes": "验证设备约束",
            }
            with self.assertRaisesRegex(ValueError, "仅允许 A100"):
                manager.prepare({**base, "device": "local"})
            with self.assertRaisesRegex(ValueError, "FP32"):
                manager.prepare({**base, "device": "a100", "precision": "bf16"})

    def test_options_report_real_a100_source_identity_and_view(self):
        with tempfile.TemporaryDirectory() as temporary:
            manager = remote_manager(temporary)
            manager._status = mock.Mock(return_value=status())
            options = manager.options()
            self.assertTrue(options["model_versions"]["ACT"]["launch_ready"])
            self.assertEqual(options["lerobot"]["version"], "0.5.2")
            self.assertTrue(options["lerobot"]["source_identity"]["dirty"])
            self.assertEqual(options["datasets"][0]["train_episodes"], 180)
            self.assertEqual(
                options["datasets"][0]["image_statistics_source"],
                "lerobot.utils.constants.IMAGENET_STATS",
            )

    def test_start_dispatch_keeps_remote_job_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            manager = remote_manager(temporary)
            manager._status = mock.Mock(return_value=status())
            manager._next_run = mock.Mock(return_value="b1k2026__act__task40__engineering001")
            job = {
                "run": "b1k2026__act__task40__engineering001",
                "state": "starting",
                "status": "starting",
                "pid": 123,
                "process_start": 456,
                "device": "a100",
            }
            manager._remote = mock.Mock(return_value=job)
            value = manager.start(
                {
                    "method_family": "ACT",
                    "benchmark": "b1k2026",
                    "task": 40,
                    "steps": 10,
                    "gpu_index": 1,
                    "notes": "验证远程提交",
                    "device": "a100",
                }
            )
            self.assertEqual(value["job"]["pid"], 123)
            action, plan = manager._remote.call_args.args
            self.assertEqual(action, "start")
            self.assertEqual(plan["config"]["device"], "a100")
            self.assertEqual(plan["argv"][0], manager.python)

    def test_snapshot_exposes_shared_delete_controls(self):
        terminal = act_remote._with_lifecycle_controls({"state": "complete"})
        live = act_remote._with_lifecycle_controls({"state": "training"})
        self.assertTrue(terminal["can_delete"])
        self.assertTrue(terminal["can_delete_files"])
        self.assertTrue(terminal["can_delete_checkpoint"])
        self.assertTrue(terminal["delete_requires_preview"])
        self.assertFalse(live["can_delete"])
        self.assertTrue(live["can_stop"])
        self.assertFalse(
            act_remote._with_lifecycle_controls({"state": "unknown"})["can_delete"]
        )

    def test_record_only_delete_preserves_output_and_permanent_delete_does_not_trash(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            run_root = project / "runs"
            run = "b1k2026__act__task40__engineering001"
            output = run_root / run
            output.mkdir(parents=True)
            marker = act_remote._record_dir(
                {"project": str(project)}, "training"
            ) / f"{run}.json"
            act_remote._atomic_json(marker, {"run": run})
            settings = {"project": str(project), "run_root": str(run_root)}
            job = {"run": run, "state": "complete", "output": str(output)}
            with mock.patch.object(
                act_remote, "_detail", return_value={"job": job}
            ):
                preview = act_remote._delete_training(
                    settings,
                    {"run": run, "preview": True},
                    checkpoint=False,
                )
                self.assertTrue(preview["files_preserved"])
                result = act_remote._delete_training(
                    settings, {"run": run, "confirm": True}, checkpoint=False
                )
                self.assertTrue(result["files_preserved"])
                self.assertTrue(output.is_dir())
                self.assertFalse(marker.exists())

                act_remote._atomic_json(marker, {"run": run})
                result = act_remote._delete_training(
                    settings,
                    {"run": run, "delete_files": True, "confirm": True},
                    checkpoint=False,
                )
                self.assertFalse(result["files_preserved"])
                self.assertFalse(output.exists())
                self.assertFalse(marker.exists())
                self.assertFalse((output / ".trash").exists())


class RemoteACTInferenceManagerTest(unittest.TestCase):
    def test_options_report_missing_websockets_without_blocking_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            training = remote_manager(temporary)
            value = status()
            value["environment"]["modules"]["websockets"] = False
            training._status = mock.Mock(return_value=value)
            training._remote = mock.Mock(return_value={"checkpoints": []})
            manager = RemoteACTInferenceManager(training)
            self.assertFalse(manager.options()["ready"])
            self.assertIn("websockets", manager.options()["reason"])
            self.assertTrue(training.options()["model_versions"]["ACT"]["launch_ready"])

    def test_prepare_uses_same_a100_interpreter_and_remote_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            training = remote_manager(temporary)
            training._status = mock.Mock(return_value=status())
            training._remote = mock.Mock(return_value={"checkpoints": [CHECKPOINT]})
            manager = RemoteACTInferenceManager(training)
            prepared = manager.prepare(
                {
                    "method_family": "ACT",
                    "benchmark": "b1k2026",
                    "task": 40,
                    "checkpoint": CHECKPOINT["path"],
                    "gpu_index": 1,
                    "port": 5593,
                }
            )
            self.assertEqual(prepared["device"], "a100")
            self.assertEqual(prepared["host"], "172.28.62.17")
            self.assertEqual(prepared["argv"][0], training.python)
            self.assertIn("--host", prepared["argv"])
            self.assertEqual(
                prepared["argv"][prepared["argv"].index("--host") + 1],
                "0.0.0.0",
            )
            self.assertEqual(prepared["serve_spec"]["method_family"], "ACT")
            self.assertEqual(
                prepared["serve_spec"]["checkpoint_sha256"],
                CHECKPOINT["checkpoint_sha256"],
            )
            source = training._execution_source()
            self.assertEqual(prepared["cwd"], source["source_root"])
            self.assertEqual(
                prepared["env"]["PYTHONPATH"].split(":")[0],
                source["source_root"],
            )
            self.assertEqual(
                prepared["serve_spec"]["source_adapter"]["commit"],
                source["source_commit"],
            )
            self.assertEqual(
                prepared["serve_spec"]["external_verifier"]["source_root"],
                source["source_root"],
            )
            self.assertEqual(prepared["serve_spec"]["external_verifier"]["project"], training.project)

    def test_resolve_returns_external_remote_process_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            training = remote_manager(temporary)
            training._remote = mock.Mock(
                return_value={
                    "pid": 321,
                    "start_ticks": 654,
                    "port": 5593,
                    "serve_spec": {
                        "method_family": "ACT",
                        "method": "act",
                        "version": "ACT",
                        "task_name": "make_microwave_popcorn",
                        "protocol": "b1k2026_websocket",
                        "checkpoint": {"path": CHECKPOINT["path"]},
                        "checkpoint_sha256": CHECKPOINT["checkpoint_sha256"],
                    },
                }
            )
            manager = RemoteACTInferenceManager(training)
            value = manager.resolve("172.28.62.17", 5593)
            self.assertEqual(value["state"], "ready")
            self.assertEqual(value["external_process"]["pid"], 321)
            self.assertEqual(value["external_verifier"]["kind"], "act")
            self.assertEqual(value["external_verifier"]["project"], training.project)
            json.dumps(value)


class ACTWiringContractTest(unittest.TestCase):
    def test_server_initializes_native_source_manager_before_act(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "workbench/api/server.py").read_text(encoding="utf-8")
        native = source.index(
            "Handler.b1k2026_training = V12RemoteTrainingManager"
        )
        act = source.index(
            "Handler.act_training = RemoteACTTrainingManager"
        )
        self.assertLess(native, act)
        self.assertIn(
            "source_manager=Handler.b1k2026_training",
            source,
        )

    def test_exact_service_stop_routes_act_family(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "workbench/ui/result_viewer.html").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "method_family:actual.method_family||actual.serve_spec?.method_family",
            source,
        )


if __name__ == "__main__":
    unittest.main()


def test_act_remote_first_inference_start_creates_log_directory(tmp_path):
    from types import SimpleNamespace
    settings = {"project": str(tmp_path)}
    payload = {"serve_spec": {"port": 5596}, "argv": ["python", "-V"],
               "cwd": str(tmp_path), "env": {}}
    with mock.patch.object(act_remote.socket, "socket"), \
         mock.patch.object(act_remote.subprocess, "Popen", return_value=SimpleNamespace(pid=12345)), \
         mock.patch.object(act_remote, "_process_ticks", return_value=123):
        job = act_remote._inference_start(settings, payload)
    assert job["state"] == "loading"
    assert Path(job["log"]).is_file()
    assert Path(job["_record"]).is_file()
    with mock.patch.object(act_remote, "_process_ticks", return_value=None):
        assert act_remote._inference_jobs(settings)[0]["state"] == "failed"
    with mock.patch.object(act_remote.socket, "socket"), \
         mock.patch.object(act_remote.subprocess, "Popen", return_value=SimpleNamespace(pid=12346)), \
         mock.patch.object(act_remote, "_process_ticks", side_effect=lambda pid: 124 if pid == 12346 else None):
        retry = act_remote._inference_start(settings, payload)
    assert retry["pid"] == 12346


def test_act_remote_verify_reads_project_registry_and_string_checkpoint(tmp_path):
    ckpt = tmp_path / "checkpoint"
    ckpt.mkdir()
    project = tmp_path / "project"
    source = tmp_path / "snapshot"
    source.mkdir()
    settings = {"project": str(project), "source_root": str(source)}
    sha = "a" * 64
    marker = act_remote._record_dir(settings, "inference") / "port-5596-123.json"
    act_remote._atomic_json(marker, {"method_family":"ACT", "pid":123, "start_ticks":456,
        "port":5596, "state":"ready", "checkpoint":str(ckpt), "checkpoint_sha256":sha,
        "serve_spec":{"checkpoint":{"path":str(ckpt)}, "checkpoint_sha256":sha}})
    payload = {"pid":123,"start_ticks":456,"port":5596,"checkpoint":str(ckpt),"checkpoint_sha256":sha}
    with mock.patch.object(act_remote, "_process_ticks", return_value=456), \
         mock.patch.object(act_remote, "urlopen"):
        assert act_remote.dispatch("inference_verify", payload, settings)["verified"] is True
        with mock.patch.object(act_remote, "_process_ticks", return_value=457):
            with __import__("pytest").raises(ValueError, match="进程身份"):
                act_remote.dispatch("inference_verify", payload, settings)


def test_remote_act_start_records_evaluation_ownership():
    from unittest.mock import patch
    import threading
    from types import SimpleNamespace
    manager = RemoteACTInferenceManager(SimpleNamespace(root=None, host="a100", bind_host="a100", lock=threading.RLock()))
    prepared = dict(checkpoint_sha256="sha", lifecycle="temporary")
    with patch.object(manager, "prepare", return_value=prepared), patch.object(manager, "_call", return_value={"ok":True}) as call:
        manager.start({}, evaluation={"checkpoint_sha256":"sha","method_family":"ACT"})
        assert call.call_args.args[1]["evaluation_owned"] is True
        manager.start({})
        assert call.call_args.args[1]["evaluation_owned"] is False
