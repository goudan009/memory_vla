import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from benchmarks.b1k2026.act.workbench import (
    ACTION_SEMANTICS_EVIDENCE,
    ACTTrainingManager,
    checkpoint_rows,
    parse_metrics_line,
)


class ParseMetricsTest(unittest.TestCase):
    def test_upstream_tracker_window_is_parsed_without_claiming_per_step_samples(self):
        row = parse_metrics_line(
            "INFO step:1K smpl:64K ep:12 epch:0.11 loss:0.250 grdn:1.500 "
            "lr:1.0e-05 updt_s:0.200 data_s:0.050 smp/s:256 mem_gb:8.40"
        )
        self.assertEqual(row["step"], 1000)
        self.assertEqual(row["loss"], 0.25)
        self.assertEqual(row["gradient_norm"], 1.5)
        self.assertEqual(row["lr"], 1.0e-5)
        self.assertEqual(row["step_seconds"], 0.25)
        self.assertEqual(row["peak_allocated_gib"], 8.4)
        self.assertEqual(row["epoch"], 0.11)

    def test_non_metric_logs_are_not_invented(self):
        self.assertIsNone(parse_metrics_line("Loading dataset"))


class CheckpointRowsTest(unittest.TestCase):
    def test_only_complete_lerobot_checkpoint_pairs_are_published(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            complete = root / "checkpoints/000100"
            (complete / "pretrained_model").mkdir(parents=True)
            (complete / "pretrained_model/config.json").write_text('{"type":"act"}')
            (complete / "training_state").mkdir()
            incomplete = root / "checkpoints/000200"
            (incomplete / "pretrained_model").mkdir(parents=True)
            (incomplete / "pretrained_model/config.json").write_text('{"type":"act"}')
            rows = checkpoint_rows(root)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["step"], 100)
            self.assertEqual(rows[0]["path"], str(complete / "pretrained_model"))
            self.assertEqual(len(rows[0]["sha"]), 64)
            self.assertTrue((complete / "checkpoint_manifest.json").is_file())

    def test_delete_checkpoint_removes_the_complete_step_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manager = ACTTrainingManager(root, run_root=root / "runs")
            run = "b1k2026__act__task40__engineering001"
            step = manager.run_root / run / "checkpoints/000100"
            (step / "pretrained_model").mkdir(parents=True)
            (step / "training_state").mkdir()
            manager._save(
                {
                    "run": run,
                    "run_id": run,
                    "method_family": "ACT",
                    "output": str(manager.run_root / run),
                    "state": "complete",
                    "status": "complete",
                    "log": str(root / "train.log"),
                    "config": {"steps": 100},
                }
            )
            preview = manager.delete_checkpoint(
                {
                    "run": run,
                    "checkpoint": str(step / "pretrained_model"),
                    "preview": True,
                }
            )
            self.assertEqual(Path(preview["checkpoint"]), step.resolve())
            manager.delete_checkpoint(
                {
                    "run": run,
                    "checkpoint": str(step / "pretrained_model"),
                    "confirm": True,
                }
            )
            self.assertFalse(step.exists())

    def test_active_training_cannot_be_deleted_by_a_stale_ui(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manager = ACTTrainingManager(root, run_root=root / "runs")
            run = "b1k2026__act__task40__engineering001"
            run_root = manager.run_root / run
            run_root.mkdir(parents=True)
            manager._save(
                {
                    "run": run,
                    "run_id": run,
                    "method_family": "ACT",
                    "output": str(run_root),
                    "state": "training",
                    "status": "training",
                    "pid": os.getpid(),
                    "process_start": manager._process_start(os.getpid()),
                    "log": str(run_root / "train.log"),
                    "config": {"steps": 100},
                }
            )
            with self.assertRaisesRegex(ValueError, "仍在运行"):
                manager.delete({"run": run, "preview": True})

    def test_delete_removes_training_directory_and_durable_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manager = ACTTrainingManager(root, run_root=root / "runs")
            run = "b1k2026__act__task40__engineering001"
            run_root = manager.run_root / run
            run_root.mkdir(parents=True)
            manager._save(
                {
                    "run": run,
                    "run_id": run,
                    "method_family": "ACT",
                    "output": str(run_root),
                    "state": "complete",
                    "status": "complete",
                    "log": str(root / "train.log"),
                    "config": {"steps": 100},
                }
            )

            manager.delete({"run": run, "confirm": True})

            self.assertFalse(run_root.exists())
            self.assertEqual(manager.snapshot()["jobs"], [])

    def test_terminal_record_can_be_removed_when_output_is_already_gone(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manager = ACTTrainingManager(root, run_root=root / "runs")
            run = "b1k2026__act__task40__engineering001"
            manager._save(
                {
                    "run": run,
                    "run_id": run,
                    "method_family": "ACT",
                    "output": str(manager.run_root / run),
                    "state": "failed",
                    "status": "failed",
                    "log": str(root / "train.log"),
                    "config": {"steps": 100},
                }
            )

            manager.delete({"run": run, "confirm": True})

            self.assertEqual(manager.snapshot()["jobs"], [])


class ACTTrainingManagerTest(unittest.TestCase):
    def test_dataset_inspection_cache_avoids_repeated_subprocess_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manager = ACTTrainingManager(
                root,
                python=root / "missing-python",
                dataset_root=root / "dataset",
            )
            manager.dataset_root.mkdir(parents=True)
            manifest = manager.dataset_root / "act_view_manifest.json"
            manifest.write_text("{}", encoding="utf-8")
            files = (
                manager.dataset_root / "train/data/chunk-000/file-000.parquet",
                manager.dataset_root / "validation/data/chunk-000/file-000.parquet",
            )
            for path in files:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            fingerprint = [
                str(manifest),
                manifest.stat().st_mtime_ns,
                manifest.stat().st_size,
                *[
                    [str(path), path.stat().st_mtime_ns, path.stat().st_size]
                    for path in files
                ],
            ]
            inspection = {
                "summary": {
                    "train": {"episodes": 180, "frames": 583195},
                    "validation": {"episodes": 20, "frames": 64360},
                }
            }
            (manager.dataset_root / ".act_view_inspection.json").write_text(
                json.dumps({"fingerprint": fingerprint, "inspection": inspection}),
                encoding="utf-8",
            )

            with mock.patch(
                "benchmarks.b1k2026.act.workbench.subprocess.check_output"
            ) as check_output:
                self.assertEqual(manager._view(), inspection)
            check_output.assert_not_called()

    def test_options_remain_available_while_act_environment_is_being_installed(self):
        with tempfile.TemporaryDirectory() as temporary:
            manager = ACTTrainingManager(temporary)
            manager._environment_ready = lambda: (False, "ACT 独立环境尚未完成")
            errors = (
                ModuleNotFoundError("No module named 'pyarrow'"),
                subprocess.CalledProcessError(1, ["python"], stderr="No module named 'pyarrow'"),
            )
            for error in errors:
                with self.subTest(error=type(error).__name__):
                    manager._view = mock.Mock(side_effect=error)
                    options = manager.options()
                    self.assertFalse(options["model_versions"]["ACT"]["launch_ready"])
                    self.assertFalse(options["datasets"][0]["ready"])
                    self.assertTrue(options["datasets"][0]["error"])

    def test_start_leaves_lerobot_output_absent_and_keeps_a_persistent_job(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manager = ACTTrainingManager(root, run_root=root / "runs")
            manager._environment_ready = lambda: (True, None)
            manager._gpus = lambda: [{"index": 0, "uuid": "GPU-x", "name": "4090",
                                      "total_mb": 49140, "used_mb": 0, "utilization": 0}]
            manager._view = lambda: {
                "summary": {
                    "train": {"episodes": 180, "frames": 10, "fps": 30,
                              "action_shape": [23], "state_shape": [25], "cameras": []},
                    "validation": {"episodes": 20, "frames": 2, "fps": 30,
                                    "action_shape": [23], "state_shape": [25], "cameras": []},
                }
            }
            request = {
                "method_family": "ACT",
                "version": "ACT",
                "benchmark": "b1k2026",
                "task": 40,
                "dataset": str(manager.dataset_root / "train"),
                "checkpoint": "from_scratch",
                "steps": 10,
                "batch_size": 2,
                "learning_rate": 1e-5,
                "save_freq": 5,
                "log_freq": 1,
                "seed": 42,
                "gpu_index": 0,
                "notes": "验收官方 ACT 训练启动目录",
                "enqueue": False,
            }
            process = mock.Mock(pid=os.getpid())
            process.poll.return_value = None
            with mock.patch("benchmarks.b1k2026.act.workbench.subprocess.Popen",
                            return_value=process), mock.patch.object(
                                manager, "_watch_process", return_value=None, create=True):
                result = manager.start(request)

            output = Path(result["output"])
            self.assertFalse(output.exists(), "lerobot-train rejects an existing output directory")
            jobs = manager.snapshot()["jobs"]
            self.assertEqual([job["run"] for job in jobs], [result["run_id"]])
            self.assertEqual(jobs[0]["output"], str(output))

    def test_durable_job_reserves_engineering_number_before_lerobot_creates_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manager = ACTTrainingManager(root, run_root=root / "runs")
            run = "b1k2026__act__task40__engineering001"
            manager._save(
                {
                    "run": run,
                    "run_id": run,
                    "method_family": "ACT",
                    "output": str(manager.run_root / run),
                    "state": "starting",
                    "status": "starting",
                    "log": str(root / "train.log"),
                    "config": {"steps": 10},
                }
            )
            self.assertFalse((manager.run_root / run).exists())
            self.assertEqual(
                manager._next_run(),
                "b1k2026__act__task40__engineering002",
            )

    def test_start_rejects_durable_run_even_before_lerobot_creates_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manager = ACTTrainingManager(root, run_root=root / "runs")
            manager._environment_ready = lambda: (True, None)
            manager._gpus = lambda: [{"index": 0, "uuid": "GPU-x", "name": "4090",
                                      "total_mb": 49140, "used_mb": 0, "utilization": 0}]
            manager._view = lambda: {
                "summary": {
                    "train": {"episodes": 180, "frames": 10, "fps": 30,
                              "action_shape": [23], "state_shape": [25], "cameras": []},
                    "validation": {"episodes": 20, "frames": 2, "fps": 30,
                                    "action_shape": [23], "state_shape": [25], "cameras": []},
                }
            }
            run = "b1k2026__act__task40__engineering001"
            manager._save(
                {
                    "run": run,
                    "run_id": run,
                    "method_family": "ACT",
                    "output": str(manager.run_root / run),
                    "state": "starting",
                    "status": "starting",
                    "log": str(root / "train.log"),
                    "config": {"steps": 10},
                }
            )
            request = {
                "method_family": "ACT",
                "version": "ACT",
                "benchmark": "b1k2026",
                "task": 40,
                "dataset": str(manager.dataset_root / "train"),
                "checkpoint": "from_scratch",
                "steps": 10,
                "batch_size": 2,
                "learning_rate": 1e-5,
                "save_freq": 5,
                "log_freq": 1,
                "seed": 42,
                "gpu_index": 0,
                "notes": "验证编号并发冲突被拒绝",
                "enqueue": False,
                "run_id": run,
            }
            with self.assertRaisesRegex(ValueError, "run_id 已存在"):
                manager.start(request)

    def test_prepare_uses_official_cli_and_independent_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manager = ACTTrainingManager(root)
            manager._environment_ready = lambda: (True, None)
            manager._gpus = lambda: [{"index": 0, "uuid": "GPU-x", "name": "4090",
                                      "total_mb": 49140, "used_mb": 0, "utilization": 0}]
            manager._view = lambda: {
                "summary": {
                    "train": {"episodes": 180, "frames": 10, "fps": 30,
                              "action_shape": [23], "state_shape": [25], "cameras": []},
                    "validation": {"episodes": 20, "frames": 2, "fps": 30,
                                    "action_shape": [23], "state_shape": [25], "cameras": []},
                }
            }
            request = {
                "method_family": "ACT",
                "version": "ACT",
                "benchmark": "b1k2026",
                "task": 40,
                "dataset": str(manager.dataset_root / "train"),
                "checkpoint": "from_scratch",
                "steps": 10,
                "batch_size": 2,
                "learning_rate": 1e-5,
                "save_freq": 5,
                "log_freq": 1,
                "seed": 42,
                "gpu_index": 0,
                "notes": "验收官方 ACT 训练链路",
                "enqueue": False,
            }
            plan = manager.prepare(request)
            self.assertTrue(plan["ready"])
            self.assertEqual(plan["run_id"], "b1k2026__act__task40__engineering001")
            self.assertIn("lerobot.scripts.lerobot_train", plan["argv"])
            self.assertIn("--policy.type=act", plan["argv"])
            self.assertIn("--policy.chunk_size=50", plan["argv"])
            self.assertIn("--policy.n_action_steps=8", plan["argv"])
            self.assertIn("--policy.optimizer_lr=1e-05", plan["argv"])
            self.assertIn("--dataset.image_transforms.enable=true", plan["argv"])
            self.assertIn('--dataset.image_transforms.tfs={"resize":{"weight":1.0,"type":"Resize","kwargs":{"size":[224,224]}}}', plan["argv"])
            self.assertTrue(plan["config"]["action_semantics_verified"])
            self.assertEqual(
                plan["config"]["action_semantics_evidence"],
                ACTION_SEMANTICS_EVIDENCE,
            )
            self.assertEqual(
                plan["config"]["image_transform"],
                {"type": "Resize", "size": [224, 224]},
            )
            self.assertFalse(any(arg.startswith("--learning_rate=") for arg in plan["argv"]))
            self.assertNotIn("b1k2026_training.json", json.dumps(plan))

    def test_gr00t_or_unverified_action_semantics_cannot_be_smuggled_in(self):
        with tempfile.TemporaryDirectory() as temporary:
            manager = ACTTrainingManager(temporary)
            manager._environment_ready = lambda: (True, None)
            manager._gpus = lambda: [{"index": 0, "uuid": "GPU-x", "name": "4090",
                                      "total_mb": 49140, "used_mb": 0, "utilization": 0}]
            request = {
                "method_family": "GR00T",
                "benchmark": "b1k2026",
                "task": 40,
                "steps": 10,
                "batch_size": 2,
                "learning_rate": 1e-5,
                "save_freq": 5,
                "log_freq": 1,
                "seed": 42,
                "gpu_index": 0,
                "notes": "不应接受",
            }
            with self.assertRaisesRegex(ValueError, "method_family=ACT"):
                manager.prepare(request)


if __name__ == "__main__":
    unittest.main()
