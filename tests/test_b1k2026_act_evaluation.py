"""CPU-only contracts for ACT evaluation through the shared B1K-2026 launcher."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "evaluation/scripts"))

from groot_web_launch import LaunchManager
from benchmarks.b1k2026.act.workbench import (
    checkpoint_identity,
    is_act_evaluation_directory,
)


RUN_ID = "b1k2026__act__task40__engineering001"


class ACTEvaluationContractTest(unittest.TestCase):
    def _fixture(self, temporary):
        root = Path(temporary)
        step = (
            root
            / "Output/B1k2026/engineering/act-workbench-integration/runs"
            / RUN_ID
            / "checkpoints/000100"
        )
        policy = step / "pretrained_model"
        policy.mkdir(parents=True)
        (policy / "config.json").write_text('{"type":"act"}', encoding="utf-8")
        (step / "training_state").mkdir()
        identity = checkpoint_identity(policy)

        python = root / "behavior-python"
        python.touch()
        behavior = root / "behavior"
        behavior.mkdir()
        manager = LaunchManager(root, log_root=root / "logs")
        manager._v12_config = lambda: {
            "python": python,
            "upstream": root,
            "behavior_python": python,
            "behavior_root": behavior,
            "checkpoint": root / "official",
            "checkpoint_sha256": "0" * 64,
            "task_metadata": root / "tasks.jsonl",
            "assets_root": root / "assets",
        }

        serve_spec = {
            "benchmark": "b1k2026",
            "method_family": "ACT",
            "implementation": "huggingface/lerobot",
            "version": "ACT",
            "display_version": "ACT",
            "method": "act",
            "protocol": "b1k2026_websocket",
            "task_name": "make_microwave_popcorn",
            "checkpoint": {"path": str(policy)},
            "checkpoint_sha256": identity["checkpoint_sha256"],
            "training_identity": identity,
            "host": "127.0.0.1",
            "port": 5591,
            "gpu_index": 0,
            "cwd": str(root),
            "env": {"CUDA_VISIBLE_DEVICES": "0"},
            "health_path": "/healthz",
            "session_isolation": "connection-v1",
            "max_envs_per_service": 4,
            "control_mode": "act_chunk_none_temporal_ensemble_off",
            "rtc": False,
            "language": {"mode": "none", "text_prompt": ""},
            "source": {"implementation": "huggingface/lerobot", "revision": "fixture"},
        }
        observed = dict(
            serve_spec,
            serve_spec=serve_spec,
            state="ready",
            pid=1234,
            start_ticks=5678,
        )
        manager.policy_resolver = lambda host, port: observed
        request = {
            "method_family": "ACT",
            "version": "ACT",
            "benchmark": "b1k2026",
            "protocol": "b1k2026_websocket",
            "task": "make_microwave_popcorn",
            "instance": 0,
            "rollouts": 1,
            "seed": 42,
            "gpu_index": 0,
            "policy_host": "127.0.0.1",
            "policy_port": 5591,
            "use_existing_policy": True,
            "checkpoint": str(policy),
            "checkpoint_sha256": identity["checkpoint_sha256"],
            "engineering_only": True,
            "language_mode": "none",
            "model_role": "act",
            "notes": "ACT 单回合闭环工程验收",
            "record_video": False,
            "video_steps_per_render": 24,
        }
        return root, manager, policy, identity, serve_spec, request

    def test_act_evaluation_path_is_the_real_engineering_tree(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, _, policy, identity, _, _ = self._fixture(temporary)
            output = (
                Path(identity["checkpoint"]["path"]).parents[2]
                / "evaluations/step000100/task040/eval001"
            )
            self.assertTrue(output.is_relative_to(root))
            self.assertTrue(is_act_evaluation_directory(root, output))
            self.assertFalse(
                is_act_evaluation_directory(
                    root,
                    policy.parents[1] / "evaluations/step000100/task040/eval001",
                )
            )

    def test_preview_is_repeatable_and_binds_the_ready_act_service(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, manager, policy, identity, _, request = self._fixture(temporary)
            first = manager.prepare(request)
            second = manager.prepare(request)
            self.assertEqual(first["plan"]["output"], second["plan"]["output"])
            plan = first["plan"]
            self.assertEqual(plan["method_family"], "ACT")
            self.assertEqual(plan["version"], "ACT")
            self.assertEqual(plan["checkpoint_sha256"], identity["checkpoint_sha256"])
            self.assertEqual(
                plan["policy_identity"]["checkpoint"]["path"],
                str(policy.resolve()),
            )
            self.assertFalse(plan["official"])
            self.assertEqual(plan["category"], "engineering")
            self.assertTrue(plan["engineering_only"])
            self.assertTrue(plan["engineering_smoke"])
            self.assertFalse(plan["research_denominator_eligible"])
            self.assertEqual(plan["language"], {"mode": "none", "text_prompt": ""})
            self.assertTrue(is_act_evaluation_directory(manager.root, plan["output"]))

    def test_remote_act_checkpoint_allocates_local_evaluation_without_reading_a100_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, manager, _, _, serve_spec, request = self._fixture(temporary)
            remote_policy = (
                "/nvme3/projects/memory_vla/Output/B1k2026/engineering/"
                "act-workbench-integration/runs/"
                f"{RUN_ID}/checkpoints/000200/pretrained_model"
            )
            identity = {
                "complete": True,
                "benchmark": "b1k2026",
                "version": "ACT",
                "method_family": "ACT",
                "method": "act",
                "run_id": RUN_ID,
                "optimizer_step": 200,
                "checkpoint_sha256": "b" * 64,
                "checkpoint": {"path": remote_policy},
                "tasks": [40],
                "language_mode": "none",
            }
            remote_spec = dict(
                serve_spec,
                checkpoint={"path": remote_policy},
                checkpoint_sha256=identity["checkpoint_sha256"],
                training_identity=identity,
            )
            remote = dict(
                remote_spec,
                state="ready",
                pid=1234,
                start_ticks=5678,
                host="172.28.62.17",
                port=5591,
                external_verifier={
                    "kind": "act",
                    "ssh_host": "172.28.62.17",
                    "project": "/nvme3/projects/memory_vla",
                    "python": "/nvme3/conda/envs/lerobot-vla-training/bin/python",
                },
                external_process={
                    "pid": 1234,
                    "start_ticks": 5678,
                    "host": "172.28.62.17",
                    "port": 5591,
                },
            )
            remote["serve_spec"] = remote_spec
            manager.policy_resolver = lambda host, port: remote
            request.update(
                policy_host="172.28.62.17",
                checkpoint=remote_policy,
                checkpoint_sha256=identity["checkpoint_sha256"],
            )
            plan = manager.prepare(request)["plan"]
            expected = (
                root
                / "Output/B1k2026/engineering/act-workbench-integration/runs"
                / RUN_ID
                / "evaluations/step000200/task040/eval001"
            )
            self.assertEqual(Path(plan["output"]), expected)
            self.assertFalse((root / remote_policy.removeprefix("/")).exists())

    def test_completed_act_evaluation_supports_additional_episodes(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, manager, _, _, _, request = self._fixture(temporary)
            plan = manager.prepare(request)["plan"]
            output = Path(plan["output"])
            plan.update(job_id="act-eval-fixture", started_at="fixture")
            (output / "job.json").write_text(json.dumps(plan), encoding="utf-8")
            (output / "json").mkdir()
            (output / "json/episode-0.json").write_text(
                json.dumps({"success": False}),
                encoding="utf-8",
            )
            relative = output.relative_to(manager.root).as_posix()
            resumed = manager.prepare(
                {
                    "benchmark": "b1k2026",
                    "resume_from": relative,
                    "additional_episodes": 2,
                }
            )["plan"]
            self.assertEqual(resumed["output"], str(output))
            self.assertEqual(resumed["recorded_episodes"], 1)
            self.assertEqual(resumed["additional_episodes"], 2)
            self.assertEqual(resumed["rollouts"], 3)
            self.assertTrue(resumed["evaluator"]["output"].endswith("/env01"))
            self.assertEqual(
                resumed["checkpoint_sha256"],
                request["checkpoint_sha256"],
            )

    def test_act_evaluation_rejects_gr00t_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, manager, _, _, _, request = self._fixture(temporary)
            with self.assertRaisesRegex(ValueError, "原生诊断"):
                manager.prepare(dict(request, native_diagnostics={"stride": 60}))

    def test_act_evaluation_rejects_a_different_policy_sha(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, manager, _, _, _, request = self._fixture(temporary)
            with self.assertRaisesRegex(ValueError, "身份不一致"):
                manager.prepare(dict(request, checkpoint_sha256="f" * 64))


if __name__ == "__main__":
    unittest.main()
