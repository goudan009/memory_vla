"""CPU-only contracts for optional A6000 native evaluation execution."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from benchmarks.b1k2026.evaluation.a6000_workbench import (
    A6000NativeEvaluationManager,
)
from benchmarks.b1k2026.inference.remote_workbench import verify_remote_policy


def manager_at(root):
    manager = object.__new__(A6000NativeEvaluationManager)
    manager.root = Path(root).resolve()
    manager.host = "a6000"
    manager.source_root = manager.root / "source"
    manager.python = manager.root / "env/bin/python"
    manager.isaac = manager.root / "isaac"
    manager.assets = manager.root / "assets"
    manager.runtime_receipt = manager.root / "runtime.json"
    manager.local_receipt = manager.root / "local-runtime.json"
    manager.record_root = manager.root / "records"
    manager.records = {}
    manager.lock = threading.RLock()
    manager._probe_cache = None
    manager._probe_at = 0.0
    manager.error = None
    return manager


class RuntimeContractTests(unittest.TestCase):
    def test_complete_a6000_jobs_allow_three_parallel_environments(self):
        manager = object.__new__(A6000NativeEvaluationManager)
        self.assertEqual(manager._parallel_environment_counts(False), (2, 3))
        self.assertEqual(manager._parallel_environment_counts(True), (2, 3))

    def test_complete_job_smoke_requires_and_binds_engineering_identity(self):
        manager = object.__new__(A6000NativeEvaluationManager)
        self.assertEqual(
            manager._engineering_smoke_identity(
                {"engineering_smoke": True, "engineering_id": "eng032"}
            ),
            (True, "eng032"),
        )
        self.assertEqual(manager._engineering_smoke_identity({}), (False, None))
        with self.assertRaisesRegex(ValueError, "independent engineering_id"):
            manager._engineering_smoke_identity({"engineering_smoke": True})
        with self.assertRaisesRegex(ValueError, "requires engineering_smoke=true"):
            manager._engineering_smoke_identity({"engineering_id": "eng032"})
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            manager._engineering_smoke_identity(
                {"engineering_smoke": 1, "engineering_id": "eng032"}
            )

    def test_complete_job_smoke_marks_plan_as_non_research(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = manager_at(tmp)
            manager.local_receipt.write_text('{"state":"accepted"}\n')
            manager._require_ready = Mock()
            manager._v12_prepare = Mock(
                return_value={"plan": {"kind": "b1k2026_websocket"}, "argv": []}
            )
            with patch(
                "workbench.experiments.engineering_catalog.engineering_catalog"
            ) as catalog:
                prepared = manager.prepare(
                    {
                        "engineering_smoke": True,
                        "engineering_id": "eng032",
                    }
                )
            catalog.assert_called_once_with(manager.root, "eng032")
            self.assertTrue(prepared["plan"]["engineering_smoke"])
            self.assertEqual(prepared["plan"]["engineering_id"], "eng032")
            self.assertFalse(
                prepared["plan"]["research_denominator_eligible"]
            )
            self.assertEqual(prepared["plan"]["category"], "engineering_smoke")

    def test_online_receipt_is_required_and_hash_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = manager_at(tmp)
            paths = {
                "source_root": str(manager.source_root),
                "python": str(manager.python),
                "isaac": str(manager.isaac),
                "assets": str(manager.assets),
            }
            receipt = {
                "schema": "b1k2026-a6000-runtime-v1",
                "state": "accepted",
                "paths": paths,
                "checks": {"imports": True, "assets": True},
            }
            manager.local_receipt.write_text(json.dumps(receipt))
            receipt_sha = hashlib.sha256(manager.local_receipt.read_bytes()).hexdigest()
            manager._remote_json = Mock(return_value={
                "online": True,
                "receipt": receipt,
                "receipt_sha256": receipt_sha,
                "gpu": {"free_mib": 43000},
                "worker_processes": [],
            })
            observed = manager.runtime_status(force=True)
            self.assertTrue(observed["receipt_matches_local"])
            self.assertTrue(observed["ready"])

            manager.local_receipt.write_text(json.dumps(dict(receipt, state="draft")))
            observed = manager.runtime_status(force=True)
            self.assertFalse(observed["receipt_matches_local"])
            self.assertFalse(observed["ready"])

    def test_remote_rpc_uses_ssh_stdin_without_consuming_payload(self):
        manager = manager_at("/tmp/a6000-rpc")
        completed = Mock(returncode=0, stdout='{"ok": true}\n', stderr="")
        with patch(
            "benchmarks.b1k2026.evaluation.a6000_workbench.subprocess.run",
            return_value=completed,
        ) as run:
            self.assertEqual(manager._ssh("python3 -", "print('ok')"), '{"ok": true}\n')
        command = run.call_args.args[0]
        self.assertEqual(command[-1], "python3 -")
        self.assertEqual(run.call_args.kwargs["input"], "print('ok')")

        manager._ssh = Mock(return_value='noise\n{"ok": true}\n')
        observed = manager._remote_json("print(payload['value'])", {"value": 3})
        self.assertTrue(observed["ok"])
        code = manager._ssh.call_args.args[1]
        self.assertIn("payload = {'value': 3}", code)
        self.assertIn("print(payload['value'])", code)

    def test_offline_is_optional_and_not_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = manager_at(tmp)
            manager._remote_json = Mock(side_effect=TimeoutError("offline"))
            observed = manager.runtime_status(force=True)
            self.assertFalse(observed["online"])
            self.assertFalse(observed["ready"])

    def test_environment_selection_prefers_capacity_then_falls_back(self):
        manager = manager_at("/tmp/a6000-capacity")
        manager.capacity = Mock(side_effect=lambda environments, force=False: {
            "available": environments <= 2,
        })
        self.assertEqual(manager.select_environments(10), 2)
        self.assertEqual(manager.select_environments(1), 1)
        self.assertEqual(manager.select_environments(10, require_dual=True), 2)
        manager.capacity = Mock(return_value={"available": True})
        self.assertEqual(manager.select_environments(10), 3)
        self.assertIsNone(manager.select_environments(0))

    def test_active_worker_blocks_duplicate_capacity(self):
        manager = manager_at("/tmp/a6000-capacity")
        manager.records = {}
        manager.runtime_status = Mock(return_value={
            "ready": True,
            "active_workers": 1,
            "gpu": {"free_mib": 43000},
        })
        result = manager.capacity(1)
        self.assertFalse(result["available"])

    def test_capacity_consumers_include_local_and_a6000_evaluations(self):
        manager = manager_at("/tmp/a6000-consumers")
        local = {"id": "local", "state": "running"}
        remote = {"id": "remote", "state": "running"}
        manager.base_manager = Mock()
        manager.base_manager.snapshot.return_value = [local]
        manager.snapshot = Mock(return_value=[remote])
        self.assertEqual(
            manager._evaluation_consumers_for_capacity(),
            [local, remote],
        )

    def test_options_use_only_the_real_a6000_gpu(self):
        manager = manager_at("/tmp/a6000-options")
        manager.base_manager = Mock()
        manager.base_manager.options.return_value = {
            "gpus": [{"index": 0}, {"index": 1}],
            "catalog": [],
        }
        manager.runtime_status = Mock(return_value={
            "online": True,
            "ready": True,
            "receipt_matches_local": True,
            "gpu": {
                "index": 0,
                "uuid": "GPU-a6000",
                "name": "RTX 6000 Ada",
                "free_mib": 43000,
                "total_mib": 49140,
            },
        })
        observed = manager.options()
        self.assertEqual([gpu["index"] for gpu in observed["gpus"]], [0])
        self.assertEqual(observed["gpus"][0]["uuid"], "GPU-a6000")
        self.assertEqual(observed["gpus"][0]["free_mb"], 43000)
        self.assertIsNone(observed["gpu_error"])

        manager.runtime_status = Mock(return_value={
            "online": False,
            "ready": False,
            "gpu_error": "offline",
        })
        observed = manager.options()
        self.assertEqual(observed["gpus"], [])
        self.assertEqual(observed["gpu_error"], "offline")

    def test_environment_disables_user_site_and_online_model_cache(self):
        manager = manager_at("/tmp/a6000-environment")
        manager.project = manager.root / "project"
        manager.settings = {"compat_paths": ["/compat/a", "/compat/b"]}
        environment = manager._environment({"path": "/snapshot"})
        self.assertEqual(environment["PYTHONNOUSERSITE"], "1")
        self.assertEqual(environment["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertEqual(environment["HF_HUB_OFFLINE"], "1")
        self.assertEqual(environment["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(
            environment["NUMBA_CACHE_DIR"], str(manager.project / "cache/numba")
        )
        self.assertEqual(
            environment["MPLCONFIGDIR"], str(manager.project / "cache/matplotlib")
        )

    def test_remote_policy_verifier_drops_simulator_library_path(self):
        serve = {
            "external_verifier": {
                "source": "/snapshot",
                "project": "/project",
                "ssh_host": "a100",
            },
            "external_process": {
                "pid": 7,
                "start_ticks": "11",
                "host": "a100",
                "port": 5581,
            },
            "checkpoint_sha256": "abc",
            "training_identity": None,
        }
        completed = Mock(returncode=0, stdout="verified\n", stderr="")
        with patch.dict(
            os.environ,
            {"LD_LIBRARY_PATH": "/sim/lib", "SSH_AUTH_SOCK": "/tmp/agent"},
        ), patch(
            "subprocess.run", return_value=completed
        ) as run:
            verify_remote_policy(serve)
        environment = run.call_args.kwargs["env"]
        self.assertNotIn("LD_LIBRARY_PATH", environment)
        self.assertEqual(environment["SSH_AUTH_SOCK"], "/tmp/agent")

    def test_remote_plan_binds_native_diagnostics_to_staging_output(self):
        manager = manager_at("/tmp/a6000-remote-plan")
        manager.staging = Path("/remote/staging")
        manager.bind_host = "172.28.62.17"
        manager.settings = {}
        canonical = "/owner/Output/eval005"
        plan = {
            "output": canonical,
            "task_id": "make_microwave_popcorn",
            "rollouts": 1,
            "instance": 0,
            "attempt": 1,
            "seed": 42,
            "protocol": "b1k2026_websocket",
            "engineering_smoke": True,
            "engineering_id": "eng032",
            "research_denominator_eligible": False,
            "policy_identity": {
                "checkpoint": {"path": "/checkpoint"},
                "training_identity": {},
            },
            "evaluator": {
                "output": canonical,
                "owner_output": canonical,
                "argv": [
                    "/owner/env/python",
                    "-m",
                    "omnigibson.eval.eval",
                    "--output-dir",
                    canonical,
                    "--host",
                    "127.0.0.1",
                ],
                "env": {},
                "task_name": "make_microwave_popcorn",
                "num_rollouts": 1,
                "instance_indices": [0],
                "seed": 42,
            },
        }
        remote, _, _, _, remote_output = manager._remote_plan(
            plan,
            {"path": "/snapshot"},
            "job1",
        )
        self.assertEqual(remote["output"], canonical)
        self.assertEqual(remote["evaluator"]["output"], str(remote_output))
        self.assertEqual(remote["evaluator"]["owner_output"], str(remote_output))

    def test_working_source_manifest_includes_evaluator_preview_helper(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = manager_at(tmp)
            files = [
                "benchmarks/__init__.py",
                "benchmarks/b1k2026/evaluator.py",
                "evaluation/scripts/groot_live_preview.py",
                "evaluation/scripts/run_v12_b1k2026.py",
                "train/run_identity.py",
                "workbench/__init__.py",
            ]
            for name in files:
                path = manager.root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# fixture\n")
            with patch(
                "benchmarks.b1k2026.evaluation.a6000_workbench.subprocess.check_output",
                return_value=("a" * 40 + "\n").encode(),
            ):
                manifest = manager._working_source_manifest()
            self.assertIn(
                "evaluation/scripts/groot_live_preview.py", manifest["files"]
            )


class ResultContractTests(unittest.TestCase):
    def test_worker_disconnect_is_unknown_not_model_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = manager_at(tmp)
            manager._save({"id": "job1", "state": "running", "created_at": "1"})
            manager._remote_worker_state = Mock(side_effect=TimeoutError("lost"))
            record = manager._reconcile("job1")
            self.assertEqual(record["state"], "unknown")
            self.assertNotEqual(record.get("state"), "failed")
            self.assertIn("不记为模型失败", record["message"])

    def test_verified_transfer_restores_canonical_terminal_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = manager_at(tmp)
            output = manager.root / "Output/B1k2026/v0/v00/train001/eval/task040/eval001"
            output.mkdir(parents=True)
            (output / "evaluation.json").write_text(json.dumps({"state": "complete"}))
            manager.transfers = Mock()
            manager.transfers.request.return_value = {
                "status": "complete",
                "verified_files": 2,
            }
            manager._save({
                "id": "job1",
                "state": "syncing",
                "created_at": "1",
                "canonical_output": str(output),
                "transfer_recipe_id": "recipe",
                "transfer_job_id": "transfer",
            })
            record = manager._reconcile("job1")
            self.assertEqual(record["state"], "complete")
            self.assertEqual(record["transfer"]["verified_files"], 2)
            self.assertIn("synced_at", record)

    def test_completed_transfer_without_terminal_receipt_is_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = manager_at(tmp)
            output = manager.root / "Output/B1k2026/v0/v00/train001/eval/task040/eval001"
            output.mkdir(parents=True)
            manager.transfers = Mock()
            manager.transfers.request.return_value = {
                "status": "complete",
                "verified_files": 2,
            }
            manager._save({
                "id": "job1",
                "state": "syncing",
                "created_at": "1",
                "canonical_output": str(output),
                "transfer_recipe_id": "recipe",
                "transfer_job_id": "transfer",
            })
            record = manager._reconcile("job1")
            self.assertEqual(record["state"], "unknown")
            self.assertIn("终态回执缺失", record["message"])
            self.assertIn("missing or invalid", record["sync_error"])

    def test_terminal_worker_with_sync_setup_error_is_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = manager_at(tmp)
            manager._save({
                "id": "job1",
                "state": "running",
                "created_at": "1",
            })
            manager._remote_worker_state = Mock(return_value={
                "alive": False,
                "worker": {"state": "complete"},
            })
            manager._begin_sync = Mock(side_effect=ValueError("transfer unavailable"))
            record = manager._reconcile("job1")
            self.assertEqual(record["state"], "unknown")
            self.assertEqual(record["error_type"], "ValueError")
            self.assertIn("不记为模型失败", record["message"])

    def test_reconcile_recovers_worker_identity_after_lost_launch_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = manager_at(tmp)
            manager._save({
                "id": "job1",
                "state": "unknown",
                "created_at": "1",
            })
            manager._remote_worker_state = Mock(return_value={
                "alive": True,
                "ticks_match": True,
                "pid": 321,
                "start_ticks": "99",
                "worker": {"state": "running", "artifact_count": 0},
            })
            record = manager._reconcile("job1")
            self.assertEqual(record["state"], "running")
            self.assertEqual(record["remote_pid"], 321)
            self.assertEqual(record["remote_start_ticks"], "99")


if __name__ == "__main__":
    unittest.main()
