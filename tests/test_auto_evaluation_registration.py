"""HTTP acceptance for automatic evaluation registration after training start."""
import json
import tempfile
import threading
import unittest
from unittest.mock import patch
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from workbench.api import server as workbench_server
from workbench.jobs.auto_evaluation import AutoEvaluation


class TrainingManager:
    def __init__(self, fail=False):
        self.fail = fail
        self.prepared = []
        self.started = []

    def prepare(self, request):
        self.prepared.append(dict(request))
        return dict(state="preview", run_id=request["run_id"])

    def start(self, request):
        self.started.append(dict(request))
        if self.fail:
            raise ValueError("training start rejected")
        return dict(job_id=request["run_id"], run_id=request["run_id"], state="starting")


class Adapter:
    def __init__(self):
        self.jobs = []

    def training_jobs(self):
        return list(self.jobs)


class RegistrationHttpTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        project = patch.object(workbench_server, "PROJECT_ROOT", Path(self.directory.name))
        project.start()
        self.addCleanup(project.stop)
        self.manager = TrainingManager()
        self.adapter = Adapter()
        self.auto = AutoEvaluation(
            Path(self.directory.name),
            None,
            self.adapter,
            threading.RLock(),
        )

        class Handler(workbench_server.Handler):
            b1k2026_training = self.manager
            training_manager = self.manager
            auto_evaluation = self.auto
            do_POST = workbench_server.Handler._do_post

        self.server = workbench_server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._close)
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def _close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)

    def request(self, route, payload):
        request = Request(
            self.base + route,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=5) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            return error.code, json.load(error)

    def payload(self, **changes):
        value = dict(
            device="a100",
            benchmark="b1k2026",
            version="V_0_0",
            run_id="b1k2026__v0__v00__train012",
            initiator="user",
            notes="自动评估登记测试",
            engineering_only=False,
            preflight_only=False,
            task=40,
            tasks=[40],
            finetune=dict(max_steps=20000, save_steps=5000),
        )
        value.update(changes)
        return value

    def test_preview_exposes_default_without_creating_a_plan(self):
        status, response = self.request(
            "/api/training/preview",
            self.payload(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            response["auto_evaluation"],
            dict(
                steps=[5000, 10000, 15000, 20000],
                episodes=10,
                scope="training",
                seed=42,
                diagnostic_mode="vision",
                require_dual_environment=True,
            ),
        )
        self.assertEqual(self.manager.started, [])
        self.assertEqual(self.auto.snapshot()["plans"], [])
        self.assertEqual(self.auto.snapshot()["pending"], [])

    def test_unconfirmed_start_creates_no_auto_evaluation_plan(self):
        self.manager.fail = True
        status, response = self.request(
            "/api/training/start",
            self.payload(),
        )
        self.assertEqual(status, 503)
        self.assertEqual(response["state"], "submission_pending")
        self.assertIn("勿重复启动", response["error"])
        self.assertEqual(self.manager.started[0]["run_id"], self.payload()["run_id"])
        self.assertEqual(self.auto.snapshot()["plans"], [])
        self.assertEqual(self.auto.snapshot()["pending"], [])

    def test_successful_start_survives_registration_failure_and_retries_once(self):
        status, response = self.request(
            "/api/training/start",
            self.payload(),
        )
        self.assertEqual(status, 202)
        self.assertIn("auto_evaluation_error", response)
        pending = self.auto.snapshot()["pending"]
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["run"], self.payload()["run_id"])
        self.assertEqual(pending[0]["config"]["episodes"], 10)
        self.assertEqual(pending[0]["config"]["seed"], 42)
        self.assertTrue(pending[0]["config"]["require_dual_environment"])

        self.adapter.jobs = [
            dict(
                id=self.payload()["run_id"],
                category="formal_training",
                max_steps=20000,
                checkpoint_interval=5000,
                training_scope=dict(kind="full", task_ids=[40]),
                output="/test/train012",
            )
        ]
        first = self.auto.retry_pending()
        second = self.auto.retry_pending()
        self.assertEqual(first[0]["state"], "registered")
        self.assertEqual(second, [])
        self.assertEqual(len(self.auto.snapshot()["plans"]), 1)
        self.assertEqual(self.auto.snapshot()["pending"], [])

    def test_independent_plans_preview_and_durable_retry(self):
        stage = dict(stage_ids=["pick"], registry_sha256="registry", language="task", execution="independent")
        configs = [dict(steps=[5000, 20000], scope="stage", stage_selection=stage),
                   dict(steps=[20000], scope="full")]
        payload = self.payload(auto_evaluation=configs)
        status, response = self.request("/api/training/preview", payload)
        self.assertEqual(status, 200)
        self.assertEqual(len(response["auto_evaluation"]), 2)
        self.assertEqual(self.auto.snapshot()["plans"], [])
        status, response = self.request("/api/training/start", payload)
        self.assertEqual(status, 202)
        self.assertIn("auto_evaluation_error", response)
        self.assertEqual(len(self.auto.snapshot()["pending"]), 1)
        self.adapter.jobs = [dict(id=payload["run_id"], category="formal_training", max_steps=20000,
                                  checkpoint_interval=5000, training_scope=dict(kind="full", task_ids=[40]),
                                  output="/test/train012")]
        reload = AutoEvaluation(Path(self.directory.name), None, self.adapter, threading.RLock())
        result = reload.retry_pending()
        self.assertEqual(result[0]["state"], "registered")
        self.assertEqual(len(result[0]["plan_ids"]), 2)
        self.assertEqual(len(reload.snapshot()["plans"]), 2)
        self.assertEqual(reload.snapshot()["pending"], [])
        self.assertEqual(reload.retry_pending(), [])
        self.assertEqual(len(reload.register(payload["run_id"], response["auto_evaluation_config"])["plans"]), 2)
        self.assertEqual(len(reload.snapshot()["plans"]), 2)

    def test_independent_duplicate_is_rejected_in_preview(self):
        config = dict(steps=[20000], scope="full")
        status, response = self.request("/api/training/preview", self.payload(auto_evaluation=[config, config]))
        self.assertEqual(status, 400)
        self.assertEqual(self.auto.snapshot()["plans"], [])

    def test_explicit_disable_and_engineering_start_skip_registration(self):
        status, response = self.request(
            "/api/training/start",
            self.payload(auto_evaluation=False),
        )
        self.assertEqual(status, 202)
        self.assertNotIn("auto_evaluation_error", response)
        self.assertEqual(self.auto.snapshot()["plans"], [])
        self.assertEqual(self.auto.snapshot()["pending"], [])

        engineering = self.payload(
            run_id="b1k2026__v0__v00__train012__preflight001",
            engineering_only=True,
            preflight_only=True,
        )
        status, response = self.request("/api/training/start", engineering)
        self.assertEqual(status, 202)
        self.assertNotIn("auto_evaluation", response)
        self.assertEqual(self.auto.snapshot()["plans"], [])
        self.assertEqual(self.auto.snapshot()["pending"], [])
