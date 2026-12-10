import tempfile
import threading
import unittest
from pathlib import Path

from workbench.jobs.auto_evaluation import AutoEvaluation
from workbench.jobs.auto_evaluation import validate_config
from benchmarks.b1k2026.evaluation.auto_evaluation import choose_sim


class AutoEvaluationTests(unittest.TestCase):
    def test_steps_and_preflight(self):
        request = dict(benchmark="b1k2026", finetune=dict(max_steps=20000, save_steps=5000))
        self.assertEqual(validate_config(dict(steps=[10000, 5000]), request)["steps"], [5000, 10000])
        with self.assertRaises(ValueError):
            validate_config(dict(steps=[7500]), request)
        with self.assertRaises(ValueError):
            validate_config(dict(steps=[5000]), dict(request, preflight_only=True))

    def test_resource_order(self):
        g = [dict(index=0, total_mb=49152, used_mb=20000), dict(index=1, total_mb=49152, used_mb=1000)]
        self.assertEqual(choose_sim(g, set(), 10), (1, 2))
        self.assertEqual(choose_sim(g, {0}, 10), (1, 2))
        self.assertIsNone(choose_sim(g, {0, 1}, 10))

    def test_published_next_checkpoint_waits_for_previous_evaluation(self):
        class Pipeline:
            def snapshot(self, benchmark):
                return [dict(id="pipe-5000", state="initializing")]

        class Adapter:
            def evaluations(self):
                return []

            def training_jobs(self):
                return [dict(id="run009", state="running", worker_alive=True)]

            def catalog(self):
                return dict(checkpoints=[
                    dict(job_id="run009", optimizer_step=5000, published=True),
                    dict(job_id="run009", optimizer_step=10000, published=True),
                ])

        with tempfile.TemporaryDirectory() as directory:
            auto = AutoEvaluation(Path(directory), Pipeline(), Adapter(), threading.RLock())
            auto.plans["plan"] = dict(
                id="plan",
                run="run009",
                config=dict(steps=[5000, 10000], episodes=10, scope="full", seed=42),
                items={
                    "5000": dict(step=5000, state="evaluating", pipeline_id="pipe-5000"),
                    "10000": dict(step=10000, state="waiting_checkpoint"),
                },
            )
            auto.tick()
            item = auto.plans["plan"]["items"]["10000"]
            self.assertEqual(item["state"], "waiting_previous_evaluation")
            self.assertIn("Checkpoint 已发布", item["message"])

    def test_review_reconciles_explicitly_resumed_same_job_without_resubmission(self):
        class Pipeline:
            def snapshot(self, benchmark):
                return [dict(id='pipe-25000', state='submitted', evaluation_id='same-eval')]
        class Adapter:
            def evaluations(self):
                return [dict(id='same-eval', state='running')]
            def training_jobs(self):
                return [dict(id='run009', state='running', worker_alive=True)]
            def catalog(self):
                return dict(checkpoints=[])
        with tempfile.TemporaryDirectory() as directory:
            auto = AutoEvaluation(Path(directory), Pipeline(), Adapter(), threading.RLock())
            auto.plans['plan'] = dict(id='plan', run='run009', config={}, items={
                '25000': dict(step=25000, state='review', pipeline_id='pipe-25000', evaluation_id='same-eval')})
            auto.tick()
            self.assertEqual(auto.plans['plan']['items']['25000']['state'], 'evaluating')

class CheckpointQueueAttachmentTests(unittest.TestCase):
    def test_opt_in_preview_persistence_and_overlap(self):
        class Adapter:
            def training_jobs(self):
                return [dict(id="run010", category="formal_training", max_steps=20000,
                             checkpoint_interval=5000, training_scope=dict(kind="full", task_ids=[40]),
                             output="/test/run010")]
            def catalog(self):
                return dict(checkpoints=[])
        with tempfile.TemporaryDirectory() as directory:
            adapter = Adapter()
            auto = AutoEvaluation(directory, None, adapter, threading.RLock())
            config = dict(steps=[5000], episodes=10, require_dual_environment=True)
            preview = auto.attach("run010", config)
            self.assertEqual(auto.snapshot()["plans"], [])
            with self.assertRaises(ValueError):
                auto.attach("run010", config, preview=False, expected_revision="wrong")
            plan = auto.attach("run010", config, preview=False,
                               expected_revision=preview["expected_revision"])
            self.assertEqual(plan["items"]["5000"]["state"], "waiting_checkpoint")
            reload = AutoEvaluation(directory, None, adapter, threading.RLock())
            self.assertEqual(reload.snapshot()["plans"][0]["id"], plan["id"])
            self.assertTrue(reload.attach("run010", config)["already_registered"])
            with self.assertRaises(ValueError):
                reload.attach("run010", dict(config, steps=[5000, 10000]))
            with self.assertRaises(ValueError):
                reload.attach("run010", dict(config, steps=[7500]))
            next_preview = reload.attach("run010", dict(config, steps=[10000]))
            second = reload.attach("run010", dict(config, steps=[10000]), preview=False,
                                   expected_revision=next_preview["expected_revision"])
            self.assertNotEqual(second["id"], plan["id"])
            self.assertEqual(len(reload.snapshot()["plans"]), 2)
            self.assertTrue(reload.protected("run010"))


class VersionRouteRetryTests(unittest.TestCase):
    def test_retries_only_definite_pre_submit_version_failure(self):
        root = '/test/run002'
        ckpt = root + '/step005000/checkpoint'
        receipt = dict(id='old-pipe', state='failed', error_phase='evaluation_prepare',
            message='new B1K-2026 evaluations require a canonical Output/B1k2026 checkpoint; legacy output is read-only',
            request=dict(evaluation=dict(version='V_0_0', checkpoint=ckpt, checkpoint_sha256='sha')))
        class Pipeline:
            def snapshot(self, benchmark):
                return [receipt]
        class Adapter:
            def training_jobs(self):
                return [dict(id='run002', version='V_0_2', output=root, state='running', worker_alive=True)]
            def evaluations(self):
                return []
            def catalog(self):
                return dict(checkpoints=[])
        with tempfile.TemporaryDirectory() as directory:
            auto = AutoEvaluation(Path(directory), Pipeline(), Adapter(), threading.RLock())
            auto.plans['plan'] = dict(id='plan', run='run002', config={}, items={
                '5000': dict(step=5000, state='review', pipeline_id='old-pipe', checkpoint_sha256='sha')})
            auto.tick()
            item = auto.plans['plan']['items']['5000']
            self.assertEqual(item['state'], 'waiting_checkpoint')
            self.assertEqual(item['previous_pipeline_id'], 'old-pipe')
            self.assertIsNone(item['pipeline_id'])
            self.assertEqual(item['retry_generation'], 1)
