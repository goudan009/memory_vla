import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from workbench.jobs.auto_evaluation import AutoEvaluation
from workbench.jobs.auto_evaluation import resolve_training_config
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

    def test_new_plan_defaults_and_explicit_video_opt_out(self):
        self.assertEqual(validate_config(dict(steps=[10000]))["diagnostic_mode"], "vision")
        self.assertEqual(validate_config(dict(steps=[10000]))["episodes"], 10)
        config = validate_config(dict(steps=[10000], episodes=4, diagnostic_mode="video"))
        self.assertEqual(config["diagnostic_mode"], "video")
        self.assertEqual(config["episodes"], 4)

    def test_explicit_seed_pairing_is_full_task_only_and_exact(self):
        mapping = {str(instance): instance * 17 for instance in range(301, 311)}
        config = validate_config(dict(steps=[20000], scope="full", paired_instance_seeds=mapping))
        self.assertEqual(config["paired_instance_seeds"], mapping)
        with self.assertRaises(ValueError):
            validate_config(dict(steps=[20000], scope="stage", stage_selection={},
                                 paired_instance_seeds=mapping))
        with self.assertRaises(ValueError):
            validate_config(dict(steps=[20000], scope="full",
                                 paired_instance_seeds={**mapping, "301": True}))

    def test_resource_order(self):
        g = [dict(index=0, total_mb=49152, used_mb=20000), dict(index=1, total_mb=49152, used_mb=1000)]
        self.assertEqual(choose_sim(g, set(), 10), (1, 2))
        self.assertEqual(choose_sim(g, {0}, 10), (1, 2))
        self.assertIsNone(choose_sim(g, {0, 1}, 10))
        at_limit = [dict(index=0, total_mb=49152, used_mb=20*1024+1)]
        self.assertIsNone(choose_sim(at_limit, set(), 10, True))
        at_limit[0]["used_mb"] -= 1
        self.assertEqual(choose_sim(at_limit, set(), 10, True), (0, 2))

    def test_formal_training_defaults_and_explicit_disable(self):
        request = dict(
            benchmark="b1k2026",
            engineering_only=False,
            preflight_only=False,
            tasks=[40],
            finetune=dict(max_steps=20000, save_steps=5000),
        )
        self.assertEqual(
            resolve_training_config(request),
            dict(
                steps=[5000, 10000, 15000, 20000],
                episodes=10,
                scope="training",
                seed=42,
                diagnostic_mode="vision",
                require_dual_environment=True,
            ),
        )
        self.assertIsNone(resolve_training_config(request, False, explicit=True))
        self.assertIsNone(resolve_training_config(dict(request, preflight_only=True)))
        self.assertIsNone(resolve_training_config(dict(request, engineering_only=True)))

    def test_explicit_formal_config_keeps_overrides(self):
        request = dict(
            benchmark="b1k2026",
            engineering_only=False,
            tasks=[40],
            finetune=dict(max_steps=20000, save_steps=5000),
        )
        config = resolve_training_config(
            request,
            dict(steps=[10000], scope="training", require_dual_environment=False),
            explicit=True,
        )
        self.assertEqual(config["steps"], [10000])
        self.assertEqual(config["episodes"], 10)
        self.assertEqual(config["seed"], 42)
        self.assertNotIn("require_dual_environment", config)

    def test_registered_task40_manifest_enables_template_default(self):
        request = dict(
            benchmark="b1k2026",
            engineering_only=False,
            data_manifest="/datasets/b1k2026-v0_0-task40-a100/data_manifest.json",
            finetune=dict(max_steps=6000, save_steps=2000),
        )
        self.assertEqual(
            resolve_training_config(request)["steps"],
            [2000, 4000, 6000],
        )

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

    def test_port_conflict_preserves_receipt_and_requeues_with_new_generation(self):
        failure = dict(
            id="pipe-5580",
            state="failed",
            message="推理端口 172.28.62.17:5580 已占用；请选择匹配的现有服务或其他端口",
            error_phase="inference_start",
            error_type="ValueError",
            evaluation_id=None,
            service=None,
            request=dict(
                inference=dict(port=5580),
                evaluation=dict(policy_host="172.28.62.17", policy_port=5580),
            ),
        )

        class Pipeline:
            def snapshot(self, benchmark):
                return [failure]

        class Adapter:
            def evaluations(self):
                return []

            def training_jobs(self):
                return [dict(id="run012", state="running", worker_alive=True)]

            def catalog(self):
                return dict(checkpoints=[])

        with tempfile.TemporaryDirectory() as directory:
            auto = AutoEvaluation(Path(directory), Pipeline(), Adapter(), threading.RLock())
            auto.plans["plan"] = dict(
                id="plan",
                run="run012",
                config=dict(steps=[15000], episodes=10, scope="training", seed=42),
                items={
                    "15000": dict(
                        step=15000,
                        state="review",
                        pipeline_id="pipe-5580",
                        checkpoint_sha256="a" * 64,
                    )
                },
            )
            auto.tick()
            item = auto.plans["plan"]["items"]["15000"]
            # No published checkpoint is visible in this fixture: retain retry
            # evidence but wait for verified weight identity before another start.
            self.assertEqual(item["state"], "waiting_checkpoint")
            self.assertIsNone(item["pipeline_id"])
            self.assertEqual(item["previous_pipeline_id"], "pipe-5580")
            self.assertEqual(item["retry_generation"], 1)
            self.assertEqual(item["excluded_ports"], [5580])
            self.assertEqual(item["transient_failures"][0]["port"], 5580)
            self.assertEqual(failure["state"], "failed")

    def test_excluded_port_is_not_selected_again(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from benchmarks.b1k2026.evaluation.auto_evaluation import B1K2026AutoAdapter

        job = dict(
            id="run012",
            output="/test/run012",
            version="V_0_2",
            state="running",
            worker_alive=True,
            gpus=[1],
        )
        checkpoint = dict(
            optimizer_step=15000,
            checkpoint_sha256="a" * 64,
            path="/test/run012/step015000/checkpoint",
            tasks=[40],
            training_scope=dict(kind="full"),
            language_mode="task_description",
            version="V_0_2",
        )
        plan = dict(
            run="run012",
            config=dict(
                steps=[15000],
                episodes=10,
                scope="training",
                seed=42,
                inference_gpus=[1],
                require_dual_environment=True,
            ),
            items={"15000": dict(step=15000, excluded_ports=[5580], retry_generation=1)},
        )
        catalog = dict(
            host="172.28.62.17",
            source_dir="/source",
            python_path="/python",
            gpus=[dict(index=1, total_mb=49152, used_mb=1000)],
            startup_inference_gpus=[],
            startup_ports={5581},
            startup_sim_gpus=[],
            training_jobs=[job],
        )
        adapter = B1K2026AutoAdapter(
            Path("/unused"),
            SimpleNamespace(),
            SimpleNamespace(snapshot=lambda: []),
            SimpleNamespace(),
        )
        with patch(
            "benchmarks.b1k2026.evaluation.auto_evaluation.local_gpus",
            return_value=[dict(index=0, total_mb=49152, used_mb=1000)],
        ):
            request = adapter.request(plan, job, checkpoint, catalog, [])
        self.assertEqual(request["inference"]["port"], 5582)
        self.assertEqual(request["evaluation"]["policy_port"], 5582)
        self.assertTrue(request["id"].startswith("auto-"))

class CheckpointQueueAttachmentTests(unittest.TestCase):
    def test_blocking_inventory_does_not_hold_snapshot_lock(self):
        started, unblock = threading.Event(), threading.Event()

        class Adapter:
            def training_jobs(self):
                started.set()
                assert unblock.wait(5)
                return [dict(
                    id="run010",
                    category="formal_training",
                    max_steps=20000,
                    checkpoint_interval=5000,
                    training_scope=dict(kind="full", task_ids=[40]),
                    output="/test/run010",
                )]

            def catalog(self, run_ids=None):
                return dict(checkpoints=[])

        with tempfile.TemporaryDirectory() as directory:
            auto = AutoEvaluation(directory, None, Adapter(), threading.RLock())
            worker = threading.Thread(
                target=auto.attach,
                args=("run010", dict(steps=[5000], episodes=10)),
            )
            worker.start()
            self.assertTrue(started.wait(2))
            try:
                with ThreadPoolExecutor(1) as pool:
                    snapshot = pool.submit(auto.snapshot).result(timeout=0.5)
                self.assertEqual(snapshot["plans"], [])
            finally:
                unblock.set()
                worker.join(2)
            self.assertFalse(worker.is_alive())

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


class CatalogFocusTests(unittest.TestCase):
    def test_catalog_keeps_snapshot_checkpoints_and_details_only_focused_runs(self):
        from types import SimpleNamespace
        from benchmarks.b1k2026.evaluation.auto_evaluation import B1K2026AutoAdapter

        details = []

        class Training:
            device_id = "a100"

            def snapshot(self):
                return dict(
                    checkpoints=[
                        dict(
                            job_id="run010",
                            optimizer_step=5000,
                            published=True,
                            checkpoint_sha256="snapshot-sha",
                        )
                    ],
                    jobs=[
                        dict(
                            id="run002",
                            state="complete",
                            checkpoints=[
                                dict(
                                    optimizer_step=5000,
                                    published=True,
                                    checkpoint_sha256="history-sha",
                                )
                            ],
                        ),
                        dict(id="run010", state="running"),
                    ],
                )

            def detail(self, request):
                details.append(request["run"])
                if request["run"] == "run010":
                    return dict(
                        checkpoints=[
                            dict(
                                optimizer_step=10000,
                                checkpoint_sha256="focused-detail-sha",
                            )
                        ]
                    )
                raise AssertionError("historical run must not be detailed")

        adapter = B1K2026AutoAdapter(
            Path("/unused"),
            Training(),
            SimpleNamespace(options=lambda: dict(checkpoints=[])),
            None,
        )
        catalog = adapter.catalog(run_ids={"run010"})
        self.assertEqual(details, ["run010"])
        keys = {
            (row.get("job_id"), row.get("optimizer_step"), row.get("checkpoint_sha256"))
            for row in catalog["checkpoints"]
        }
        self.assertIn(("run002", 5000, "history-sha"), keys)
        self.assertIn(("run010", 5000, "snapshot-sha"), keys)
        self.assertIn(("run010", 10000, "focused-detail-sha"), keys)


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

    def test_retries_only_definite_pre_submit_paired_seed_allowlist_failure(self):
        root = '/test/run002'
        ckpt = root + '/step005000/checkpoint'
        mapping = {str(instance): instance - 259 for instance in range(301, 311)}
        receipt = dict(id='old-pipe', state='failed', error_phase='evaluation_prepare',
            message='B1K-2026 不支持的启动参数：paired_instance_seeds',
            request=dict(evaluation=dict(version='V_0_2', checkpoint=ckpt,
                checkpoint_sha256='sha', paired_instance_seeds=mapping)))
        class Pipeline:
            def snapshot(self, benchmark):
                return [receipt]
        class Adapter:
            def training_jobs(self):
                return [dict(id='run002', version='V_0_2', output=root,
                             state='running', worker_alive=True)]
            def evaluations(self):
                return []
            def catalog(self):
                return dict(checkpoints=[])
        with tempfile.TemporaryDirectory() as directory:
            auto = AutoEvaluation(Path(directory), Pipeline(), Adapter(), threading.RLock())
            auto.plans['plan'] = dict(id='plan', run='run002',
                config=dict(paired_instance_seeds=mapping), items={
                    '5000': dict(step=5000, state='review', pipeline_id='old-pipe',
                                 checkpoint_sha256='sha')})
            auto.tick()
            item = auto.plans['plan']['items']['5000']
            self.assertEqual(item['state'], 'waiting_checkpoint')
            self.assertEqual(item['previous_pipeline_id'], 'old-pipe')
            self.assertIsNone(item['pipeline_id'])
            self.assertEqual(item['retry_generation'], 1)

class PairedSeedRestartTests(unittest.TestCase):
    def test_explicit_restart_requeues_only_review_that_never_created_evaluation(self):
        mapping = {str(instance): instance - 259 for instance in range(301, 311)}
        base_config = validate_config(dict(
            steps=[20000], episodes=10, scope='full',
            paired_instance_seeds=mapping))
        class Adapter:
            def training_jobs(self):
                return [dict(id='run002', category='formal_training', max_steps=20000,
                             checkpoint_interval=5000,
                             training_scope=dict(kind='full', task_ids=[40]),
                             output='/test/run002')]
        with tempfile.TemporaryDirectory() as directory:
            auto = AutoEvaluation(Path(directory), None, Adapter(), threading.RLock())
            auto.plans['0123456789abcdef01234567'] = dict(id='0123456789abcdef01234567', run='run002',
                config=base_config, items={'20000': dict(
                    step=20000, state='review', pipeline_id='old-pipe',
                    checkpoint_sha256='sha',
                    message='B1K-2026 不支持的启动参数：paired_instance_seeds')})
            request = dict(base_config, restart_plan_id='0123456789abcdef01234567')
            preview = auto.attach('run002', request)
            restarted = auto.attach('run002', request, preview=False,
                                    expected_revision=preview['expected_revision'])
            self.assertNotEqual(restarted['id'], '0123456789abcdef01234567')
            self.assertEqual(restarted['items']['20000']['state'], 'waiting_checkpoint')
            self.assertEqual(len(auto.snapshot()['plans']), 2)
