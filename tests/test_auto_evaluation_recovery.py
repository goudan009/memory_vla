"""CPU acceptance for explicit reviewed recovery, without GPU workers."""
import copy
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from workbench.jobs.auto_evaluation import AutoEvaluation


class Pipeline:
    def __init__(self):
        self.records = []

    def snapshot(self, benchmark):
        return copy.deepcopy(self.records)

    def submit(self, request):
        self.records.append(dict(id=request['id'], state='queued', request=request))
        return self.records[-1]


class Adapter:
    def __init__(self):
        self.published = False
        self.resources = False
        self.existing = None
        self.associated = []
        self.alive = True

    def training_jobs(self):
        return [dict(id='run009', category='additive_training', max_steps=40000,
                     training_scope=dict(kind='full'), state='running', worker_alive=self.alive)]

    def recovery_identity(self, job):
        return dict(parent_checkpoint='/original/step020000/checkpoint',
                    parent_checkpoint_sha256='parent-sha', parent_step=20000,
                    data_manifest_sha256='manifest-sha', recipe_sha256='recipe-sha')

    def catalog(self):
        return dict(checkpoints=[dict(job_id='run009', optimizer_step=25000,
                                      published=self.published, checkpoint_sha256='25k-sha')])

    def evaluations(self):
        return self.associated

    def associated_evaluations(self, plan, step, job, evaluations):
        return evaluations if int(step) == 25000 else []

    def find_existing(self, plan, step, evaluations):
        return self.existing if int(step) == 25000 else None

    def request(self, *args):
        return dict(id='only-one-pipeline') if self.resources else None


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.pipeline, self.adapter = Pipeline(), Adapter()
        self.auto = AutoEvaluation(Path(self.directory.name), self.pipeline, self.adapter, threading.RLock())
        self.plan = self.auto.register('run009', dict(steps=[25000], episodes=10, scope='full', seed=42, inference_gpu=3))
        self.key = self.plan['id']
        self.auto._update(self.key, '25000', state='review', message='first initialization failed')
        self.request = dict(plan_id=self.key, request_id='review-recovery-001',
                            reason='用户审核首次初始化失败后同一训练已正常继续',
                            retry_steps=[25000], add_steps=[30000, 40000], hold_steps=[40000],
                            allocation=dict(inference_gpus=[2, 3], require_dual_environment=True),
                            training_identity=self.adapter.recovery_identity(None))

    def confirm(self):
        preview = self.auto.recover(dict(self.request, preview=True))
        return self.auto.recover(dict(self.request, confirm=True, expected_revision=preview['expected_revision']))

    def test_idle_review_throttle_and_unchanged_write(self):
        from unittest.mock import patch
        before = copy.deepcopy(self.auto.plans[self.key])
        with patch.object(self.auto, "_save", wraps=self.auto._save) as save:
            self.auto._update(self.key, '25000', state='review', message='first initialization failed')
            save.assert_not_called()
        self.assertEqual(self.auto.plans[self.key], before)
        with patch.object(self.adapter, "training_jobs", wraps=self.adapter.training_jobs) as jobs:
            self.auto.tick(review_interval=120)
            self.auto.tick(review_interval=120)
            self.assertEqual(jobs.call_count, 1)
            self.auto._update(self.key, '25000', state='waiting_checkpoint')
            self.auto.tick(review_interval=120)
            self.assertEqual(jobs.call_count, 2)

    def test_review_exact_terminal_receipt_reconciles_without_submit(self):
        self.auto._update(self.key, '25000', pipeline_id='old-pipe', evaluation_id='eval-one')
        self.pipeline.records.append(dict(id='old-pipe', state='submitted', evaluation_id='eval-one'))
        self.adapter.associated = [dict(id='eval-one', state='complete')]
        self.adapter.release = lambda receipt: None
        self.auto.tick()
        self.assertEqual(self.auto.plans[self.key]['items']['25000']['state'], 'complete')
        self.assertEqual(len(self.pipeline.records), 1)

    def test_review_wait_checkpoint_then_resources_and_keep_history(self):
        other = dict(id='unrelated', run='other', config={}, items={'1': dict(state='cancelled')})
        self.auto.plans['unrelated'] = copy.deepcopy(other)
        result = self.confirm()
        self.assertEqual(result['id'], self.key)
        self.assertEqual(result['items']['25000']['state'], 'waiting_checkpoint')
        self.assertEqual(result['items']['30000']['state'], 'waiting_checkpoint')
        self.assertEqual(result['items']['40000']['state'], 'review')
        self.assertTrue(result['items']['40000']['manual_gate'])
        self.assertEqual(result['recovery_history'][0]['previous_items']['25000']['message'], 'first initialization failed')
        self.auto.tick()
        self.assertFalse(self.pipeline.records)
        self.adapter.published = True
        self.auto.tick()
        self.assertEqual(self.auto.plans[self.key]['items']['25000']['state'], 'waiting_resources')
        self.assertEqual(self.auto.plans['unrelated'], other)
        restored = AutoEvaluation(Path(self.directory.name), self.pipeline, self.adapter, threading.RLock())
        self.assertEqual(restored.plans[self.key], self.auto.plans[self.key])

    def test_concurrent_duplicate_confirm_and_tick_submit_once(self):
        preview = self.auto.recover(dict(self.request, preview=True))
        request = dict(self.request, confirm=True, expected_revision=preview['expected_revision'])
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: self.auto.recover(request), range(4)))
        self.assertEqual(len(results[-1]['recovery_history']), 1)
        self.adapter.published = self.adapter.resources = True
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda _: self.auto.tick(), range(4)))
        self.assertEqual(len(self.pipeline.records), 1)
        self.assertEqual(self.auto.recover(request)['items']['25000']['state'], 'evaluating')
        with self.assertRaises(ValueError):
            self.auto.recover(dict(request, reason='different request'))

    def test_remote_catalog_poll_does_not_hold_resource_start_lock(self):
        started, unblock = threading.Event(), threading.Event()
        original = self.adapter.catalog

        def catalog(run_ids=None):
            started.set()
            self.assertTrue(unblock.wait(2))
            return original(run_ids=run_ids) if run_ids else original()

        self.adapter.catalog = catalog
        worker = threading.Thread(target=self.auto.tick)
        worker.start()
        self.assertTrue(started.wait(2))
        acquired = self.auto.resource_lock.acquire(timeout=0.5)
        if acquired:
            self.auto.resource_lock.release()
        unblock.set()
        worker.join(2)
        self.assertTrue(acquired)
        self.assertFalse(worker.is_alive())

    def test_remote_recovery_reads_do_not_hold_snapshot_lock(self):
        started, unblock = threading.Event(), threading.Event()
        original = self.adapter.training_jobs

        def training_jobs():
            started.set()
            self.assertTrue(unblock.wait(2))
            return original()

        self.adapter.training_jobs = training_jobs
        worker = threading.Thread(
            target=self.auto.recover,
            args=(dict(self.request, preview=True),),
        )
        worker.start()
        self.assertTrue(started.wait(2))
        try:
            with ThreadPoolExecutor(1) as pool:
                snapshot = pool.submit(self.auto.snapshot).result(timeout=0.5)
            self.assertEqual(snapshot["plans"][0]["id"], self.key)
        finally:
            unblock.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())

    def test_reject_stale_identity_dead_worker_and_unconfirmed(self):
        with self.assertRaises(ValueError):
            self.auto.recover(dict(self.request, confirm=True))
        with self.assertRaises(ValueError):
            self.auto.recover(dict(self.request, preview=True, training_identity={}))
        self.adapter.alive = False
        with self.assertRaises(ValueError):
            self.auto.recover(dict(self.request, preview=True))
        self.adapter.alive = True
        preview = self.auto.recover(dict(self.request, preview=True))
        self.auto._update(self.key, '25000', message='changed after preview')
        with self.assertRaises(ValueError):
            self.auto.recover(dict(self.request, confirm=True, expected_revision=preview['expected_revision']))

    def test_active_unknown_and_completed_never_replayed(self):
        for changes in (dict(state='evaluating'), dict(state='complete'), dict(pipeline_id='unknown')):
            original = copy.deepcopy(self.auto.plans[self.key]['items']['25000'])
            self.auto.plans[self.key]['items']['25000'].update(changes)
            with self.assertRaises(ValueError):
                self.auto.recover(dict(self.request, preview=True))
            self.auto.plans[self.key]['items']['25000'] = original
        self.adapter.associated = [dict(id='active-eval', state='running')]
        with self.assertRaises(ValueError):
            self.auto.recover(dict(self.request, preview=True))
        self.adapter.associated = [dict(id='done-eval', state='complete')]
        self.adapter.existing = 'done-eval'
        result = self.confirm()
        self.assertEqual(result['items']['25000']['state'], 'existing')
        self.assertEqual(result['items']['25000']['evaluation_id'], 'done-eval')
        self.assertFalse(self.pipeline.records)

    def test_unknown_pipeline_receipt_blocks_recovery(self):
        self.adapter.training_jobs = lambda: [dict(id='run009', category='additive_training',
            max_steps=40000, state='running', worker_alive=True, output='/run009')]
        self.pipeline.records = [dict(id='unknown-submission', state='interrupted',
            request=dict(evaluation=dict(checkpoint='/run009/step025000/checkpoint'))) ]
        with self.assertRaises(ValueError):
            self.auto.recover(dict(self.request, preview=True))


class AllocationTests(unittest.TestCase):
    def test_dual_uses_occupancy_ceiling(self):
        from benchmarks.b1k2026.evaluation.auto_evaluation import choose_sim
        small = dict(index=0, total_mb=49152, used_mb=20000)
        large = dict(index=1, total_mb=49152, used_mb=16384)
        self.assertEqual(choose_sim([small], set(), 10, True), (0, 2))
        self.assertEqual(choose_sim([small, large], set(), 10, True), (1, 2))
        self.assertEqual(choose_sim([small, large], {1}, 10, True), (0, 2))

    def test_adapter_keeps_dual_budget_and_allowed_inference_order(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from benchmarks.b1k2026.evaluation.auto_evaluation import B1K2026AutoAdapter
        adapter = B1K2026AutoAdapter(Path('/unused'), SimpleNamespace(snapshot=lambda: []),
            SimpleNamespace(snapshot=lambda: []), None)
        plan = dict(run='run009', config=dict(steps=[25000], scope='full', episodes=10,
                    seed=42, inference_gpus=[2, 3], require_dual_environment=True))
        job = dict(id='run009', worker_alive=True, gpus=[3])
        checkpoint = dict(optimizer_step=25000, tasks=[40], checkpoint_sha256='25k',
                          path='/run009/step025000/checkpoint', language_mode='task_description',
                          training_scope=dict(kind='full'))
        catalog = dict(gpus=[dict(index=i, total_mb=81920, used_mb=1000) for i in range(4)],
                       host='a100', source_dir='/source', python_path='/python')
        with patch('benchmarks.b1k2026.evaluation.auto_evaluation.local_gpus', return_value=[dict(index=0, total_mb=49152, used_mb=1000)]):
            request = adapter.request(plan, job, checkpoint, catalog, [])
        self.assertEqual(request['inference']['gpu_index'], 2)
        self.assertEqual(request['evaluation']['rollouts'], 5)
        self.assertEqual(request['evaluation']['environment_gpus'], [0, 0])
        self.assertEqual(request['evaluation']['instances'], [0, 1])
        self.assertEqual(request['evaluation']['seed'], 42)
        adapter.inference.snapshot = lambda: [dict(gpu_index=2, state='ready', port=5580)]
        with patch('benchmarks.b1k2026.evaluation.auto_evaluation.local_gpus', return_value=[dict(index=0, total_mb=49152, used_mb=1000)]):
            request = adapter.request(plan, job, checkpoint, catalog, [])
        self.assertEqual(request['inference']['gpu_index'], 2)

    def test_idle_training_gpu_priority_and_matching_service_reuse(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from benchmarks.b1k2026.evaluation.auto_evaluation import B1K2026AutoAdapter
        job = dict(id='run009', worker_alive=True, gpus=[3])
        adapter = B1K2026AutoAdapter(Path('/unused'), SimpleNamespace(snapshot=lambda: [job]),
            SimpleNamespace(snapshot=lambda: []), None)
        plan = dict(run='run009', config=dict(steps=[30000], scope='full', episodes=10,
                    seed=42, inference_gpus=[3, 2], require_dual_environment=True))
        checkpoint = dict(optimizer_step=30000, tasks=[40], checkpoint_sha256='30k',
                          path='/run009/step030000/checkpoint', language_mode='task_description',
                          training_scope=dict(kind='full'))
        catalog = dict(gpus=[dict(index=i, total_mb=81920, used_mb=1000) for i in range(4)],
                       host='a100', source_dir='/source', python_path='/python')
        service = dict(gpu_index=2, state='ready', port=5582, pid=11, start_ticks=22,
                       checkpoint='/radio', checkpoint_sha256='radio')
        adapter.inference.snapshot = lambda: [service]
        with patch('benchmarks.b1k2026.evaluation.auto_evaluation.local_gpus', return_value=[dict(index=1, total_mb=49152, used_mb=1000)]):
            # A different resident model does not exclude an explicitly allowed,
            # non-training card with ample measured memory.
            request = adapter.request(plan, job, checkpoint, catalog, [])
            self.assertEqual(request['inference']['gpu_index'], 2)
            catalog['gpus'][2]['used_mb'] = 74000
            request = adapter.request(plan, job, checkpoint, catalog, [])
            self.assertEqual(request['inference']['gpu_index'], 3)
            # An exact ready service takes precedence even on the training card.
            service.update(gpu_index=3, checkpoint=checkpoint['path'], checkpoint_sha256='30k',
                task_name='make_microwave_popcorn', language=dict(mode='task_description'),
                argv=['/python'], serve_spec=dict(source=dict(root='/source'),
                    session_isolation='connection-v1', max_envs_per_service=4,
                    native_diagnostics_capability='native-inference-diagnostics-v1'))
            request = adapter.request(plan, job, checkpoint, catalog, [])
            self.assertIsNone(request['inference'])
            self.assertEqual(request['evaluation']['policy_port'], 5582)
            # Unspecified inference GPU must also reuse the compatible model.
            plan['config'].pop('inference_gpus')
            request = adapter.request(plan, job, checkpoint, catalog, [])
            self.assertIsNone(request['inference'])
            # With a genuinely free alternate GPU, avoid serializing independent
            # evaluation behind a loading compatible service.
            service['state'] = 'loading'
            fallback = adapter.request(plan, job, checkpoint, catalog, [])
            self.assertEqual(fallback['inference']['gpu_index'], 0)
            self.assertNotEqual(fallback['inference']['port'], service['port'])
            service['state'] = 'ready'
            active = dict(id='consumer', state='running', gpus=[0],
                policy_identities=[dict(host='a100', port=5582)] * 3)
            fallback = adapter.request(plan, job, checkpoint, catalog, [active])
            self.assertEqual(fallback['inference']['gpu_index'], 0)
            self.assertNotEqual(fallback['inference']['port'], service['port'])
            active['policy_identities'].pop()
            request = adapter.request(plan, job, checkpoint, catalog, [active])
            self.assertIsNone(request['inference'])
            self.assertEqual(request['evaluation']['policy_endpoints'],
                             [dict(host='a100', port=5582)] * 2)
            plan['config']['inference_gpus'] = [3, 2]
            service['language']['mode'] = 'official_default'
            request = adapter.request(plan, job, checkpoint, catalog, [])
            self.assertIsNotNone(request['inference'])

    def test_http_recovery_uses_same_manager(self):
        import json
        import sys
        from urllib.request import Request, urlopen
        from types import SimpleNamespace
        scripts = str(Path(__file__).resolve().parents[1] / 'evaluation/scripts')
        sys.path.insert(0, scripts)
        import view_results as viewer
        calls = []
        class Handler(viewer.Handler):
            auto_evaluation = SimpleNamespace(recover=lambda request: calls.append(request) or dict(plan_id='same-plan'))
        server = viewer.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            request = dict(preview=True, plan_id='same-plan')
            req = Request(f'http://127.0.0.1:{server.server_port}/api/training/auto-evaluation/recover',
                          data=json.dumps(request).encode(), headers={'Content-Type': 'application/json'})
            with urlopen(req, timeout=5) as response:
                self.assertEqual(response.status, 202)
                self.assertEqual(json.load(response)['plan_id'], 'same-plan')
            self.assertEqual(calls, [request])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
