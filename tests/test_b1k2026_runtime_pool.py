import unittest
from dataclasses import replace
from threading import Thread

from benchmarks.b1k2026.simulation.runtime_pool import (
    CleanUnit, ColdWorkerRequired, RuntimeCleanupError, RuntimeKey, RuntimePool, UnitRef, WarmRestoreError,
)


KEY = RuntimeKey("1"*40, "2"*40, "3"*64, "4"*64,
                 "GPU-12345678-1234-1234-1234-123456789abc")
GOOD = CleanUnit(True, True, True, True, True)


class FakeBackend:
    def __init__(self):
        self.calls = []
        self.next_runtime = 0
        self.live = None
        self.scene = None
        self.open_failures = []
        self.stop_fail = False
        self.start_fail = False
        self.finish_fail = False
        self.clean = GOOD

    def start_runtime(self, key):
        assert self.live is None
        if self.start_fail:
            raise RuntimeError("startup uncertain")
        self.next_runtime += 1
        self.live = self.next_runtime
        self.calls.append(("start", self.live, key))
        return self.live

    def open_scene(self, runtime, unit):
        assert self.live == runtime and self.scene is None
        self.calls.append(("open", runtime, unit.unit_id))
        self.scene = {"runtime": runtime, "initial": unit.receipt_sha256, "history": []}
        if self.open_failures:
            raise self.open_failures.pop(0)
        return self.scene

    def finish_scene(self, runtime, scene, unit):
        assert self.live == runtime and self.scene is scene
        self.calls.append(("finish", runtime, unit.unit_id))
        if self.finish_fail:
            raise RuntimeError("writer close failed")
        self.scene = None
        return self.clean

    def stop_runtime(self, runtime):
        assert self.live == runtime
        self.calls.append(("stop", runtime))
        if self.stop_fail:
            raise OSError("failed to stop")
        self.live = self.scene = None


class RuntimePoolTest(unittest.TestCase):
    def setUp(self):
        self.backend = FakeBackend()
        self.now = 0
        self.pool = RuntimePool(self.backend, job_id="registered-job", ttl_seconds=10,
                                clock=lambda: self.now)
        self.addCleanup(self.pool.close)

    def unit(self, unit="first", attempt=1, receipt="5"*64):
        return UnitRef("registered-job", unit, attempt, receipt)

    def test_batch_reuses_runtime_without_old_scene_or_data(self):
        with self.pool.acquire(KEY, self.unit()) as first:
            self.assertEqual(first.startup, "cold")
            first.scene["history"].append("prior-unit-output")
        with self.pool.acquire(KEY, self.unit("second", receipt="6"*64)) as second:
            self.assertEqual(second.startup, "warm")
            self.assertEqual(second.scene, {"runtime": 1, "initial": "6"*64, "history": []})
        self.assertIsNone(self.backend.scene)
        self.assertEqual([s[0] for s in self.backend.calls],
                         ["start", "open", "finish", "open", "finish"])

    def test_different_identity_stops_and_requires_fresh_worker(self):
        for key_field, value in (("worker_revision", "7"*40), ("behavior_revision", "8"*40),
                                 ("asset_manifest_sha256", "9"*64), ("runtime_profile_sha256", "a"*64),
                                 ("gpu_uuid", "GPU-abcdef12-1234-1234-1234-123456789abc")):
            with self.subTest(key_field):
                fresh = RuntimePool(FakeBackend(), job_id="registered-job", ttl_seconds=10)
                with fresh:
                    with fresh.acquire(KEY, self.unit()) as first:
                        self.assertEqual(first.scene["runtime"], 1)
                    with self.assertRaises(ColdWorkerRequired):
                        with fresh.acquire(replace(KEY, **{key_field: value}), self.unit("second")):
                            self.fail("changed identity must not reload Kit")
                    self.assertIsNone(fresh._backend.live)

    def test_ttl_reap_at_boundary_and_automatic_acquire(self):
        with self.pool.acquire(KEY, self.unit()):
            self.assertRaises(RuntimeError, self.pool.reap_idle)
        self.now = 9
        self.assertFalse(self.pool.reap_idle())
        self.now = 10
        self.assertTrue(self.pool.reap_idle())
        with self.assertRaises(ColdWorkerRequired):
            with self.pool.acquire(KEY, self.unit("second")):
                self.fail("expired native process is never reopened")
        self.assertEqual(self.backend.next_runtime, 1)
        with RuntimePool(FakeBackend(),job_id="registered-job",ttl_seconds=10,clock=lambda: self.now) as pool:
            with pool.acquire(KEY,self.unit()):
                pass
            self.now=20
            with self.assertRaises(ColdWorkerRequired):
                with pool.acquire(KEY,self.unit("second")):
                    self.fail("acquire automatically checks expiry")

    def test_default_cold_and_missing_or_inexact_clean_proof(self):
        with RuntimePool(self.backend, job_id="registered-job") as cold:
            with cold.acquire(KEY, self.unit()):
                pass
            self.assertIsNone(self.backend.live)
        receipts = [None, {"scene_state_reset_or_unloaded": True}]
        for name in GOOD.__dataclass_fields__:
            receipts.append(replace(GOOD, **{name: False}))
        receipts.append(replace(GOOD, writers_closed=1))
        for receipt in receipts:
            backend = FakeBackend()
            backend.clean = receipt
            with RuntimePool(backend,job_id="registered-job",ttl_seconds=10) as fresh:
                with fresh.acquire(KEY,self.unit()):
                    pass
                self.assertIsNone(backend.live)
                with self.assertRaises(ColdWorkerRequired):
                    with fresh.acquire(KEY,self.unit("second")):
                        self.fail("non-clean receipt must close the worker")

    def test_cold_open_failure_and_warm_cancellation_do_not_replay(self):
        self.backend.open_failures.append(RuntimeError("first cold"))
        with self.assertRaisesRegex(RuntimeError,"first cold"):
            with self.pool.acquire(KEY,self.unit()):
                self.fail("failed cold restore never hands out the scene")
        self.assertEqual(self.backend.next_runtime,1)
        self.assertIsNone(self.backend.live)
        backend=FakeBackend()
        with RuntimePool(backend,job_id="registered-job",ttl_seconds=10) as fresh:
            with fresh.acquire(KEY,self.unit()):
                pass
            backend.open_failures.append(KeyboardInterrupt("paused"))
            with self.assertRaises(KeyboardInterrupt):
                with fresh.acquire(KEY,self.unit("cancelled")):
                    self.fail("paused restore must not hand out a scene")
            self.assertEqual(backend.next_runtime,1)
            self.assertIsNone(backend.live)

    def test_stale_warm_scene_requires_new_process_before_client(self):
        with self.pool.acquire(KEY,self.unit()):
            pass
        self.backend.open_failures.append(WarmRestoreError("stale scene"))
        with self.assertRaises(ColdWorkerRequired):
            with self.pool.acquire(KEY,self.unit("second")):
                self.fail("Kit globals are not proven restartable")
        self.assertEqual([op for op,*_ in self.backend.calls],["start","open","finish","open","stop"])
        self.assertEqual(self.backend.next_runtime,1)

    def test_permanent_warm_restore_failure_never_retries_cold(self):
        with self.pool.acquire(KEY, self.unit()):
            pass
        self.backend.open_failures.append(ValueError("certificate mismatch"))
        with self.assertRaisesRegex(ValueError, "certificate mismatch"):
            with self.pool.acquire(KEY, self.unit("second")):
                self.fail("certificate failure is not retryable")
        self.assertEqual(self.backend.next_runtime, 1)
        self.assertIsNone(self.backend.live)

    def test_body_error_never_replays_or_leaks_and_finalizer_error_unloads(self):
        with self.assertRaisesRegex(ValueError,"experiment failed"):
            with self.pool.acquire(KEY,self.unit()):
                raise ValueError("experiment failed")
        self.assertIsNone(self.backend.live)
        self.assertEqual(self.backend.next_runtime,1)
        backend=FakeBackend()
        backend.finish_fail=True
        with RuntimePool(backend,job_id="registered-job",ttl_seconds=10) as fresh:
            with self.assertRaisesRegex(RuntimeError,"writer close"):
                with fresh.acquire(KEY,self.unit("other")):
                    pass
            self.assertIsNone(backend.live)

    def test_shutdown_failure_quarantines_worker_no_extra_start(self):
        with self.pool.acquire(KEY, self.unit()):
            pass
        self.backend.stop_fail = True
        self.backend.open_failures.append(WarmRestoreError("stale"))
        with self.assertRaises(RuntimeCleanupError):
            with self.pool.acquire(KEY, self.unit("bad")):
                self.fail("cleanup failure should not reopen")
        self.assertEqual(self.backend.next_runtime, 1)
        with self.assertRaises(RuntimeCleanupError):
            with self.pool.acquire(KEY, self.unit("retry")):
                self.fail("worker must be discarded")

    def test_failed_start_quarantines_unknown_process_state(self):
        self.backend.start_fail = True
        with self.assertRaisesRegex(RuntimeError, "startup uncertain"):
            with self.pool.acquire(KEY, self.unit()):
                self.fail("native runtime never came up")
        self.backend.start_fail = False
        with self.assertRaises(RuntimeCleanupError):
            with self.pool.acquire(KEY, self.unit("retry")):
                self.fail("must use new process")

    def test_reject_cross_job_duplicate_attempt_and_nested_lease(self):
        with self.assertRaises(ValueError):
            with self.pool.acquire(KEY, replace(self.unit(), job_id="other")):
                self.fail("cross-job leak")
        with self.pool.acquire(KEY, self.unit()):
            with self.assertRaises(RuntimeError):
                with self.pool.acquire(KEY, self.unit("nested")):
                    self.fail("concurrent active lease")
        with self.assertRaises(ValueError):
            with self.pool.acquire(KEY, self.unit(receipt="c"*64)):
                self.fail("receipt mutation is not a new attempt")
        with self.pool.acquire(KEY, self.unit(attempt=2)) as second:
            self.assertEqual(second.startup, "warm")

    def test_cross_thread_rejected_and_close_idempotent(self):
        errors = []
        def foreign():
            try:
                with self.pool.acquire(KEY, self.unit()):
                    self.fail("Kit was accessed from a foreign thread")
            except RuntimeError as exc:
                errors.append(str(exc))
        worker = Thread(target=foreign)
        worker.start()
        worker.join()
        self.assertEqual(len(errors), 1)
        self.assertFalse(self.backend.calls)
        with self.pool.acquire(KEY, self.unit()):
            pass
        self.pool.close()
        self.pool.close()
        self.assertIsNone(self.backend.live)
        self.assertEqual(sum(item[0]=="stop" for item in self.backend.calls), 1)
