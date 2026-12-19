import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from workbench.experiments.submissions import (
    SubmissionPending,
    SubmissionRegister,
    SubmissionRejected,
    submission_path,
)


class SubmissionRegisterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = submission_path(self.temp.name)
        self.store = SubmissionRegister(self.path)
        self.payload = dict(run="Output/B1k2026/v0/v04/train021", device="a100")
        self.key = "b1k2026:train021"

    def fail_if_called(self):
        self.fail("the native dispatch callback must not run")

    def test_read_only_when_store_absent(self):
        self.assertEqual(self.store.list_records(), [])
        self.assertIsNone(self.store.lookup("training", self.key, self.payload))
        self.assertFalse(self.path.parent.exists())

    def test_train_dispatch_observes_durable_pending_intent_then_replays_native_receipt(self):
        def launch():
            independent_connection = SubmissionRegister(self.path)
            intent, = independent_connection.list_records()
            self.assertEqual(intent["context"], dict(run=self.payload["run"], benchmark="b1k2026"))
            self.assertEqual(intent["state"], "dispatching")
            self.assertIsNone(intent["native"])
            self.assertNotIn("receipt", intent)
            return dict(job_id="n17/train021", run_id=self.payload["run"], state="queued", private_test="not in catalog")

        receipt = self.store.submit("training", self.key, self.payload, launch,
                                    context=dict(run=self.payload["run"], benchmark="b1k2026"))
        fresh = SubmissionRegister(self.path)
        self.assertEqual(fresh.lookup("training", self.key, dict(reversed(list(self.payload.items())))), receipt)
        self.assertEqual(fresh.submit("training", self.key, self.payload, self.fail_if_called), receipt)
        item, = fresh.list_records(kind="training", limit=1)
        self.assertEqual(item["state"], "submitted")
        self.assertEqual(item["native"], dict(job_id="n17/train021", run_id=self.payload["run"]))
        self.assertNotIn("private_test", json.dumps(item))
        self.assertEqual(fresh.describe(item["registration_id"]), item)
        self.assertIsNone(fresh.describe("0" * 64))
        with self.assertRaises(ValueError):
            fresh.describe("../invalid")
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        with self.assertRaisesRegex(ValueError, "不同"):
            self.store.submit("training", self.key, dict(self.payload, device="local"), self.fail_if_called)

    def test_parallel_native_attempt_cannot_be_repeated_across_clients_or_new_token(self):
        entered, release = threading.Event(), threading.Event()
        replies = []

        def launch():
            entered.set()
            if not release.wait(5):
                raise AssertionError("timed out waiting for concurrent lookup")
            return {"job": {"id": "1849bcd192cd"}, "status": "queued"}

        def first_client():
            try:
                replies.append(SubmissionRegister(self.path).submit("evaluation", "client.same", self.payload, launch))
            except BaseException as error:
                replies.append(error)

        thread = threading.Thread(target=first_client)
        thread.start()
        try:
            self.assertTrue(entered.wait(5))
            for key in ("client.same", "client.retry.with.new.token"):
                with self.assertRaises(SubmissionPending):
                    self.store.submit("evaluation", key, self.payload, self.fail_if_called)
            # Independently scoped payload is not serialized behind the first.
            other = self.store.submit("evaluation", "independent", dict(self.payload, device="local"),
                                      lambda: {"id": "other-native"})
            self.assertEqual(other["id"], "other-native")
        finally:
            release.set()
            thread.join(5)
        self.assertEqual(replies, [{"job": {"id": "1849bcd192cd"}, "status": "queued"}])

    def test_known_pre_dispatch_validation_can_be_corrected_with_same_static_run_key(self):
        def blocked():
            raise SubmissionRejected("预检失败，配置可更正")

        with self.assertRaises(SubmissionRejected):
            self.store.submit("training", self.key, self.payload, blocked)
        item, = self.store.list_records()
        self.assertEqual(item["state"], "rejected")
        self.assertEqual(item["error_code"], "pre_dispatch_rejected")
        fixed = dict(self.payload, corrected=True)
        self.assertIsNone(self.store.lookup("training", self.key, fixed))
        self.assertEqual(self.store.submit("training", self.key, fixed, lambda: {"id": "native"}), {"id": "native"})
        self.assertEqual(self.store.list_records()[0]["registration_id"], item["registration_id"])

    def test_uncertain_remote_error_remains_fenced_until_authoritatively_reconciled(self):
        def lost_response():
            raise OSError("possible remote creation; private detail")
        with self.assertRaises(SubmissionPending) as err:
            self.store.submit("evaluation", "pipeline.2", self.payload, lost_response,
                              context={"entrypoint": "pipeline"})
        fresh = SubmissionRegister(self.path)
        item, = fresh.list_records()
        self.assertEqual(item["registration_id"], err.exception.registration_id)
        self.assertEqual(item["state"], "submission_unknown")
        self.assertNotIn("private detail", json.dumps(item))
        with self.assertRaises(SubmissionPending):
            fresh.lookup("evaluation", "pipeline.2", self.payload)
        with self.assertRaises(ValueError):
            fresh.reconcile("evaluation", "pipeline.other", self.payload, {"id": "different"})
        with self.assertRaises(ValueError):
            fresh.reconcile("evaluation", "pipeline.2", dict(self.payload, device="different"), {"id": "different"})
        result = fresh.reconcile("evaluation", "pipeline.2", self.payload,
                                 {"receipt_identity": "native.eval.2"},
                                 native_identity=lambda row: {"evaluation_id": row["receipt_identity"]})
        self.assertEqual(fresh.lookup("evaluation", "pipeline.2", self.payload), result)
        self.assertEqual(fresh.list_records()[0]["native"], {"evaluation_id": "native.eval.2"})
        self.assertEqual(fresh.submit("evaluation", "new-intent", self.payload, lambda: {"id": "valid-rerun"})["id"],
                         "valid-rerun")

    def test_worker_crash_leaves_prior_committed_dispatch_intent(self):
        class SimulatedCrash(BaseException):
            pass

        def stopped():
            raise SimulatedCrash

        with self.assertRaises(SimulatedCrash):
            self.store.submit("evaluation", "crash", self.payload, stopped)
        self.assertEqual(SubmissionRegister(self.path).list_records()[0]["state"], "dispatching")
        with self.assertRaises(SubmissionPending):
            SubmissionRegister(self.path).submit("evaluation", "crash", self.payload, self.fail_if_called)

    def test_actual_process_exit_does_not_lose_dispatch_fence(self):
        code = """import json, os, sys
from workbench.experiments.submissions import SubmissionRegister
path, payload = sys.argv[1:]
SubmissionRegister(path).submit("evaluation", "abrupt-exit", json.loads(payload), lambda: os._exit(73))
"""
        root = Path(__file__).resolve().parents[1]
        done = subprocess.run([sys.executable, "-c", code, str(self.path), json.dumps(self.payload)],
                              cwd=root, capture_output=True, timeout=15)
        self.assertEqual(done.returncode, 73, done.stderr.decode())
        item, = self.store.list_records(kind="evaluation")
        self.assertEqual(item["state"], "dispatching")
        with self.assertRaises(SubmissionPending):
            self.store.submit("evaluation", "abrupt-exit", self.payload, self.fail_if_called)

    def test_storage_failure_prevents_any_native_dispatch(self):
        self.path.parent.mkdir(parents=True)
        self.path.mkdir()
        with self.assertRaisesRegex(OSError, "不是普通文件"):
            self.store.submit("evaluation", "broken", self.payload, self.fail_if_called)

    def test_missing_real_native_identity_does_not_invent_a_job(self):
        with self.assertRaises(SubmissionPending):
            self.store.submit("evaluation", "lost", self.payload, lambda: {"status": "ok", "id": "unknown"})
        item, = self.store.list_records()
        self.assertEqual(item["error_code"], "native_receipt_unconfirmed")
        self.assertIsNone(item["native"])


if __name__ == "__main__":
    unittest.main()

