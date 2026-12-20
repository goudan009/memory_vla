"""Registration at the 8765 benchmark entry point, outside remote runtimes."""
import re
from uuid import uuid4

from workbench.experiments.submissions import (
    PreDispatchResourceWait, SubmissionRegister, SubmissionRejected, submission_path,
)
from workbench.jobs.benchmarks import BenchmarkManager


class RegisteredBenchmarkManager(BenchmarkManager):
    def start(self, request, *, submission_key=None, expected_fingerprint=None):
        register = SubmissionRegister(submission_path(self.root))
        internal = isinstance(submission_key, str) and submission_key.startswith("resource-wait:")
        if internal != (expected_fingerprint is not None):
            raise ValueError("保留的诊断队列登记编号")
        key = 'benchmark:' + (submission_key if submission_key is not None else uuid4().hex)
        intent = ({"native_request": request, "fingerprint": expected_fingerprint}
                  if internal else request)
        receipt = register.lookup('benchmark', key, intent)
        if receipt is not None:
            return receipt
        try:
            plan = self.prepare(request)
        except PreDispatchResourceWait:
            raise
        except (ValueError, OSError) as error:
            if internal:
                raise SubmissionRejected("冻结诊断未通过原生提交前校验") from error
            raise
        if expected_fingerprint is not None and self.benchmark_plan_fingerprint(plan) != expected_fingerprint:
            raise SubmissionRejected('诊断源码、协议或场景已改变，队列需重新核验')
        if not plan['ready']:
            raise PreDispatchResourceWait('所选 GPU 可用显存不足，未提交作业')
        kind = plan['config']['kind']
        scope = 'libero' if kind.startswith('libero') else 'b1k2026' if kind.startswith(('b1k2026_', 'n17_')) else 'b1k'
        def launch():
            native = super(RegisteredBenchmarkManager, self).start
            if expected_fingerprint is None:
                return native(request)
            return native(request, expected_fingerprint=expected_fingerprint)

        context = {'benchmark': scope, 'operation': kind}
        if internal:
            spec = plan["stages"][0]["spec"]
            context.update(resource_queue_id=submission_key.removeprefix("resource-wait:"),
                           plan_fingerprint=expected_fingerprint, gpu_uuid=spec["gpu_uuid"])
        return register.submit(
            'benchmark', key, intent, launch, context=context,
            native_identity=lambda value: {'id': value['job']['id']})

    @staticmethod
    def _validate_waitable(request):
        # Only a registered mode with a tested typed, pre-dispatch admission
        # may opt in. Other diagnostic modes keep their existing routes.
        if (not isinstance(request, dict)
                or request.get("kind") != "b1k2026_stage_restore"
                or request.get("mode") != "task40_load_readback_v1"
                or request.get("phase") != "mass_only"
                or request.get("allow_a3_concurrency") is not True):
            raise ValueError("该原生诊断还没有可核验的持久资源等待协议")
        return request

    def _waiting_store(self):
        from workbench.jobs.resource_wait_queue import ResourceWaitQueue
        return ResourceWaitQueue(submission_path(self.root))

    def _preview_waiting(self, request):
        from benchmarks.b1k2026.simulation.restore_workbench import prepare
        plan = prepare(self, self._validate_waitable(request), identity_only=True)
        fingerprint = self.benchmark_plan_fingerprint(plan)
        with self.lock:
            try:
                if not plan["ready"]:
                    raise PreDispatchResourceWait("所选 GPU 可用显存不足，已核原始配对")
                self._gpu_launch_admission(plan, self.snapshot()["jobs"])
                ready, reason = True, None
            except PreDispatchResourceWait as error:
                ready, reason = False, str(error)
        return {"ok": True, "status": "preview", "preview_sha256": fingerprint,
                "ready": ready, "wait_reason": reason, "native_preview": plan}

    def queue_action(self, message):
        action = message.get("action")
        fields = {
            "preview": {"action", "request"},
            "enqueue": {"action", "request", "request_id", "preview_sha256"},
            "detail": {"action", "request_id"},
            "cancel": {"action", "request_id"},
            "list": {"action", "limit"},
        }
        if not isinstance(action, str) or action not in fields or set(message) != fields[action]:
            raise ValueError("invalid native diagnostic queue operation")
        if action == "preview":
            return self._preview_waiting(message["request"])
        store = self._waiting_store()
        if action == "enqueue":
            request = self._validate_waitable(message["request"])
            request_id, fingerprint = message["request_id"], message["preview_sha256"]
            prior = store.get(request_id)
            if prior is not None:
                # Dedup before repeating volatile hardware and current source checks.
                return {"ok": True, "queue": store.enqueue(request_id, request, fingerprint)}
            if self._preview_waiting(request)["preview_sha256"] != fingerprint:
                raise ValueError("native diagnostic source or request changed; preview again")
            return {"ok": True, "queue": store.enqueue(request_id, request, fingerprint)}
        if action == "list":
            limit = message["limit"]
            if type(limit) is not int or not 1 <= limit <= 50:
                raise ValueError("native diagnostic queue limit must be 1..50")
            return {"ok": True, "items": store.list(limit=limit)}
        request_id = message["request_id"]
        if action == "detail":
            row = store.get(request_id)
        else:
            row = store.cancel(request_id)
        if row is None:
            raise ValueError("native diagnostic queue ID not found")
        return {"ok": True, "queue": row}

    def service_waiting(self, resource_lock, active_local_evaluations):
        from workbench.jobs.resource_wait_queue import ResourceQueueRejected
        from workbench.maintenance import MaintenanceBusy, maintenance_guard

        def submit(item):
            request = self._validate_waitable(item["request"])
            try:
                with maintenance_guard(self.root), resource_lock:
                    for row in active_local_evaluations():
                        if row.get("state") in ("queued", "starting", "running", "stopping"):
                            gpus = row.get("gpus")
                            if not gpus or str(request["gpu"]) in {str(gpu) for gpu in gpus}:
                                raise PreDispatchResourceWait("正式评估保留本卡，诊断继续等待",
                                                              reason="formal_evaluation_reserved")
                    # Reuse the ordinary native launch and its independent ledger.
                    # The same queue ID is the original identity, never a retry ID.
                    accepted = self.start(request, submission_key="resource-wait:" + item["request_id"],
                                          expected_fingerprint=item["fingerprint"])
                    job = accepted.get("job") or {}
                    job_id = job.get("id")
                    if not isinstance(job_id, str) or not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}", job_id):
                        raise RuntimeError("diagnostic launch receipt missing exact native job ID")
                    return job_id
            except MaintenanceBusy as error:
                raise PreDispatchResourceWait("工作台正在维护，诊断继续等待", reason="maintenance") from error
            except PreDispatchResourceWait:
                raise
            except SubmissionRejected as error:
                raise ResourceQueueRejected(str(error)) from error

        return self._waiting_store().tick(submit, limit=8)
