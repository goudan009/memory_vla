"""Server-owned, idempotent inference -> evaluation submission.

A browser disconnect does not interrupt submission. After a workbench restart,
unfinished submissions are marked interrupted, never replayed automatically.
"""
import copy
import hashlib
import json
import re
import shlex
from pathlib import Path
import threading
import time
import traceback


ACTIVE = frozenset(("queued", "starting", "loading", "initializing"))


def _safe_sim_rejection(job):
    # Native launcher rejects this before creating an evaluation or worker.
    return (job.get("state") == "failed" and job.get("error_phase") == "evaluation_start"
            and job.get("error_type") == "ValueError" and not job.get("evaluation_id")
            and job.get("message") == "该 GPU 已有工作台评估，请选择另一张 GPU 或等待结束")


def _confirmed_unstarted_native_worker(job):
    """A local execve E2BIG never entered the evaluator; don't pin its policy.

    Deliberately distinct from submission/retry eligibility. An ambiguous RPC,
    a failure after Popen, and an error in another launcher remain protected.
    """
    if (job.get("benchmark") != "b1k2026" or (job.get("request") or {}).get("device") != "local"
            or job.get("state") != "failed" or job.get("error_phase") != "evaluation_start"
            or job.get("error_type") != "OSError" or job.get("evaluation_id") or job.get("receipt")):
        return False
    trace = job.get("error_traceback") or ""
    return (bool(re.fullmatch(r"\[Errno 7\] Argument list too long: '[^'\n]+/bin/python(?:3(?:\.\d+)?)?'", job.get("message") or ""))
            and bool(re.search(r'/groot_web_launch\.py", line \d+, in \w+\n\s+process = subprocess\.Popen\(prepared\[', trace))
            and "/subprocess.py" in trace and "in _execute_child" in trace)


class EvaluationPipeline:
    def __init__(self, directory, resource_lock, inference_for, evaluation_for, sync_native,
                 *, timeout=1800, interval=3, submission_register=None):
        self.directory = directory
        self.resource_lock = resource_lock
        self.inference_for = inference_for
        self.evaluation_for = evaluation_for
        self.sync_native = sync_native
        self.submission_register = submission_register
        self.timeout, self.interval = timeout, interval
        self.lock = threading.RLock()
        self.records = {}
        self.release_event = threading.Event()
        self.release_thread = None
        self.reaper_health = {"state":"not_started","checks":{},"decisions":{}}
        if directory.exists():
            for path in directory.glob("*.json"):
                try:
                    job = json.loads(path.read_text())
                    if job["id"] != path.stem:
                        continue
                    self.records[job["id"]] = job
                    if job["state"] in ACTIVE:
                        self._update(job["id"], state="interrupted",
                                     message="工作台重启，提交状态待核对；不会自动重复启动")
                except (OSError, ValueError, KeyError):
                    continue

    def _save(self, job):
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / (job["id"] + ".json")
        tmp = path.with_suffix(".pending")
        tmp.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def _update(self, key, **values):
        with self.lock:
            job = self.records[key]
            if values.get("state") in ACTIVE or values.get("state") == "submitted":
                values["stage"] = values["state"]
            job.update(values, updated_at=time.strftime("%Y-%m-%d %H:%M:%S"))
            self._save(job)

    @staticmethod
    def _validate(request):
        if not isinstance(request, dict) or set(request) != {"id", "benchmark", "device", "inference_device", "inference", "evaluation"}:
            raise ValueError("统一启动参数不正确")
        key = request["id"]
        if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{12,80}", key):
            raise ValueError("提交标识不正确")
        if request["benchmark"] not in ("b1k", "b1k2026"):
            raise ValueError("当前 Benchmark 不支持统一启动")
        evaluation, inference = request["evaluation"], request["inference"]
        if not isinstance(evaluation, dict) or any(evaluation.get(k) for k in ("resume_from", "task40_collect", "task40_forward", "task40_restore")):
            raise ValueError("统一启动只用于新建正式或调试评估")
        if request["benchmark"] == "b1k2026":
            if evaluation.get("benchmark") != "b1k2026" or evaluation.get("use_existing_policy") is not True:
                raise ValueError("N1.7 评估协议不正确")
            if request["device"] not in ("local", "a6000"):
                raise ValueError("N1.7 评估须使用已验证的 local 或 a6000 环境")
        if inference is not None:
            if not isinstance(inference, dict) or inference.get("task40_diagnostics"):
                raise ValueError("请使用普通推理服务")
            if type(inference.get("port")) is not int or inference["port"] != evaluation.get("policy_port"):
                raise ValueError("推理与评估端口不一致")
            if not inference.get("checkpoint"):
                raise ValueError("请选择模型权重")
            if request["benchmark"] == "b1k2026":
                if inference.get("task") != evaluation.get("task"):
                    raise ValueError("推理与评估任务不一致")
        if not evaluation.get("policy_host") or type(evaluation.get("policy_port")) is not int:
            raise ValueError("请选择明确的推理服务")
        return key

    def submit(self, request):
        key = self._validate(request)
        request = copy.deepcopy(request)
        with self.lock:
            old = self.records.get(key)
            if old:
                if old["request"] != request:
                    raise ValueError("提交标识已用于其他配置")
                if old.get("state") == "deleted":
                    raise ValueError("启动记录已删除，请使用新的提交标识")
                if self.submission_register is not None:
                    from workbench.jobs.evaluation_registration import reconcile_pipeline
                    reconcile_pipeline(self.submission_register, request, old)
                return copy.deepcopy(old)
            # Uncertain receipts are not safe to replay under a new ID.
            # Only an exact equivalent request is held; unrelated work proceeds.
            for job in self.records.values():
                uncertain=(job["state"]=="interrupted" or
                    (job["state"]=="failed" and job.get("error_phase") in ("inference_start","evaluation_start","evaluation_receipt")
                     and not _safe_sim_rejection(job)))
                if (job["state"] in ACTIVE or uncertain) and all(
                        job["request"].get(k) == v for k,v in request.items() if k!="id"):
                    return copy.deepcopy(job)
            job = dict(id=key, kind="evaluation_pipeline", benchmark=request["benchmark"],
                       state="queued", message="等待配置检查", request=request,
                       started_at=time.strftime("%Y-%m-%d %H:%M:%S"))
            def enqueue():
                self._save(job)
                self.records[key] = job
                threading.Thread(target=self._run, args=(key, request), daemon=True).start()
                return copy.deepcopy(job)
            if self.submission_register is not None:
                from workbench.jobs.evaluation_registration import register_pipeline
                return register_pipeline(self.submission_register, request, enqueue)
            return enqueue()

    def snapshot(self, benchmark):
        with self.lock:
            return [copy.deepcopy(j) for j in reversed(list(self.records.values()))
                    if j["benchmark"] == benchmark and j["state"] != "deleted"]

    def delete(self, request):
        """Delete a terminal startup receipt, retaining an idempotency tombstone.

        This never stops a process or removes evaluation/checkpoint artifacts.
        """
        allowed = {"id", "benchmark", "preview", "confirm", "expected_revision"}
        if not isinstance(request, dict) or set(request) - allowed:
            raise ValueError("启动记录删除参数不正确")
        key, benchmark = request.get("id"), request.get("benchmark")
        if not isinstance(key, str) or benchmark not in ("b1k", "b1k2026"):
            raise ValueError("请选择明确的启动记录与 Benchmark")
        if type(request.get("preview", False)) is not bool or type(request.get("confirm", False)) is not bool:
            raise ValueError("删除预览与确认必须是开关")
        with self.lock:
            job = self.records.get(key)
            if not job or job["benchmark"] != benchmark:
                raise ValueError("找不到该 Benchmark 的启动记录")
            if job["state"] not in ("failed", "interrupted") or job.get("evaluation_id"):
                raise ValueError("仅可删除失败或中断且未登记评估编号的启动记录")
            revision = hashlib.sha256(json.dumps(job, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if request.get("preview") is True:
                return dict(id=key, benchmark=benchmark, state=job["state"], expected_revision=revision,
                            message="仅删除此启动记录，保留推理服务、权重及评估结果")
            if request.get("confirm") is not True or request.get("expected_revision") != revision:
                raise ValueError("启动记录已变化或尚未确认，请重新预览删除")
            deleted = dict(job, state="deleted", previous_state=job["state"],
                           deleted_at=time.strftime("%Y-%m-%d %H:%M:%S"))
            self._save(deleted)
            self.records[key] = deleted
            return dict(id=key, benchmark=benchmark, deleted=True, message="启动记录已删除")

    def _run(self, key, request):
        inference, evaluation = request["inference"], request["evaluation"]
        benchmark = request["benchmark"]
        phase = "configuration"
        try:
            self._update(key, state="starting", message="检查配置与资源")
            manager = self.evaluation_for(request["device"], benchmark)
            if inference is not None:
                # Combined launch is evaluation-owned, regardless of old client defaults.
                # Existing explicit manual services can still be selected via inference=None.
                if benchmark == "b1k2026":
                    inference = dict(inference, lifecycle="temporary")
                method_family = inference.get("method_family")
                policy_manager = (
                    self.inference_for(
                        request["inference_device"], benchmark, method_family
                    )
                    if method_family
                    else self.inference_for(request["inference_device"], benchmark)
                )
                if evaluation["policy_host"] != policy_manager.bind_host:
                    raise ValueError("推理主机与评估配置不一致")
                if (benchmark == "b1k2026" and request["inference_device"] == "a100"
                        and not getattr(policy_manager,"auto_source_sync",False)):
                    self._update(key, message="同步已登记的 N1.7 源码")
                    phase = "source_sync"
                    self.sync_native()
                phase = "inference_start"
                with self.resource_lock:
                    if benchmark == "b1k2026" and hasattr(policy_manager, "start_for_evaluation"):
                        # Validate the binding inside the one authoritative start.
                        started = policy_manager.start_for_evaluation(dict(request=inference, evaluation=evaluation))
                    else:
                        # Preserve legacy adapters and their existing preflight.
                        prepared = policy_manager.prepare(inference)
                        if benchmark == "b1k2026":
                            spec = prepared["serve_spec"]
                            if spec["task_name"] != evaluation["task"] or spec["method"] != evaluation.get("model_role"):
                                raise ValueError("预检返回的模型或任务身份不匹配")
                            if spec.get("language", {}).get("mode") != evaluation.get("language_mode"):
                                raise ValueError("预检返回的指令模式不匹配")
                            if evaluation.get("checkpoint_sha256") and spec["checkpoint_sha256"] != evaluation["checkpoint_sha256"]:
                                raise ValueError("权重 SHA256 已变化")
                        started = policy_manager.start(inference)
                self._update(key, state="loading", message="加载模型，等待推理就绪",
                             service=dict(host=started.get("host", policy_manager.bind_host), port=started["port"],
                                          pid=started["pid"], start_ticks=started.get("start_ticks"),
                                          checkpoint=started.get("checkpoint"),
                                          owned=bool(started.get("evaluation_owned") and not started.get("reused"))))
                phase = "inference_snapshot"
                deadline = time.monotonic() + self.timeout
                while time.monotonic() < deadline:
                    snapshot = policy_manager.snapshot()
                    rows = snapshot.get("jobs") if isinstance(snapshot, dict) else snapshot
                    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                        raise ValueError("推理状态返回格式无效，无法确认服务身份")
                    match = next((j for j in rows if j.get("pid") == started["pid"]
                                  and j.get("port") == started["port"]
                                  and j.get("start_ticks") == started.get("start_ticks")), None)
                    if match and match.get("state") == "ready":
                        break
                    if match and match.get("state") in ("failed", "stopped", "stopping"):
                        raise ValueError("推理服务未能就绪，请查看对应服务日志")
                    time.sleep(self.interval)
                else:
                    raise ValueError("推理服务等待超时；未启动评估，请检查服务状态")
            self._update(key, state="initializing", message="检查评估配置并提交",
                         evaluation_start_attempted=False)
            with self.resource_lock:
                phase = "evaluation_prepare"
                manager.prepare(evaluation)
                phase = "evaluation_start"
                # Persist the dispatch boundary before the native call. A restart
                # before this point cannot have created a native evaluation.
                self._update(key, evaluation_start_attempted=True)
                receipt = manager.start(evaluation)
                phase = "evaluation_receipt"
                if not isinstance(receipt,dict):
                    raise ValueError("评估提交结果未知：无有效回执，禁止重复提交")
                nested=receipt.get("job") or {}
                identity=receipt.get("id") or (nested.get("id") if isinstance(nested,dict) else None)
                if not isinstance(identity,str) or not identity.strip() or identity=="unknown" or receipt.get("error") or receipt.get("ok") is False:
                    raise ValueError("评估提交结果未知：缺少真实作业编号，禁止重复提交")
                # Record the actual receipt before leaving the resource lock.
                self._update(key, state="submitted", message="评估已提交",
                             evaluation_id=identity,receipt=receipt)
        except Exception as error:
            self._update(key, state="failed", message=str(error)[:2000] or type(error).__name__,
                         error_phase=phase, error_type=type(error).__name__,
                         error_traceback=traceback.format_exc()[-12000:])


    def reaper_snapshot(self):
        with self.lock:
            return copy.deepcopy(self.reaper_health)

    def _reaper_observe(self,key,error=None):
        with self.lock:
            checks=self.reaper_health["checks"]
            checks[key]={"checked_at":time.time(),"state":"error" if error else "checked",
                         "error":str(error)[:500] if error else None}
            self.reaper_health["state"]="degraded" if any(v["state"]=="error" for v in checks.values()) else "checked"

    def start_reaper(self, evaluation_snapshots, interval=30, *, pending_plans=None, managed_manager=None,
                     other_consumers=None, additional_managers=(), resource_waiting_tick=None):
        """Use the existing control-plane lock and persistent pipeline records.

        Only services actually created by a native pipeline are auto-owned.
        Manual services, unknown identities, and interrupted submissions remain
        available for explicit review. No GPU-utilization based process killing.
        """
        if self.release_thread is not None:
            return
        def loop():
            while not self.release_event.wait(interval):
                try:
                    self.reap_native_services(evaluation_snapshots, pending_plans=pending_plans, other_consumers=other_consumers)
                    self._reaper_observe("pipeline")
                except Exception as exc:
                    # One failed backend must not prevent checking another.
                    self._reaper_observe("pipeline",exc)
                for index,factory in enumerate(([managed_manager] if managed_manager is not None else []) + list(additional_managers)):
                    label="managed_"+str(index)
                    try:
                        self.reap_managed_services(factory, evaluation_snapshots, pending_plans, other_consumers, observer_key=label)
                        self._reaper_observe(label)
                    except Exception as exc:
                        self._reaper_observe(label,exc)
                if resource_waiting_tick is not None:
                    try:
                        resource_waiting_tick()
                        self._reaper_observe("resource_waiting")
                    except Exception as exc:
                        self._reaper_observe("resource_waiting", exc)
        self.release_thread=threading.Thread(target=loop,daemon=True,name="native-policy-release")
        self.release_thread.start()

    def close(self):
        self.release_event.set()

    @staticmethod
    def _endpoints(job):
        req=job.get("request",{}).get("evaluation",{})
        return req.get("policy_endpoints") or [{"host":req.get("policy_host"),"port":req.get("policy_port")}]

    @staticmethod
    def _live_local_sessions(proc=Path("/proc")):
        """Read the host workbench's native runner session IDs, fail closed."""
        sessions=set()
        # Check our own stat as well so an unavailable mount is not proof of absence.
        own=(proc/"self"/"stat").read_text().rsplit(")",1)[1].split()
        if int(own[3])<=0:
            raise ValueError("local process inventory not available")
        for path in proc.iterdir():
            if not path.name.isdigit():
                continue
            try:
                values=(path/"stat").read_text().rsplit(")",1)[1].split()
            except (FileNotFoundError,ProcessLookupError):
                # Process exited during the read; it is not a live consumer.
                continue
            if values[0] not in {"Z","X"}:
                sessions.add(int(values[3]))
        return sessions

    def _orphaned_local_submissions(self, by_id, *, now=None, min_age=300):
        """Exclude stale local receipts only with exact native launch evidence.

        Local LaunchManager uses start_new_session=True, while its evaluator
        subprocesses inherit that session. A vanished parent alone is not enough.
        Remote, unreadable, very recent and ambiguous launches keep protection.
        """
        from benchmarks.b1k2026.evaluation.parallel_specs import is_native_runner

        now=time.time() if now is None else now
        candidates={}
        for pipeline in self.records.values():
            request=pipeline.get("request") or {}
            receipt=pipeline.get("receipt") or {}
            eid=pipeline.get("evaluation_id")
            if (pipeline.get("benchmark")!="b1k2026" or pipeline.get("state")!="submitted"
                    or request.get("device")!="local" or not isinstance(eid,str)
                    or not re.fullmatch(r"[a-f0-9]{12}",eid) or eid in by_id
                    or not isinstance(receipt,dict) or receipt.get("id")!=eid
                    or receipt.get("kind")!="b1k2026_websocket" or receipt.get("state")!="running"
                    or type(receipt.get("pid")) is not int or receipt["pid"]<=1
                    or not re.fullmatch(r"[1-9][0-9]*",str(receipt.get("process_start","")))):
                continue
            try:
                argv=shlex.split(receipt["command"])
                updated=time.mktime(time.strptime(pipeline["updated_at"],"%Y-%m-%d %H:%M:%S"))
            except (KeyError,ValueError,TypeError,OverflowError):
                continue
            if now-updated<min_age or not is_native_runner(argv):
                continue
            candidates[pipeline["id"]]=receipt["pid"]
        if not candidates:
            return set()
        try:
            sessions=self._live_local_sessions()
        except (OSError,ValueError,IndexError,TypeError):
            return set()
        return {key for key,pid in candidates.items() if pid not in sessions}

    @staticmethod
    def _pipeline_active(pipeline, by_id, terminal, orphaned=()):
        """A confirmed terminal evaluation supersedes an old uncertain receipt."""
        state = pipeline.get("state")
        if state in ACTIVE:
            return True
        if _confirmed_unstarted_native_worker(pipeline):
            return False
        evaluation = by_id.get(pipeline.get("evaluation_id"))
        if evaluation is not None and evaluation.get("state") in terminal:
            return False
        if evaluation is None and state=="submitted" and pipeline.get("id") in orphaned:
            return False
        if state == "interrupted" and not pipeline.get("evaluation_id"):
            # Old records retain their last durable stage. New records also
            # explicitly distinguish prepare from the irreversible start call.
            if (pipeline.get("stage") in ("queued", "starting", "loading")
                    or (pipeline.get("stage") == "initializing"
                        and pipeline.get("evaluation_start_attempted") is False)):
                return False
        return (state in ("submitted", "interrupted")
                or (state == "failed" and pipeline.get("error_phase") in
                    ("evaluation_start", "evaluation_receipt") and not _safe_sim_rejection(pipeline)))

    @staticmethod
    def _diagnostic_blocks_service(consumers, service):
        """Known replay jobs have no policy; explicit consumers protect only their endpoint."""
        # Backwards-compatible boolean callback for legacy adapters.
        if isinstance(consumers, bool):
            return consumers
        if not isinstance(consumers, list):
            raise ValueError("diagnostic consumer inventory unavailable")
        offline_restore = {
            "both", "legacy_initial_state", "native_scene_action_rebuild",
            "native_stage_certification", "official_visual_replay", "official_state_capture",
            "official_snapshot_smoke", "official_stage_certification",
            "official_stage_calibration", "official_stage_failure_trace",
            "native_frame0_full_replay", "native_frame0_prefix_replay",
            "task40_load_readback_v1",
        }
        for row in consumers:
            if not isinstance(row, dict):
                raise ValueError("invalid diagnostic consumer")
            config = row.get("config") or {}
            if row.get("kind", config.get("kind")) == "b1k2026_stage_restore":
                if config.get("mode") in offline_restore:
                    continue
                # This registered mode uses exactly WebsocketPolicy(host, port).
                if config.get("mode") == "native_spatial_capture" and config.get("host") and type(config.get("port")) is int:
                    if (config["host"], config["port"]) != (service.get("host"), service.get("port")):
                        continue
            # Other/unknown diagnostics may have an implicit policy binding.
            return True
        return False

    def reap_native_services(self, evaluation_snapshots, *, pending_plans=None, other_consumers=None):
        terminal={"complete","failed","cancelled","stopped","exited","paused"}
        # Do not poll remote services unless an owned pipeline has reached
        # a release candidate state. Serializing with all start/stop calls
        # prevents stopping a service during a new consumer submission.
        with self.resource_lock, self.lock:
            candidates=[p for p in self.records.values() if p.get("benchmark")=="b1k2026"
                        and p.get("service",{}).get("owned") is True
                        and not p.get("service_released")
                        and p.get("state") in ("submitted","failed","interrupted")]
            if not candidates:
                return
            evaluations=evaluation_snapshots()
            if not isinstance(evaluations,list) or any(not isinstance(x,dict) or
                    not isinstance(x.get("state"),str) for x in evaluations):
                raise ValueError("evaluation consumer state unavailable")
            by_id={e.get("id"):e for e in evaluations if e.get("id")}
            diagnostic_consumers = other_consumers() if other_consumers is not None else []
            orphaned=self._orphaned_local_submissions(by_id)
            def active_pipeline(p):
                return self._pipeline_active(p, by_id, terminal,orphaned)
            snapshots = {}
            pending_cache = None
            def pending_once():
                nonlocal pending_cache
                if pending_cache is None:
                    pending_cache = pending_plans()
                return pending_cache
            for owner in candidates:
                service=owner["service"]
                if active_pipeline(owner) or not all(service.get(k) is not None
                        for k in ("host","port","pid","start_ticks","checkpoint")):
                    continue
                host,port=service["host"],service["port"]
                if any(active_pipeline(p) and self._pipeline_uses_service(p, service)
                       for p in self.records.values()):
                    continue
                # All evaluation devices, including direct launches and shared
                # endpoint lists. Confirmed paused jobs have no live worker.
                in_use=False
                for e in evaluations:
                    if e["state"] in terminal:
                        continue
                    if self._evaluation_blocks_service(e, service):
                        in_use=True
                        break
                if in_use:
                    continue
                owner_inference = owner["request"].get("inference") or {}
                method_family = owner_inference.get("method_family")
                key = (owner["request"]["inference_device"], method_family)
                if key not in snapshots:
                    manager = (
                        self.inference_for(key[0], "b1k2026", method_family)
                        if method_family else self.inference_for(key[0], "b1k2026")
                    )
                    snapshot = manager.snapshot()
                    snapshots[key] = manager, snapshot
                manager, snapshot = snapshots[key]
                rows=snapshot.get("jobs") if isinstance(snapshot,dict) else snapshot
                if not isinstance(rows,list) or any(not isinstance(row,dict) for row in rows):
                    continue
                identity={k:service[k] for k in ("pid","start_ticks","port","checkpoint")}
                matches=[row for row in rows if all(row.get(k)==v for k,v in identity.items())]
                if len(matches)!=1:
                    continue
                row=matches[0]
                if row.get("state") in ("stopped","failed","exited","complete"):
                    self._update(owner["id"],service_released=True,service_release_state=row["state"])
                    continue
                if row.get("state")=="stopping":
                    continue
                if (self._diagnostic_blocks_service(diagnostic_consumers, row)
                        or row.get("lifecycle") == "persistent" or self._pending_weight(row, pending_once if pending_plans is not None else None)
                        or row.get("evaluation_owned") is not True or row.get("state") not in ("ready","loading")):
                    continue
                try:
                    manager.stop(identity)
                    snapshots.pop(key, None)
                    self._update(owner["id"],service_release_state="stopping",service_release_error=None)
                except Exception as exc:
                    snapshots.pop(key, None)
                    self._update(owner["id"],service_release_error=str(exc)[:500])

    @classmethod
    def _pipeline_uses_service(cls, pipeline, service):
        # A historical pipeline can reserve the same port in a different
        # process lifetime. Exact identity overrides the old endpoint.
        bound = pipeline.get("service") or {}
        if (bound.get("host"), bound.get("port")) == (service.get("host"), service.get("port")):
            if all(bound.get(k) is not None and service.get(k) is not None
                   for k in ("pid", "start_ticks")):
                return all(bound[k] == service[k] for k in ("pid", "start_ticks"))
        return any((p.get("host"), p.get("port")) == (service.get("host"), service.get("port"))
                   for p in cls._endpoints(pipeline))

    @staticmethod
    def _pending_weight(service, pending_plans):
        if pending_plans is None:
            return False
        plans = pending_plans()
        if not isinstance(plans, list):
            raise ValueError("pending evaluation inventory unavailable")
        spec = service.get("serve_spec") or {}
        identity = spec.get("training_identity") or {}
        checkpoint = service.get("checkpoint")
        if isinstance(checkpoint, dict):
            checkpoint = checkpoint.get("path")
        run, step = identity.get("run_id"), identity.get("optimizer_step")
        sha = service.get("checkpoint_sha256") or spec.get("checkpoint_sha256")
        # Explicit waiting items do not yet have a pipeline endpoint.
        # Bind the real published training identity, not a display label.
        waiting = {"pending", "queued", "waiting_checkpoint", "waiting_resources", "waiting_previous_evaluation",
                   "submitting", "evaluating", "resume_queued", "resume_submitting"}
        for plan in plans:
            for item in plan.get("items", {}).values():
                # Explicit queue pause currently resumes with the existing endpoint.
                # Keep it until the queued-resume path supports cold reload;
                # historical paused/review records must never pin a service.
                if item.get("state") not in waiting and not (item.get("state") == "paused" and item.get("user_paused")):
                    continue
                # A submitted evaluation is protected by its actual endpoint,
                # not by every duplicate model process with the same hash.
                if item.get("state") == "evaluating" and item.get("evaluation_id"):
                    continue
                if service.get("port") in (item.get("excluded_ports") or []):
                    continue
                if sha and item.get("checkpoint_sha256"):
                    if item["checkpoint_sha256"] == sha:
                        return True
                    # A run label cannot override an explicit different weight.
                    continue
                if run and plan.get("run") == run and item.get("step") == step:
                    return True
                # Existing append/correction records can have a phase id
                # while the manifest's run_id refers to the parent.
                if checkpoint and run and plan.get("run", "").startswith(run + "__"):
                    phase = plan["run"].rsplit("__", 1)[-1]
                    if f"/{phase}/step{int(item['step']):06d}/checkpoint" in checkpoint:
                        return True
        return False

    @staticmethod
    def _policy_identity_matches(policy, service):
        if not isinstance(policy, dict):
            return False
        external = policy.get("external_process") or {}
        return (policy.get("host", external.get("host")) == service.get("host")
                and policy.get("port", external.get("port")) == service.get("port")
                and policy.get("pid", external.get("pid")) == service.get("pid")
                and policy.get("start_ticks", external.get("start_ticks")) == service.get("start_ticks"))

    @classmethod
    def _evaluation_blocks_service(cls, evaluation, service):
        """Live unknown consumers are protected; old ports are not process identities."""
        policies = evaluation.get("policy_identities") or [evaluation.get("policy_identity") or {}]
        policies = [p for p in policies if isinstance(p, dict)]
        if evaluation.get("state") in ("paused", "interrupted"):
            # Preserve an exact paused service for continuation, not every
            # subsequent model that happens to reuse the same port.
            return any(cls._policy_identity_matches(p, service) for p in policies)
        if evaluation.get("kind") == "b1k2026_websocket" and not any(
                p.get("host") and p.get("port") is not None for p in policies):
            return True
        from benchmarks.b1k2026.inference.sessions import same_policy_process
        return any(same_policy_process(p, service) for p in policies)

    def reap_managed_services(self, manager_factory, evaluation_snapshots, pending_plans, other_consumers=None,
                              *, idle_grace=300, now=None, observer_key="managed"):
        """Reap direct temporary policies, including known legacy eval consumers.

        Never adopt a legacy service without a positive process-identity match.
        New standalone policies receive a startup grace period; a used policy
        is eligible as soon as all consumers finish. Unknown live consumers, explicit queued continuations and
        pending same-checkpoint work retain it, as do persistent policies.
        """
        terminal = {"complete", "failed", "cancelled", "stopped", "exited", "paused"}
        with self.resource_lock, self.lock:
            manager = manager_factory()
            snapshot = manager.snapshot()
            services = snapshot.get("jobs") if isinstance(snapshot, dict) else snapshot
            if not isinstance(services, list) or any(not isinstance(s, dict) for s in services):
                raise ValueError("inference inventory unavailable")
            # No releasable service means consumer discovery cannot influence
            # a stop decision. Avoid historical result scans and remote probes.
            if not any(s.get("state") in ("ready", "loading") and s.get("lifecycle") != "persistent"
                       for s in services):
                self.reaper_health["decisions"][observer_key] = {
                    "checked_at":time.time(),"services":[],"consumer_scan":"not_needed"}
                return
            evaluations = evaluation_snapshots()
            if not isinstance(evaluations, list) or any(
                    not isinstance(e, dict) or not isinstance(e.get("state"), str) for e in evaluations):
                raise ValueError("evaluation consumer state unavailable")
            diagnostic_consumers = other_consumers() if other_consumers is not None else []
            by_id = {e.get("id"): e for e in evaluations if e.get("id")}
            orphaned=self._orphaned_local_submissions(by_id,now=now)
            release_errors=[]
            decisions = []
            pending_cache = None
            def pending_once():
                nonlocal pending_cache
                if pending_cache is None:
                    pending_cache = pending_plans()
                return pending_cache
            def observe(service, reason, **details):
                decisions.append({k:service.get(k) for k in ("host","port","pid","start_ticks","state","lifecycle","checkpoint")} | {"reason":reason, **details})
            for service in services:
                if service.get("state") not in ("ready", "loading") or service.get("lifecycle") == "persistent":
                    continue
                if not all(service.get(k) is not None for k in ("pid", "start_ticks", "host", "port", "checkpoint")):
                    observe(service, "missing_identity")
                    continue
                spec = service.get("serve_spec") or {}
                if service.get("lifecycle") != "temporary" and any(k in spec for k in ("spatial_diagnostics", "residual_diagnostic", "behavior_seed", "visual_grounding")):
                    observe(service, "legacy_diagnostic")
                    continue
                if self._diagnostic_blocks_service(diagnostic_consumers, service):
                    observe(service, "diagnostic_consumer")
                    continue
                used, busy = False, False
                for e in evaluations:
                    policies = e.get("policy_identities") or [e.get("policy_identity") or {}]
                    if any(self._policy_identity_matches(p, service) for p in policies):
                        used = True
                    if e["state"] in terminal:
                        continue
                    if self._evaluation_blocks_service(e, service):
                        busy = True
                        observe(service, "evaluation_consumer", consumer_id=e.get("id"), consumer_state=e.get("state"))
                        break
                if busy:
                    continue
                for pipeline in self.records.values():
                    if pipeline.get("benchmark") != "b1k2026":
                        continue
                    uncertain = self._pipeline_active(pipeline, by_id, terminal,orphaned)
                    if uncertain and self._pipeline_uses_service(pipeline, service):
                        busy = True
                        observe(service, "pipeline_consumer", consumer_id=pipeline.get("id"), consumer_state=pipeline.get("state"), evaluation_id=pipeline.get("evaluation_id"))
                        break
                if busy:
                    continue
                if self._pending_weight(service, pending_once if pending_plans is not None else None):
                    observe(service, "queued_checkpoint")
                    continue
                explicit = service.get("lifecycle") == "temporary"
                if not used and not explicit:
                    observe(service, "legacy_unowned")
                    continue
                created = service.get("created_epoch")
                # A standalone loading process without consumers must not live
                # forever. Allow the full model-load timeout (not the ready-idle
                # grace), and only act on a valid, positive creation timestamp.
                if not used:
                    grace = max(idle_grace, self.timeout) if service["state"] == "loading" else idle_grace
                    age = (time.time() if now is None else now) - created if type(created) in (int, float) else -1
                    if not (type(created) in (int, float) and created > 0 and age >= grace):
                        observe(service, "startup_grace_or_unknown_age")
                        continue
                try:
                    manager.stop({k: service[k] for k in ("pid", "start_ticks", "port", "checkpoint")})
                    observe(service, "stop_requested")
                except Exception as exc:
                    # Re-observe on next tick; never force kill. Make the
                    # backend failure visible to the periodic health receipt.
                    release_errors.append(str(exc)[:200])
                    observe(service, "stop_failed", error=str(exc)[:200])
                    continue
            self.reaper_health["decisions"][observer_key] = {"checked_at":time.time(),"services":decisions,"orphaned_local_pipeline_ids":sorted(orphaned),
                "confirmed_unstarted_pipeline_ids":sorted(p["id"] for p in self.records.values() if _confirmed_unstarted_native_worker(p))}
            if release_errors:
                raise RuntimeError("temporary service release failed: "+"; ".join(release_errors[:5]))
