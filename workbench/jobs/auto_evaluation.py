"""Persistent checkpoint evaluation plans; submission uses EvaluationPipeline."""
import copy
import hashlib
import json
import threading
import time
from pathlib import Path

TERMINAL = {"complete", "failed", "review", "cancelled", "existing"}
ACTIVE = {"queued", "starting", "loading", "initializing"}


def validate_config(config, training=None):
    if not isinstance(config, dict) or set(config) - {"steps", "episodes", "scope", "stage_selection", "seed", "inference_gpu"}:
        raise ValueError("自动评估配置不正确")
    steps = config.get("steps")
    if not isinstance(steps, list) or not steps or len(steps) > 64 or any(type(s) is not int or s <= 0 for s in steps) or len(set(steps)) != len(steps):
        raise ValueError("请指定不同的正整数 Checkpoint 步数")
    episodes = config.get("episodes", 10)
    seed = config.get("seed", 42)
    scope = config.get("scope", "training")
    gpu = config.get("inference_gpu")
    if type(episodes) is not int or not 1 <= episodes <= 100 or type(seed) is not int or not 0 <= seed < 2**32 or scope not in ("training", "full", "stage"):
        raise ValueError("自动评估回合、种子或范围不正确")
    if gpu is not None and (type(gpu) is not int or gpu < 0):
        raise ValueError("推理 GPU 不正确")
    selection = config.get("stage_selection")
    if (scope == "stage") != isinstance(selection, dict):
        raise ValueError("分阶段评估需要明确阶段选择")
    if training is not None:
        if training.get("benchmark") != "b1k2026" or training.get("preflight_only") or training.get("engineering_only"):
            raise ValueError("自动评估只绑定 B1K-2026 正式训练")
        ft = training.get("finetune", {})
        total, interval = ft.get("max_steps"), ft.get("save_steps")
        if type(total) is not int or type(interval) is not int or interval < 1 or any(s > total or (s % interval and s != total) for s in steps):
            raise ValueError("评估步数必须是正式训练保存点")
        trained = training.get("stage_selection")
        if trained and scope == "full":
            raise ValueError("专项训练不能安排完整评估")
        if trained and selection and (not set(selection.get("stage_ids", [])) <= set(trained.get("stage_ids", [])) or selection.get("registry_sha256") != trained.get("registry_sha256") or selection.get("language") != trained.get("language")):
            raise ValueError("评估阶段超出训练数据范围")
    result = dict(steps=sorted(steps), episodes=episodes, scope=scope, seed=seed)
    if selection is not None:
        result["stage_selection"] = copy.deepcopy(selection)
    if gpu is not None:
        result["inference_gpu"] = gpu
    return result


def rows(value):
    return value.get("jobs", []) if isinstance(value, dict) else value


class AutoEvaluation:
    def __init__(self, directory, pipeline, adapter, resource_lock, interval=15):
        self.directory = Path(directory)
        self.pipeline, self.adapter, self.resource_lock = pipeline, adapter, resource_lock
        self.interval = interval
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.plans = {}
        self.last_error = None
        for path in self.directory.glob("*.json"):
            value = json.loads(path.read_text())
            if value["id"] != path.stem:
                raise ValueError("自动评估计划身份不一致")
            self.plans[value["id"]] = value

    def _save(self, plan):
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / (plan["id"] + ".json")
        tmp = path.with_suffix(".pending")
        tmp.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def register(self, run, config):
        config = validate_config(config)
        jobs = [j for j in self.adapter.training_jobs() if j.get("id") == run or j.get("run") == run]
        if len(jobs) != 1 or jobs[0].get("category") not in ("formal_training", "additive_training"):
            raise ValueError("必须绑定唯一的正式训练或追加训练作业")
        job = jobs[0]
        if isinstance(job.get("max_steps"), int) and max(config["steps"]) > job["max_steps"]:
            raise ValueError("计划步数超过训练预算")
        from benchmarks.b1k2026.training_scope import enforce_scope
        scope = job.get('training_scope')
        if not scope or scope.get('kind') == 'unknown':
            raise ValueError('训练数据范围待核实')
        if config['scope'] != 'training':
            enforce_scope(scope, config.get('stage_selection'), 40)
        key = hashlib.sha256(run.encode()).hexdigest()[:24]
        with self.lock:
            if key in self.plans:
                old = self.plans[key]
                if old["config"] != config:
                    raise ValueError("该训练已有自动评估计划；不能静默覆盖")
                return copy.deepcopy(old)
            plan = dict(id=key, run=run, config=config, created_at=time.time(),
                        items={str(s): dict(step=s, state="waiting_checkpoint") for s in config["steps"]})
            self._save(plan)
            self.plans[key] = plan
            return copy.deepcopy(plan)

    def snapshot(self):
        with self.lock:
            return dict(available=True, last_error=self.last_error, plans=copy.deepcopy(list(self.plans.values())))

    def _update(self, key, step, **changes):
        with self.lock:
            plan = self.plans[key]
            plan["items"][step].update(changes, updated_at=time.time())
            self._save(plan)

    def cancel(self, plan_id, step):
        with self.lock:
            if plan_id not in self.plans or str(step) not in self.plans[plan_id]['items']:
                raise ValueError('自动评估计划或步数不存在')
            item = self.plans[plan_id]['items'][str(step)]
            if item.get('pipeline_id') and item['state'] not in TERMINAL:
                raise ValueError('正在提交或评估，请先通过原评估管理器停止')
            if item['state'] in ('complete','existing'):
                raise ValueError('已完成的评估不得取消')
            if item.get('pipeline_id'):
                p=next((p for p in self.pipeline.snapshot('b1k2026') if p['id']==item['pipeline_id']), None)
                if p and p['state'] in ACTIVE:
                    raise ValueError('启动流水线仍活动')
            self._update(plan_id, str(step), state='cancelled', message='用户取消自动评估计划；不删除权重和历史结果')
            return copy.deepcopy(self.plans[plan_id])

    def protected(self, run, checkpoint=None):
        with self.lock:
            for plan in self.plans.values():
                base = plan['run'].split('__append')[0]
                if run not in (base, plan['run']):
                    continue
                for step, item in plan['items'].items():
                    if item['state'] in ('complete', 'existing', 'cancelled', 'failed'):
                        continue
                    if not checkpoint or Path(checkpoint).parent.name == f'step{int(step):06d}':
                        return True
        return False

    def start(self):
        threading.Thread(target=self._loop, name="checkpoint-auto-evaluation", daemon=True).start()

    def close(self):
        self.stop_event.set()

    def _loop(self):
        while not self.stop_event.is_set():
            try:
                self.tick()
                self.last_error = None
            except Exception as error:
                self.last_error = str(error)[:1000]
            self.stop_event.wait(self.interval)

    def tick(self):
        plans = self.snapshot()["plans"]
        if not any(
            i["state"] not in TERMINAL
            or (i["state"] == "review" and not i.get("pipeline_id"))
            for p in plans for i in p["items"].values()
        ):
            return
        pipelines = {p["id"]: p for p in self.pipeline.snapshot("b1k2026")}
        evaluations = self.adapter.evaluations()
        jobs = self.adapter.training_jobs()
        catalog = self.adapter.catalog()
        # Reconcile durable receipts before attempting any new submission.
        for plan in plans:
            for step, item in plan["items"].items():
                # A historical plan can be left in review after the controller
                # missed a published checkpoint.  Before treating review as a
                # terminal state, safely re-associate an already-completed,
                # exact-match evaluation.  This path never submits a new job.
                if item["state"] == "review" and not item.get("pipeline_id"):
                    finder = getattr(self.adapter, "find_existing", None)
                    existing_id = finder(plan, step, evaluations) if finder else None
                    if existing_id:
                        self._update(plan["id"], step,
                                     state="existing",
                                     evaluation_id=existing_id,
                                     message="已回挂同范围、协议及回合数的完成评估")
                        continue
                    job = next((j for j in jobs if j.get("id") == plan["run"] or j.get("run") == plan["run"]), None)
                    ckpt = next((c for c in catalog.get("checkpoints", [])
                                 if c.get("published") is True
                                 and c.get("job_id") == plan["run"]
                                 and c.get("optimizer_step") == int(step)), None)
                    if job and ckpt:
                        try:
                            existing = self.adapter.request(plan, job, ckpt, catalog, evaluations)
                        except (KeyError, TypeError, ValueError):
                            existing = None
                        if existing and existing.get("existing"):
                            self._update(plan["id"], step,
                                         state="existing",
                                         evaluation_id=existing["existing"],
                                         checkpoint_sha256=ckpt.get("checkpoint_sha256"),
                                         message="已回挂同范围、协议及回合数的完成评估")
                            continue
                if item["state"] in TERMINAL or not item.get("pipeline_id"):
                    continue
                p = pipelines.get(item["pipeline_id"])
                if p is None:
                    self._update(plan["id"], step, state="review", message="启动收据缺失，人工核对；不重复启动")
                    continue
                if p["state"] in ACTIVE:
                    continue
                eid = p.get("evaluation_id")
                e = next((j for j in evaluations if eid and j.get("id") == eid), None)
                if p["state"] == "submitted" and e and e.get("state") in ("complete", "failed", "cancelled", "stopped"):
                    self._update(plan["id"], step, state="cancelled" if e["state"] == "stopped" else e["state"], evaluation_id=eid, message="评估进程已结束，查看原始结果")
                    try:
                        self.adapter.release(p)
                    except Exception as error:
                        self._update(plan["id"], step, cleanup_error=str(error)[:500])
                elif p["state"] in ("failed", "interrupted"):
                    self._update(plan["id"], step, state="review", message=p.get("message", "提交状态待核对"))
                    # Interrupted starts can have unrecorded side effects; never replay or kill.
                    if p["state"] == "failed":
                        try:
                            self.adapter.release(p)
                        except Exception as error:
                            self._update(plan["id"], step, cleanup_error=str(error)[:500])
                elif p['state'] == 'submitted' and (not e or e.get('state') in ('paused', 'interrupted')):
                    self._update(plan['id'], step, state='review', evaluation_id=eid,
                                 message='评估已暂停或收据暂不可见，请核对；不阻塞其他作业')
                elif item.get('state') != 'evaluating' or item.get('evaluation_id') != eid:
                    self._update(plan["id"], step, state="evaluating", evaluation_id=eid)
        # A checkpoint can be published before its turn is eligible to start.
        # Make that durable state visible instead of leaving the item at the
        # initial waiting_checkpoint label while an earlier evaluation runs.
        # This preserves strict per-training checkpoint ordering.
        for plan in plans:
            ordered_steps = sorted(plan["items"], key=int)
            published = {
                int(c.get("optimizer_step"))
                for c in catalog.get("checkpoints", [])
                if c.get("published") is True
                and c.get("job_id") == plan["run"]
                and isinstance(c.get("optimizer_step"), int)
            }
            for index, step in enumerate(ordered_steps):
                if index == 0 or int(step) not in published:
                    continue
                item = plan["items"][step]
                previous = plan["items"][ordered_steps[index - 1]]
                if item["state"] in TERMINAL or item.get("pipeline_id"):
                    continue
                if previous.get("pipeline_id") and previous.get("state") not in TERMINAL:
                    self._update(
                        plan["id"],
                        step,
                        state="waiting_previous_evaluation",
                        message="Checkpoint 已发布，等待同训练较早步数评估完成",
                    )
        # Serialize startup only (port/remote process record), not running evaluation.
        if any(p["state"] in ACTIVE for p in pipelines.values()):
            return
        for plan in self.snapshot()["plans"]:
            # Preserve per-training checkpoint order but allow other plans on the other GPU.
            if any(i.get('pipeline_id') and i['state'] not in TERMINAL for i in plan['items'].values()):
                continue
            job = next((j for j in jobs if j.get("id") == plan["run"] or j.get("run") == plan["run"]), None)
            if not job:
                continue
            for step in sorted(plan["items"], key=int):
                item = plan["items"][step]
                if item["state"] in TERMINAL or item.get("pipeline_id"):
                    continue
                ckpt = next((c for c in catalog["checkpoints"] if c.get("published") is True and c.get("job_id") == plan["run"] and c.get("optimizer_step") == int(step)), None)
                if not ckpt:
                    if not job.get('worker_alive') and job.get('state') in ('complete','failed','cancelled'):
                        self._update(plan['id'], step, state='review', message='训练已结束，但未发现完整发布的该步权重')
                        continue
                    break
                try:
                    with self.resource_lock:
                        request = self.adapter.request(plan, job, ckpt, catalog, self.adapter.evaluations())
                        if request is None:
                            self._update(plan["id"], step, state="waiting_resources", message="等待可用 GPU")
                            break
                        if "existing" in request:
                            self._update(plan["id"], step, state="existing", message="已有同范围、协议及回合数的完成评估", evaluation_id=request["existing"])
                            continue
                        self._update(plan["id"], step, state="submitting", pipeline_id=request["id"], checkpoint_sha256=ckpt["checkpoint_sha256"])
                        receipt = self.pipeline.submit(request)
                        self._update(plan["id"], step, state="evaluating", pipeline_id=receipt["id"])
                        return
                except ValueError as error:
                    self._update(plan["id"], step, state="review", message=str(error)[:1000])
                except Exception as error:
                    # Keep an unknown submission receipt for reconciliation, not replay.
                    raise RuntimeError(str(error)[:1000]) from error
