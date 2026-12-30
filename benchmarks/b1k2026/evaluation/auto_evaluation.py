"""Task40 adapter for the shared automatic evaluation controller."""
import hashlib
import json
import os
import subprocess
from pathlib import Path
from workbench.jobs.auto_evaluation import rows, simulation_warmed
from benchmarks.b1k2026.training_scope import enforce_scope


def free_mib(row):
    return float(row["total_mb"]) - float(row["used_mb"])


# Based on observed dual-environment usage (~26 GiB); keep conservative until
# a per-workload peak is measured. The ceiling includes this projected growth.
SIM_ENV_BUDGET_MIB = 13 * 1024
SIM_OCCUPANCY_LIMIT_MIB = 46 * 1024


def choose_sim(gpus, reserved, episodes, require_dual=False, allow_three=False, require_three=False):
    candidates = sorted((row for row in gpus if row["index"] in (0, 1)
                         and row["index"] not in reserved),
                        key=lambda row: (float(row["used_mb"]), row["index"]))
    def fits(row, count):
        return float(row["used_mb"]) + count * SIM_ENV_BUDGET_MIB <= min(
            SIM_OCCUPANCY_LIMIT_MIB, float(row["total_mb"]))
    if allow_three and episodes >= 3:
        for row in candidates:
            if fits(row, 3):
                return row["index"], 3
    if require_three:
        return None
    if episodes % 2 == 0:
        for row in candidates:
            if fits(row, 2):
                return row["index"], 2
    if not require_dual:
        for row in candidates:
            if fits(row, 1):
                return row["index"], 1
    return None

def stage_environment_quotas(episodes, environments):
    if type(episodes) is not int or type(environments) is not int or not 1 <= environments <= episodes:
        raise ValueError('invalid stage environment allocation')
    return [(episodes + environments - 1 - slot) // environments for slot in range(environments)]


def choose_simulation_layout(gpus, reserved, episodes, *, single_card=False,
                             require_dual=False, environment_count=None):
    """Return physical GPU slots; reservations exclude whole cards this tick."""
    if single_card or environment_count is not None:
        chosen = choose_sim(gpus, reserved, episodes, require_dual,
                            allow_three=environment_count == 3,
                            require_three=environment_count == 3)
        return [chosen[0]] * chosen[1] if chosen is not None else None
    available = {row['index']: row for row in gpus
                 if row['index'] in (0, 1) and row['index'] not in reserved}
    def fits(index, count):
        row = available[index]
        return float(row['used_mb']) + count * SIM_ENV_BUDGET_MIB <= min(
            SIM_OCCUPANCY_LIMIT_MIB, float(row['total_mb']))
    if episodes >= 4 and all(index in available and fits(index, 2) for index in (0, 1)):
        return [0, 0, 1, 1]
    # Default single-card fallback never silently expands to three workers.
    chosen = choose_sim(list(available.values()), set(), episodes)
    if chosen is not None and chosen[1] == 2:
        return [chosen[0]] * 2
    if episodes >= 2 and all(index in available and fits(index, 1) for index in (0, 1)):
        return [0, 1]
    return [chosen[0]] if chosen is not None else None


def matching_simulation_gpu(row, gpu):
    """Never reuse another device or unknown physical allocation for a fixed-slot pair."""
    device = row.get("execution_device") or row.get("device")
    return device == "local" and row.get("gpus") in ([gpu], [str(gpu)])


def matching_result(e, sha, selection, episodes, seed, instance, stage_budget_steps=None, door_condition=None, capture_job_id=None, diagnostic_mode=None, recovery_mode=None, paired_instance_seeds=None):
    if (e.get("state") != "complete" or e.get("checkpoint_sha256") != sha
            or e.get("task_id") != 40 or e.get("seed") != seed
            or e.get("instance") != instance or e.get("engineering_smoke")
            or e.get("research_denominator_eligible") is False
            or any(r.get("navigation_observation_mode") is not None for r in
                (e,e.get("stage_plan") or {},e.get("stage_summary") or {},e.get("request") or {},e.get("evaluation_request") or {}))):
        return False
    if diagnostic_mode is not None:
        capture = e.get("native_diagnostics")
        if diagnostic_mode == "video" and capture:
            return False
        if diagnostic_mode == "vision" and not isinstance(capture, dict):
            return False
    if selection:
        plan = e.get("stage_plan") or {}
        if plan.get("recovery_mode") != recovery_mode:
            return False
        if plan.get("stage_budget_steps") != stage_budget_steps or plan.get("door_condition") != door_condition:
            return False
        if capture_job_id is not None and plan.get("bundle_job") != capture_job_id:
            return False
        previous = plan.get("selection") or {}
        if previous.get("stage_ids") != selection["stage_ids"] or previous.get("execution") != selection["execution"] or previous.get("language") != selection["language"] or plan.get("registry_sha256") != selection["registry_sha256"]:
            return False
        summary = e.get("stage_summary") or {}
        valid = {row["stage_id"]: row.get("valid", 0) for row in summary.get("stages", [])}
        return summary.get("remaining_units") == 0 and all(valid.get(i) == episodes for i in selection["stage_ids"])
    # For full evaluations do not reuse a different instance allocation merely
    # because it has the same weight and total number of results.
    if e.get('stage_protocol') or e.get('rollouts') != episodes or len(e.get('native_metrics') or []) != episodes:
        return False
    if paired_instance_seeds is not None:
        request = e.get('evaluation_request') or {}
        if request.get('paired_instance_seeds') != paired_instance_seeds:
            return False
    parallel = e.get('parallel_environments') or []
    if not parallel:
        return True
    instances = [p.get('instance') for p in parallel]
    quotas = [p.get('eval_spec', {}).get('num_rollouts') for p in parallel]
    if len(parallel) == 2:
        return instances == [0, 1] and quotas == stage_environment_quotas(episodes, 2)
    if len(parallel) == 3 and e.get('execution_device') == 'a6000':
        return instances == [0, 1, 2] and quotas == stage_environment_quotas(episodes, 3)
    if len(parallel) == 4:
        return instances == [0, 1, 2, 3] and quotas == stage_environment_quotas(episodes, 4)
    return False


def local_gpus():
    result = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"], text=True, timeout=10)
    return [dict(index=int(i), total_mb=float(t), used_mb=float(u))
            for i, t, u in (line.split(",") for line in result.splitlines() if line.strip())]


class B1K2026AutoAdapter:
    scoped_dispatch = True

    def __init__(self, root, training, inference, evaluation, a6000_evaluation=None):
        self.root = Path(root)
        self.training, self.inference, self.evaluation = training, inference, evaluation
        self.a6000_evaluation = a6000_evaluation

    def training_jobs(self):
        return rows(self.training.snapshot())

    def recovery_identity(self, job):
        detail = self.training.detail(dict(device='a100', run=job['id'], arm=job.get('arm', 'baseline')))
        configuration = detail.get('configuration') or {}
        continuation = configuration.get('continuation') or {}
        identity = dict(parent_checkpoint=continuation.get('parent_checkpoint'),
                        parent_checkpoint_sha256=continuation.get('parent_checkpoint_sha256'),
                        parent_step=continuation.get('parent_step'),
                        data_manifest_sha256=configuration.get('data_manifest_sha256'),
                        recipe_sha256=configuration.get('recipe_sha256'))
        # A recovered native save is a real optimizer-boundary parent for
        # the same run, even though this was not an additive training phase.
        if not continuation:
            index = detail.get('checkpoint_index') or {}
            if (index.get('recovered_publication') == 'qnext-fk-legacy-bounds-v1'
                    and index.get('complete') is True
                    and index.get('run_id') == job.get('id')
                    and index.get('recipe_sha256') == configuration.get('recipe_sha256')
                    and index.get('data_manifest_sha256') == configuration.get('data_manifest_sha256')
                    and any(c.get('path') == index.get('checkpoint')
                            and c.get('sha') == index.get('checkpoint_sha256')
                            and c.get('step') == index.get('optimizer_step')
                            for c in detail.get('checkpoints', []))):
                identity.update(parent_checkpoint=index['checkpoint'],
                                parent_checkpoint_sha256=index['checkpoint_sha256'],
                                parent_step=index['optimizer_step'])
        if not all(identity.values()) or configuration.get('output') != job.get('output'):
            raise ValueError('缺少可核对的原训练 parent/manifest/recipe 身份')
        return identity

    def associated_evaluations(self, plan, step, job, evaluations):
        checkpoint = str(Path(job['output']) / f'step{int(step):06d}' / 'checkpoint')
        return [e for e in evaluations if e.get('checkpoint') == checkpoint
                or (e.get('_run_id', e.get('run_id')) == plan['run']
                    and e.get('_optimizer_step', e.get('optimizer_step')) == int(step))]

    def catalog(self, run_ids=None, jobs=None):
        """Resolve published weights from the existing native catalog first.

        The native inference catalog exposes only complete checkpoint identities.
        Never scan all training details merely to submit a single evaluation.
        A mapping of run -> steps restricts fallback to missing requested weights.
        """
        focus = None if run_ids is None else set(run_ids)
        wanted = run_ids if isinstance(run_ids, dict) else {}
        catalog = dict(self.inference.options())
        snapshot = self.training.snapshot() if jobs is None else {"jobs": jobs}
        jobs = rows(snapshot)
        by_output = {str(Path(j["output"])): j for j in jobs
                     if isinstance(j, dict) and j.get("output")}
        jobs_by_id = {
            (job.get("id") or job.get("run")): job
            for job in jobs
            if isinstance(job, dict) and (job.get("id") or job.get("run"))
        }
        checkpoints = {}
        conflicts = set()

        def add_checkpoint(raw, job, *, native=False):
            if not isinstance(raw, dict) or not isinstance(job, dict):
                return
            item = dict(raw)
            run = job.get("id") or job.get("run")
            step = item.get("optimizer_step", item.get("step"))
            sha = item.get("checkpoint_sha256") or item.get("sha")
            path = item.get("path") or item.get("checkpoint")
            scope = item.get("training_scope") or job.get("training_scope")
            strict = native or (
                isinstance(job.get("output"), str)
                and isinstance(job.get("training_scope"), dict)
            )
            if strict:
                if (not run or type(step) is not int or step <= 0
                        or not isinstance(sha, str) or len(sha) != 64
                        or any(c not in "0123456789abcdef" for c in sha)
                        or not isinstance(path, str) or not job.get("output")
                        or Path(path) != Path(job["output"]) / f"step{step:06d}" / "checkpoint"
                        or not isinstance(scope, dict) or scope.get("kind") not in ("full", "stage")):
                    return
            elif (not run or type(step) is not int or step <= 0
                  or not isinstance(sha, str)):
                return
            if native:
                if item.get("model_role") != "self_trained":
                    return
                # A continuation can publish the parent model identity; its
                # canonical output path still binds the exact continuation job.
                if item.get("run_id") not in (run, run.split("__append")[0], run.split("__correction")[0]):
                    return
            elif item.get("published") is not True and item.get("complete") is not True:
                return
            version = item.get("version") or job.get("version")
            if strict and job.get("version") and version != job["version"]:
                return
            item.update(job_id=run, optimizer_step=step, checkpoint_sha256=sha,
                        path=path, published=True, training_scope=scope, version=version)
            key = (run, step)
            if key in conflicts:
                return
            if key in checkpoints and checkpoints[key]["checkpoint_sha256"] != sha:
                # Never silently pick a different published weight.
                checkpoints.pop(key)
                conflicts.add(key)
                return
            checkpoints[key] = item

        for item in catalog.get("checkpoints") or []:
            if isinstance(item, dict) and isinstance(item.get("path"), str):
                job = by_output.get(str(Path(item["path"]).parent.parent))
                if job:
                    add_checkpoint(item, job, native=True)
        # Local compatibility: old snapshots exposed checkpoint rows before
        # canonical job identity was added. They remain a catalog-only view;
        # all canonical/native rows still require exact path, hash and scope.
        for item in (snapshot.get("checkpoints") or []) if isinstance(snapshot, dict) else []:
            if not isinstance(item, dict):
                continue
            run = item.get("job_id") or item.get("run") or item.get("training_run")
            add_checkpoint(item, jobs_by_id.get(run) or dict(id=run))
        for job in jobs:
            if not isinstance(job, dict):
                continue
            run = job.get("id") or job.get("run")
            if not run:
                continue
            # Snapshot checkpoint rows are cheap and remain visible for all
            # runs. Detail fallback is restricted to the requested run/step set.
            for field in ("checkpoints", "published_checkpoints"):
                for item in job.get(field) or []:
                    add_checkpoint(item, job)
            if focus is not None and run not in focus:
                continue
            requested = wanted.get(run)
            if requested is not None and all((run, step) in checkpoints for step in requested):
                continue
            # No requested run means catalog-only: do not query every historical
            # training job. Targeted requests may fall back to its own detail.
            if focus is None:
                continue
            detail_fn = getattr(self.training, "detail", None)
            if detail_fn is not None:
                detail = detail_fn(dict(device=getattr(self.training, "device_id", "a100"),
                                        run=run, arm=job.get("arm", "baseline")))
                if isinstance(detail, dict):
                    for item in detail.get("checkpoints") or []:
                        add_checkpoint(dict(item, published=True), job)
        if conflicts:
            catalog["checkpoint_conflicts"] = sorted(conflicts)
        catalog["checkpoints"] = list(checkpoints.values())
        catalog["training_jobs"] = jobs
        return catalog

    def evaluations(self, run_ids=None, jobs=None):
        focus = None if run_ids is None else set(run_ids)
        records = rows(self.evaluation.snapshot())
        if self.a6000_evaluation is not None:
            records.extend(rows(self.a6000_evaluation.snapshot()))
        seen = {value.get("id") for value in records if isinstance(value, dict)}
        # Some older B1K evaluations were completed through the native runner
        # before a launch receipt was persisted.  Treat their canonical output
        # artifacts as read-only evaluation records so auto-evaluation can
        # safely reconcile them without relaunching anything.
        for training in (self.training_jobs() if jobs is None else jobs):
            if not isinstance(training, dict) or (focus is not None and (training.get("id") or training.get("run")) not in focus):
                continue
            output = training.get("output")
            if not output:
                continue
            root = Path(output)
            if not root.exists():
                continue
            evaluation_paths = list(root.glob("step*/eval/task*/eval*/evaluation.json"))
            evaluation_paths.extend(root.glob("continuations/append*/step*/eval/task*/eval*/evaluation.json"))
            evaluation_paths.extend(root.glob("continuations/correction*/step*/eval/task*/eval*/evaluation.json"))
            for evaluation_path in evaluation_paths:
                try:
                    evaluation = json.loads(evaluation_path.read_text())
                    job_path = evaluation_path.with_name("job.json")
                    job = json.loads(job_path.read_text()) if job_path.exists() else {}
                except (OSError, ValueError):
                    continue
                if not isinstance(evaluation, dict) or evaluation.get("state") != "complete":
                    continue
                record = dict(job) if isinstance(job, dict) else {}
                record.update(evaluation)
                record.setdefault("id", evaluation.get("workbench_job_id") or job.get("job_id"))
                step_name = evaluation_path.parents[3].name
                if step_name.startswith("step") and step_name[4:].isdigit():
                    record["_optimizer_step"] = int(step_name[4:])
                record["_run_id"] = training.get("id") or training.get("run")
                record.setdefault("run_id", record["_run_id"])
                if not record.get("id") or record["id"] in seen:
                    continue
                records.append(record)
                seen.add(record["id"])
        return records

    def find_existing(self, plan, step, evaluations):
        config = plan["config"]
        selection = config.get("stage_selection") if config.get("scope") == "stage" else None
        for value in evaluations:
            if not isinstance(value, dict):
                continue
            if value.get("_run_id") != plan["run"] or value.get("_optimizer_step") != int(step):
                continue
            if "simulation_gpu" in config and not matching_simulation_gpu(value, config["simulation_gpu"]):
                continue
            if matching_result(value, value.get("checkpoint_sha256"), selection,
                               config["episodes"], config["seed"], 0, config.get("stage_budget_steps"), config.get("door_condition"), config.get("capture_job_id"), config.get("diagnostic_mode"), config.get("recovery_mode"), config.get("paired_instance_seeds")):
                return value.get("id")
        return None

    def release(self, pipeline):
        service = pipeline.get("service")
        if service and "owned" in service:
            # New pipeline receipts use the consumer-aware shared reaper.
            # A reused manual service is never stopped by this adapter.
            return
        if service and all(service.get(k) is not None for k in ("pid", "start_ticks", "port", "checkpoint")):
            self.inference.stop({k: service[k] for k in ("pid", "start_ticks", "port", "checkpoint")})

    def request(self, plan, job, checkpoint, catalog, evaluations):
        c = plan["config"]
        # Report the actual unavailable resource; never infer it from a generic wait.
        def wait(reason):
            catalog["dispatch_wait_reason"] = reason
            return None

        diagnostic_mode = c.get("diagnostic_mode", "vision")  # historical plans retain their original default
        scope = checkpoint.get("training_scope")
        if checkpoint.get("tasks") != [40]:
            raise ValueError("自动评估当前仅支持 Task40")
        if c["scope"] == "stage":
            selection = c["stage_selection"]
        elif c["scope"] == "training" and scope and scope.get("kind") == "stage":
            selection = dict(stage_ids=scope["stage_ids"], registry_sha256=scope["registry_sha256"],
                             language=scope["language"], execution="independent")
        else:
            selection = None
        enforce_scope(scope, selection, 40)
        instance = 0
        if selection:
            from benchmarks.b1k2026.stages.catalog import registry_options
            stage_options = registry_options(self.root, 40, "local")
            if (not stage_options.get("available") or stage_options.get("registry_sha256") != selection.get("registry_sha256")
                    or not set(selection["stage_ids"]) <= set(stage_options.get("available_stage_ids", []))):
                raise ValueError("阶段缺少本机原生快照")
            from benchmarks.b1k2026.stages.catalog import _load
            root, registry = _load(self.root, 40, "local")
            payload = json.loads((root / "task040.json").read_text())
            heldout = sorted(ep["source_episode_id"] for ep in payload["episodes"] if ep.get("split") == "validation")
            if stage_options.get("snapshot_source_episode_id") not in heldout:
                raise ValueError("快照场景不在验证集")
            instance = heldout.index(stage_options["snapshot_source_episode_id"])
        sha = checkpoint["checkpoint_sha256"]
        for e in evaluations:
            if c.get("simulation_gpu") is not None:
                if not matching_simulation_gpu(e, c["simulation_gpu"]):
                    continue
            if matching_result(e, sha, selection, c['episodes'], c['seed'], instance, c.get('stage_budget_steps'), c.get('door_condition'), c.get('capture_job_id'), c.get('diagnostic_mode'), c.get('recovery_mode'), c.get('paired_instance_seeds')):
                return dict(existing=e.get('id'))
        item = plan.get("items", {}).get(str(checkpoint["optimizer_step"]), {})
        associated = self.associated_evaluations(plan, checkpoint["optimizer_step"], job, evaluations) if plan.get("training_identity") else []
        if any(not (item.get("startup_environment_retries") == 1
                    and e.get("id") == item.get("previous_evaluation_id")
                    and e.get("state") == "failed")
               for e in associated):
            raise ValueError('该步已有评估记录，人工核对原作业；不重复启动')
        reserved = set(catalog.get("startup_sim_gpus", []))
        for e in evaluations:
            if (e.get("state") in ("queued", "starting", "running")
                    and (e.get("state") != "running" or not simulation_warmed(e))
                    and (e.get("execution_device") or e.get("device") or "local") == "local"):
                reserved.update(int(g) for g in e.get("gpus", []) if str(g).isdigit())
        # Local validated workers are primary. Optional A6000 auto-dispatch
        # is an explicit operator opt-in, not implied by being reachable.
        execution_device = "local"
        pinned_sim_gpu = c.get("simulation_gpu")
        sim_gpus = [g for g in local_gpus() if pinned_sim_gpu is None or g["index"] == pinned_sim_gpu]
        environment_gpus = choose_simulation_layout(
            sim_gpus, reserved, c["episodes"],
            single_card=pinned_sim_gpu is not None or bool(c.get('recovery_mode')),
            require_dual=c.get("require_dual_environment", False),
            environment_count=c.get("environment_count"),
        )
        sim = (environment_gpus[0], len(environment_gpus)) if environment_gpus else None
        item = plan.get("items", {}).get(str(checkpoint["optimizer_step"]), {})
        if (sim is None and pinned_sim_gpu is None and selection is None and self.a6000_evaluation is not None
                and os.environ.get("B1K2026_AUTO_A6000") == "1"
                and not item.get("startup_environment_retries")):
            environments = self.a6000_evaluation.select_environments(
                c["episodes"], require_dual=bool(c.get("require_dual_environment")),
            )
            if environments is not None:
                execution_device = "a6000"
                sim = (0, environments)
                environment_gpus = [0] * environments
        if sim is None:
            return wait("仿真 GPU 显存不足或正在启动/运行评估")
        policy_jobs = rows(self.inference.snapshot())
        occupied_gpus = {j.get('gpu_index') for j in policy_jobs if j.get('state') not in ('failed','stopped','exited','complete')}
        # Only the explicitly authorized pool may colocate models. Never use
        # another training run's GPU implicitly. Prefer cards without training.
        own = set(job.get('gpus', [])) if job.get('worker_alive') else set()
        active_training = [peer for peer in (catalog["training_jobs"] if "training_jobs" in catalog else self.training_jobs())
                           if peer.get('worker_alive') or peer.get('state') in ('queued','waiting_for_gpus','starting','running')]
        training_gpus = {g for peer in active_training for g in peer.get('gpus', [])} | own
        unrelated = {g for peer in active_training if peer.get('id') != job.get('id') for g in peer.get('gpus', [])}
        authorized = c.get('inference_gpus')
        reusable = None
        allowed_pool = (authorized if authorized is not None else
                        [c["inference_gpu"]] if "inference_gpu" in c else None)
        from benchmarks.b1k2026.inference.sessions import check_capacity
        selected_item=plan.get("items",{}).get(str(checkpoint["optimizer_step"]),{})
        capacity_excluded=set(selected_item.get("excluded_ports") or [])
        for service in policy_jobs:
            spec = service.get("serve_spec") or {}
            if (service.get("state") not in ("ready", "loading", "stopping")
                    or service.get("port") in capacity_excluded
                    or service.get("port") in catalog.get('startup_ports', [])
                    or (allowed_pool is not None and service.get("gpu_index") not in allowed_pool)
                    or service.get("checkpoint") != checkpoint["path"]
                    or service.get("checkpoint_sha256") != sha
                    or service.get("task_name") != "make_microwave_popcorn"
                    or service.get("language", {}).get("mode") != checkpoint["language_mode"]
                    or spec.get("source", {}).get("root") != catalog["source_dir"]
                    or not service.get("argv") or service["argv"][0] != catalog["python_path"]
                    or any(k in spec for k in ("spatial_diagnostics", "residual_diagnostic",
                                              "behavior_seed", "visual_grounding", "gripper_te_mode"))):
                continue
            # Prefer a ready compatible policy, but allow another GPU if its sessions are busy.
            if diagnostic_mode == "vision" and spec.get("native_diagnostics_capability") != "native-inference-diagnostics-v1":
                continue
            if spec.get("session_isolation") != "connection-v1":
                continue
            if (service.get("state") != "ready" or not service.get("pid")
                    or not service.get("start_ticks")):
                continue
            try:
                check_capacity([dict(spec, host=catalog["host"], port=service["port"],
                                     pid=service["pid"], start_ticks=service["start_ticks"])] * sim[1],
                               [e for e in evaluations if e.get("state") in
                                ("running", "starting", "queued", "stopping")])
            except ValueError:
                continue
            reusable = service
            break
        # N1.7 models measured ~6.6GiB resident in this setup; retain at least
        # 8GiB plus 2GiB loading/allocator headroom for a newly loaded model.
        minimum_free = (10 if authorized is not None else 8) * 1024
        candidates = [g for g in catalog['gpus'] if free_mib(g) >= minimum_free
                      and g['index'] not in catalog.get('startup_inference_gpus', [])
                      and (g['index'] not in occupied_gpus or authorized is not None)
                      and (g['index'] not in unrelated or g['index'] in own)]
        if "inference_gpu" in c:
            candidates = [g for g in candidates if g["index"] == c["inference_gpu"]]
        if 'inference_gpus' in c:
            candidates = [g for g in candidates if g['index'] in c['inference_gpus']]
        # Prefer genuinely free headroom over the ordering of an authorized pool.
        candidates.sort(key=lambda g: (g['index'] in training_gpus,
            -free_mib(g), c['inference_gpus'].index(g['index']) if authorized is not None else 0,
            g['index']))
        if not candidates and reusable is None:
            return wait("A100 推理：无可复用会话且授权 GPU 显存不足或正被其他任务使用")
        gpu, n = sim
        version = job.get("version") or checkpoint.get("version") or "V_0_0"
        from benchmarks.b1k2026.contracts import B1K2026_VERSIONS
        if version not in B1K2026_VERSIONS:
            raise ValueError("自动评估需要明确的模型版本")
        key_data = [plan["run"], checkpoint["optimizer_step"], sha, c]
        item = plan.get("items", {}).get(str(checkpoint["optimizer_step"]), {})
        generation = item.get("retry_generation")
        if generation:
            key_data.append({"retry_generation": generation})
        key = "auto-" + hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()[:32]
        occupied = {j.get("port") for j in policy_jobs if j.get("state") not in ("failed", "stopped")}
        occupied.update(catalog.get("startup_ports", []))
        occupied.update(port for port in item.get("excluded_ports", [])
                        if type(port) is int)
        port = reusable['port'] if reusable else next((p for p in range(5580, 5680) if p not in occupied), None)
        if port is None:
            return wait("A100 推理端口全部占用")
        task = "make_microwave_popcorn"
        host = catalog["host"]
        inference = None if reusable else dict(checkpoint=checkpoint["path"], gpu_index=candidates[0]["index"], port=port,
                         source_dir=catalog["source_dir"], python_path=catalog["python_path"],
                         task=task, language_mode=checkpoint["language_mode"])
        evaluation = dict(version=version, benchmark="b1k2026", protocol="b1k2026_websocket",
                          task=task, instance=instance, seed=c["seed"], rollouts=c["episodes"] // n,
                          gpu_index=gpu, policy_host=host, policy_port=port, use_existing_policy=True,
                          video_steps_per_render=6 if diagnostic_mode == "video" else 24, record_video=True, notes=key, attempt=1,
                          model_role="self_trained", language_mode=checkpoint["language_mode"],
                          checkpoint=checkpoint["path"], checkpoint_sha256=sha, engineering_only=True)
        if c.get('paired_instance_seeds') is not None:
            evaluation['paired_instance_seeds'] = c['paired_instance_seeds']
        if diagnostic_mode == "video":
            evaluation["native_diagnostics"] = False
        if selection:
            evaluation["stage_selection"] = selection
            if c.get("recovery_mode"):
                evaluation["recovery_mode"] = c["recovery_mode"]
            if c.get("stage_budget_steps") is not None:
                evaluation["stage_budget_steps"] = c["stage_budget_steps"]
            if c.get("door_condition") is not None:
                evaluation["door_condition"] = c["door_condition"]
            if c.get("capture_job_id") is not None:
                evaluation["capture_job_id"] = c["capture_job_id"]
        if n >= 2:
            evaluation.update(policy_endpoints=[dict(host=host, port=port)] * n,
                              environment_gpus=environment_gpus,
                              instances=[instance] * n if selection else list(range(n)))
            if n in (3, 4) or c['episodes'] % n:
                evaluation['environment_rollouts'] = stage_environment_quotas(c['episodes'], n)
                evaluation['rollouts'] = evaluation['environment_rollouts'][0]
        return dict(id=key, benchmark="b1k2026", device=execution_device, inference_device="a100",
                    inference=inference, evaluation=evaluation)
