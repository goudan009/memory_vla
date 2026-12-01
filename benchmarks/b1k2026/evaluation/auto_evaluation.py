"""Task40 adapter for the shared automatic evaluation controller."""
import hashlib
import json
import subprocess
from pathlib import Path
from workbench.jobs.auto_evaluation import rows
from benchmarks.b1k2026.training_scope import enforce_scope


def free_mib(row):
    return float(row["total_mb"]) - float(row["used_mb"])


def choose_sim(gpus, reserved, episodes):
    for index in (0, 1):
        row = next((g for g in gpus if g["index"] == index), None)
        if not row or index in reserved:
            continue
        free = free_mib(row)
        if free > 32 * 1024 and episodes % 2 == 0:
            return index, 2
        if free >= 10 * 1024:
            return index, 1
    return None


def matching_result(e, sha, selection, episodes, seed, instance):
    if (e.get("state") != "complete" or e.get("checkpoint_sha256") != sha
            or e.get("task_id") != 40 or e.get("seed") != seed
            or e.get("instance") != instance or e.get("engineering_smoke")):
        return False
    if selection:
        plan = e.get("stage_plan") or {}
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
    parallel = e.get('parallel_environments') or []
    return not parallel or (len(parallel) == 2 and [p.get('instance') for p in parallel] == [0, 1]
        and all(p.get('eval_spec', {}).get('num_rollouts') == episodes // 2 for p in parallel)
        and episodes % 2 == 0)


def local_gpus():
    result = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"], text=True, timeout=10)
    return [dict(index=int(i), total_mb=float(t), used_mb=float(u))
            for i, t, u in (line.split(",") for line in result.splitlines() if line.strip())]


class B1K2026AutoAdapter:
    def __init__(self, root, training, inference, evaluation):
        self.root = Path(root)
        self.training, self.inference, self.evaluation = training, inference, evaluation

    def training_jobs(self):
        return rows(self.training.snapshot())

    def catalog(self):
        return self.inference.options()

    def evaluations(self):
        return rows(self.evaluation.snapshot())

    def release(self, pipeline):
        service = pipeline.get("service")
        if service and all(service.get(k) is not None for k in ("pid", "start_ticks", "port", "checkpoint")):
            self.inference.stop({k: service[k] for k in ("pid", "start_ticks", "port", "checkpoint")})

    def request(self, plan, job, checkpoint, catalog, evaluations):
        c = plan["config"]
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
                    or not set(selection["stage_ids"]) <= set(stage_options.get("certified_stage_ids", []))):
                raise ValueError("阶段尚未获得本机恢复认证")
            from benchmarks.b1k2026.stages.catalog import _load
            root, registry = _load(self.root, 40, "local")
            payload = json.loads((root / "task040.json").read_text())
            heldout = sorted(ep["source_episode_id"] for ep in payload["episodes"] if ep.get("split") == "validation")
            if stage_options.get("certified_source_episode_id") not in heldout:
                raise ValueError("认证场景不在验证集")
            instance = heldout.index(stage_options["certified_source_episode_id"])
        sha = checkpoint["checkpoint_sha256"]
        for e in evaluations:
            if matching_result(e, sha, selection, c['episodes'], c['seed'], instance):
                return dict(existing=e.get('id'))
        reserved = set()
        for e in evaluations:
            if e.get("state") in ("queued", "starting", "running", "stopping"):
                reserved.update(int(g) for g in e.get("gpus", []) if str(g).isdigit())
        sim = choose_sim(local_gpus(), reserved, c["episodes"])
        if sim is None:
            return None
        policy_jobs = rows(self.inference.snapshot())
        occupied_gpus = {j.get('gpu_index') for j in policy_jobs if j.get('state') not in ('failed','stopped','exited','complete')}
        # Do not start a second model on the same GPU; never use another live
        # training run's GPU implicitly. The owning run's GPUs are eligible.
        own = set(job.get('gpus', [])) if job.get('worker_alive') else set()
        unrelated = {g for peer in self.training_jobs() if peer.get('id') != job.get('id')
                     and (peer.get('worker_alive') or peer.get('state') in ('queued','waiting_for_gpus','starting','running'))
                     for g in peer.get('gpus', [])}
        candidates = [g for g in catalog['gpus'] if free_mib(g) > 8 * 1024
                      and g['index'] not in occupied_gpus and (g['index'] not in unrelated or g['index'] in own)]
        if "inference_gpu" in c:
            candidates = [g for g in candidates if g["index"] == c["inference_gpu"]]
        training_gpus = own
        candidates.sort(key=lambda g: (g["index"] not in training_gpus, -free_mib(g), g["index"]))
        if not candidates:
            return None
        gpu, n = sim
        key = "auto-" + hashlib.sha256(json.dumps([plan["run"], checkpoint["optimizer_step"], sha, c], sort_keys=True).encode()).hexdigest()[:32]
        occupied = {j.get("port") for j in policy_jobs if j.get("state") not in ("failed", "stopped")}
        port = next((p for p in range(5580, 5680) if p not in occupied), None)
        if port is None:
            return None
        task = "make_microwave_popcorn"
        host = catalog["host"]
        inference = dict(checkpoint=checkpoint["path"], gpu_index=candidates[0]["index"], port=port,
                         source_dir=catalog["source_dir"], python_path=catalog["python_path"],
                         task=task, language_mode=checkpoint["language_mode"])
        evaluation = dict(version="V_0_0", benchmark="b1k2026", protocol="b1k2026_websocket",
                          task=task, instance=instance, seed=c["seed"], rollouts=c["episodes"] // n,
                          gpu_index=gpu, policy_host=host, policy_port=port, use_existing_policy=True,
                          video_steps_per_render=24, record_video=True, notes=key, attempt=1,
                          model_role="self_trained", language_mode=checkpoint["language_mode"],
                          checkpoint=checkpoint["path"], checkpoint_sha256=sha, engineering_only=True)
        if selection:
            evaluation["stage_selection"] = selection
        if n == 2:
            evaluation.update(policy_endpoints=[dict(host=host, port=port)] * 2,
                              environment_gpus=[gpu, gpu], instances=[instance, instance] if selection else [0, 1])
        return dict(id=key, benchmark="b1k2026", device="local", inference_device="a100",
                    inference=inference, evaluation=evaluation)
