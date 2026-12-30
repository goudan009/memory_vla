"""Persistent checkpoint evaluation plans; submission uses EvaluationPipeline."""
import copy
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from workbench.maintenance import maintenance_guard, MaintenanceBusy

TERMINAL = {"complete", "failed", "review", "cancelled", "existing"}
ACTIVE = {"queued", "starting", "loading", "initializing"}
WAITING_ITEMS = {"waiting_checkpoint", "waiting_resources", "waiting_previous_evaluation", "queued", "pending"}

def dispatch_order(plan, step):
    item = plan["items"][str(step)]
    return (-int(item.get("priority", 0)), plan.get("created_at", 0), int(step), plan["id"])

def eligible_items(plans):
    """Priority first; held or already submitted items never dispatch again."""
    return sorted(((p, step) for p in plans for step, item in p["items"].items()
                   if (item["state"] in WAITING_ITEMS and not item.get("pipeline_id")
                   and not item.get("evaluation_id")) or (item["state"] == "resume_queued"
                   and item.get("user_paused") and item.get("evaluation_id"))),
                  key=lambda pair: dispatch_order(*pair))



def validate_config(config, training=None):
    if not isinstance(config, dict) or set(config) - {"steps", "episodes", "scope", "stage_selection", "seed", "paired_instance_seeds", "inference_gpu", "inference_gpus", "require_dual_environment", "stage_budget_steps", "door_condition", "capture_job_id", "diagnostic_mode", "environment_count", "restart_plan_id", "recovery_mode", "simulation_gpu"}:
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
    paired = config.get("paired_instance_seeds")
    if paired is not None:
        if scope != "full":
            raise ValueError("paired_instance_seeds 仅支持完整 Task40 公平对照")
        from benchmarks.b1k2026.evaluation.full_scene_protocol import validate_paired_instance_seeds
        paired = validate_paired_instance_seeds(tuple(range(301, 311)), paired)
    if "simulation_gpu" in config and (paired is None or type(config["simulation_gpu"]) is not int
            or config["simulation_gpu"] not in (0, 1)):
        raise ValueError("指定 4090 GPU 仅支持完整 Task40 配对评估，GPU 为 0 或 1")
    if gpu is not None and (type(gpu) is not int or gpu < 0):
        raise ValueError("推理 GPU 不正确")
    gpus = config.get('inference_gpus')
    if gpus is not None and (gpu is not None or not isinstance(gpus, list) or not gpus
                            or any(type(g) is not int or g < 0 for g in gpus) or len(set(gpus)) != len(gpus)):
        raise ValueError('推理 GPU 优先顺序不正确')
    dual = config.get('require_dual_environment', False)
    if type(dual) is not bool or (dual and episodes % 2):
        raise ValueError('双环境需要偶数回合预算')
    selection = config.get("stage_selection")
    if (scope == "stage") != isinstance(selection, dict):
        raise ValueError("分阶段评估需要明确阶段选择")
    budget = config.get("stage_budget_steps")
    if budget is not None and (type(budget) is not int or not 1 <= budget <= 10000 or scope != "stage" or selection.get("execution") != "independent" or len(selection.get("stage_ids", [])) != 1):
        raise ValueError("显式步数预算需要单个独立阶段，1..10000步")
    capture = config.get("capture_job_id")
    if capture is not None and (scope != "stage" or not isinstance(capture,str) or not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{8}",capture)):
        raise ValueError("指定已登记的阶段快照作业 ID")
    condition = config.get("door_condition")
    if condition is not None and (condition not in ("open","closed") or scope != "stage" or selection.get("execution") != "independent" or selection.get("stage_ids") != ["task040_1967bff4ce71"]):
        raise ValueError("门状态干预只支持独立抓袋阶段")
    if training is not None:
        if training.get("benchmark") != "b1k2026" or training.get("preflight_only") or training.get("engineering_only"):
            raise ValueError("自动评估只绑定 B1K-2026 正式训练")
        ft = training.get("finetune", {})
        total, interval = ft.get("max_steps"), ft.get("save_steps")
        explicit = training.get("checkpoint_steps")
        def scheduled(step):
            return step == total or (step in explicit if isinstance(explicit, list)
                else type(interval) is int and interval > 0 and step % interval == 0)
        if type(total) is not int or any(s > total or not scheduled(s) for s in steps):
            raise ValueError("评估步数必须是正式训练保存点")
        trained = training.get("stage_selection")
        if trained and scope == "full":
            raise ValueError("专项训练不能安排完整评估")
        if trained and selection and (not set(selection.get("stage_ids", [])) <= set(trained.get("stage_ids", [])) or selection.get("registry_sha256") != trained.get("registry_sha256") or selection.get("language") != trained.get("language")):
            raise ValueError("评估阶段超出训练数据范围")
    mode = config.get("diagnostic_mode", "vision")
    if mode not in ("video", "vision"):
        raise ValueError("请选择视频快速评估或完整视觉诊断")
    result = dict(steps=sorted(steps), episodes=episodes, scope=scope, seed=seed, diagnostic_mode=mode)
    if paired is not None:
        result["paired_instance_seeds"] = paired
        if "simulation_gpu" in config:
            result["simulation_gpu"] = config["simulation_gpu"]
    if "recovery_mode" in config:
        if (config["recovery_mode"] not in ("native-v1", "feedback-v1")
                or scope != "stage" or selection.get("execution") != "independent"
                or selection.get("stage_ids") != ["task040_8f4e844fcf43"]
                or mode != "video" or not dual or config.get("environment_count") is not None
                or not capture or not budget or condition is not None):
            raise ValueError("纠偏对照需要固定的开门快照、步数和双环境视频评估")
        result["recovery_mode"] = config["recovery_mode"]
    count = config.get("environment_count")
    if count is not None:
        if type(count) is not int or count != 3 or scope != "stage" or mode != "video" or episodes < count:
            raise ValueError("explicit three environments require stage video evaluation")
        result["environment_count"] = count
    restart = config.get("restart_plan_id")
    if restart is not None:
        if not isinstance(restart, str) or not re.fullmatch(r"[a-f0-9]{24}", restart) or len(steps) != 1:
            raise ValueError("explicit restart requires one prior plan and checkpoint")
        result["restart_plan_id"] = restart
    if capture is not None:
        result["capture_job_id"] = capture
    if condition is not None:
        result["door_condition"] = condition
    if budget is not None:
        result["stage_budget_steps"] = budget
    if selection is not None:
        result["stage_selection"] = copy.deepcopy(selection)
    if gpu is not None:
        result["inference_gpu"] = gpu
    if gpus is not None:
        result['inference_gpus'] = list(gpus)
    if dual:
        result['require_dual_environment'] = True
    return result


def validate_configs(config, training=None):
    if not isinstance(config, list):
        return validate_config(config, training)
    if not 1 <= len(config) <= 16:
        raise ValueError("请选择 1–16 个独立自动评估计划")
    result = [validate_config(item, training) for item in config]
    seen = set()
    for item in result:
        selection = copy.deepcopy(item.get("stage_selection"))
        if selection is None and item["scope"] == "training" and training:
            selection = copy.deepcopy(training.get("stage_selection"))
        if selection:
            selection["stage_ids"] = sorted(selection.get("stage_ids", []))
        for step in item["steps"]:
            key = json.dumps([step, selection, item["episodes"], item["seed"], item.get("paired_instance_seeds"), item.get("stage_budget_steps"), item.get("door_condition"), item.get("capture_job_id"), item.get("diagnostic_mode", "vision"), item.get("recovery_mode")], sort_keys=True)
            if key in seen:
                raise ValueError("同一保存点和评估协议不得重复选择")
            seen.add(key)
    return result


def is_formal_task40_training(training):
    """Return whether a request is a new formal B1K-2026 Task40 training."""
    if not isinstance(training, dict) or training.get("benchmark") != "b1k2026":
        return False
    if training.get("method_family") == "ACT":
        return False
    if training.get("engineering_only") is not False:
        return False
    if training.get("preflight_only", False) is not False:
        return False
    if training.get("performance_only", False) is not False:
        return False
    tasks = training.get("tasks")
    if tasks is None and training.get("task") is not None:
        tasks = [training["task"]]
    if tasks is not None:
        return isinstance(tasks, list) and tasks == [40]
    # Current N1.7 training templates identify Task40 through their registered
    # data manifest but do not carry a separate task field.
    values = [
        training.get("data_manifest"),
        training.get("dataset"),
        training.get("run_id"),
    ]
    return any(isinstance(value, str) and "task40" in value.lower() for value in values)


def default_training_config(training):
    """Build the visible default for a new formal Task40 training run."""
    if not is_formal_task40_training(training):
        return None
    finetune = training.get("finetune")
    if not isinstance(finetune, dict):
        raise ValueError("正式训练缺少 finetune 配置，无法登记默认自动评估")
    total = finetune.get("max_steps")
    interval = finetune.get("save_steps")
    if type(total) is not int or total <= 0:
        raise ValueError("正式训练总步数不正确，无法登记默认自动评估")
    explicit = training.get("checkpoint_steps")
    if explicit is not None:
        if (not isinstance(explicit, list) or not explicit
                or any(type(step) is not int or step <= 0 or step > total for step in explicit)):
            raise ValueError("正式训练 checkpoint_steps 不正确，无法登记默认自动评估")
        steps = set(explicit)
        steps.add(total)
    else:
        if type(interval) is not int or interval <= 0:
            raise ValueError("正式训练保存间隔不正确，无法登记默认自动评估")
        steps = set(range(interval, total + 1, interval))
        steps.add(total)
    config = dict(
        steps=sorted(steps),
        episodes=10,
        scope="training",
        seed=42,
        require_dual_environment=True,
    )
    return validate_config(config, training)


def resolve_training_config(training, requested=None, *, explicit=False):
    """Resolve opt-out/default/explicit auto-evaluation for training requests."""
    if requested is False:
        return None
    if not is_formal_task40_training(training):
        if explicit:
            raise ValueError("自动评估当前仅支持 B1K-2026 Task40 正式训练")
        return None
    defaults = default_training_config(training)
    if not explicit:
        return defaults
    if isinstance(requested, list):
        if any(not isinstance(item, dict) for item in requested):
            raise ValueError("自动评估列表必须为配置对象")
        return validate_configs([{**defaults, **item} for item in requested], training)
    if not isinstance(requested, dict):
        raise ValueError("自动评估配置必须是 JSON 对象、列表或 false")
    config = copy.deepcopy(defaults)
    config.update(copy.deepcopy(requested))
    return validate_config(config, training)


def transient_inference_port_failure(pipeline):
    """Return safe retry evidence for a pre-start inference port collision."""
    if not isinstance(pipeline, dict):
        return None
    if (pipeline.get("state") != "failed"
            or pipeline.get("error_phase") != "inference_start"
            or pipeline.get("evaluation_id")
            or pipeline.get("service")):
        return None
    message = str(pipeline.get("message") or "")
    lowered = message.lower()
    port_conflict = (
        ("推理端口" in message and "已占用" in message)
        or "address already in use" in lowered
        or "eaddrinuse" in lowered
    )
    if not port_conflict:
        return None
    request = pipeline.get("request") or {}
    inference = request.get("inference") or {}
    evaluation = request.get("evaluation") or {}
    port = inference.get("port", evaluation.get("policy_port"))
    if type(port) is not int:
        return None
    return dict(
        pipeline_id=pipeline.get("id"),
        phase="inference_start",
        error_type=pipeline.get("error_type"),
        message=message[:1000],
        port=port,
        host=evaluation.get("policy_host"),
    )


def verified_parallel_argv_start_failure(receipt, item, checkpoint, config, pipelines, evaluations):
    """Prove an unstarted stage failure before accepting an explicit replacement."""
    if (config.get("scope") != "stage" or not config.get("stage_selection")
            or item.get("state") != "review" or item.get("evaluation_id")
            or not item.get("pipeline_id") or not item.get("checkpoint_sha256")
            or item.get("user_paused")):
        return False
    message = str(receipt.get("message", ""))
    if (receipt.get("id") != item["pipeline_id"] or receipt.get("state") != "failed"
            or receipt.get("error_phase") != "evaluation_start"
            or receipt.get("error_type") != "OSError" or receipt.get("evaluation_id")
            or message != item.get("message")
            or not re.fullmatch(r"\[Errno 7\] Argument list too long: '/[^'\r\n]+/bin/python(?:3(?:\.\d+)?)?'", message)):
        return False
    def request(p):
        return (p.get("request") or {}).get("evaluation") or {}
    requested = request(receipt)
    sha = item["checkpoint_sha256"]
    if requested.get("checkpoint") != checkpoint or requested.get("checkpoint_sha256") != sha:
        return False
    if requested.get("task") != "make_microwave_popcorn" or requested.get("stage_selection") != config["stage_selection"]:
        return False
    for key in ("seed", "stage_budget_steps", "door_condition", "capture_job_id", "recovery_mode"):
        if requested.get(key) != config.get(key):
            return False
    if any(requested.get(k) for k in ("resume", "resume_job_id", "additional_episodes")):
        return False
    if len(requested.get("policy_endpoints") or []) < 2:
        return False
    for p in pipelines:
        req=request(p)
        if (p.get("id") != receipt["id"]
                and (req.get("checkpoint") == checkpoint or req.get("checkpoint_sha256") == sha)
                and p.get("state") not in ("failed","deleted","complete","cancelled","stopped")
                and not (p.get("state") == "submitted" and p.get("evaluation_id") and any(
                    e.get("id") == p["evaluation_id"] and e.get("state") in ("complete","failed","cancelled","stopped")
                    for e in evaluations))
                and (not req.get("stage_selection") or req.get("stage_selection") == requested["stage_selection"])):
            return False
    for e in evaluations:
        if e.get("checkpoint") != checkpoint and e.get("checkpoint_sha256") != sha:
            continue
        if e.get("state") in ("failed", "cancelled", "stopped"):
            continue
        selection=(e.get("evaluation_request") or {}).get("stage_selection") or (e.get("stage_plan") or {}).get("selection")
        if not selection and e.get("id"):
            binding=next((p for p in pipelines if p.get("evaluation_id")==e["id"]
                          and request(p).get("checkpoint_sha256")==sha),None)
            if binding is not None:
                selection=request(binding).get("stage_selection")
                if not selection and request(binding).get("paired_instance_seeds") is not None:
                    continue  # Verified full-task pipeline is not this stage.
        if not selection and e.get("state") != "complete":
            return False
        if isinstance(selection,dict) and selection.get("stage_ids") == requested["stage_selection"].get("stage_ids"):
            return False
    return True


def _paused_different_protocol(row, config):
    """Ignore only identifiable, stopped history of another protocol, never a live/unknown run."""
    if (row.get("state") != "paused" or type(row.get("returncode")) is not int
            or row.get("active") or config.get("scope") != "full" or not config.get("paired_instance_seeds")):
        return False
    stage = (row.get("stage_plan") or {}).get("selection") or {}
    if isinstance(stage, dict) and stage.get("stage_ids"):
        return True
    # Detail rows keep the old argv even after exit, and need not expose
    # evaluation_request. Read the immutable launch identity for legacy smoke.
    try:
        job = json.loads((Path(row["output"]) / "job.json").read_text())
    except (KeyError, OSError, ValueError, TypeError):
        return False
    if not isinstance(job, dict) or not row.get("id") or job.get("job_id") != row["id"]:
        return False
    req = job.get("request")
    if not isinstance(req, dict) or not req or req.get("paired_instance_seeds") or job.get("paired_instance_seeds"):
        return False
    count = job.get("requested_episodes", job.get("rollouts"))
    return (job.get("checkpoint_sha256") == row.get("checkpoint_sha256")
            and type(count) is int and count == 1 and config["episodes"] > 1)


def paired_restart_unoccupied(receipt, sha, checkpoint, wanted, evaluations, pipelines):
    """Unpaired results of the same weight must not block a paired restart."""
    def req(p):
        return (p.get("request") or {}).get("evaluation") or {}
    for e in evaluations:
        if e.get("checkpoint") != checkpoint and e.get("checkpoint_sha256") != sha:
            continue
        current=(e.get("evaluation_request") or {}).get("paired_instance_seeds")
        binding=None
        if e.get("id"):
            binding=next((p for p in pipelines if p.get("evaluation_id")==e["id"]
                          and req(p).get("checkpoint_sha256")==sha),None)
            if current is None and binding is not None:
                current=req(binding).get("paired_instance_seeds")
        if current == wanted:
            return False
        if current is None and binding is None and e.get("state") not in (
                "complete","failed","stopped","cancelled","exited"):
            return False
    return not any(p.get("id") != receipt.get("id")
                   and req(p).get("checkpoint")==checkpoint
                   and req(p).get("checkpoint_sha256")==sha
                   and req(p).get("paired_instance_seeds")==wanted
                   and p.get("state") not in ("failed","deleted","cancelled","stopped")
                   for p in pipelines)


def transient_inference_capacity_failure(pipeline, item, job, step):
    r=(pipeline.get("request") or {}).get("evaluation") or {}
    port=r.get("policy_port")
    if (not job or pipeline.get("id") != item.get("pipeline_id")
            or pipeline.get("state")!="failed" or pipeline.get("error_phase")!="evaluation_prepare"
            or pipeline.get("error_type")!="ValueError" or pipeline.get("evaluation_id")
            or item.get("evaluation_id") or item.get("user_paused")
            or pipeline.get("message")!="推理服务会话容量不足；旧版仅支持单环境，请启动新版共享服务（最多 4 环境）"
            or not item.get("checkpoint_sha256") or r.get("checkpoint_sha256")!=item["checkpoint_sha256"]
            or r.get("task")!="make_microwave_popcorn" or type(port) is not int
            or not AutoEvaluation._pipeline_for_step(pipeline,job,step)):
        return None
    return port


def transient_sim_gpu_failure(pipeline):
    """Exact native start guard runs before job identity, output or Popen."""
    return (pipeline.get("state") == "failed"
            and pipeline.get("error_phase") == "evaluation_start"
            and pipeline.get("error_type") == "ValueError"
            and not pipeline.get("evaluation_id")
            and pipeline.get("message") == "该 GPU 已有工作台评估，请选择另一张 GPU 或等待结束")


def _verified_zero_failure(pipeline, evaluations, item, *, heartbeat=False):
    """Only retry an exact, terminal, zero-result Isaac initialization failure.

    A missing receipt, partial rollout, user pause, or unknown failure is not
    evidence that replay is safe. Keep failed artifacts and submit a new ID.
    """
    if (not pipeline or pipeline.get("state") != "submitted"
            or item.get("policy_heartbeat_retries" if heartbeat else "startup_environment_retries", 0) >= 1
            or item.get("user_paused")):
        return False
    eid = pipeline.get("evaluation_id")
    request = pipeline.get("request") or {}
    sha = (request.get("evaluation") or {}).get("checkpoint_sha256")
    if not eid or not sha or sha != item.get("checkpoint_sha256"):
        return False
    if item.get("evaluation_id") not in (None, eid):
        return False
    records = [e for e in evaluations if e.get("id") == eid]
    if not records or any(e.get("state") != "failed" for e in records):
        return False
    if any(e.get("native_metrics") or e.get("native_results")
           or e.get("native_episode_keys") or e.get("result_ready")
           or (e.get("progress") or {}).get("completed_episodes", 0)
           for e in records):
        return False
    for e in records:
        if e.get("checkpoint_sha256") != sha or not e.get("output"):
            continue
        root = Path(e["output"])
        # Native JSON is the authoritative episode boundary. Incomplete or
        # unparseable files are not permission to run the whole batch again.
        if heartbeat and (not root.is_dir() or any(root.glob("json/*.json"))
                          or any(root.glob("env*/json/*.json"))):
            continue
        logs = sorted(root.glob("env*/evaluator.log"))
        if not logs and (root / "evaluator.log").is_file():
            logs = [root / "evaluator.log"]
        expected = len((request.get("evaluation") or {}).get("environment_gpus") or [0])
        if len(logs) != expected:
            continue
        try:
            tails = []
            for log in logs:
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 65536))
                    tails.append(stream.read(65536).decode("utf-8", errors="replace"))
        except OSError:
            continue
        if heartbeat:
            reason = ("RuntimeError: Websocket connection error: received 1011 (internal error) "
                      "keepalive ping timeout; then sent 1011 (internal error) keepalive ping timeout")
            if all(reason in tail for tail in tails):
                return True
            continue
        if all("RuntimeError: isolated Isaac extension path is not a symlink:" in tail
               or "RuntimeError: unexpected isolated Isaac extension link:" in tail
               for tail in tails):
            return True
    return False


def verified_isaac_startup_failure(pipeline, evaluations, item):
    return _verified_zero_failure(pipeline, evaluations, item)


def verified_paired_heartbeat_failure(pipeline, evaluations, item, config):
    """Retry only a newly failed paired full batch, once, from the original physical starts."""
    seeds = config.get("paired_instance_seeds")
    req = ((pipeline or {}).get("request") or {}).get("evaluation") or {}
    if (not isinstance(seeds, dict) or not seeds or len(seeds) != config.get("episodes")
            or config.get("scope") != "full" or config.get("restart_plan_id")
            or req.get("paired_instance_seeds") != seeds or req.get("stage_selection")
            or item.get("state") not in ("evaluating", "submitting", "submitted")):
        return False
    return _verified_zero_failure(pipeline, evaluations, item, heartbeat=True)


def _fresh_native_stage_worker(row, folder, evaluator):
    """Exact live child of the registered launcher, not an old appended log."""
    from workbench.jobs.benchmarks import process_start
    pid,started=row.get('pid'),row.get('process_start')
    if type(pid) is not int or pid<=0 or started is None:
        return False
    try:
        if process_start(pid)!=str(started):
            return False
        if (folder/'stage_crash_recovery.json').exists():
            # Older workers append logs across retries; these may contain
            # valid prior ticks but cannot certify a currently starting child.
            return False
        if any((folder/name).is_symlink() for name in ('runner.json','stage-native-spec.json','evaluator.log')):
            return False
        runner=json.loads((folder/'runner.json').read_text())
        spec=json.loads((folder/'stage-native-spec.json').read_text())
        argv=runner.get('evaluator_argv')
        if (runner.get('state')!='ready' or not isinstance(argv,list) or len(argv)!=8
                or argv[1:4]!=['-u','-m','benchmarks.b1k2026.evaluation.stage_native']
                or argv[4:]!=['--spec',str(folder/'stage-native-spec.json'),'--output',str(folder)]):
            return False
        if (spec.get('stage_plan')!=evaluator.get('stage_plan')
                or runner.get('checkpoint_sha256')!=evaluator['stage_plan'].get('checkpoint_sha256')
                or runner.get('instance_indices')!=evaluator.get('instance_indices')
                or runner.get('evaluation_seed')!=evaluator.get('seed')
                or spec.get('stage_chunk_sha256')!=evaluator.get('stage_chunk_sha256')):
            return False
        # Parent wrapper is the registered launcher. A parallel worker adds
        # one runner child, so use a bounded descendant walk (no /proc scan).
        todo=[pid];seen=set();matched=[]
        log=(folder/'evaluator.log').resolve(strict=True)
        for _ in range(4):
            more=[]
            for child in todo:
                if child in seen:
                    continue
                seen.add(child)
                proc=Path('/proc')/str(child)
                try:
                    ident=process_start(child)
                    command=(proc/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
                    if ident and command==argv and (proc/'fd/1').resolve(strict=True)==log:
                        matched.append((child,ident))
                    more.extend(int(v) for v in (proc/'task'/str(child)/'children').read_text().split())
                except (OSError,ValueError,IndexError):
                    continue
            todo=more
            if not todo:
                break
        return (len(matched)==1 and process_start(matched[0][0])==matched[0][1]
            and process_start(pid)==str(started))
    except (OSError,ValueError,TypeError,KeyError,IndexError,RuntimeError):
        return False


def _native_stage_layout(row, root):
    """Bind actual worker directories and one-env specs to the frozen job."""
    path=root/'job.json'
    if path.is_symlink() or root.resolve()!=root:
        return None
    plan=json.loads(path.read_text())
    identity=row.get('job_id') or row.get('id')
    stage=plan.get('stage_plan') or {}
    evaluator=plan.get('evaluator') or {}
    if (not isinstance(identity,str) or not identity or plan.get('job_id')!=identity
            or plan.get('kind')!='b1k2026_websocket' or plan.get('stage_protocol')!='diagnostic-stage-v1'
            or stage.get('protocol')!='diagnostic-stage-v1' or plan.get('output')!=str(root)
            or not isinstance(stage.get('units'),list) or not stage['units']
            or stage.get('checkpoint_sha256')!=plan.get('checkpoint_sha256')
            or plan.get('resume_from') or plan.get('resume_history')):
        return None
    observed_stage=row.get('stage_plan')
    if isinstance(observed_stage,dict) and isinstance(observed_stage.get('units'),list) and observed_stage!=stage:
        return None
    # Fresh launch directory only: old append/restart traces are not warm proof.
    def valid_worker(spec, folder, expected):
        return (isinstance(spec,dict) and type(spec.get('num_envs')) is int and spec['num_envs']==1
                and spec.get('output')==str(folder) and spec.get('stage_plan')==expected
                and isinstance(expected.get('units'),list) and bool(expected['units'])
                and bool(spec.get('instance_indices')) and type(spec.get('seed')) is int
                and not folder.is_symlink())
    parallel=plan.get('parallel_environments') or []
    if not parallel:
        if stage.get('environments') or (plan.get('request') or {}).get('policy_endpoints'):
            return None
        workers=[(root,evaluator)] if valid_worker(evaluator,root,stage) else []
    else:
        children=stage.get('environments') or []
        if (not isinstance(parallel,list) or len(parallel)>4 or len(parallel)!=len(children)):
            return None
        registered={c['output']:c['plan'] for c in children}
        workers=[]
        for child in parallel:
            folder=Path(child['output'])
            if (folder.parent!=root or not re.fullmatch(r'env[0-9]+',folder.name)
                    or folder.name not in registered
                    or not valid_worker(child.get('eval_spec'),folder,registered[folder.name])):
                return None
            workers.append((folder,child['eval_spec']))
        if len({folder for folder,_ in workers})!=len(workers):
            return None
    count=row.get('environment_count')
    if not workers or (count is not None and (type(count) is not int or count!=len(workers))):
        return None
    return workers


def _stage_chunk_first_ack(folder, evaluator):
    """Legacy and new K16 both journal only after the server commit."""
    import math
    stage=evaluator['stage_plan']
    if stage.get('stage_chunk_ack') is not True:
        return evaluator.get('stage_chunk_ack') is not True
    if evaluator.get('stage_chunk_ack') is not True:
        return False
    journal=folder/'stage_chunk_applied'
    if journal.is_symlink() or journal.resolve()!=journal:
        return False
    for unit in stage['units']:
        unit_id=unit.get('unit_id')
        if not isinstance(unit_id,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',unit_id):
            return False
        path=journal/(unit_id+'.jsonl')
        if path.is_symlink():
            return False
        try:
            with path.open('rb') as f:
                line=f.readline(65536)
            if not line.endswith(b'\n'):
                continue
            rec=json.loads(line)
            a,b=rec.get('a_applied'),rec.get('a_final')
            connection=rec.get('connection_id')
            if (rec.get('event')=='stage_chunk_applied'
                    and rec.get('dispatch_status')=='client_application_acknowledged'
                    and type(rec.get('control_tick')) is int and rec['control_tick']==1
                    and type(rec.get('chunk_index')) is int and rec['chunk_index']==0
                    and type(rec.get('execution_steps')) is int and rec['execution_steps']==16
                    and isinstance(connection,str) and re.fullmatch(r'[0-9a-f]{32}',connection)
                    and type(rec.get('epoch')) is int and rec['epoch']>=1
                    and type(rec.get('tick')) is int and rec['tick']>=1
                    and isinstance(a,list) and isinstance(b,list) and len(a)==len(b)==23 and a==b
                    and all(type(v) in (int,float) and math.isfinite(v) for v in a+b)):
                return True
        except (OSError,ValueError,TypeError,AttributeError,OverflowError):
            continue
    return False


def _native_stage_stepped(log):
    """These structured events are emitted only by stage_native's completed
    backend step callback, after native application (and K16 ACK). Read only
    known registered fresh workers; historical prose or fake numeric tick
    fields from other events never release startup."""
    import math
    for line in log.splitlines():
        for prefix in (b'STAGE_MILESTONE ',b'STAGE_PROGRESS '):
            if not line.startswith(prefix):
                continue
            try:
                obj=json.loads(line[len(prefix):])
                if type(obj.get('tick')) is not int or obj['tick']<=0:
                    continue
                if prefix==b'STAGE_MILESTONE ':
                    if obj.get('event')=='first_native_step_completed' and obj['tick']==1:
                        return True
                else:
                    seconds=obj.get('elapsed_s')
                    timing=obj.get('mean_seconds')
                    if (type(seconds) in (int,float) and math.isfinite(seconds) and seconds>=0
                            and isinstance(timing,dict) and 'infer' in timing and 'observe' in timing
                            and all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in timing.values())):
                        return True
            except (ValueError,TypeError,AttributeError):
                continue
    return False


def simulation_warmed(row):
    """Do not release a startup reservation until every worker has stepped."""
    row=row or {}
    output = row.get("output")
    if not output:
        return False
    root = Path(output)
    def tail(path):
        with path.open("rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 65536))
            return f.read()
    is_stage=bool(row.get('stage_protocol') or row.get('stage_plan') or (row.get('request') or {}).get('stage_selection'))
    try:
        if (root/'job.json').is_file():
            frozen=json.loads((root/'job.json').read_text())
            is_stage=is_stage or bool(frozen.get('stage_protocol') or frozen.get('stage_plan'))
        if is_stage:
            workers=_native_stage_layout(row,root)
            return bool(workers) and all(_fresh_native_stage_worker(row,folder,evaluator)
                and _native_stage_stepped(tail(folder/'evaluator.log'))
                and _stage_chunk_first_ack(folder,evaluator) for folder,evaluator in workers)
        parallel = row.get("parallel_environments") or []
        count = len(parallel) or row.get("environment_count") or 2
        if type(count) is not int or count < 1:
            return False
        logs = ([root / "evaluator.log"] if count == 1 else
                [root / f"env{n:02d}" / "evaluator.log" for n in range(1, count + 1)])
        return all(b"first_native_step_completed" in tail(path) for path in logs)
    except (OSError,ValueError,TypeError,KeyError,AttributeError,RuntimeError):
        return False


def reserve_pipeline_resources(catalog, pipelines, evaluations):
    """Keep submitted starts reserved across a stale evaluation snapshot."""
    observed = {e.get("id"): e.get("state") for e in evaluations}
    observed_rows = {e.get("id"): e for e in evaluations}
    terminal = {"complete", "failed", "cancelled", "stopped", "paused", "interrupted", "exited"}
    for p in pipelines:
        state = p.get("state")
        observed_state = observed.get(p.get("evaluation_id"))
        if state == "submitted" and observed_state is None and p.get("updated_at"):
            # A missing historical receipt must not reserve an entire card
            # forever; current native inventory is authoritative after the
            # bounded handoff window. Native start still checks real workers.
            try:
                if time.time()-time.mktime(time.strptime(p["updated_at"], "%Y-%m-%d %H:%M:%S")) > 300:
                    continue
            except (ValueError, TypeError, OverflowError):
                pass
        if state not in ACTIVE and not (state == "submitted" and observed_state not in terminal):
            continue
        req = p.get("request") or {}
        ev, inf = req.get("evaluation") or {}, req.get("inference") or {}
        if req.get("device") == "local" and (observed_state != "running"
                or not simulation_warmed(observed_rows.get(p.get("evaluation_id")))):
            catalog["startup_sim_gpus"].update(g for g in (ev.get("environment_gpus") or [ev.get("gpu_index")]) if type(g) is int)
        # A submitted receipt is already an accepted startup, even before the
        # native evaluation snapshot exposes its worker. Keep its A100 and
        # policy-port reservations just like the earlier startup states.
        if req.get("inference_device") == "a100":
            if type(inf.get("gpu_index")) is int:
                catalog["startup_inference_gpus"].add(inf["gpu_index"])
            if type(ev.get("policy_port")) is int:
                catalog["startup_ports"].add(ev["policy_port"])


def rows(value):
    return value.get("jobs", []) if isinstance(value, dict) else value


class AutoEvaluation:
    def __init__(self, directory, pipeline, adapter, resource_lock, interval=15):
        self.directory = Path(directory)
        self.pipeline, self.adapter, self.resource_lock = pipeline, adapter, resource_lock
        self.interval = interval
        self.lock = threading.RLock()
        self.tick_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.wake_event = threading.Event()
        self.plans = {}
        self.pending_directory = self.directory / "pending"
        self.pending = {}
        self.last_error = None
        self._last_review_scan = None
        for path in self.directory.glob("*.json"):
            value = json.loads(path.read_text())
            if value["id"] != path.stem:
                raise ValueError("自动评估计划身份不一致")
            self.plans[value["id"]] = value
        if self.pending_directory.is_dir():
            for path in self.pending_directory.glob("*.json"):
                value = json.loads(path.read_text())
                if value["id"] != path.stem:
                    raise ValueError("自动评估待登记身份不一致")
                self.pending[value["id"]] = value

    def _save(self, plan):
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / (plan["id"] + ".json")
        tmp = path.with_suffix(".pending")
        tmp.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def _save_pending(self, record):
        self.pending_directory.mkdir(parents=True, exist_ok=True)
        path = self.pending_directory / (record["id"] + ".json")
        tmp = path.with_suffix(".pending")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    @staticmethod
    def _pending_id(run, config):
        return hashlib.sha256(json.dumps([run, config], sort_keys=True).encode()).hexdigest()[:24]

    def _clear_pending_locked(self, run, config):
        for key, record in list(self.pending.items()):
            if record.get("run") == run and record.get("config") == config:
                path = self.pending_directory / (key + ".json")
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                self.pending.pop(key, None)

    def queue_registration(self, run, config, *, training_receipt=None, error=None):
        """Persist a failed post-start registration for later idempotent retry."""
        config = validate_configs(config)
        key = self._pending_id(run, config)
        with self.lock:
            if any(plan.get("run") == run and plan.get("config") == config
                   for plan in self.plans.values()):
                return None
            for record in self.pending.values():
                if record.get("run") == run and record.get("config") != config:
                    raise ValueError("该训练已有不同配置的待补自动评估登记")
            now = time.time()
            previous = self.pending.get(key)
            receipt = {}
            if isinstance(training_receipt, dict):
                receipt = {
                    field: training_receipt.get(field)
                    for field in ("job_id", "run_id", "pid", "state", "status", "output")
                    if training_receipt.get(field) is not None
                }
            record = dict(
                id=key,
                run=run,
                config=config,
                state="pending",
                created_at=previous.get("created_at", now) if previous else now,
                updated_at=now,
                attempts=previous.get("attempts", 0) if previous else 0,
                last_error=str(error)[:1000] if error else None,
                training_receipt=receipt,
            )
            self._save_pending(record)
            self.pending[key] = record
            self.wake_event.set()
            return copy.deepcopy(record)

    def retry_pending(self):
        """Retry durable pending registrations without holding the plan lock."""
        with self.lock:
            records = copy.deepcopy(list(self.pending.values()))
        results = []
        for record in records:
            try:
                plan = self.register(record["run"], record["config"])
            except Exception as error:
                with self.lock:
                    current = self.pending.get(record["id"])
                    if current is not None:
                        current["attempts"] = current.get("attempts", 0) + 1
                        current["last_error"] = str(error)[:1000]
                        current["updated_at"] = time.time()
                        self._save_pending(current)
                results.append(dict(id=record["id"], run=record["run"], state="pending", error=str(error)))
            else:
                results.append(dict(id=record["id"], run=record["run"], state="registered", **(
                    {"plan_ids": [item["id"] for item in plan["plans"]]} if "plans" in plan
                    else {"plan_id": plan["id"]})))
        return results

    def register(self, run, config):
        if isinstance(config, list):
            config = validate_configs(config)
            plans = []
            # Each independently persisted receipt is idempotent. A partial
            # failure keeps the complete batch in the durable pending queue.
            for item in config:
                preview = self.attach(run, item)
                plans.append(self.attach(run, item, preview=False,
                                         expected_revision=preview["expected_revision"]))
            with self.lock:
                self._clear_pending_locked(run, config)
            return dict(plans=plans)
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
                self._clear_pending_locked(run, config)
                return copy.deepcopy(old)
            plan = dict(id=key, run=run, config=config, created_at=time.time(),
                        items={str(s): dict(step=s, state="waiting_checkpoint") for s in config["steps"]})
            self._save(plan)
            self.plans[key] = plan
            self._clear_pending_locked(run, config)
            self.wake_event.set()
            return copy.deepcopy(plan)

    def _catalog(self, run_ids, jobs=None):
        """Read catalog data while supporting scoped and legacy adapter signatures."""
        if getattr(self.adapter, "scoped_dispatch", False):
            try:
                return self.adapter.catalog(run_ids=run_ids, jobs=jobs)
            except TypeError as error:
                if "jobs" not in str(error):
                    raise
        try:
            return self.adapter.catalog(run_ids=run_ids)
        except TypeError as error:
            if "run_ids" not in str(error):
                raise
            return self.adapter.catalog()

    def attach(self, run, config, *, preview=True, expected_revision=None):
        """Attach explicit checkpoint evaluations to an existing formal run."""
        if type(preview) is not bool:
            raise ValueError("预览必须为布尔值")
        config = validate_config(config)
        jobs = [j for j in self.adapter.training_jobs()
                if run in (j.get("id"), j.get("run"))]
        if len(jobs) != 1 or jobs[0].get("category") not in ("formal_training", "additive_training"):
            raise ValueError("请选择唯一正式训练")
        job = jobs[0]
        total, interval = job.get("max_steps"), job.get("checkpoint_interval")
        explicit = job.get("checkpoint_steps")
        if type(total) is not int or any(s > total for s in config["steps"]):
            raise ValueError("评估步数超出训练预算")

        def scheduled(step):
            return step == total or (step in explicit if isinstance(explicit, list)
                else type(interval) is int and interval > 0 and step % interval == 0)

        unscheduled = [s for s in config["steps"] if not scheduled(s)]
        if unscheduled:
            published = {
                c.get("optimizer_step")
                for c in self._catalog({run: set(unscheduled)}, jobs).get("checkpoints", [])
                if c.get("job_id") == run and c.get("published") is True
            }
            if not set(unscheduled) <= published:
                raise ValueError("请选择已发布或明确配置的保存点")
        from benchmarks.b1k2026.training_scope import enforce_scope
        scope = job.get("training_scope")
        if not scope or scope.get("kind") == "unknown":
            raise ValueError("训练数据范围待核实")
        if config["scope"] != "training":
            enforce_scope(scope, config.get("stage_selection"), 40)

        def protocol(candidate):
            selection = candidate.get("stage_selection")
            if candidate["scope"] == "training" and scope.get("kind") == "stage":
                selection = dict(
                    stage_ids=scope["stage_ids"],
                    registry_sha256=scope["registry_sha256"],
                    language=scope["language"],
                    execution="independent",
                )
            if selection:
                selection = copy.deepcopy(selection)
                selection["stage_ids"] = sorted(selection.get("stage_ids", []))
            return dict(selection=selection, episodes=candidate["episodes"], seed=candidate["seed"], paired_instance_seeds=candidate.get("paired_instance_seeds"), stage_budget_steps=candidate.get("stage_budget_steps"), door_condition=candidate.get("door_condition"), capture_job_id=candidate.get("capture_job_id"), diagnostic_mode=candidate.get("diagnostic_mode", "vision"), recovery_mode=candidate.get("recovery_mode"))

        def safe_failed_plan(p, reviewed_descendants):
            if p["run"] != run or protocol(p["config"]) != protocol(config):
                return False
            item = p["items"].get(str(config["steps"][0]), {})
            if item.get("state") not in ("review", "failed"):
                return False
            if not item.get("evaluation_id"):
                if (item.get("state") == "review" and item.get("pipeline_id")
                        and item.get("message") == "B1K-2026 不支持的启动参数：paired_instance_seeds"
                        and p.get("config", {}).get("paired_instance_seeds") is not None):
                    return True
                if config.get("scope") != "stage" or not str(item.get("message") or "").startswith("[Errno 7] Argument list too long:"):
                    return False
                pipelines = self.pipeline.snapshot("b1k2026")
                receipt = next((r for r in pipelines if r.get("id") == item.get("pipeline_id")), {})
                if not job.get("output"):
                    return False
                checkpoint = str(Path(job["output"]) / f'step{config["steps"][0]:06d}' / "checkpoint")
                return verified_parallel_argv_start_failure(
                    receipt, item, checkpoint, p["config"], pipelines, self.adapter.evaluations())
            records = self.adapter.evaluations()
            old = [e for e in records if e.get("id") == item["evaluation_id"]]
            if not old or any(e.get("state") not in ("paused", "stopped", "failed", "cancelled") for e in old):
                return False
            if item["state"] == "review" and config.get("scope") == "full":
                # A stopped zero-result full evaluation can be replayed only
                # with intact empty artifacts and the exact checkpoint.
                sha = item.get("checkpoint_sha256")
                if not sha or any(e.get("state") != "paused" or e.get("checkpoint_sha256") != sha
                                  or not e.get("output") or not Path(e["output"]).is_dir()
                                  or e.get("native_metrics") or e.get("native_results")
                                  or e.get("native_episode_keys") or e.get("result_ready")
                                  or (e.get("progress") or {}).get("completed_episodes", 0)
                                  or any(Path(e["output"]).glob("json/*.json"))
                                  or any(Path(e["output"]).glob("env*/json/*.json"))
                                  for e in old):
                    return False
            if item["state"] == "failed":
                sha = item.get("checkpoint_sha256")
                if not sha or not any(e.get("checkpoint_sha256") == sha for e in old):
                    return False
                if any(e.get("state") != "failed" or e.get("native_metrics")
                       or e.get("native_results") or e.get("native_episode_keys")
                       or e.get("result_ready")
                       or (e.get("progress") or {}).get("completed_episodes", 0)
                       for e in old):
                    return False
                reviewed_ids = {self.plans[d]["items"][str(config["steps"][0])].get("evaluation_id")
                                for d in reviewed_descendants}
                if any(e.get("checkpoint_sha256") == sha and e.get("state")
                       not in ("complete", "failed", "cancelled", "stopped")
                       and e.get("id") not in reviewed_ids
                       and not _paused_different_protocol(e, config) for e in records):
                    return False
            return True

        def reviewed_restarts():
            # Old plans remain immutable. Skip a predecessor only when each
            # link is the same protocol and independently safe to replace.
            target=config.get("restart_plan_id")
            chain=set()
            for _ in range(8):
                if not target:
                    return chain
                if target in chain:
                    return set()
                p=self.plans.get(target)
                if not p or not safe_failed_plan(p, chain):
                    return set()
                chain.add(target)
                target=p["config"].get("restart_plan_id")
            return set()

        key = hashlib.sha256(json.dumps([run, config], sort_keys=True).encode()).hexdigest()[:24]
        with self.lock:
            existing = None
            reviewed = reviewed_restarts()
            for p in self.plans.values():
                if p["run"] != run:
                    continue
                if p["config"] == config:
                    existing, key = p, p["id"]
                    break
                if p["id"] in reviewed:
                    continue
                if protocol(p["config"]) == protocol(config) and any(
                        str(s) in p["items"] and p["items"][str(s)]["state"] != "cancelled"
                        for s in config["steps"]):
                    raise ValueError("已有相同权重及协议的排队项，请查看原计划")
            identity = dict(run=run, output=job.get("output"), max_steps=total,
                            checkpoint_interval=interval, checkpoint_steps=explicit, training_scope=scope)
            result = dict(plan_id=key, run=run, config=config, training_identity=identity,
                          already_registered=existing is not None)
            revision = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
        if preview:
            return dict(result, expected_revision=revision)
        with self.resource_lock:
            with self.lock:
                existing = None
                reviewed = reviewed_restarts()
                for p in self.plans.values():
                    if p["run"] != run:
                        continue
                    if p["config"] == config:
                        existing, key = p, p["id"]
                        break
                    if p["id"] in reviewed:
                        continue
                    if protocol(p["config"]) == protocol(config) and any(
                            str(s) in p["items"] and p["items"][str(s)]["state"] != "cancelled"
                            for s in config["steps"]):
                        raise ValueError("已有相同权重及协议的排队项，请查看原计划")
                if existing is not None:
                    return copy.deepcopy(existing)
                if expected_revision != revision:
                    raise ValueError("训练或计划身份已变化，请重新检查配置")
                plan = dict(id=key, run=run, config=config, created_at=time.time(),
                            items={str(s): dict(step=s, state="waiting_checkpoint") for s in config["steps"]})
                self._save(plan)
                self.plans[key] = plan
                self.wake_event.set()
                return copy.deepcopy(plan)

    def snapshot(self):
        with self.lock:
            return dict(
                available=True,
                last_error=self.last_error,
                plans=copy.deepcopy(sorted(
                    self.plans.values(),
                    key=lambda p: (p.get("created_at", 0), p["id"]),
                )),
                pending=copy.deepcopy(sorted(
                    self.pending.values(),
                    key=lambda p: (p.get("created_at", 0), p["id"]),
                )),
            )

    def recover(self, request):
        """Explicit reviewed transition, never an overwrite or submission replay."""
        allowed = {'plan_id', 'request_id', 'reason', 'retry_steps', 'add_steps',
                   'hold_steps', 'allocation', 'training_identity', 'preview',
                   'confirm', 'expected_revision'}
        if not isinstance(request, dict) or set(request) - allowed:
            raise ValueError('恢复参数不正确')
        if not re.fullmatch(r'[A-Za-z0-9_-]{12,80}', str(request.get('request_id', ''))):
            raise ValueError('请提供唯一恢复请求标识')
        reason = request.get('reason')
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 2000:
            raise ValueError('请填写人工审核原因')
        for field in ('preview', 'confirm'):
            if type(request.get(field, False)) is not bool:
                raise ValueError('预览和确认必须是开关')
        if request.get('preview') and request.get('confirm'):
            raise ValueError('请先预览再确认')
        payload = {k: v for k, v in request.items() if k not in ('preview', 'confirm', 'expected_revision')}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        with self.lock:
            current = self.plans.get(request.get('plan_id'))
            if current is None:
                raise ValueError('自动评估计划不存在')
            for event in current.get('recovery_history', []):
                if event['request_id'] == request['request_id']:
                    if event['request_sha256'] != digest:
                        raise ValueError('恢复请求标识已用于其他内容')
                    return copy.deepcopy(current)
            old = copy.deepcopy(current)
        retry, added, held = (request.get(k, []) for k in ('retry_steps', 'add_steps', 'hold_steps'))
        for values in (retry, added, held):
            if not isinstance(values, list) or any(type(s) is not int or s <= 0 for s in values) or len(set(values)) != len(values):
                raise ValueError('恢复步数不正确')
        if (not retry and not added) or set(retry) & set(added) or not set(held) <= set(retry + added):
            raise ValueError('请明确恢复、新增及人工决策步骤')
        for step in retry:
            item = old['items'].get(str(step), {})
            if item.get('state') != 'review' or item.get('pipeline_id') or item.get('evaluation_id'):
                raise ValueError('只能恢复无提交收据的 review；活动、完成或未知提交须先核对')
        if any(str(step) in old['items'] for step in added):
            raise ValueError('新增步骤已存在，不得覆盖')

        jobs = [j for j in self.adapter.training_jobs() if old['run'] in (j.get('id'), j.get('run'))]
        if (len(jobs) != 1 or jobs[0].get('category') not in ('formal_training', 'additive_training')
                or jobs[0].get('state') != 'running' or not jobs[0].get('worker_alive')):
            raise ValueError('审核恢复必须核对同一正式训练真实运行中')
        job = jobs[0]
        identity = self.adapter.recovery_identity(job)
        if request.get('training_identity') != identity:
            raise ValueError('训练来源或数据身份与审核不一致，请核对 parent/manifest/recipe SHA')
        config = copy.deepcopy(old['config'])
        allocation = request.get('allocation', {})
        if not isinstance(allocation, dict) or set(allocation) - {'inference_gpus', 'require_dual_environment'}:
            raise ValueError('仅可显式调整推理优先卡及双环境资源要求')
        if allocation and any(i.get('pipeline_id') or i.get('evaluation_id') for i in old['items'].values()):
            raise ValueError('已有提交的计划不得改变资源配置')
        if 'inference_gpus' in allocation:
            config.pop('inference_gpu', None)
        config.update(allocation)
        config['steps'] = sorted(set(config['steps'] + added))
        config = validate_config(config)
        if max(config['steps']) > job.get('max_steps', 0):
            raise ValueError('计划步数超过训练预算')
        interval = job.get('checkpoint_interval')
        if interval and any(step % interval and step != job['max_steps'] for step in config['steps']):
            raise ValueError('评估步数必须是正式训练保存点')
        plan = copy.deepcopy(old)
        plan['config'] = config
        evaluations = self.adapter.evaluations()
        pipelines = self.pipeline.snapshot('b1k2026')
        for step in retry + added:
            associated = self.adapter.associated_evaluations(plan, step, job, evaluations)
            existing = self.adapter.find_existing(plan, step, evaluations)
            if any(e.get('state') != 'complete' or e.get('id') != existing for e in associated):
                raise ValueError('已有评估或活动提交，须核对原作业，不重复派发')
            if any(self._pipeline_for_step(p, job, step) for p in pipelines):
                raise ValueError('已有该权重的启动收据，不自动重发')
            item = dict(step=step, state='waiting_checkpoint', message='人工审核恢复；等待完整发布权重和资源', updated_at=time.time())
            if step in held:
                item.update(state='review', manual_gate=True, message='等待较早评估结果及人工决策；不会自动启动')
            if existing:
                item.update(state='existing', evaluation_id=existing, message='回挂已有等价完成评估，不重新启动')
            plan['items'][str(step)] = item
        revision = hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()
        if request.get('preview') is True:
            return dict(plan_id=old['id'], expected_revision=revision, training_identity=identity,
                        worker_pid=job.get('pid'), config=config, items=plan['items'])
        if request.get('confirm') is not True or request.get('expected_revision') != revision:
            raise ValueError('计划已变化或尚未确认，请重新预览恢复')
        plan['training_identity'] = identity
        plan.setdefault('recovery_history', []).append(dict(
            request_id=request['request_id'], request_sha256=digest, reason=reason,
            reviewed_at=time.time(), worker_pid=job.get('pid'), training_identity=identity,
            previous_config=old['config'], previous_items={str(s): old['items'][str(s)] for s in retry},
            retry_steps=retry, add_steps=added, hold_steps=held, allocation=allocation))
        with self.resource_lock, self.lock:
            current = self.plans.get(old['id'])
            if current is None:
                raise ValueError('自动评估计划不存在')
            for event in current.get('recovery_history', []):
                if event['request_id'] == request['request_id']:
                    if event['request_sha256'] != digest:
                        raise ValueError('恢复请求标识已用于其他内容')
                    return copy.deepcopy(current)
            if hashlib.sha256(json.dumps(current, sort_keys=True).encode()).hexdigest() != revision:
                raise ValueError('计划已变化，请重新预览恢复')
            self._save(plan)
            self.plans[old['id']] = plan
            return copy.deepcopy(plan)

    @staticmethod
    def _pipeline_for_step(pipeline, job, step):
        checkpoint = (pipeline.get('request', {}).get('evaluation') or {}).get('checkpoint')
        return bool(checkpoint and job.get('output') and
                    checkpoint == str(Path(job['output']) / f'step{step:06d}' / 'checkpoint'))

    def _update(self, key, step, **changes):
        with self.lock:
            plan = self.plans[key]
            item = plan["items"][step]
            if all(k in item and item[k] == v for k, v in changes.items()):
                return
            item.update(changes, updated_at=time.time())
            self._save(plan)

    def queue_control(self, plan_id, step, action):
        """Mutate scheduling metadata, never a scientific evaluation protocol."""
        if type(step) is not int or action not in ("promote", "hold", "release", "pause", "resume"):
            raise ValueError("无效队列操作")
        with self.resource_lock, self.lock:
            plan = self.plans.get(plan_id)
            item = (plan or {}).get("items", {}).get(str(step))
            if not item:
                raise ValueError("任务不存在")
            if action in ("pause", "resume"):
                return self._control_existing(plan, step, action)
            if item.get("pipeline_id") or item.get("evaluation_id"):
                if item["state"] == "resume_queued" and item.get("user_paused"):
                    if action == "hold":
                        self._update(plan_id, str(step), state="paused", message="已暂停；保留已完成回合")
                    elif action == "promote":
                        priority = max((int(i.get("priority", 0)) for p in self.plans.values()
                                        for i in p["items"].values()), default=0) + 1
                        self._update(plan_id, str(step), priority=priority)
                    else:
                        raise ValueError("续跑任务已在队列中")
                    self.wake_event.set()
                    return copy.deepcopy(self.plans[plan_id])
                raise ValueError("任务已提交；请使用原评估暂停/继续")
            state = item["state"]
            if action == "hold":
                if state == "held":
                    return copy.deepcopy(plan)
                if state not in WAITING_ITEMS:
                    raise ValueError("仅可暂挂未提交的等待任务")
                changes = dict(state="held", message="已暂挂")
            elif action == "release":
                if state != "held":
                    raise ValueError("仅可恢复暂挂任务")
                changes = dict(state="waiting_checkpoint", message="已恢复排队")
            else:
                if state not in WAITING_ITEMS and state != "held":
                    raise ValueError("仅可置顶等待任务")
                # Monotonic, durable priority; no mutation of config/hash.
                priority = max((int(i.get("priority", 0)) for p in self.plans.values()
                                for i in p["items"].values()), default=0) + 1
                changes = dict(priority=priority)
            self._update(plan_id, str(step), **changes)
            self.wake_event.set()
            return copy.deepcopy(self.plans[plan_id])

    def _control_existing(self, plan, step, action):
        """Only control the exact native local receipt; never restart from zero."""
        item = plan["items"][str(step)]
        eid = item.get("evaluation_id")
        if not eid or item["state"] in ("complete", "existing", "cancelled"):
            raise ValueError("无可操作的原评估")
        manager = self.adapter.evaluation
        row = next((e for e in rows(manager.snapshot_native(catalog=True))
                    if e.get("id") == eid), None)
        if not row or not row.get("management", {}).get("pause") or not row.get("folder"):
            raise ValueError("原生本机评估身份未确认")
        if action == "pause":
            if row.get("state") not in ("running", "starting"):
                raise ValueError("评估已停止或尚未就绪")
            receipt = manager.pause(dict(run=row["folder"], benchmark="b1k2026"))
            if receipt.get("state") not in ("stopping", "paused"):
                raise ValueError("暂停回执待核对")
            self._update(plan["id"], str(step), user_paused=True,
                         state="pause_requested", message="正在暂停；保留已完成回合")
        else:
            if row.get("state") != "paused":
                raise ValueError("等待仿真清理结束后再继续")
            if row.get("stage_protocol") != "diagnostic-stage-v1":
                raise ValueError("完整任务请在原评估详情中继续；避免改变回合分配")
            priority = max((int(i.get("priority", 0)) for p in self.plans.values()
                            for i in p["items"].values()), default=0) + 1
            self._update(plan["id"], str(step), user_paused=True, priority=priority,
                         state="resume_queued", message="等待原仿真资源；仅续跑剩余回合")
        self.wake_event.set()
        return copy.deepcopy(self.plans[plan["id"]])

    def _resume_queued(self, plan, step, evaluations, catalog):
        item = plan["items"][step]
        eid = item["evaluation_id"]
        row = next((e for e in evaluations if e.get("id") == eid), None)
        if not row or row.get("state") != "paused":
            return False
        manager = self.adapter.evaluation
        # Only local native stage continuation is supported. Preserve the
        # original GPU/environment allocation, exact seed units and source.
        if row.get("stage_protocol") != "diagnostic-stage-v1" or not row.get("folder"):
            self._update(plan["id"], step, state="review", message="原阶段续评身份待核对")
            return False
        gpus = set(map(str, row.get("gpus", [])))
        reserved = set(map(str, catalog.get("startup_sim_gpus", [])))
        for other in evaluations:
            if other.get("state") in ("running", "starting", "queued", "stopping"):
                reserved.update(map(str, other.get("gpus", [])))
        if not gpus or gpus & reserved:
            return False
        request = dict(benchmark="b1k2026", resume_from=row["folder"])
        try:
            prepared = manager.prepare(request)
        except ValueError as error:
            # Wait on verified resource shortage; leave source/identity
            # mismatch for review rather than retrying blindly.
            if any(s in str(error) for s in ("显存", "GPU 已有", "GPU 空闲", "GPU资源", "capacity", "free memory")):
                return False
            self._update(plan["id"], step, state="review", message=str(error)[:500])
            return False
        if (prepared.get("plan") or {}).get("resume_job_id") != eid:
            self._update(plan["id"], step, state="review", message="续评身份不匹配")
            return False
        try:
            with maintenance_guard(Path(__file__).resolve().parents[2]):
                self._update(plan["id"], step, state="resume_submitting", message="正在提交原评估续跑")
                receipt = manager.start(request)
                if receipt.get("id") != eid:
                    raise ValueError("续评回执待核对，禁止重复提交")
                self._update(plan["id"], step, state="evaluating", user_paused=False,
                             message="已续跑原评估")
                return True
        except MaintenanceBusy:
            return False
        except Exception as error:
            self._update(plan["id"], step, state="review", message=str(error)[:500])
            return False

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
        self.wake_event.set()

    def _loop(self):
        while not self.stop_event.is_set():
            self.wake_event.clear()
            try:
                self.tick(review_interval=120)
                self.last_error = None
            except Exception as error:
                self.last_error = str(error)[:1000]
            self.wake_event.wait(self.interval)

    def tick(self, *, review_interval=0):
        with self.tick_lock:
            snapshot = self.snapshot()
            if snapshot["pending"]:
                self.retry_pending()
                snapshot = self.snapshot()
            plans = snapshot["plans"]
            active = any(item["state"] not in TERMINAL and item["state"] not in ("held", "paused")
                         for plan in plans for item in plan["items"].values())
            review = tuple((plan["id"], step, item.get("updated_at"))
                           for plan in plans for step, item in plan["items"].items()
                           if item["state"] == "review")
            # Manual pauses are still reconciled (e.g. externally resumed).
            paused = any(item["state"] == "paused" for plan in plans for item in plan["items"].values())
            if not active and not paused:
                if not review:
                    self._last_review_scan = None
                    return
                previous = self._last_review_scan
                now = time.monotonic()
                if previous and previous[0] == review and now - previous[1] < review_interval:
                    return
            else:
                self._last_review_scan = None
            # Catalog reads can take minutes because the native adapter checks
            # remote training details. Poll outside the startup lock, then
            # serialize all mutations and discard results if a reviewed plan
            # changed while polling.
            pipelines = {p["id"]: p for p in self.pipeline.snapshot("b1k2026")}
            jobs = self.adapter.training_jobs()
            wanted = {plan["run"]: set() for plan in plans}
            for plan in plans:
                wanted[plan["run"]].update(int(step) for step, item in plan["items"].items()
                    if (item["state"] not in TERMINAL and item["state"] != "held") or item["state"] == "review")
            wanted = {run: steps for run, steps in wanted.items() if steps}
            # The native adapter accepts scoped snapshots; legacy adapters keep
            # their original contract. No full historical detail scan.
            if getattr(self.adapter, "scoped_dispatch", False):
                evaluations = self.adapter.evaluations(run_ids=wanted, jobs=jobs)
                catalog = self._catalog(wanted, jobs)
            else:
                evaluations = self.adapter.evaluations()
                catalog = self.adapter.catalog()
            with self.resource_lock:
                if self.snapshot()["plans"] != plans:
                    return
                self._tick(plans, pipelines, evaluations, jobs, catalog)
                if not active and not paused and review:
                    self._last_review_scan = (review, time.monotonic())

    def _tick(self, plans, pipelines, evaluations, jobs, catalog):
        # Reconcile durable receipts before attempting any new submission.
        for plan in plans:
            for step, item in plan["items"].items():
                receipt = pipelines.get(item.get("pipeline_id")) or {}
                explicitly_restarted = any(
                    other["config"].get("restart_plan_id") == plan["id"]
                    and step in other["items"] and other["items"][step]["state"] != "cancelled"
                    for other in plans
                )
                if not explicitly_restarted and verified_paired_heartbeat_failure(receipt, evaluations, item, plan["config"]):
                    # No score or episode is retried inside a partially executed
                    # policy session. A new pipeline ID and fresh simulation use
                    # the persisted original map and all normal admission checks.
                    other = [e for e in evaluations if e.get("id") != receipt["evaluation_id"]]
                    if any(e.get("checkpoint_sha256") == item.get("checkpoint_sha256")
                           and e.get("state") not in ("failed", "complete", "cancelled", "stopped")
                           and not _paused_different_protocol(e, plan["config"]) for e in other):
                        continue
                    self._update(plan["id"], step, state="waiting_resources",
                                 previous_pipeline_id=receipt["id"], previous_evaluation_id=receipt["evaluation_id"],
                                 pipeline_id=None, evaluation_id=None,
                                 retry_generation=item.get("retry_generation", 0) + 1,
                                 policy_heartbeat_retries=1,
                                 message="推理心跳中断且零回合；保留失败记录，按原场景和种子重排一次")
                    try:
                        self.adapter.release(receipt)
                    except Exception as error:
                        self._update(plan["id"], step, cleanup_error=str(error)[:500])
                    continue
                if not explicitly_restarted and item["state"] not in ("complete", "existing", "cancelled", "held", "paused") and verified_isaac_startup_failure(receipt, evaluations, item):
                    eid = receipt["evaluation_id"]
                    # Never race another live evaluation of this weight.
                    if any(e.get("checkpoint_sha256") == item.get("checkpoint_sha256")
                           and e.get("state") not in ("failed", "complete", "cancelled", "stopped")
                           for e in evaluations):
                        continue
                    try:
                        self.adapter.release(receipt)
                    except Exception as error:
                        self._update(plan["id"], step, cleanup_error=str(error)[:500])
                    self._update(plan["id"], step, state="waiting_resources",
                                 previous_pipeline_id=receipt["id"], previous_evaluation_id=eid,
                                 pipeline_id=None, evaluation_id=None,
                                 retry_generation=item.get("retry_generation", 0)+1,
                                 startup_environment_retries=1,
                                 message="Isaac 环境初始化失败且零回合；保留失败记录，自动换本地 GPU 重试")
                    continue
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
                if item['state'] == 'review' and item.get('pipeline_id'):
                    receipt = pipelines.get(item['pipeline_id']) or {}
                    if transient_sim_gpu_failure(receipt) and not item.get("evaluation_id") and item.get("sim_gpu_retries", 0) < 4:
                        self._update(plan["id"], step, state="waiting_resources",
                                     previous_pipeline_id=item["pipeline_id"], pipeline_id=None,
                                     retry_generation=item.get("retry_generation", 0)+1,
                                     sim_gpu_retries=item.get("sim_gpu_retries", 0)+1,
                                     message="仿真卡启动冲突，尚未创建评估；等待空闲卡自动重试")
                        continue
                    failure = transient_inference_port_failure(receipt)
                    if failure:
                        generation = item.get("retry_generation", 0) + 1
                        excluded = sorted(set(item.get("excluded_ports") or [])
                                          | {failure["port"]})
                        history = list(item.get("transient_failures") or [])
                        history.append(dict(failure, observed_at=time.time(),
                                            retry_generation=generation))
                        self._update(
                            plan['id'], step,
                            state='waiting_resources',
                            pipeline_id=None,
                            previous_pipeline_id=item['pipeline_id'],
                            retry_generation=generation,
                            excluded_ports=excluded,
                            transient_failures=history[-10:],
                            message='推理端口临时占用；保留原失败收据并等待选择新端口',
                        )
                        continue
                    req = (receipt.get('request') or {}).get('evaluation') or {}
                    job = next((j for j in jobs if plan['run'] in (j.get('id'), j.get('run'))), None)
                    capacity_port = (transient_inference_capacity_failure(receipt,item,job,int(step))
                        if not explicitly_restarted and item.get("inference_capacity_retries",0)<1 else None)
                    if capacity_port is not None:
                        self._update(plan["id"], step,state="waiting_resources",
                            previous_pipeline_id=receipt["id"],pipeline_id=None,
                            retry_generation=item.get("retry_generation",0)+1,
                            inference_capacity_retries=1,
                            excluded_ports=sorted(set(item.get("excluded_ports") or [])|{capacity_port}),
                            message="原评估尚未启动；会话容量不足，改选兼容推理服务")
                        continue
                    version = job.get('version') if job else None
                    version_route_fixed = (
                        'canonical Output/B1k2026 checkpoint' in str(receipt.get('message', ''))
                        and version in ('V_0_1', 'V_0_2')
                        and req.get('version') == 'V_0_0'
                    )
                    paired_seed_allowlist_fixed = (
                        '不支持的启动参数：paired_instance_seeds' in str(receipt.get('message', ''))
                        and plan.get('config', {}).get('paired_instance_seeds') is not None
                        and req.get('paired_instance_seeds')
                            == plan['config'].get('paired_instance_seeds')
                    )
                    same_unpaired_free = version_route_fixed and not any(
                        e.get('checkpoint') == req.get('checkpoint')
                        or e.get('checkpoint_sha256') == req.get('checkpoint_sha256')
                        for e in evaluations) and not any(
                        p.get('id') != receipt.get('id') and self._pipeline_for_step(p, job, int(step))
                        and p.get('state') not in ('failed','deleted') for p in pipelines.values())
                    same_paired_free = paired_seed_allowlist_fixed and paired_restart_unoccupied(
                        receipt, req.get('checkpoint_sha256'), req.get('checkpoint'),
                        req.get('paired_instance_seeds'), evaluations, pipelines.values())
                    if (not explicitly_restarted and job and not item.get('user_paused')
                            and not item.get('retry_generation') and not item.get('evaluation_id')
                            and receipt.get('state') == 'failed'
                            and receipt.get('error_phase') == 'evaluation_prepare'
                            and not receipt.get('evaluation_id') and item.get('checkpoint_sha256')
                            and (same_unpaired_free or same_paired_free)
                            and self._pipeline_for_step(receipt, job, int(step))
                            and req.get('checkpoint_sha256') == item.get('checkpoint_sha256')):
                        reason = ('修复模型版本路由后重试' if version_route_fixed
                                  else '修复配对种子启动白名单后重试')
                        self._update(plan['id'], step, state='waiting_checkpoint',
                                     previous_pipeline_id=item['pipeline_id'], pipeline_id=None,
                                     retry_generation=1, message=reason + '；原评估未启动')
                        continue
                    eid = receipt.get('evaluation_id')
                    observed = [e for e in evaluations if eid and e.get('id') == eid]
                    if (receipt.get('state') == 'submitted' and len(observed) == 1
                            and item.get('evaluation_id') in (None, eid)):
                        original = observed[0]
                        if original.get('state') == 'running':
                            self._update(plan['id'], step, state='evaluating', evaluation_id=eid,
                                         message='已回挂人工续跑的原评估；不重复提交')
                        elif original.get('state') in ('complete', 'failed', 'cancelled', 'stopped'):
                            terminal = 'cancelled' if original['state'] == 'stopped' else original['state']
                            self._update(plan['id'], step, state=terminal, evaluation_id=eid,
                                         message='已核对原提交收据及终态；不重复提交')
                            try:
                                self.adapter.release(receipt)
                            except Exception as error:
                                self._update(plan['id'], step, cleanup_error=str(error)[:500])
                if (item["state"] in TERMINAL and item['state'] != 'review') or not item.get("pipeline_id"):
                    continue
                if item['state'] == 'review':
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
                    if transient_sim_gpu_failure(p) and not item.get("evaluation_id") and item.get("sim_gpu_retries", 0) < 4:
                        self._update(plan["id"], step, state="waiting_resources",
                                     previous_pipeline_id=p["id"], pipeline_id=None,
                                     retry_generation=item.get("retry_generation", 0)+1,
                                     sim_gpu_retries=item.get("sim_gpu_retries", 0)+1,
                                     message="仿真卡启动冲突，尚未创建评估；等待空闲卡自动重试")
                        continue
                    failure = transient_inference_port_failure(p)
                    if failure:
                        generation = item.get("retry_generation", 0) + 1
                        excluded = sorted(set(item.get("excluded_ports") or [])
                                          | {failure["port"]})
                        history = list(item.get("transient_failures") or [])
                        history.append(dict(failure, observed_at=time.time(),
                                            retry_generation=generation))
                        self._update(
                            plan['id'], step,
                            state='waiting_resources',
                            pipeline_id=None,
                            previous_pipeline_id=p["id"],
                            retry_generation=generation,
                            excluded_ports=excluded,
                            transient_failures=history[-10:],
                            message='推理端口临时占用；保留原失败收据并等待选择新端口',
                        )
                        continue
                    self._update(plan["id"], step, state="review", message=p.get("message", "提交状态待核对"))
                    # Interrupted starts can have unrecorded side effects; never replay or kill.
                    if p["state"] == "failed":
                        try:
                            self.adapter.release(p)
                        except Exception as error:
                            self._update(plan["id"], step, cleanup_error=str(error)[:500])
                elif p['state'] == 'submitted' and e and e.get('state') == 'paused' and item.get('user_paused'):
                    if item["state"] == "resume_submitting":
                        self._update(plan["id"], step, state="review", message="续评提交状态不明；禁止自动重复提交")
                    elif item["state"] not in ("paused", "resume_queued"):
                        self._update(plan["id"], step, state="paused", evaluation_id=eid,
                                     message="已暂停；保留已完成回合")
                elif p['state'] == 'submitted' and (not e or e.get('state') in ('paused', 'interrupted')):
                    self._update(plan['id'], step, state='review', evaluation_id=eid,
                                 message='评估已暂停或收据暂不可见，请核对；不阻塞其他作业')
                elif item.get("state") == "pause_requested":
                    continue
                elif item.get('state') != 'evaluating' or item.get('evaluation_id') != eid:
                    self._update(plan["id"], step, state="evaluating", evaluation_id=eid)
        # Reserve resources of in-flight starts instead of blocking every GPU.
        # Legacy adapters without reservation support retain serial startup.
        scoped = getattr(self.adapter, "scoped_dispatch", False)
        if not scoped and any(p["state"] in ACTIVE for p in pipelines.values()):
            published = {(c.get("job_id"), c.get("optimizer_step"))
                         for c in catalog.get("checkpoints", []) if c.get("published") is True}
            for plan, step in eligible_items(self.snapshot()["plans"]):
                if (plan["run"], int(step)) in published and plan["items"][step]["state"] != "resume_queued":
                    self._update(plan["id"], step, state="waiting_previous_evaluation",
                                 message="Checkpoint 已发布；旧版适配器等待前序提交完成")
            return
        if scoped:
            catalog = dict(catalog)
            catalog["startup_sim_gpus"] = set()
            catalog["startup_inference_gpus"] = set()
            catalog["startup_ports"] = set()
            reserve_pipeline_resources(catalog, self.pipeline.snapshot("b1k2026"), evaluations)
        # Do not force chronological checkpoints or one active item per plan.
        # Every published, unsubmitted item can use a suitable idle resource.
        for plan, step in eligible_items(self.snapshot()["plans"]):
            item = plan["items"][step]
            if item["state"] == "resume_queued":
                if self._resume_queued(plan, step, evaluations, catalog):
                    return
                continue
            job = next((j for j in jobs if j.get("id") == plan["run"] or j.get("run") == plan["run"]), None)
            if not job:
                continue
            ckpt = next((c for c in catalog["checkpoints"] if c.get("published") is True and c.get("job_id") == plan["run"] and c.get("optimizer_step") == int(step)), None)
            if not ckpt:
                if not job.get('worker_alive') and job.get('state') in ('complete','failed','cancelled'):
                    self._update(plan['id'], step, state='review', message='训练已结束，但未发现完整发布的该步权重')
                else:
                    self._update(plan['id'], step, state='waiting_checkpoint', message='等待权重')
                continue
            try:
                with self.resource_lock:
                    if plan.get('training_identity') and self.adapter.recovery_identity(job) != plan['training_identity']:
                        raise ValueError('审核后的训练来源或数据身份已变化，请重新核对')
                    catalog.pop("dispatch_wait_reason", None)
                    request = self.adapter.request(plan, job, ckpt, catalog, evaluations)
                    if request is None:
                        self._update(plan["id"], step, state="waiting_resources", message=catalog.get("dispatch_wait_reason", "权重已发布，等待可用推理或仿真 GPU"))
                        # If an adapter cannot safely admit this item, stop
                        # this tick instead of probing more work against the
                        # same exhausted resource snapshot.
                        return
                    if "existing" in request:
                        self._update(plan["id"], step, state="existing", message="已有同范围、协议及回合数的完成评估", evaluation_id=request["existing"])
                        continue
                    # Only the actual submit transaction competes with
                    # maintenance, not catalog polling or durable waits.
                    try:
                        with maintenance_guard(Path(__file__).resolve().parents[2]):
                            self._update(plan["id"], step, state="submitting", pipeline_id=request["id"], checkpoint_sha256=ckpt["checkpoint_sha256"])
                            receipt = self.pipeline.submit(request)
                            self._update(plan["id"], step, state="evaluating", pipeline_id=receipt["id"])
                    except MaintenanceBusy:
                        return
                    if not scoped:
                        return
                    # The request adapter consumes the reservation catalog. Add
                    # this durable receipt before considering another item in
                    # the same tick, so a just-submitted startup cannot have its
                    # simulation GPU, inference GPU, or policy port claimed a
                    # second time while native inventory is still stale.
                    reserve_pipeline_resources(
                        catalog, self.pipeline.snapshot("b1k2026"), evaluations
                    )
            except ValueError as error:
                self._update(plan["id"], step, state="review", message=str(error)[:1000])
            except Exception as error:
                # Keep an unknown submission receipt for reconciliation, not replay.
                raise RuntimeError(str(error)[:1000]) from error
