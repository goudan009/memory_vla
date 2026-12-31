"""Simulator-independent stage execution protocol.

No Isaac imports, launch or fake physical success. A locally verified adapter
must implement restore, reset_policy, observe, infer_chunk, step, goal and
precondition. Each step is one actual control tick. Native task termination
must not be replaced with demonstration state teleportation.
"""
from collections import deque
import re


class InvalidStageState(RuntimeError):
    """Backend detected an invalid snapshot, physics or policy transport."""


BASE_POSE_CHECKPOINT = '7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6'
BASE_POSE_CAPTURE = '20261201-001920-c8eb0e81'
BASE_POSE_CONDITIONS = ((0., 0., 0.), (.1, 0., 0.), (-.1, 0., 0.),
                        (0., .1, 0.), (0., -.1, 0.), (0., 0., 5.), (0., 0., -5.))


def valid_base_pose_batch(seed, rollouts):
    """Five registered seeds (42..46); one isolated invocation handles at most three."""
    return (type(seed) is int and type(rollouts) is int
            and 42 <= seed <= 46 and 1 <= rollouts <= 3 and seed + rollouts <= 47)


# Bind the same executable sources irrespective of the selected certified stage.
CHUNK_SOURCES = ('benchmarks/b1k2026/task40_controls.py',
                 'benchmarks/b1k2026/inference/stage_chunk_ack.py',
                 'benchmarks/b1k2026/inference/action_chunk.py',
                 'benchmarks/b1k2026/inference/action_safety.py',
                 'benchmarks/b1k2026/inference/server.py')


def is_stage_chunk_trial(record):
    return ('stage_chunk_sha256' in record or 'stage_chunk_ack' in record or
            any('stage_chunk_ack' in (record.get(k) or {})
                for k in ('request','policy_identity','stage_plan','evaluator')))


def validate_stage_chunk_request(req, selection):
    from .stage_shards import layout
    lanes=layout(req,selection)
    if lanes is not None:
        # The layout validator owns these fields. Single-leaf validation stays strict.
        req={k:v for k,v in req.items() if k not in ('num_envs','instances','environment_gpus')}
        req=dict(req,instance=lanes[0][0][0],rollouts=sum(n for lane in lanes for _,_,n in lane))
    # Membership and capture/digest certification are resolved by the workbench
    # against its trusted registry, not a list embedded in the MCP adapter.
    if (not isinstance(selection, dict) or set(selection) != {'execution','language','registry_sha256','stage_ids'}
            or selection['execution'] != 'independent' or selection['language'] != 'task'
            or not isinstance(selection['stage_ids'], list) or len(selection['stage_ids']) != 1
            or not isinstance(selection['stage_ids'][0], str) or not selection['stage_ids'][0]
            or not re.fullmatch('[a-f0-9]{64}', str(selection['registry_sha256']))):
        raise ValueError('stage chunk requires one registered independent Task40 stage')
    if (req.get('stage_chunk_ack') is not True or req.get('execution_steps') != 16
            or type(req['execution_steps']) is not int or req.get('task') != 'make_microwave_popcorn'
            or req.get('model_role') != 'self_trained'
            or not re.fullmatch('[a-f0-9]{64}', str(req.get('checkpoint_sha256')))
            or req.get('engineering_only') is not True or req.get('native_diagnostics') is not False
            or req.get('use_existing_policy') is not True or req.get('record_video', True) is not True
            or req.get('language_mode', 'task_description') != 'task_description'
            or req.get('device','local') != 'local' or type(req.get('instance')) is not int
            or not 0 <= req['instance'] < 20 or type(req.get('rollouts')) is not int or req['rollouts'] < 1
            or type(req.get('seed')) is not int or not 0 <= req['seed'] <= (1<<32)-req['rollouts']
            or req.get('engineering_smoke',False) is not False or req.get('diagnostic_capture',False) is not False
            or req.get('wait_for_gpu',False) is not False
            or set(req) & {'action_mux','gripper_te_mode','stage_gripper_intervention','stage_base_pose',
                'navigation_observation_mode','door_condition','recovery_mode','benchmark_branch','benchmark_commit',
                'policy_endpoints','environment_gpus','instances','environment_rollouts','paired_instance_seeds',
                'local_full_three','engineering_id','resume_from'}):
        raise ValueError('stage chunk requires independent Task40 K16, a ready policy and valid engineering episodes')


def validate_stage_chunk_service(spec):
    from benchmarks.b1k2026.contracts import FORK_REVISION
    from benchmarks.b1k2026.task40_controls import controls, verify_service, GRIPPER, K16
    wire = controls(spec)
    if wire:
        if wire != {K16: True, GRIPPER: 0}:
            raise ValueError('independent stage requires K16 without gripper intervention')
        verify_service(spec, wire)  # canonical full-task wire contract
    elif spec.get('stage_chunk_ack') is not True:
        raise ValueError('stage chunk requires application ACKs')
    training = spec.get('training_identity') or {}
    if ((spec.get('control_mode'), spec.get('execution_steps')) != ('receeding_horizon',16)
            or type(spec['execution_steps']) is not int or not spec.get('version')
            or spec.get('method') != 'self_trained' or spec.get('task_name') != 'make_microwave_popcorn'
            or type(training.get('optimizer_step')) is not int or training['optimizer_step'] <= 0
            or not re.fullmatch('[a-f0-9]{64}',str(spec.get('checkpoint_sha256')))
            or training.get('checkpoint_sha256') != spec['checkpoint_sha256']
            or training.get('version') != spec['version'] or spec.get('rtc') is not False
            or spec.get('session_isolation') != 'connection-v1'
            or (spec.get('source') or {}).get('revision') != FORK_REVISION
            or (spec.get('checkpoint') or {}).get('valid_action_steps') != 16
            or (spec.get('checkpoint') or {}).get('physical_action_dim') != 23
            or (spec.get('language') or {}).get('mode') != 'task_description'
            or not (spec.get('language') or {}).get('text_prompt')
            or any(spec.get(key) not in (None,False) for key in ('action_mux','gripper_te_mode',
                   'spatial_diagnostics','visual_grounding','residual_diagnostic','behavior_seed','state_drift','native_diagnostics_capability'))):
        raise ValueError('stage chunk service identity is not the verified Task40 H16/23D self-trained policy')


def stage_chunk_policy_identity(policy):
    validate_stage_chunk_service(policy)
    keys=('host','port','control_mode','execution_steps','rtc','source','adapter_source','language',
          'checkpoint_sha256','training_identity','session_isolation')
    keys += tuple(k for k in ('stage_chunk_ack','task40_k16_ack','task40_gripper_open_confirm_ticks') if k in policy)
    external=policy['external_process']
    return dict(policy={k:policy[k] for k in keys},
                external={k:external[k] for k in ('pid','start_ticks','host','port')})


def stage_chunk_binding(plan):
    import hashlib, json
    stage=plan['stage_plan']
    if 'num_envs' in plan['request'] or 'source_parts' in stage or 'environments' in stage:
        from .stage_shards import chunk_binding
        return chunk_binding(plan)
    policy=plan['policy_identity']
    validate_stage_chunk_service(policy)
    external=policy['external_process']
    req=plan['request']
    validate_stage_chunk_request(req,req.get('stage_selection'))
    selection = req['stage_selection']
    sha = req['checkpoint_sha256']
    # Each repeat can have several occurrences of the *same* registered skill.
    units = stage['units']
    unit_count, remainder = divmod(len(units), req['rollouts'])
    if not unit_count or remainder:
        raise ValueError('stage chunk repeat group is incomplete')
    occurrence_order = []
    for i, u in enumerate(units):
        steps = u['stages']
        if (len(steps) != 1 or steps[0]['stage_id'] != selection['stage_ids'][0]
                or u.get('execution') != 'independent' or u.get('source_episode_id') != stage['source_episode_id']
                or u['seed'] != req['seed'] + i // unit_count or not u.get('state_ref') or not u.get('video_ref')
                or not steps[0].get('goal_ref')):
            raise ValueError('stage chunk unit differs from registered selection')
        oid = steps[0]['occurrence_id']
        budget = u['budgets'].get(oid)
        if (set(u['budgets']) != {oid} or type(budget) is not int or budget <= 0
                or (req.get('stage_budget_steps') is not None and budget != req['stage_budget_steps'])):
            raise ValueError('stage chunk unit budget mismatch')
        if i < unit_count:
            if oid in occurrence_order:
                raise ValueError('repeated stage chunk occurrence in unit group')
            occurrence_order.append(oid)
        elif oid != occurrence_order[i % unit_count]:
            raise ValueError('stage chunk occurrence order changed between repeats')
    if (type(external.get('pid')) is not int or external['pid'] < 1 or not str(external.get('start_ticks','')).isdigit()
            or external.get('port') != policy['port'] or external.get('host') != policy['host']
            or not policy.get('adapter_source') or plan.get('engineering_only') is not True
            or plan.get('research_denominator_eligible') is not False or plan.get('stage_chunk_ack') is not True
            or plan.get('execution_steps') != 16 or plan.get('checkpoint_sha256') != sha or policy['checkpoint_sha256'] != sha
            or stage.get('stage_chunk_ack') is not True or stage.get('research_denominator_eligible') is not False
            or dict(stage['selection'], registry_sha256=stage['registry_sha256']) != selection
            or stage.get('checkpoint_sha256') != sha or not stage.get('bundle_job')
            or (req.get('capture_job_id') is not None and stage.get('source_capture_job',stage['bundle_job']) != req['capture_job_id'])
            or not re.fullmatch('[0-9a-f]{64}', stage.get('bundle_sha256',''))
            or type(stage.get('source_episode_id')) is not int or stage['task_prompt'] != policy['language']['text_prompt']
            or stage.get('stage_budget_steps') != req.get('stage_budget_steps')):
        raise ValueError('stage chunk frozen request, policy or stage identity changed')
    from .stage_bundle import EXECUTION_SOURCES
    sources=stage['source_sha256']
    if set(sources)!=set(EXECUTION_SOURCES+CHUNK_SOURCES) or any(not re.fullmatch('[0-9a-f]{64}',v) for v in sources.values()):
        raise ValueError('stage chunk executable source binding incomplete')
    stable=dict(stage=stage,instance=req['instance'],gpu=plan['gpu_index'],**stage_chunk_policy_identity(policy))
    return hashlib.sha256(json.dumps(stable,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def validate_stage_base_pose(value, *, execution, stage_ids):
    """One of seven predeclared base-local SE(2) conditions, not a policy input."""
    import math
    if value is None:
        return None
    keys = ('forward_m', 'left_m', 'yaw_deg')
    if (not isinstance(value, dict) or set(value) != set(keys)
            or any(type(value[k]) not in (int, float) or not math.isfinite(value[k]) for k in keys)
            or tuple(value[k] for k in keys) not in BASE_POSE_CONDITIONS
            or execution != 'independent' or list(stage_ids or []) != ['task040_8f4e844fcf43']):
        raise ValueError('stage_base_pose requires one declared independent Task40 door SE(2) condition')
    return {k: float(value[k]) for k in keys}


def validate_base_pose_request(request, *, execution, stage_ids):
    """Shared MCP/Workbench admission; no default request is changed."""
    if 'stage_base_pose' not in request:
        return None
    config = validate_stage_base_pose(request['stage_base_pose'], execution=execution, stage_ids=stage_ids)
    if (config is None or request.get('engineering_only') is not True
            or request.get('native_diagnostics') is not False
            or request.get('use_existing_policy') is not True
            or request.get('task') != 'make_microwave_popcorn'
            or request.get('capture_job_id') != BASE_POSE_CAPTURE
            or request.get('checkpoint_sha256') != BASE_POSE_CHECKPOINT
            or request.get('stage_budget_steps') != 858
            or not valid_base_pose_batch(request.get('seed'), request.get('rollouts'))
            or request.get('device', 'local') != 'local'
            or any(request.get(k) is not None for k in ('stage_gripper_intervention', 'action_mux',
                'execution_steps', 'door_condition', 'recovery_mode', 'benchmark_branch',
                'benchmark_commit', 'policy_endpoints', 'environment_gpus', 'environment_rollouts',
                'instances', 'paired_instance_seeds', 'local_full_three', 'navigation_observation_mode',
                'expected_navigation_observation_sha256'))
            or request.get('diagnostic_capture')):
        raise ValueError('stage_base_pose requires frozen single-environment engineering-only door protocol')
    return config


def validate_stage_gripper_intervention(value):
    """Explicit, bounded engineering-only open-door intervention (never a policy feature)."""
    import math
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("stage_gripper_intervention must be an object")
    mode = value.get("mode")
    fields = {"mode", "hold_ticks"}
    if mode == "oracle_release":
        fields.add("release_angle_deg")
    elif mode != "empty_retry":
        raise ValueError("unknown stage gripper intervention mode")
    if set(value) != fields or type(value.get("hold_ticks")) is not int or not 1 <= value["hold_ticks"] <= 30:
        raise ValueError("stage gripper intervention requires explicit hold_ticks in 1..30")
    if mode == "oracle_release":
        angle = value["release_angle_deg"]
        if type(angle) not in (int, float) or not math.isfinite(angle) or not 20 <= angle <= 40:
            raise ValueError("oracle release requires an explicit angle in [20,40] degrees")
    return dict(value)


def validate_stage_gripper_scope(value, *, execution, stage_ids):
    config = validate_stage_gripper_intervention(value)
    if config is not None and (execution != "independent" or not isinstance(stage_ids, (list, tuple))
                               or list(stage_ids) != ["task040_8f4e844fcf43"]):
        raise ValueError("stage gripper intervention requires independent Task40 open-door")
    return config


NAVIGATION_WINDOW = "task40-navigation-door-window-v1"
REAL_NAV_ANCHOR = "task40-real-navigation-anchor-ab-v1"
NAVIGATION_MODES = (NAVIGATION_WINDOW, REAL_NAV_ANCHOR)
REAL_NAV_SEEDS = (20261224, 20261225, 20261227)
REAL_NAV_ORDER = ('A1','B1','B2','A2')
NAVIGATION_STAGES = ("task040_a0a78df61be3", "task040_8f4e844fcf43")
NAVIGATION_BUDGETS = (1560, 858)
TASK40_CONTINUOUS_BOUNDARY = "task40-nav-door-boundary-v2"


def validate_navigation_window(mode, *, execution, stage_ids):
    if mode is None:
        return
    if mode not in NAVIGATION_MODES or execution != "continuous" or tuple(stage_ids) != NAVIGATION_STAGES:
        raise ValueError("navigation observation window requires exact continuous Task40 navigation and opening")


def validate_navigation_window_request(request, *, execution, stage_ids):
    mode = request.get("navigation_observation_mode")
    validate_navigation_window(mode, execution=execution, stage_ids=stage_ids)
    if (mode not in NAVIGATION_MODES or request.get("engineering_only") is not True
            or request.get("engineering_smoke",False) is not False
            or request.get("task") != "make_microwave_popcorn"
            or request.get("native_diagnostics") is not False
            or not request.get("capture_job_id") or request.get("use_existing_policy") is not True
            or request.get("diagnostic_capture") or request.get("engineering_id") is not None
            or request.get("wait_for_gpu") is True
            or request.get("language_mode","task_description")!="task_description"
            or any(request.get(k) is not None for k in (
                "action_mux","execution_steps","door_condition","recovery_mode","stage_base_pose",
                "expected_stage_base_pose_sha256",
                "benchmark_branch","benchmark_commit","stage_gripper_intervention","stage_budget_steps",
                "policy_endpoints","instances","environment_gpus","environment_rollouts","paired_instance_seeds","local_full_three"))):
        raise ValueError("navigation observation requires fixed unmodified single-environment engineering Task40 capture")

    if mode==REAL_NAV_ANCHOR and (request.get('capture_job_id')!=BASE_POSE_CAPTURE
            or request.get('checkpoint_sha256')!=BASE_POSE_CHECKPOINT
            or request.get('seed') not in REAL_NAV_SEEDS or request.get('rollouts')!=1
            or request.get('record_video',True) is not True or request.get('device','local')!='local'
            or any(k in request for k in ('gripper_te_mode','stage_chunk_ack','resume_from','additional_episodes'))):
        raise ValueError('real-navigation anchor requires exactly the frozen source, policy and one registered seed')



def navigation_window_binding(plan):
    """Stable prepare/submit identity, excluding allocated output/job paths."""
    import hashlib,json
    stage=plan.get("stage_plan") or {}
    policy=plan.get("policy_identity") or {}
    external=policy.get("external_process") or {}
    mode=plan.get("navigation_observation_mode")
    if (mode not in NAVIGATION_MODES
            or plan.get("engineering_only") is not True or plan.get("engineering_smoke") is not False
            or plan.get("research_denominator_eligible") is not False
            or stage.get("navigation_observation_mode")!=mode
            or type(external.get("pid")) is not int or external["pid"]<1 or not str(external.get("start_ticks","")).isdigit()
            or not isinstance(policy.get("host"),str) or type(policy.get("port")) is not int
            or policy.get("control_mode")!="temporal_ensemble" or policy.get("execution_steps") is not None
            or not isinstance(policy.get("source"),dict) or not policy["source"].get("revision")
            or not policy.get("adapter_source") or not policy.get("language")):
        raise ValueError("navigation observation prepare lacks exact native policy/engineering binding")
    if mode==REAL_NAV_ANCHOR:
        if (stage.get('checkpoint_sha256')!=BASE_POSE_CHECKPOINT or stage.get('bundle_job')!=BASE_POSE_CAPTURE
                or stage.get('source_episode_id')!=8180 or len(stage.get('units',[]))!=1
                or stage['units'][0].get('seed') not in REAL_NAV_SEEDS
                or policy.get('gripper_te_mode') is not None):
            raise ValueError('real-navigation anchor frozen identity changed')
        real_anchor_policy_identity(policy)
    stable=dict(stage=stage,checkpoint_sha256=plan.get("checkpoint_sha256"),gpu_index=plan.get("gpu_index"),
                policy={key:policy.get(key) for key in ("host","port","control_mode","execution_steps","source",
                    "adapter_source","language","checkpoint_sha256")},
                external={key:external.get(key) for key in ("pid","start_ticks","host","port")})
    if mode==REAL_NAV_ANCHOR:
        stable["anchor_policy"]=real_anchor_policy_identity(policy)
    return hashlib.sha256(json.dumps(stable,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def base_pose_policy_identity(policy):
    """The observed policy fields that may not change between preview and execution."""
    external = policy.get('external_process') or {}
    keys = ('host', 'port', 'control_mode', 'execution_steps', 'rtc', 'source',
            'adapter_source', 'language', 'checkpoint_sha256')
    if (type(external.get('pid')) is not int or external['pid'] < 1
            or not str(external.get('start_ticks', '')).isdigit()
            or not policy.get('host') or type(policy.get('port')) is not int
            or external.get('host') != policy['host'] or external.get('port') != policy['port']
            or policy.get('control_mode') != 'temporal_ensemble'
            or policy.get('execution_steps') is not None or policy.get('rtc') is not False
            or not isinstance(policy.get('source'), dict) or not policy['source'].get('revision')
            or not policy.get('adapter_source') or not isinstance(policy.get('language'), dict)
            or policy['language'].get('mode') != 'task_description'
            or not policy['language'].get('text_prompt')
            or policy.get('checkpoint_sha256') != BASE_POSE_CHECKPOINT):
        raise ValueError('base pose requires exact observed ready policy identity')
    return dict(policy={k: policy.get(k) for k in keys},
                external={k: external[k] for k in ('pid', 'start_ticks', 'host', 'port')})


def real_anchor_policy_identity(policy):
    identity=base_pose_policy_identity(policy)
    flags=('gripper_te_mode','stage_chunk_ack','action_mux','residual_diagnostic','behavior_seed','visual_grounding','kinematic_runtime')
    if any(policy.get(k) not in (None,False) for k in flags):
        raise ValueError('real anchor requires unmodified original TE policy')
    identity['policy'].update({k:policy.get(k) for k in flags})
    return identity


def base_pose_binding(plan):
    """Reuse navigation's resolved-plan binding, with an opt-in base-pose scope."""
    import hashlib, json
    stage = plan.get('stage_plan') or {}
    policy = plan.get('policy_identity') or {}
    pose = validate_stage_base_pose(stage.get('stage_base_pose'),
        execution=(stage.get('selection') or {}).get('execution'),
        stage_ids=(stage.get('selection') or {}).get('stage_ids'))
    if (pose is None or stage.get('navigation_observation_mode') is not None
            or plan.get('navigation_observation_mode') is not None
            or stage.get('engineering_only') is not True
            or stage.get('research_denominator_eligible') is not False
            or plan.get('research_denominator_eligible') is not False
            or stage.get('checkpoint_sha256') != BASE_POSE_CHECKPOINT
            or plan.get('checkpoint_sha256') != BASE_POSE_CHECKPOINT
            or stage.get('task_prompt') != (policy.get('language') or {}).get('text_prompt')):
        raise ValueError('base pose prepare lacks frozen engineering scope')
    stable = dict(stage=stage, checkpoint_sha256=plan['checkpoint_sha256'],
                  gpu_index=plan.get('gpu_index'), **base_pose_policy_identity(policy))
    return hashlib.sha256(json.dumps(stable, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def verify_base_pose_policy(policy, root, *, identity=base_pose_policy_identity):
    """Re-read the registered process, not user-supplied policy metadata."""
    import json
    from pathlib import Path
    expected=identity(policy)
    if policy.get('external_verifier'):
        from benchmarks.b1k2026.inference.remote_workbench import verify_remote_policy
        verify_remote_policy(policy, expected_identity=expected)
    else:
        from benchmarks.b1k2026.inference.workbench import process_ticks
        external=policy['external_process']
        rows=json.loads((Path(root)/'outputs/shared/web_launch/native_inference_jobs.json').read_text())
        rows=[r for r in rows if r.get('pid')==external['pid'] and r.get('start_ticks')==external['start_ticks']
              and r.get('port')==external['port'] and r.get('state')=='ready']
        if len(rows)!=1 or process_ticks(external['pid'])!=external['start_ticks']:
            raise ValueError('base pose policy process is not the frozen ready service')
        observed=dict(rows[0]['serve_spec'], external_process=external)
        if identity(observed)!=expected:
            raise ValueError('base pose policy identity changed')
    from .runner import _health
    _health(policy, timeout=1)


def _window_summary(samples, *, actual_steps, gate_hold, door_hold):
    """Reduce actual measured ticks without treating missing readbacks as false."""
    def values(key):
        return [(t,d[key]) for t,d in samples if d.get(key) is not None]
    def boolean(key):
        rows=values(key)
        first_true=next((t for t,v in rows if v is True),None)
        complete=len(rows)==actual_steps+1 and [t for t,_ in rows]==list(range(actual_steps+1))
        return dict(samples=len(rows),expected_samples=actual_steps+1,
                    first_true_tick=first_true,ever=True if first_true is not None else False if complete else None,
                    final=rows[-1][1] if rows and rows[-1][0]==actual_steps else None)
    angles=values("raw_hinge_deg")
    complete=len(angles)==actual_steps+1 and [t for t,_ in angles]==list(range(actual_steps+1))
    first80=next((t for t,v in angles if v>=80),None)
    opening=values('opening_deg')
    opening_complete=len(opening)==actual_steps+1 and [t for t,_ in opening]==list(range(actual_steps+1))
    first_opening80=next((t for t,v in opening if v>=80),None)
    gate=values("strict_navigation")
    stable=0;previous=None;first_gate=None
    for t,v in gate:
        if t==0:continue
        stable=(stable+1 if previous==t-1 else 1) if v is True else 0
        if stable>=gate_hold and first_gate is None:first_gate=t
        previous=t
    gate_complete=(len(gate)==actual_steps+1 and [t for t,_ in gate]==list(range(actual_steps+1)))
    door=values('strict_open')
    first_door_satisfied=next((t for t,v in door if v is True),None)
    door_stable=0;door_previous=None;first_door=None
    for t,v in door:
        if t==0:continue
        door_stable=(door_stable+1 if door_previous==t-1 else 1) if v is True else 0
        if door_stable>=door_hold and first_door is None:first_door=t
        door_previous=t
    door_complete=(len(door)==actual_steps+1 and [t for t,_ in door]==list(range(actual_steps+1)))
    raw80=dict(samples=len(angles), expected_samples=actual_steps+1,
        first_reached_tick=first80, ever=True if first80 is not None else False if complete else None,
        initial_deg=angles[0][1] if angles and angles[0][0]==0 else None,
        maximum_deg=max((v for _,v in angles),default=None),
        final_deg=angles[-1][1] if angles and angles[-1][0]==actual_steps else None)
    calibrated=dict(samples=len(opening),expected_samples=actual_steps+1,
        first_reached_tick=first_opening80,
        ever=True if first_opening80 is not None else False if opening_complete else None,
        initial_deg=opening[0][1] if opening and opening[0][0]==0 else None,
        maximum_deg=max((v for _,v in opening),default=None),
        final_deg=opening[-1][1] if opening and opening[-1][0]==actual_steps else None)
    opened=boolean("native_open")
    toggled=boolean("toggled_on")
    by_tick=dict(samples)
    premature_ticks=[]
    for t in range(1,actual_steps+1):
        prev=by_tick.get(t-1,{})
        current=by_tick.get(t,{})
        if prev.get("toggled_on") is False and current.get("toggled_on") is True and (
                current.get("inside") is False or current.get("native_open") is True or current.get("held") is True):
            premature_ticks.append(t)
    logic_complete=all(all(type(by_tick.get(t,{}).get(k)) is bool
                           for k in ("toggled_on","inside","native_open","held"))
                       for t in range(actual_steps+1))
    def relative(t):
        if t is None:return None
        if first_gate is not None:
            return "before_observed_gate" if t<first_gate else "same_tick" if t==first_gate else "after_observed_gate"
        return "gate_not_observed_in_complete_window" if gate_complete else "gate_unknown"
    ordered_hold_first=None
    ordered_open_tick=None
    premature_before_gate=bool(first_gate is not None and first_door_satisfied is not None
                               and first_door_satisfied<first_gate)
    if first_gate is not None:
        ordered_stable=0
        for t in range(first_gate,actual_steps+1):
            current=by_tick.get(t,{}).get('strict_open')
            previous=by_tick.get(t-1,{}).get('strict_open') if t>0 else None
            if current is True and previous is False:
                if ordered_hold_first is None:ordered_open_tick=t
                ordered_stable=1
            elif current is True and ordered_open_tick is not None and ordered_stable:
                ordered_stable+=1
            else:
                ordered_stable=0
            if ordered_stable>=door_hold and ordered_hold_first is None:
                ordered_hold_first=t
    if not gate_complete or not door_complete:
        ordered=dict(assessable=False,success=None,outcome='unknown_observation',
            navigation_first_pass_tick=first_gate,door_first_satisfied_tick=first_door_satisfied,
            door_open_transition_tick=ordered_open_tick,door_hold_first_pass_tick=ordered_hold_first,
            premature_open_before_navigation=premature_before_gate,
            door_reopened_after_navigation=premature_before_gate and ordered_open_tick is not None,
            required_hold_ticks=door_hold)
    elif first_gate is None:
        ordered=dict(assessable=True,success=False,outcome='navigation_not_reached',
            navigation_first_pass_tick=None,door_first_satisfied_tick=first_door_satisfied,
            door_open_transition_tick=None,door_hold_first_pass_tick=None,
            premature_open_before_navigation=False,door_reopened_after_navigation=False,
            required_hold_ticks=door_hold)
    elif ordered_hold_first is not None:
        ordered=dict(assessable=True,success=True,outcome='ordered_open_hold',
            navigation_first_pass_tick=first_gate,door_first_satisfied_tick=first_door_satisfied,
            door_open_transition_tick=ordered_open_tick,door_hold_first_pass_tick=ordered_hold_first,
            premature_open_before_navigation=premature_before_gate,
            door_reopened_after_navigation=premature_before_gate and ordered_open_tick is not None,
            required_hold_ticks=door_hold)
    else:
        ordered=dict(assessable=True,success=False,
            outcome=('door_opened_before_navigation' if premature_before_gate and ordered_open_tick is None
                     else 'door_not_reached_after_navigation' if ordered_open_tick is None
                     else 'door_open_hold_not_sustained'),
            navigation_first_pass_tick=first_gate,door_first_satisfied_tick=first_door_satisfied,
            door_open_transition_tick=ordered_open_tick,door_hold_first_pass_tick=None,
            premature_open_before_navigation=premature_before_gate,
            door_reopened_after_navigation=premature_before_gate and ordered_open_tick is not None,
            required_hold_ticks=door_hold)
    return dict(strict_gate=dict(samples=len(gate),expected_samples=actual_steps+1,required_hold_ticks=gate_hold,
                    first_pass_tick=first_gate,ever=True if first_gate is not None else False if gate_complete else None),
                strict_open_gate=dict(samples=len(door),expected_samples=actual_steps+1,
                    required_hold_ticks=door_hold,first_satisfied_tick=first_door_satisfied,
                    first_pass_tick=first_door,
                    ever=True if first_door is not None else False if door_complete else None),
                native_open=opened, toggled_on=toggled,raw_hinge_80=raw80,opening_angle=calibrated,
                premature_toggle=dict(ever=True if premature_ticks else False if logic_complete else None,
                                      first_tick=premature_ticks[0] if premature_ticks else None),
                native_open_relative_to_gate=relative(opened["first_true_tick"]),
                strict_open_relative_to_gate=relative(first_door_satisfied),
                raw_80_relative_to_gate=relative(first80),
                opening_80_relative_to_gate=relative(first_opening80),
                ordered_sequence=ordered)


def run_navigation_window(unit, backend, *, execution, budgets, hold_steps):
    """Continue the same native policy after the old strict diagnostic stops.

    The known native adapter emits one action per inference; a chunk of another
    size is rejected rather than dropping a buffered action at the old cutoff.
    No additional steps, resets, prompt changes or control writes are observed.
    """
    import math
    mode=unit.get("navigation_observation_mode")
    stages=unit.get("stages",[])
    validate_navigation_window(mode,execution=execution,stage_ids=[s.get("stage_id") for s in stages])
    if (mode != NAVIGATION_WINDOW or unit.get("engineering_only") is not True
            or [budgets.get(s["occurrence_id"]) for s in stages] != list(NAVIGATION_BUDGETS)
            or len(budgets)!=2 or not stages[0].get("prompt")
            or stages[0]["prompt"]!=stages[1].get("prompt")
            or unit.get("door_condition") is not None or unit.get("stage_gripper_intervention") is not None
            or not callable(getattr(backend,"navigation_window_readback",None))):
        raise ValueError("invalid frozen navigation observation unit")
    limit=sum(NAVIGATION_BUDGETS)
    samples=[]
    door_hold=getattr(backend,'goal_hold_steps',lambda stage,default:default)(stages[1],hold_steps)
    if type(door_hold) is not int or not hold_steps<=door_hold<=budgets[stages[1]['occurrence_id']]:
        raise ValueError('door goal hold exceeds available continuous observation budget')
    class TrackingBackend:
        ticks=0
        done=False
        physical_error=None
        actual_steps_known=True
        def __getattr__(self,name):
            return getattr(backend,name)
        def read(self):
            row=backend.navigation_window_readback(stages[0]["goal_ref"])
            row=row if isinstance(row,dict) else {}
            result={k:row.get(k) if type(row.get(k)) is bool else None
                    for k in ("strict_navigation","native_open","toggled_on","inside","held")}
            try:
                strict_open=backend.goal(stages[1]['goal_ref'])
                result['strict_open']=strict_open if type(strict_open) is bool else None
            except InvalidStageState:
                result['strict_open']=None
            for key in ("raw_hinge_deg","opening_deg"):
                val=row.get(key)
                result[key]=val if type(val) in (int,float) and math.isfinite(val) else None
            samples.append((self.ticks,result))
            return result
        def restore(self,ref):
            backend.restore(ref)
            initial=self.read()
            if (initial["native_open"] is not False or initial["toggled_on"] is not False
                    or initial["strict_navigation"] is not False or initial["raw_hinge_deg"] is None
                    or initial["opening_deg"] is None or not -1e-6<=initial["opening_deg"]<=5.):
                raise InvalidStageState("navigation window initial observation not verified closed and before gate")
        def observe(self):
            try:return backend.observe()
            except InvalidStageState as exc:
                self.physical_error=str(exc);raise
        def infer_chunk(self,obs,prompt):
            try:
                chunk=list(backend.infer_chunk(obs,prompt))
                if len(chunk)!=1:
                    raise InvalidStageState("navigation window requires one native action per inference")
                return chunk
            except InvalidStageState as exc:
                self.physical_error=str(exc);raise
        def step(self,action):
            try:
                self.done=backend.step(action)
                if type(self.done) is not bool:
                    raise InvalidStageState("invalid native termination result")
            except InvalidStageState as exc:
                self.physical_error=str(exc)
                observed=getattr(backend,"control_ticks",None)
                if type(observed) is int and observed==self.ticks+1:
                    self.ticks=observed
                else:
                    self.actual_steps_known=False
                raise
            self.ticks+=1
            try:self.read()
            except InvalidStageState as exc:
                self.physical_error=str(exc);raise
            return self.done
    tracked=TrackingBackend()
    legacy_unit={k:v for k,v in unit.items()
                 if k not in ("navigation_observation_mode", "continuous_boundary_protocol")}
    legacy=run_stage_unit(legacy_unit,tracked,execution=execution,budgets=budgets,hold_steps=hold_steps)
    # A zero-step invalid initial restore/validation cannot be rescued. A
    # shadow-only late readback/precondition failure is not a physical failure.
    shadow_only=legacy.get("invalid_reason") in (
        "stage goal already satisfied at entry","unknown candidate-specific grasp truth")
    actual_valid=tracked.physical_error is None and (legacy["valid"] or (shadow_only and tracked.ticks>0))
    if actual_valid and not tracked.done:
        try:
            while tracked.ticks<limit:
                action=tracked.infer_chunk(tracked.observe(),stages[0]["prompt"])[0]
                if tracked.step(action):break
        except InvalidStageState:
            actual_valid=False
    physical=dict(mode=mode,valid=actual_valid,planned_steps=limit,actual_steps=tracked.ticks if tracked.actual_steps_known else None,
                  actual_steps_known=tracked.actual_steps_known,observed_step_lower_bound=tracked.ticks,
                  completed_budget=actual_valid and tracked.ticks==limit,
                  native_terminated=tracked.done is True,
                  stop_reason="native_termination" if tracked.done is True else "window_budget" if actual_valid else "invalid",
                  shadow_steps=legacy["steps"],tail_steps=tracked.ticks-legacy["steps"],
                  tail_steps_known=actual_valid,
                  **_window_summary(samples,actual_steps=tracked.ticks,gate_hold=hold_steps,door_hold=door_hold))
    if not actual_valid:
        physical['ordered_sequence']=dict(assessable=False,success=None,
            outcome='invalid_before_action' if tracked.ticks==0 else 'invalid_during_observation',
            navigation_first_pass_tick=None,door_first_satisfied_tick=None,
            door_open_transition_tick=None,door_hold_first_pass_tick=None,
            premature_open_before_navigation=False,door_reopened_after_navigation=False,
            required_hold_ticks=door_hold)
    result=dict(legacy, valid=actual_valid, steps=tracked.ticks, sequence_success=False,
                navigation_observation_mode=mode,research_denominator_eligible=False,
                navigation_observation=physical,
                legacy_shadow=dict(valid=legacy["valid"],steps=legacy["steps"],
                    sequence_success=legacy["sequence_success"],invalid_reason=legacy.get("invalid_reason")))
    result.pop("invalid_reason",None)
    if not actual_valid:result["invalid_reason"]=tracked.physical_error or legacy.get("invalid_reason") or "native window invalid"
    return result


def run_task40_continuous(unit, backend, *, execution, budgets, hold_steps):
    """Run one fixed native nav-to-door window and retain strict stage shadow."""
    if unit.get('continuous_boundary_protocol') != TASK40_CONTINUOUS_BOUNDARY:
        raise ValueError('unknown Task40 continuous boundary protocol')
    window_unit=dict(unit,navigation_observation_mode=NAVIGATION_WINDOW,engineering_only=True)
    record=run_navigation_window(window_unit,backend,execution=execution,
                                 budgets=budgets,hold_steps=hold_steps)
    record.pop('navigation_observation_mode',None)
    record['continuous_boundary_protocol']=TASK40_CONTINUOUS_BOUNDARY
    record['continuous_boundary_observation']=record.pop('navigation_observation')
    record['continuous_boundary_observation']['protocol']=TASK40_CONTINUOUS_BOUNDARY
    return record


def run_real_navigation_anchor(unit, backend, *, execution, budgets, hold_steps):
    """One actual prefix, one registered scene, independent A/B physical restores.
    No-anchor means unavailable evidence, not opening failure.
    """
    import math
    stages=unit['stages']
    validate_navigation_window(REAL_NAV_ANCHOR,execution=execution,stage_ids=[s['stage_id'] for s in stages])
    if (unit.get('engineering_only') is not True or unit.get('seed') not in REAL_NAV_SEEDS
            or unit.get('source_episode_id')!=8180 or not unit.get('video_ref')
            or list(budgets.values())!=list(NAVIGATION_BUDGETS)):
        raise ValueError('unexpected real-navigation anchor unit')
    result=dict(unit_id=unit['unit_id'],source_episode_id=unit['source_episode_id'],
        state_ref=unit['state_ref'],execution=execution,steps=0,actual_steps_known=True,valid=False,sequence_success=False,
        research_denominator_eligible=False,navigation_observation_mode=REAL_NAV_ANCHOR,
        stages=[dict(s,steps=0,status='not_scored') for s in stages])
    trial=dict(mode=REAL_NAV_ANCHOR,research_denominator_eligible=False,eligible_valid=0,
        policy_rng_pairing_verified=False,prefix_steps=0,prefix_steps_known=True,prefix_events={},anchor=None,branches=[],stop_reason='no_anchor')
    result['navigation_observation']=trial
    def step():
        chunk=list(backend.infer_chunk(backend.observe(),stages[0]['prompt']))
        if len(chunk)!=1:
            raise InvalidStageState('anchor requires one native action per inference')
        try:
            done=backend.step(chunk[0])
        except InvalidStageState:
            result['actual_steps_known']=False
            raise
        result['steps']+=1
        if type(done) is not bool:
            result['actual_steps_known']=False
            raise InvalidStageState('unknown native termination')
        return done,float(chunk[0][22])
    try:
        backend.restore(unit['state_ref'])
        backend.reset_policy(stages[0]['prompt'])
        backend.active_stage=stages[0]['stage_id']
        stable=0; near=False; post_attempt=False; previous=None; reject_reason=None
        for t in range(1001):
            done,command=step() if t else (False,None)
            trial['prefix_steps']=t
            row=backend.real_anchor_readback(stages[0]['goal_ref'],stages[1]['goal_ref'],command)
            distance=row['distance_m']; yaw=row['yaw_error_rad']
            if t==0 and distance<=.25:
                reject_reason='f0 already within capture region';break
            events=trial['prefix_events']
            if row['registered_non_ground_contact']:events.setdefault('first_reported_non_ground_contact_tick',t)
            if command is not None and command<=0.:events.setdefault('first_closing_command_tick',t)
            if distance<=.25:
                near=True;events.setdefault('first_near_oven_tick',t)
            if row['open'] or row['toggled_on'] or row['inside'] or not row['on_bar'] or row['held_any'] or abs(row['opening_deg'])>3.:
                reject_reason='prefix already opened/toggled/inside/held';break
            if near and (row['registered_non_ground_contact'] or min(row['right_fingers_m'])<.04 or (command is not None and command<=0.)):
                post_attempt=True
                trial['prefix_events'].setdefault('first_near_oven_contact_or_closure_tick',t)
            if post_attempt:
                reject_reason='near-oven contact or prior closing command';break
            if previous is not None:
                speed=30*math.hypot(row['position'][0]-previous['position'][0],row['position'][1]-previous['position'][1])
                omega=30*abs(math.remainder(row['yaw_rad']-previous['yaw_rad'],2*math.pi))
                stable=stable+1 if (distance<=.25 and yaw<=math.radians(25) and speed<=.03
                    and omega<=.03 and row['max_nonbase_speed']<=.09
                    and min(row['right_fingers_m'])>=.04 and command is not None and command>0.) else 0
                if 650<=t<=1000 and stable>=3 and not done:
                    row.update(tick=t,stable_ticks=stable,speed_m_s=speed,yaw_speed_rad_s=omega,
                        prefix_events=dict(trial['prefix_events']),no_contact_claim='registered near-oven observation only')
                    trial['anchor']=backend.capture_real_anchor(unit,row)
                    break
            previous=row
            if done:
                reject_reason='native prefix terminated';break
        if trial['anchor'] is None:
            result['invalid_reason']=reject_reason or 'no eligible anchor in frozen 650..1000 window'
            return result
        trial['stop_reason']='invalid_branch'
        for name in REAL_NAV_ORDER:
            branch=dict(name=name,anchor_sha256=trial['anchor']['state_sha256'],valid=False,steps=0,
                control_tick_first=result['steps']+1,stage_base_pose_policy_verified=False)
            trial['branches'].append(branch)
            try:
                # Both arms restore the exact same registered scene independently.
                # The policy RNG on the remote service is not controlled.
                restore,receipt,config=backend.restore_real_anchor(unit,name,trial['anchor'])
                branch.update(restore=restore,stage_base_pose_receipt=receipt,stage_base_pose=config)
                backend.active_stage=stages[1]['stage_id']
                backend.reset_policy(stages[1]['prompt'])
                samples=[]
                for tick in range(859):
                    done,_=step() if tick else (False,None)
                    branch['steps']=tick
                    row=backend.navigation_window_readback(stages[0]['goal_ref'])
                    angle=row['raw_hinge_deg']; native=row['native_open']
                    if type(angle) in (int,float):
                        o=trial['anchor']['observation']
                        angle=(angle-math.degrees(o['door_start_rad']))*(1 if o['door_target_rad']>o['door_start_rad'] else -1)
                    if type(native) is not bool or not isinstance(angle,(int,float)) or not math.isfinite(angle):
                        raise InvalidStageState('unknown actual opening outcome')
                    strict=bool(backend.goal(stages[1]['goal_ref']))
                    samples.append(dict(tick=tick,opened_angle_deg=angle,native_open=native,strict_instant=strict))
                    if done:break
                backend.verify_real_anchor_policy()
                branch.update(valid=True,actual_steps_known=True,stage_base_pose_policy_verified=True,native_terminated=done,control_tick_last=result['steps'],sequence_success=False,
                    stages=[dict(stages[1],steps=branch['steps'],status='not_scored')],
                    door_pose_outcome=dict(samples=samples,sample_count=len(samples),expected_samples=branch['steps']+1,
                    peak_opened_angle_deg=max(r['opened_angle_deg'] for r in samples),
                    final_opened_angle_deg=samples[-1]['opened_angle_deg'],
                    angle_ge_80_any=any(r['opened_angle_deg']>=80. for r in samples),
                    angle_ge_80_final=samples[-1]['opened_angle_deg']>=80.,
                    native_open_any=any(r['native_open'] for r in samples),native_open_final=samples[-1]['native_open'],
                    strict_instant_any=any(r['strict_instant'] for r in samples)))
            except InvalidStageState as exc:
                branch['invalid_reason']=str(exc)
                branch['actual_steps_known']=result['actual_steps_known']
                branch['steps']=result['steps']-branch['control_tick_first']+1
                if getattr(backend,'real_anchor_restore_proof',None) is not None:
                    branch['restore']=backend.real_anchor_restore_proof
                if getattr(backend,'base_pose_receipt',None) is not None:
                    branch['stage_base_pose_receipt']=backend.base_pose_receipt
                branch['control_tick_last']=result['steps']
                result['invalid_reason']='branch '+name+': '+str(exc)
                return result
        trial.update(stop_reason='complete',eligible_valid=1)
        result['valid']=True
    except InvalidStageState as exc:
        result['invalid_reason']=str(exc)
        if trial['anchor'] is None:
            trial['prefix_steps_known']=result['actual_steps_known']
            trial['prefix_steps']=result['steps']
        trial['stop_reason']='invalid_prefix' if trial['anchor'] is None else 'invalid_branch'
    return result


def run_stage_unit(unit, backend, *, execution, budgets, hold_steps=1):
    """Execute one resolved unit, returning a terminal diagnostic record.

    backend.restore(state_ref) performs validated restoration and stabilization;
    backend.reset_policy(prompt) resets only the independent session;
    backend.infer_chunk(observation,prompt) returns atomic actions;
    backend.step(action) -> bool (native terminated);
    backend.goal(goal_ref), backend.precondition(stage) -> bool.
    All backend infrastructure failures must be translated to InvalidStageState.
    Skill prompt changes require backend.change_prompt(prompt) to invalidate any
    server-side temporal action buffer, without resetting physical state.
    """
    if unit.get("navigation_observation_mode")==REAL_NAV_ANCHOR:
        return run_real_navigation_anchor(unit,backend,execution=execution,budgets=budgets,hold_steps=hold_steps)
    if unit.get('continuous_boundary_protocol') == TASK40_CONTINUOUS_BOUNDARY:
        return run_task40_continuous(unit,backend,execution=execution,budgets=budgets,hold_steps=hold_steps)
    if "navigation_observation_mode" in unit:
        if unit.get('stage_base_pose') is not None:
            raise ValueError('base pose and navigation observation are mutually exclusive')
        return run_navigation_window(unit,backend,execution=execution,budgets=budgets,hold_steps=hold_steps)
    if execution not in ("continuous","independent"):
        raise ValueError("invalid execution")
    if type(hold_steps) is not int or hold_steps<1:
        raise ValueError("positive goal stability ticks required")
    stages=unit["stages"]
    if not stages or (execution=="independent" and len(stages)!=1):
        raise ValueError("invalid unit stage count")
    if unit.get("missing") or not unit.get("state_ref"):
        raise ValueError("unresolved stage plan")
    ids=[s["occurrence_id"] for s in stages]
    if len(set(ids))!=len(ids) or set(budgets)!=set(ids):
        raise ValueError("explicit per-occurrence step budgets required")
    if any(type(budgets[i]) is not int or budgets[i]<hold_steps for i in ids):
        raise ValueError("invalid stage step budget")
    if any(not s.get("goal_ref") or not s.get("prompt") for s in stages):
        raise ValueError("unresolved stage goal or prompt")
    rows=[dict(stage_id=s["stage_id"],occurrence_id=s["occurrence_id"],
               status="not_reached",steps=0) for s in stages]
    result=dict(unit_id=unit["unit_id"],source_episode_id=unit["source_episode_id"],
        execution=execution,valid=True,stages=rows,steps=0,
        state_ref=unit["state_ref"])
    if unit.get("door_condition") is not None:
        result["door_condition"]=unit["door_condition"]
    intervention = validate_stage_gripper_scope(unit.get("stage_gripper_intervention"),
        execution=execution, stage_ids=[s["stage_id"] for s in stages])
    if intervention is not None:
        result["stage_gripper_intervention"] = intervention
    base_pose = validate_stage_base_pose(unit.get('stage_base_pose'), execution=execution, stage_ids=[s['stage_id'] for s in stages])
    if base_pose is not None:
        if intervention is not None or unit.get('door_condition') is not None:
            raise ValueError('base pose cannot combine other interventions')
        result['stage_base_pose'] = base_pose
    buffer=deque()
    previous_prompt=None
    terminated=False
    try:
        configure_pose = getattr(backend, 'configure_base_pose', None)
        if base_pose is not None and not callable(configure_pose):
            raise InvalidStageState('backend does not support base pose intervention')
        if callable(configure_pose):
            configure_pose(base_pose)
        configure = getattr(backend, "configure_gripper_intervention", None)
        if intervention is not None and not callable(configure):
            raise InvalidStageState("backend does not support stage gripper intervention")
        if callable(configure):
            configure(intervention)
        backend.restore(unit["state_ref"])
        backend.reset_policy(stages[0]["prompt"])
        for stage,row in zip(stages,rows):
            if terminated:
                # A native early termination makes the remaining task fail.
                row.update(status="failed",reason="native_termination_before_stage")
                break
            if not backend.precondition(stage):
                if row is rows[0]:
                    raise InvalidStageState("snapshot precondition false")
                row.update(status="failed",reason="stage_precondition_false")
                break
            if backend.goal(stage["goal_ref"]):
                # Do not grant zero-step success caused by a bad initial
                # state or ambiguous simultaneously completed skill labels.
                raise InvalidStageState("stage goal already satisfied at entry")
            prompt=stage["prompt"]
            if previous_prompt is not None and prompt!=previous_prompt:
                buffer.clear()
                backend.change_prompt(prompt)
            previous_prompt=prompt
            required_hold = getattr(backend, "goal_hold_steps", lambda stage, default: default)(stage, hold_steps)
            if type(required_hold) is not int or not hold_steps <= required_hold <= budgets[row["occurrence_id"]]:
                raise InvalidStageState("stage goal hold exceeds available step budget")
            stable=0
            for _ in range(budgets[row["occurrence_id"]]):
                if not buffer:
                    chunk=backend.infer_chunk(backend.observe(),prompt)
                    buffer.extend(chunk)
                    if not buffer:
                        raise InvalidStageState("empty policy action chunk")
                terminated=backend.step(buffer.popleft())
                if type(terminated) is not bool:
                    raise InvalidStageState("invalid native termination result")
                row["steps"]+=1
                result["steps"]+=1
                stable=stable+1 if backend.goal(stage["goal_ref"]) else 0
                if stable>=required_hold:
                    row["status"]="success"
                    break
                if terminated:
                    row.update(status="failed",reason="native_termination")
                    break
            if row["status"]=="not_reached":
                row.update(status="failed",reason="stage_timeout")
            if row["status"]!="success":
                break
    except InvalidStageState as exc:
        result.update(valid=False,invalid_reason=str(exc))
    finally:
        buffer.clear()
    if intervention is not None:
        # Registered terminal stage records (MCP artifact=stage_gripper_intervention)
        # retain the exact native-returned intervention receipts, no new file.
        result["stage_gripper_intervention_receipts"] = list(getattr(backend,"gripper_intervention_receipts",[]))
    if base_pose is not None:
        result['stage_base_pose_receipt'] = getattr(backend, 'base_pose_receipt', None)
        result['door_pose_outcome'] = dict(getattr(backend, 'door_pose_outcome', {}))
        result['research_denominator_eligible'] = False
    result["sequence_success"]=result["valid"] and all(r["status"]=="success" for r in rows)
    return result
