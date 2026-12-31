"""Stable display numbering for native evaluations, separate from physical paths."""
from collections import defaultdict
from pathlib import Path
import json
import os
import re
import tempfile
import fcntl
import hashlib
from workbench.episode_validity import episode_validity_summary

ACTIVE={'running','starting','queued','stopping','initializing','loading'}
STAGES={'task040_a0a78df61be3':'接近微波炉','task040_8f4e844fcf43':'开门',
    'task040_ab4451098817':'接近袋子','task040_1967bff4ce71':'抓袋',
    'task040_614082a26265':'运送袋子','task040_188a33b94c78':'放入微波炉',
    'task040_ffd654eaff30':'关门','task040_b57d225aa65a':'开机'}

NAVIGATION_OBSERVATION_MODE = 'task40-navigation-door-window-v1'
REAL_NAV_ANCHOR = "task40-real-navigation-anchor-ab-v1"
NAVIGATION_OBSERVATION_MODES = (NAVIGATION_OBSERVATION_MODE, REAL_NAV_ANCHOR)
CONTINUOUS_BOUNDARY_PROTOCOL = 'task40-nav-door-boundary-v2'


def is_navigation_observation(row):
    """Recognize the exact persisted observation subtype even after compaction."""
    return any(isinstance(v, dict) and v.get('navigation_observation_mode') in NAVIGATION_OBSERVATION_MODES
               for v in (row, row.get('stage_plan'), row.get('request'),
                         row.get('evaluation_request'), row.get('stage_summary')))


def is_continuous_boundary_observation(row):
    sources = (row, row.get('stage_plan'), row.get('request'),
               row.get('evaluation_request'), row.get('stage_summary'))
    return (any(isinstance(value, dict)
                and value.get('continuous_boundary_protocol') == CONTINUOUS_BOUNDARY_PROTOCOL
                for value in sources)
            or any(isinstance(value, dict)
                   and (value.get('continuous_boundary_observation') or {}).get('protocol') == CONTINUOUS_BOUNDARY_PROTOCOL
                   for value in sources))


def is_base_pose_diagnostic(row):
    return any(isinstance(v,dict) and isinstance(v.get('stage_base_pose'),dict)
               for v in (row,row.get('stage_plan'),row.get('request'),
                         row.get('evaluation_request'),row.get('stage_summary')))


def uniform_stage_budget(stage):
    explicit=stage.get('stage_budget_steps')
    if type(explicit) is int and explicit>0:
        return explicit
    units=stage.get('units') or []
    budgets=[u.get('budgets') or {} for u in units]
    if budgets and all(b and all(type(v) is int and v>0 for v in b.values()) for b in budgets):
        totals={sum(b.values()) for b in budgets}
        if len(totals)==1:
            return totals.pop()
    return None

def _stable_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def _stage_experiment_family(row, *, valid):
    """A navigation-only family, not a continuation or pooled result.

    Require the exact registered frozen stage plan and request. No inference
    from notes, display names, or approximate checkpoint names.
    """
    if (is_navigation_observation(row) or is_continuous_boundary_observation(row)
            or is_base_pose_diagnostic(row) or type(valid) is not int or valid < 1):
        return None
    stage, request = row.get('stage_plan'), row.get('request')
    policy = row.get('policy_identity')
    if row.get('stage_protocol') != 'diagnostic-stage-v1' or not all(
            isinstance(x, dict) for x in (stage, request, policy)):
        return None
    selection, units = stage.get('selection'), stage.get('units')
    source, adapter = stage.get('source_sha256'), policy.get('adapter_source')
    sha = lambda x: isinstance(x, str) and re.fullmatch(r'[0-9a-f]{64}', x)
    if (stage.get('protocol') != 'diagnostic-stage-v1' or not isinstance(selection, dict) or not isinstance(units, list) or not units
            or not isinstance(source, dict) or not source or not all(sha(x) for x in source.values())
            or not isinstance(adapter, str) or not sha(adapter.rsplit('/', 1)[-1])
            or not sha(stage.get('checkpoint_sha256')) or not sha(stage.get('bundle_sha256'))
            or not sha(stage.get('registry_sha256')) or not stage.get('bundle_job')
            or not stage.get('task_prompt') or not row.get('task_id')
            or not policy.get('control_mode') or not isinstance(policy.get('source'), dict)
            or not policy['source'].get('revision')):
        return None
    ids = selection.get('stage_ids')
    if not isinstance(ids, list) or not ids or not all(x in STAGES for x in ids):
        return None
    seeds, contracts = [], []
    unit_fields = ('execution', 'source_episode_id', 'start_frame', 'end_frame_exclusive',
                   'state_ref', 'stages', 'hold_steps', 'budgets', 'stage_gripper_intervention')
    for unit in units:
        if not isinstance(unit, dict) or type(unit.get('seed')) is not int or not 0 <= unit['seed'] < 2**32:
            return None
        if not all(k in unit for k in unit_fields[:-1]):
            return None
        seeds.append(unit['seed'])
        contracts.append({k: unit.get(k) for k in unit_fields})
    if len(set(seeds)) != len(seeds) or any(c != contracts[0] for c in contracts):
        return None
    if valid > len(units):
        return None
    # Historic launch versions conflate engineering_only with engineering_smoke.
    # The 858-tick Task40 door diagnostic (or a longer sequence containing it)
    # is an engineering evaluation, not the 30-tick acceptance probe. Do not
    # infer this from notes: the frozen per-stage budget is the evidence.
    legacy_engineering_only = row.get('engineering_smoke') is True
    if legacy_engineering_only:
        if (request.get('engineering_only') is not True or request.get('engineering_smoke') is True
                or request.get('diagnostic_capture') is True or request.get('engineering_id')
                or row.get('engineering_id') or 'task040_8f4e844fcf43' not in ids):
            return None
        door_budgets = [contracts[0]['budgets'].get(x.get('occurrence_id')) for x in contracts[0]['stages']
                        if x.get('stage_id') == 'task040_8f4e844fcf43']
        if not door_budgets or any(type(x) is not int or x < 858 for x in door_budgets):
            return None
    from benchmarks.b1k2026.inference.action_chunk import gripper_te_identity
    gripper_mode = gripper_te_identity(request)
    if gripper_te_identity(policy) != gripper_mode:
        return None
    intervention = stage.get('stage_gripper_intervention')
    if intervention != request.get('stage_gripper_intervention') or any(
            c['stage_gripper_intervention'] != intervention for c in contracts):
        return None
    if 'task040_8f4e844fcf43' in ids and not isinstance(stage.get('door_completion'), dict):
        return None
    checkpoint=stage['checkpoint_sha256']
    if checkpoint != row.get('checkpoint_sha256'):
        return None
    identities=[policy,request]
    endpoints=row.get('policy_identities') or []
    if not isinstance(endpoints,list) or any(not isinstance(x,dict) for x in endpoints):
        return None
    identities.extend(endpoints)
    if any(x.get('checkpoint_sha256') not in (None,checkpoint) for x in identities):
        return None
    if any(x.get('adapter_source') not in (None,adapter) or x.get('control_mode') not in (None,policy['control_mode'])
           or x.get('source') not in (None,policy['source']) for x in endpoints):
        return None
    # Frozen units prove effective budget and initial state. Only known
    # operational submission fields are omitted; any other request option
    # conservatively creates another family.
    operational = {'attempt', 'notes', 'rollouts', 'seed', 'gpu_index', 'environment_gpus',
                   'instances', 'policy_host', 'policy_port', 'policy_endpoints', 'stage_budget_steps'}
    request_traits = {k: v for k, v in request.items() if k not in operational}
    family = dict(request_traits=request_traits, protocol=stage['protocol'], task=row['task_id'], checkpoint=stage['checkpoint_sha256'],
                  capture=stage['bundle_job'], bundle=stage['bundle_sha256'], registry=stage['registry_sha256'],
                  snapshot=stage.get('snapshot_source'), scene_protocol=stage.get('scene_protocol'),
                  selection=selection, task_prompt=stage['task_prompt'], unit=contracts[0],
                  door_completion=stage.get('door_completion'), door_condition=stage.get('door_condition'),
                  action_mux=request.get('action_mux'), native_diagnostics=request.get('native_diagnostics'),
                  control=policy['control_mode'], rtc=policy.get('rtc'), intervention=intervention)
    # Batch provenance is displayed; no aggregation is performed even when
    # fingerprints match. Different deployment snapshots are separate batches.
    batch = dict(family=family, source=source, policy_source=policy.get('source'), adapter=adapter,
                 environment_count=len(stage.get('environments') or [None]))
    label = '、'.join(STAGES[x] for x in ids)
    if intervention is not None:
        if not isinstance(intervention, dict):
            return None
        if intervention.get('mode') == 'oracle_release':
            label += f" · 真值{intervention.get('release_angle_deg')}°松爪"
        elif intervention.get('mode') == 'empty_retry':
            label += ' · 抓空重试'
        else:
            return None
        label += f" · {intervention.get('hold_ticks')}拍"
    elif gripper_mode is not None:
        label += ' · 夹爪同拍TE' if gripper_mode == 'aligned-v1' else ' · 夹爪最新预测对照'
    elif request.get('action_mux'):
        label += ' · Action Mux'
        if isinstance(request.get('action_mux'), dict):
            label += ' ' + str(request['action_mux'].get('mode', ''))
            thresholds = request['action_mux'].get('thresholds') or {}
            if isinstance(thresholds, dict):
                label += f" N={thresholds.get('gripper_open_confirm_ticks', 0)}"
    else:
        label += ' · 原版'
    return dict(id=_stable_digest(family), label=label, protocol_batch=_stable_digest(batch),
                adapter=adapter.rsplit('/', 1)[-1], environment_count=batch['environment_count'],
                seeds=sorted(seeds), display_only=True, legacy_engineering_only=legacy_engineering_only)


def stage_experiment_family(row, *, valid):
    try:
        return _stage_experiment_family(row, valid=valid)
    except (TypeError, ValueError, KeyError, AttributeError):
        # Malformed historical metadata must never break evaluation inventory.
        return None


def stage_family_from_summary(plan, summary):
    if (is_navigation_observation(plan) or is_continuous_boundary_observation(plan)
            or is_navigation_observation({'stage_summary':summary})
            or is_continuous_boundary_observation({'stage_summary':summary})
            or is_base_pose_diagnostic(plan) or is_base_pose_diagnostic({'stage_summary':summary})):
        return None
    try:
        units = summary['units']
        if not isinstance(units, list) or any(type(x.get('valid')) is not int or x['valid'] < 0 for x in units):
            return None
        return stage_experiment_family(plan, valid=sum(x['valid'] for x in units))
    except (TypeError, ValueError, KeyError, AttributeError):
        return None


def _catalog_family(row, valid):
    if (is_navigation_observation(row) or is_continuous_boundary_observation(row)
            or is_base_pose_diagnostic(row) or type(valid) is not int or valid < 1
            or row.get('stage_protocol') != 'diagnostic-stage-v1'):
        return None
    family = row.get('evaluation_family')
    # The catalog producer computed this from the full frozen plan before
    # dropping heavyweight fields. Never reconstruct it from truncated rows.
    if (not isinstance(family, dict) or family.get('display_only') is not True
            or not isinstance(family.get('label'), str)
            or not all(isinstance(family.get(k), str) and re.fullmatch(r'[0-9a-f]{64}', family[k])
                       for k in ('id','protocol_batch','adapter'))):
        return None
    if row.get('engineering_smoke') is True and family.get('legacy_engineering_only') is not True:
        return None
    seeds=family.get('seeds')
    if not isinstance(seeds,list) or len(seeds)<valid or not all(type(x) is int and 0<=x<2**32 for x in seeds) or len(set(seeds))!=len(seeds):
        return None
    if type(family.get('environment_count')) is not int or family['environment_count'] < 1:
        return None
    return family


def _compact_validity(row):
    summary = row.get('episode_validity')
    if not isinstance(summary, dict):
        return None
    keys = ('episodes_total', 'episodes_valid', 'episodes_invalid', 'episodes_validity_unknown')
    values = [summary.get(key) for key in keys]
    if (any(type(value) is not int or value < 0 for value in values)
            or sum(values[1:]) != values[0]):
        return None
    return dict(zip(keys, values))


_EMPTY_RESULT_STATES = frozenset({'complete', 'failed', 'paused', 'interrupted', 'cancelled'})


def _empty_terminal_result(row):
    """Recognize only an explicitly terminal row with no result payload."""
    return (
        row.get('state') in _EMPTY_RESULT_STATES
        and row.get('result_ready') is False
        and isinstance(row.get('native_metrics'), list)
        and not row['native_metrics']
        and not any(row.get(key) for key in (
            'stage_summary', 'stage_records', 'stage_metric_records',
            'native_results', 'episodes',
        ))
    )


def _merge_identity_value(row, key):
    value = row.get(key)
    if key == 'episode_validity' and _empty_terminal_result(row):
        compact = _compact_validity(row)
        if compact is None or compact == {
            'episodes_total': 0,
            'episodes_valid': 0,
            'episodes_invalid': 0,
            'episodes_validity_unknown': 0,
        }:
            return None
    return value


def describe(row):
    state=row.get('state')
    stage=row.get('stage_plan') or {}
    selection=stage.get('selection') or {}
    ids=selection.get('stage_ids') or []
    condition=stage.get('door_condition')
    if is_continuous_boundary_observation(row):
        raw_summary=row.get('stage_summary')
        summary=raw_summary if isinstance(raw_summary,dict) else {}
        boundary=summary.get('continuous_boundary')
        boundary=boundary if isinstance(boundary,dict) else {}
        valid=boundary.get('valid')
        invalid=boundary.get('invalid')
        recorded=summary.get('recorded_units')
        known=(type(valid) is int and valid>=0 and type(invalid) is int and invalid>=0
               and type(recorded) is int and recorded>=valid+invalid)
        if not known:
            valid=invalid=None
        unknown=recorded-valid-invalid if known else None
        return dict(evaluation_family=None,evaluation_category='engineering',evaluation_archive_reason=None,
            valid_episodes=valid,invalid_episodes=invalid,validity_unknown_episodes=unknown,
            planned_episodes=summary.get('planned_units',row.get('rollouts')),
            evaluation_purpose='连续导航 → 开门 · 边界观察（不计成绩）',
            evaluation_budget_steps=2418,evaluation_capture=stage.get('bundle_job'),
            evaluation_condition=condition,evaluation_stage_ids=ids)
    if is_navigation_observation(row):
        raw_summary=row.get('stage_summary')
        summary=raw_summary if isinstance(raw_summary,dict) else {}
        measured=summary.get('navigation_observation')
        valid=measured.get('eligible_valid') if isinstance(measured,dict) else None
        recorded=summary.get('recorded_units')
        known=type(recorded) is int and recorded>=0 and type(valid) is int and 0<=valid<=recorded
        if not known:
            valid=0 if row.get('result_ready') is False else None
        if row.get('detail_error'):
            valid=None
            known=False
        return dict(evaluation_family=None,evaluation_category='engineering',evaluation_archive_reason=None,
            valid_episodes=valid,invalid_episodes=(recorded-valid if known else None),
            validity_unknown_episodes=0 if known else None,
            planned_episodes=(summary or {}).get('planned_units',row.get('rollouts')),
            evaluation_purpose='真实导航锚点 A/B 工程敏感性筛查' if row.get('navigation_observation_mode',stage.get('navigation_observation_mode'))==REAL_NAV_ANCHOR else '连续导航 → 开门 · 2418拍观察（不计成绩）',
            evaluation_budget_steps=4432 if row.get('navigation_observation_mode',stage.get('navigation_observation_mode'))==REAL_NAV_ANCHOR else 2418,evaluation_capture=stage.get('bundle_job'),
            evaluation_condition=condition,evaluation_stage_ids=ids)
    if row.get('stage_protocol')=='diagnostic-stage-v1':
        summary=row.get('stage_summary')
        units=summary.get('units') if isinstance(summary,dict) else None
        recorded=summary.get('recorded_units') if isinstance(summary,dict) else None
        unit_counts_known=(isinstance(units,list) and type(recorded) is int and recorded>=0
            and len(units)<=recorded and all(isinstance(u,dict)
            and type(u.get('valid')) is int and u['valid']>=0
            and type(u.get('invalid')) is int and u['invalid']>=0 for u in units))
        if unit_counts_known:
            valid=sum(u['valid'] for u in units)
            invalid=sum(u['invalid'] for u in units)
            unit_counts_known=valid+invalid<=recorded
        else:
            valid=invalid=None
        validity_unknown=recorded-valid-invalid if unit_counts_known else (recorded if type(recorded) is int and recorded>=0 else None)
        requested=(summary or {}).get('planned_units',row.get('rollouts'))
        purpose='、'.join(STAGES.get(s,s) for s in ids) or '阶段评估'
        if condition in ('open','closed'):
            purpose+=' · 门'+('打开' if condition=='open' else '关闭')+'干预'
        budget=uniform_stage_budget(stage)
    else:
        metrics=row.get('native_metrics')
        compact=_compact_validity(row)
        if isinstance(metrics,list):
            measured=episode_validity_summary(metrics)
        elif compact is not None:
            measured=compact
        elif row.get('catalog_only') is True:
            measured=None
        elif row.get('result_ready') is False:
            measured=episode_validity_summary([])
        else:
            measured=None
        valid=measured.get('episodes_valid') if measured else None
        invalid=measured.get('episodes_invalid') if measured else None
        validity_unknown=measured.get('episodes_validity_unknown') if measured else None
        requested=row.get('rollouts')
        purpose='完整任务评估'
        budget=row.get('evaluation_budget_steps')
    if row.get('detail_error'):
        valid=None
    explicit_engineering=(row.get('engineering_smoke') is True or
                          row.get('engineering_only') is True or
                          row.get('research_denominator_eligible') is False)
    if explicit_engineering:
        category='engineering'
    elif state in ACTIVE:
        category='running'
    elif valid is None or validity_unknown is None or validity_unknown>0:
        category='unverified'
    elif valid==0:
        category='no_valid_result'
    elif state=='complete' and (not isinstance(requested,int) or valid>=requested):
        category='complete'
    else:
        category='partial'
    archive_reason=None
    if state not in ACTIVE and isinstance(requested,int) and requested in (2,4):
        archive_reason='short_evaluation'
    elif state not in ACTIVE and 'task040_8f4e844fcf43' in ids and (stage.get('door_completion') or {}).get('protocol')!='demonstrated-door-angle-v1':
        archive_reason='superseded_door_completion'
    if archive_reason and validity_unknown==0:
        category='archived'
    family=(stage_experiment_family(row,valid=valid) or _catalog_family(row,valid)) if validity_unknown==0 else None
    if family is not None:
        purpose=family['label']
    return dict(evaluation_family=family,evaluation_category=category,evaluation_archive_reason=archive_reason,valid_episodes=valid,
        invalid_episodes=invalid,validity_unknown_episodes=validity_unknown,
        planned_episodes=requested,evaluation_purpose=purpose,
        evaluation_budget_steps=budget,evaluation_capture=stage.get('bundle_job'),
        evaluation_condition=condition,evaluation_stage_ids=ids)


def merge_registered_sources(rows):
    """Fold only duplicate registrations of the same physical native result."""
    groups = defaultdict(list)
    unidentified = []
    for row in rows:
        item = dict(row)
        if not isinstance(item.get('id'), str) or not item['id']:
            source = item.get('registry_source') or item.get('device') or 'unknown'
            unidentified.append(dict(item, sources=[source], identity_ambiguous=True))
        else:
            groups[item['id']].append(item)

    result = unidentified
    identity_fields = ('checkpoint_sha256', 'task_id', 'version', 'seed', 'protocol',
                       'evaluation_protocol', 'instance', 'language', 'policy_identity',
                       'state', 'result_ready', 'native_metrics', 'episode_validity',
                       'stage_summary')
    for group in groups.values():
        if len(group) == 1:
            item = group[0]
            item['sources'] = [item.get('registry_source') or item.get('device') or 'unknown']
            item['identity_ambiguous'] = False
            result.append(item)
            continue

        identities = []
        for item in group:
            output = item.get('output')
            checkpoint = item.get('checkpoint_sha256')
            seed = item.get('seed')
            stage_plan = item.get('stage_plan')
            if type(seed) is int:
                seed_identity = ('job', seed)
            else:
                units = stage_plan.get('units') if isinstance(stage_plan, dict) else None
                unit_seeds = ([unit.get('seed') for unit in units]
                              if isinstance(units, list) and units else None)
                seed_identity = (('units', tuple(unit_seeds))
                                 if unit_seeds is not None
                                 and all(type(value) is int for value in unit_seeds) else None)
            if (not isinstance(output, str) or not output
                    or not isinstance(checkpoint, str) or not re.fullmatch(r'[0-9a-f]{64}', checkpoint)
                    or not isinstance(item.get('task_id'), str) or not item['task_id']
                    or not isinstance(item.get('version'), str) or not item['version']
                    or seed_identity is None):
                identities.append(None)
                continue
            identities.append((os.path.realpath(output), seed_identity) + tuple(
                json.dumps(_merge_identity_value(item, key), sort_keys=True,
                            separators=(',', ':'), ensure_ascii=False)
                for key in identity_fields))

        if identities[0] is not None and all(identity == identities[0] for identity in identities[1:]):
            item = group[0]
            item['sources'] = sorted({row.get('registry_source') or row.get('device') or 'unknown'
                                      for row in group})
            item['identity_ambiguous'] = False
            result.append(item)
        else:
            sources = sorted({row.get('registry_source') or row.get('device') or 'unknown'
                              for row in group})
            result.extend(dict(item, sources=sources, identity_ambiguous=True) for item in group)
    return result

def _atomic(path,data):
    fd,name=tempfile.mkstemp(prefix='.evaluation-ledger-',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(data,f,ensure_ascii=False,indent=2)
            f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)

def annotate(rows,path):
    """Retain immutable job IDs. Release display slots only on proven zero valid
    results or explicit engineering jobs. Unknown evidence never releases a slot.
    Do not reassign a live/valid existing display slot when another disappears."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            previous=json.loads(path.read_text())
        except FileNotFoundError:
            previous={'schema':1,'assignments':{}}
        if previous.get('schema')!=1 or not isinstance(previous.get('assignments'),dict):
            raise ValueError('invalid evaluation display ledger')
        assignments=dict(previous['assignments'])
        result=[]
        for raw in rows:
            row=dict(raw,**describe(raw))
            folder=Path(str(row.get('folder') or row.get('output') or ''))
            uid=row.get('id')
            scope=str(folder.parent) if re.fullmatch(r'eval[0-9]+',folder.name) else None
            row['physical_evaluation_name']=folder.name if scope else None
            row['evaluation_number']=None
            row['display_evaluation_name']=None
            row['evaluation_scope']=scope
            if uid and row['evaluation_category'] in ('no_valid_result','engineering'):
                assignments.pop(uid,None)
                row['display_evaluation_name']='工程记录 '+str(uid)[:8]
            result.append(row)
        used=defaultdict(set)
        for uid,entry in assignments.items():
            if not isinstance(entry,dict) or not isinstance(entry.get('scope'),str) or type(entry.get('number')) is not int or entry['number']<1:
                raise ValueError('invalid evaluation number assignment')
            if entry['number'] in used[entry['scope']]:
                raise ValueError('duplicate evaluation number assignment')
            used[entry['scope']].add(entry['number'])
        for row in sorted(result,key=lambda x:(str(x.get('started_at') or ''),str(x.get('folder') or ''),str(x.get('id') or ''))):
            uid,scope=row.get('id'),row['evaluation_scope']
            if not uid or not scope or row['evaluation_category'] in ('no_valid_result','engineering'):
                continue
            entry=assignments.get(uid)
            if entry is not None and entry['scope']!=scope:
                raise ValueError('evaluation display identity scope changed')
            if entry is None:
                n=1
                while n in used[scope]:n+=1
                entry={'scope':scope,'number':n}
                assignments[uid]=entry
                used[scope].add(n)
            row['evaluation_number']=entry['number']
            row['display_evaluation_name']=f"Eval{entry['number']:03d}"
        current={'schema':1,'assignments':assignments}
        if current!=previous or not path.exists():
            _atomic(path,current)
        return result

HISTORY_TERMINAL_STATES = frozenset(('complete','existing','failed','review'))
HISTORY_MISSING_MESSAGE = '仅保留调度记录，原始评估结果不可读。'


def historical_reference(plans, job_id):
    """Describe a unique terminal queue reference, never a recovered result."""
    matches = [(plan, item) for plan in plans
               for item in (plan.get('items') or {}).values()
               if item.get('evaluation_id') == job_id and item.get('state') != 'cancelled']
    if len(matches) != 1:
        return None
    plan, item = matches[0]
    if item.get('state') not in HISTORY_TERMINAL_STATES:
        return None
    return dict(job_id=job_id, run=plan.get('run'), step=item.get('step'),
                state=item.get('state'), message=HISTORY_MISSING_MESSAGE)


def coverage(rows,plans,*,inventory_complete=True):
    """Queue items are intent, not completed evaluations. Keep exact job links."""
    by_id={r.get('id'):r for r in rows}
    cells=[]
    for plan in plans:
        config=plan.get('config') or {}
        for item in (plan.get('items') or {}).values():
            if item.get('state')=='cancelled':continue
            job=by_id.get(item.get('evaluation_id')) or {}
            if job and item.get('checkpoint_sha256') and (job.get('checkpoint_sha256') or (job.get('policy_identity') or {}).get('checkpoint_sha256')) != item['checkpoint_sha256']:
                job={}
            state=item.get('state')
            if not job and item.get('evaluation_id') and state in HISTORY_TERMINAL_STATES:
                state='history_missing' if inventory_complete else 'history_unverified'
            cells.append(dict(plan_id=plan.get('id'),run=plan.get('run'),step=item.get('step'),
                scope=config.get('scope'),stage_ids=(config.get('stage_selection') or {}).get('stage_ids'),
                door_condition=config.get('door_condition'),capture_job_id=config.get('capture_job_id'),
                budget=config.get('stage_budget_steps'),requested=config.get('episodes'),
                diagnostic_mode=config.get('diagnostic_mode','vision'),seed=config.get('seed'),
                inference_gpus=config.get('inference_gpus'),require_dual_environment=config.get('require_dual_environment',False),
                checkpoint_sha256=item.get('checkpoint_sha256'),
                message=(HISTORY_MISSING_MESSAGE if state=='history_missing' else
                         '评估存储暂不可核验。' if state=='history_unverified' else item.get('message')),
                historical_job_id=item.get('evaluation_id') if state=='history_missing' else None,
                queue_state=state,priority=item.get('priority',0),created_at=plan.get('created_at'),pipeline_id=item.get('pipeline_id'),user_paused=item.get('user_paused',False),job_state=job.get('state'),stage_protocol=job.get('stage_protocol'),job_folder=job.get('folder'),job_id=None if state in ('history_missing','history_unverified') else item.get('evaluation_id'),evaluation_name=job.get('display_evaluation_name'),
                valid=job.get('valid_episodes'),evaluation_category=job.get('evaluation_category')))
    return cells


def describe_registered(raw,path):
    """Read existing display assignment without allocating/releasing slots on a partial inventory."""
    row=dict(raw,**describe(raw))
    folder=Path(str(row.get("folder") or row.get("output") or ""))
    scope=str(folder.parent) if re.fullmatch(r"eval[0-9]+",folder.name) else None
    row.update(physical_evaluation_name=folder.name if scope else None,
               evaluation_scope=scope,evaluation_number=None,display_evaluation_name=None)
    if row["evaluation_category"] in ("engineering","no_valid_result"):
        row["display_evaluation_name"]="工程记录 "+str(row.get("id") or "")[:8]
        return row
    try:
        # Ledger is atomically replaced by the full-inventory writer.
        data=json.loads(Path(path).read_text())
    except FileNotFoundError:
        return row
    if data.get("schema")!=1 or not isinstance(data.get("assignments"),dict):
        raise ValueError("invalid evaluation display ledger")
    entry=data["assignments"].get(row.get("id"))
    if entry is not None:
        if entry.get("scope")!=scope or type(entry.get("number")) is not int or entry["number"]<1:
            raise ValueError("invalid evaluation display identity")
        row["evaluation_number"]=entry["number"]
        row["display_evaluation_name"]=f"Eval{entry['number']:03d}"
    return row
