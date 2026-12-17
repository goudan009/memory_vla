"""Stable display numbering for native evaluations, separate from physical paths."""
from collections import defaultdict
from pathlib import Path
import json
import os
import re
import tempfile
import fcntl

ACTIVE={'running','starting','queued','stopping','initializing','loading'}
STAGES={'task040_a0a78df61be3':'接近微波炉','task040_8f4e844fcf43':'开门',
    'task040_ab4451098817':'接近袋子','task040_1967bff4ce71':'抓袋',
    'task040_614082a26265':'运送袋子','task040_188a33b94c78':'放入微波炉',
    'task040_ffd654eaff30':'关门','task040_b57d225aa65a':'开机'}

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

def describe(row):
    state=row.get('state')
    stage=row.get('stage_plan') or {}
    selection=stage.get('selection') or {}
    ids=selection.get('stage_ids') or []
    condition=stage.get('door_condition')
    if row.get('stage_protocol')=='diagnostic-stage-v1':
        summary=row.get('stage_summary')
        valid=(sum(u.get('valid',0) for u in summary.get('units',[]))
               if isinstance(summary,dict) else 0 if row.get('result_ready') is False else None)
        requested=(summary or {}).get('planned_units',row.get('rollouts'))
        purpose='、'.join(STAGES.get(s,s) for s in ids) or '阶段评估'
        if condition in ('open','closed'):
            purpose+=' · 门'+('打开' if condition=='open' else '关闭')+'干预'
        budget=uniform_stage_budget(stage)
    else:
        metrics=row.get('native_metrics')
        valid=(sum(m.get('valid',True) is not False for m in metrics)
               if isinstance(metrics,list) and (metrics or row.get('result_ready') is False) else None)
        requested=row.get('rollouts')
        purpose='完整任务评估'
        budget=row.get('evaluation_budget_steps')
    if row.get('detail_error'):
        valid=None
    explicit_engineering=(row.get('engineering_smoke') is True or
                          row.get('research_denominator_eligible') is False)
    if explicit_engineering:
        category='engineering'
    elif state not in ACTIVE and valid==0:
        category='no_valid_result'
    elif state in ACTIVE:
        category='running'
    elif valid is None:
        category='unverified'
    elif state=='complete' and (not isinstance(requested,int) or valid>=requested):
        category='complete'
    else:
        category='partial'
    archive_reason=None
    if state not in ACTIVE and isinstance(requested,int) and requested in (2,4):
        archive_reason='short_evaluation'
    elif state not in ACTIVE and 'task040_8f4e844fcf43' in ids and (stage.get('door_completion') or {}).get('protocol')!='demonstrated-door-angle-v1':
        archive_reason='superseded_door_completion'
    if archive_reason:
        category='archived'
    return dict(evaluation_category=category,evaluation_archive_reason=archive_reason,valid_episodes=valid,
        planned_episodes=requested,evaluation_purpose=purpose,
        evaluation_budget_steps=budget,evaluation_capture=stage.get('bundle_job'),
        evaluation_condition=condition,evaluation_stage_ids=ids)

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
