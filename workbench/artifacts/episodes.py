"""Resolve benchmark episodes into the shared review / notes contract.

Only registered jobs are resolved; display indices are never storage identities.
"""
from pathlib import Path


NAVIGATION_OBSERVATION_MODE = "task40-navigation-door-window-v1"
REAL_NAV_ANCHOR = "task40-real-navigation-anchor-ab-v1"
NAVIGATION_OBSERVATION_MODES = (NAVIGATION_OBSERVATION_MODE, REAL_NAV_ANCHOR)
CONTINUOUS_BOUNDARY_PROTOCOL = "task40-nav-door-boundary-v2"


def navigation_observation_job(job):
    """Recognize explicit mode in a full or compact Workbench row."""
    sources = (job, job.get("stage_plan"), job.get("stage_summary"),
               job.get("evaluation_request"), job.get("request"))
    return (any(isinstance(v, dict) and v.get("navigation_observation_mode") in NAVIGATION_OBSERVATION_MODES
                for v in sources)
            or any(isinstance(v, dict)
                   and v.get("continuous_boundary_protocol") == CONTINUOUS_BOUNDARY_PROTOCOL
                   for v in sources))


def continuous_boundary_observation_job(job):
    sources = (job, job.get("stage_plan"), job.get("stage_summary"),
               job.get("evaluation_request"), job.get("request"))
    return any(isinstance(v, dict)
               and v.get("continuous_boundary_protocol") == CONTINUOUS_BOUNDARY_PROTOCOL
               for v in sources)


def navigation_observation_records(job):
    """Independent terminal records, never fall back to legacy score rows."""
    if not navigation_observation_job(job) or job.get("stage_protocol") != "diagnostic-stage-v1":
        raise ValueError("select exact registered navigation observation job")
    boundary = continuous_boundary_observation_job(job)
    records = (job.get("continuous_boundary_observation_records") or job.get("stage_records")
               if boundary else job.get("navigation_observation_records"))
    if records is None:
        return None
    if not isinstance(records, list):
        raise ValueError("invalid navigation observation record collection")
    keys = set()
    for r in records:
        observation = r.get("continuous_boundary_observation") if isinstance(r, dict) else None
        expected_observation = (isinstance(observation, dict)
                                and observation.get("protocol") in (None, CONTINUOUS_BOUNDARY_PROTOCOL))
        old_observation = isinstance(r, dict) and r.get("navigation_observation_mode") in NAVIGATION_OBSERVATION_MODES
        if (not isinstance(r, dict) or (not old_observation and not expected_observation)
                or (boundary and r.get("continuous_boundary_protocol") != CONTINUOUS_BOUNDARY_PROTOCOL)
                or type(r.get("valid")) is not bool or not isinstance(r.get("unit_id"), str)
                or not r["unit_id"] or r["unit_id"] in keys or type(r.get("source_episode_id")) is not int
                or (not boundary and not isinstance(r.get("navigation_observation"), dict))
                or (boundary and not isinstance(r.get("legacy_shadow"), dict))
                or (not boundary and r.get("navigation_observation_mode") != REAL_NAV_ANCHOR
                    and not isinstance(r.get("legacy_shadow"),dict))
                or not isinstance(r.get("stages"), list)):
            raise ValueError("invalid or ambiguous navigation observation terminal identity")
        keys.add(r["unit_id"])
    return records


def native_rows(job):
    """Only stable terminal identities from an already registered native job."""
    task_id = {'make_microwave_popcorn':40,'turning_on_radio':0}.get(job.get('task_id'))
    if job.get('stage_protocol') == 'diagnostic-stage-v1':
        records = navigation_observation_records(job) if navigation_observation_job(job) else job.get('stage_records',[])
        return [dict(m,episode_index=i+1,key='native:'+m['unit_id'],
                     task_id=task_id,instance_id=m['source_episode_id'],
                     video_file=m.get('video_ref'))
                for i,m in enumerate(records or [])]
    keys=job.get('native_episode_keys',[])
    metrics=job.get('native_metrics',[])
    if len(keys)!=len(metrics):
        raise ValueError("native episode identities and terminal metrics differ")
    return [dict(m,episode_index=i+1,key='native:'+key,task_id=task_id)
            for i,(key,m) in enumerate(zip(keys,metrics))]


def resolve(scope, root, launch_manager, benchmark_manager):
    benchmark, separator, run = scope.partition('/')
    if not separator or benchmark not in ('b1k2026','libero') or not run or '/' in run:
        raise ValueError('评估记录身份无效')
    if benchmark == 'b1k2026':
        lookup = getattr(launch_manager, 'snapshot_for', None)
        job = (lookup(run, kind='b1k2026_websocket') if lookup else
               next((j for j in launch_manager.snapshot()
                     if j.get('id') == run and j.get('kind') == 'b1k2026_websocket'), None))
        if job is None:
            raise ValueError('找不到评估记录')
        directory = Path(job['output']).resolve()
        rows = native_rows(job)
    else:
        detail = benchmark_manager.detail({'run':run})
        job = detail['job']
        if job.get('kind') != 'libero_eval':
            raise ValueError('不是策略评估记录')
        directory = benchmark_manager._directory(run).resolve()
        rows = [dict(e,episode_index=i+1,key=f"task:{e['task']}:trial:{e['trial']}:initial:{e['initial_state_index']}",
                     task_id=e['task'],task_scope='libero:'+str(report['data'].get('suite') or job.get('config',{}).get('suite')))
                for i,(report,e) in enumerate((r,e) for r in detail.get('reports',[]) if r.get('data',{}).get('type')=='libero_eval'
                                              for e in r['data'].get('episodes',[]))]
    if not directory.is_relative_to(Path(root).resolve()):
        raise ValueError('评估产物不在工作台根目录内')
    return directory, rows


def target(rows, index, key=None):
    if type(index) is not int or index < 1:
        raise ValueError('回合编号必须为正整数')
    # New clients bind the stable key. Older clients can still select by index.
    matches = [r for r in rows if (r['key']==key if key else r['episode_index']==index)]
    if len(matches)!=1:
        raise ValueError('找不到唯一的已结束回合')
    row = matches[0]
    return {name:row.get(name) for name in ('key','episode_index','video_file','instance_id','seed','gpu_index','env_idx','task_id','task_scope')}
