"""Plan certified independent stages; `rollouts` is total, not per worker.

A lane is a single writer. Source changes require a fresh native scene, never
loading a snapshot into another demonstration's object graph.
"""
from copy import deepcopy
from itertools import groupby
from pathlib import Path
import hashlib
import json


def layout(req, selection):
    """None leaves all legacy single and explicit endpoint protocols untouched."""
    if 'num_envs' not in req and ('policy_endpoints' in req or not selection or
                                   not ({'instances','environment_gpus'} & req.keys())):
        return None
    if (not isinstance(selection, dict) or selection.get('execution') != 'independent'
            or selection.get('language') != 'task' or len(selection.get('stage_ids', [])) != 1
            or req.get('task') != 'make_microwave_popcorn' or req.get('use_existing_policy') is not True
            or req.get('model_role') != 'self_trained' or req.get('engineering_only') is not True
            or req.get('device', 'local') != 'local'
            or set(req) & {'policy_endpoints','environment_rollouts','paired_instance_seeds','resume_from',
                           'action_mux','stage_base_pose','stage_gripper_intervention','gripper_te_mode',
                           'navigation_observation_mode','door_condition','recovery_mode','benchmark_branch','benchmark_commit'}
            or any(req.get(key) for key in ('engineering_smoke','diagnostic_capture','wait_for_gpu'))):
        raise ValueError('certified stage lanes require a new independent engineering evaluation')
    gpu = req.get('gpu_index', 0)
    gpus = req.get('environment_gpus')
    n = req.get('num_envs', len(gpus) if isinstance(gpus,list) else 1)
    if (type(n) is not int or n not in (1,2) or type(gpu) is not int or gpu < 0
            or ('environment_gpus' in req and (not isinstance(gpus,list) or
                any(type(g) is not int for g in gpus) or gpus != [gpu]*n))):
        raise ValueError('certified stages support one or two environments on the selected GPU')
    indices = req.get('instances', [req.get('instance', 0)])
    if (not isinstance(indices,list) or not indices
            or any(type(i) is not int or not 0<=i<20 for i in indices)
            or len(indices)!=len(set(indices)) or type(req.get('instance',indices[0])) is not int
            or req.get('instance',indices[0]) != indices[0]
            or (len(indices)>1 and 'capture_job_id' in req)):
        raise ValueError('select distinct held-out indices; a single capture cannot cover multiple sources')
    total = req.get('rollouts',len(indices))
    seed = req.get('seed',0)
    if (type(total) is not int or total<n or total>100 or total%len(indices)
            or total//len(indices)>20 or type(seed) is not int or not 0<=seed<=2**32-total):
        raise ValueError('total rollouts must cover each source equally (1..20 repeats) and fit requested lanes/seeds')
    jobs = [(i,seed+j) for j,i in enumerate(i for i in indices for _ in range(total//len(indices)))]
    lanes=[]
    start=0
    for slot in range(n):
        stop=start+total//n+(slot<total%n)
        lanes.append([(i,group[0][1],len(group)) for i,rows in groupby(jobs[start:stop],key=lambda j:j[0])
                      for group in [list(rows)]])
        start=stop
    return lanes


def lane_plan(groups, build):
    """Each leaf uses the standard certified diagnostic_plan lookup and checks."""
    parts=[]
    for index,seed,count in groups:
        leaf=build(index,seed,count)
        parts.append(dict(instance=index,seed=seed,rollouts=count,plan=leaf))
    episodes=[p['plan']['source_episode_id'] for p in parts]
    distinct=len(parts)>1
    return dict(parts[0]['plan'], source_parts=parts, source_episode_ids=episodes,
                source_episode_id=None if distinct else episodes[0],
                bundle_job=None if distinct else parts[0]['plan']['bundle_job'],
                bundle_sha256=None if distinct else parts[0]['plan']['bundle_sha256'],
                units=[u for p in parts for u in p['plan']['units']])


def joined(lanes):
    units=[]
    for lane in lanes:
        for u in deepcopy(lane['plan']['units']):
            if u.get('video_ref'):
                u['video_ref']=lane['output']+'/'+u['video_ref']
            units.append(u)
    episodes=list(dict.fromkeys(u['source_episode_id'] for u in units))
    top=dict(lanes[0]['plan'], environments=lanes,units=units,source_episode_ids=episodes)
    top.pop('source_parts')
    if len(episodes)>1:
        top.update(source_episode_id=None,bundle_job=None,bundle_sha256=None)
    return top


def chunk_binding(job):
    """Re-derive the requested partition and bind each certified single-source job."""
    from .stage_runner import stage_chunk_binding
    req=job['request']
    groups=layout(req,req['stage_selection'])
    root=job['stage_plan']
    children=job.get('parallel_environments',[])
    expected_lanes=(root.get('environments') or [dict(plan=root)])
    if (groups is None or len(expected_lanes)!=len(groups)
            or len(children)!=len(groups)
            or job.get('gpu_index')!=req.get('gpu_index',0)
            or root.get('stage_chunk_ack') is not True
            or (children and root!=joined(expected_lanes))):
        raise ValueError('stage K16 lane allocation differs from frozen request')
    digests=[]
    for s,(lane,allocation) in enumerate(zip(expected_lanes,groups)):
        worker=lane['plan']
        policy=job['policy_identity']
        if children:
            c=children[s]; e=c['eval_spec']
            if (lane['output']!=f'env{s+1:02d}' or Path(c['output'])!=Path(job['output'])/lane['output']
                    or worker!=e['stage_plan'] or c['serve_spec']!=policy
                    or e['env']['CUDA_VISIBLE_DEVICES']!=str(job['gpu_index'])):
                raise ValueError('stage K16 worker output or policy mismatch')
        parts=worker['source_parts']
        if ([(p['instance'],p['seed'],p['rollouts']) for p in parts]!=allocation
                or worker!=lane_plan(allocation,lambda *key: next(p['plan'] for p in parts
                            if (p['instance'],p['seed'],p['rollouts'])==key))):
            raise ValueError('stage K16 source allocation changed')
        for p in parts:
            leaf_req={k:v for k,v in req.items() if k not in ('num_envs','environment_gpus','instances')}
            leaf_req.update(instance=p['instance'],seed=p['seed'],rollouts=p['rollouts'])
            digests.append((s,p['instance'],stage_chunk_binding(dict(job,request=leaf_req,
                                                    stage_plan=p['plan']))))
    if len({u['unit_id'] for u in root['units']})!=len(root['units']):
        raise ValueError('duplicate stage K16 unit across lanes')
    return hashlib.sha256(json.dumps(digests,separators=(',',':')).encode()).hexdigest()
