"""Read-only, fixed-source Task40 door-tail capture. Not a task-success test."""
from pathlib import Path
import hashlib
import json
import math
import os
import subprocess

MODE = 'task40_expert_door_tail_capture'
PROTOCOL = 'task40-expert-door-tail-v2'
SOURCE = 'benchmarks/b1k2026/simulation/door_tail_capture.py'
PHYSICAL_SOURCE = 'benchmarks/b1k2026/simulation/door_tail_physical.py'
GRIPPER_SOURCES = ('benchmarks/b1k2026/simulation/behavior_capture.py',
                   'benchmarks/b1k2026/evaluation/behavior_diagnostics.py')
CAPTURE = '20261201-001920-c8eb0e81'
RAW = 'a9ad4856b0756c1c81b09923657ef49d73617bc8aa9c01ec3413242aca9e5812'
FULL = 'a350d394ba325123afbe1f0d52c489e7180078cd9db55e7733b64a4a2a8f4d28'
PREFIX = '637d0715716da4684096f5d550b0b5c5f39a68aa1388dbd01bcc1c5da339a4f1'
TAIL = 'e8b1242aac04e35ed122a6fbd0b029037aa0bba14b3ca6dce18e5f682bccdf3b'
WINDOW = 'd01ccc1ac69475085095055bb8f7d5fcb8a4b55c4d3a794fb8368ea46a4e9c68'
SNAPSHOT = '46d9a90c2cbc672cc03bfdb517e7ff392cf1019cd8cff43a604d3b98c424a5fa'
BEGIN, VERIFIED_END, END, FIRST_STATE = 780, 1209, 1299, 1175
BUDGET = END-BEGIN
ARTIFACT = 'door-tail-observations.jsonl'
SCOPE = ('right fingers, gripper body, collision wrist and forearm vs microwave, bar and nonadjacent robot links; '
         'four sampled PhysX post-steps, sleep-aware interval veto and conservative collision AABB clearances; '
         'not full-scene swept certification, A/A, or task score')


def validate(r):
    if (not isinstance(r,dict) or set(r)!={'kind','mode','gpu','notes','episode','seed','capture_job'}
            or (r['kind'],r['mode'],r['capture_job'])!=('b1k2026_stage_restore',MODE,CAPTURE)
            or any(type(r[k]) is not int for k in ('gpu','episode','seed'))
            or (r['gpu'],r['episode'],r['seed'])!=(0,8180,42)
            or not isinstance(r['notes'],str) or not 1<=len(r['notes'].strip())<=500):
        raise ValueError('fixed Task40 archived expert tail request required')


def digest_actions(actions):
    import numpy as np
    if hasattr(actions,'detach'):actions=actions.detach().cpu().numpy()
    a=np.asarray(actions)
    if a.dtype!=np.dtype('<f4') or not np.isfinite(a).all():
        raise ValueError('expected unchanged finite float32 expert actions')
    h=hashlib.sha256(str(('torch.float32',tuple(a.shape))).encode());h.update(a.tobytes(order='C'))
    return h.hexdigest()


def source_identity():
    return dict(raw_sha256=RAW,original_snapshot_sha256=SNAPSHOT,full_action_sha256=FULL,
        original_prefix_sha256=PREFIX,certified_half_open=[BEGIN,VERIFIED_END],
        acquired_tail_half_open=[VERIFIED_END,END],run_half_open=[BEGIN,END],
        tail_action_sha256=TAIL,run_action_sha256=WINDOW)


def bind_actions(actions):
    if (actions.shape!=(3322,23) or digest_actions(actions)!=FULL
            or digest_actions(actions[BEGIN:VERIFIED_END])!=PREFIX
            or digest_actions(actions[VERIFIED_END:END])!=TAIL
            or digest_actions(actions[BEGIN:END])!=WINDOW):
        raise ValueError('raw episode, certified prefix, or audited tail bytes differ')
    return source_identity()


def read_registered_h5(raw):
    from benchmarks.b1k2026.data.manifest import digest
    if (raw.get('source_episode_id')!=8180 or raw.get('raw_sha256')!=RAW
            or raw.get('raw_group')!='demo_0'):
        raise ValueError('registered held-out raw HDF5 identity differs')
    p=Path(raw['raw_path'])
    if p.name!='episode_00402800.hdf5' or not p.is_absolute() or p.resolve()!=p or not p.is_file():
        raise ValueError('registered held-out raw HDF5 is not readable here')
    if digest(p)!=RAW:
        raise ValueError('registered raw HDF5 bytes differ')
    try:
        import h5py
    except ImportError as e:
        raise ValueError('control-plane interpreter cannot read registered HDF5') from e
    with h5py.File(p,'r') as h:
        d=h['data'][raw['raw_group']]
        if (d['action'].shape!=(raw['source_action_length'],23)
                or d['state'].shape[0]!=raw['source_action_length']+1):
            raise ValueError('expert source/action state alignment differs')
        actions=d['action'][:]
    return bind_actions(actions)


def read_via_runtime(root, spec):
    """Existing registered native Python has h5py; do not import Isaac or use a GPU here."""
    raw=spec['requests']['requests'][0]
    if raw.get('raw_sha256')!=RAW or raw.get('source_episode_id')!=8180:
        raise ValueError('native preflight selected a different expert HDF5')
    # Only the two registered CPU dependency roots already used by the worker.
    cpu_packages=os.pathsep.join([
        str(Path(spec['python']).parent.parent/'lib/python3.11/site-packages'),
        '/nvme3/envs/b1k2025-policy/lib/python3.11/site-packages'])
    try:
        r=subprocess.run([spec['python'],'-m','benchmarks.b1k2026.simulation.door_tail_capture'],
            input=json.dumps(raw),text=True,cwd=root, timeout=25,capture_output=True,check=True,
            env=dict(PATH=os.defpath,PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
                     OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH=cpu_packages))
        receipt=json.loads(r.stdout)
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        raise ValueError('registered read-only expert HDF5 tail preflight did not resolve') from exc
    if receipt!=source_identity():
        raise ValueError('registered read-only HDF5 receipt differs from audited bytes')
    return receipt


def prepare(manager, request):
    from . import expert_door_se3 as base,p1_recovery as p1
    from benchmarks.b1k2026.evaluation.stage_bundle import capture_door_completion
    from .single_arm_pilot import gpu_available
    from benchmarks.b1k2026.data.manifest import digest
    validate(request)
    plan=base.prepare(manager,dict(request,mode=base.MODE))
    s=plan['stages'][0]['spec']
    if s['expert_action_sha256']!=FULL or s['snapshot_sha256']!=SNAPSHOT:
        raise ValueError('prior expert identity differs')
    metadata=read_via_runtime(manager.root,s)
    _,env_certificate=p1.capture(manager.root,s['certificate']['sha256'])
    completion=capture_door_completion(env_certificate)
    gpu,uuid=gpu_available(0,allow_shared=False)
    if uuid!=s['simulation_gpu_uuid']:raise ValueError('local simulation GPU identity changed')
    files=list(dict.fromkeys([*plan['source_files'],SOURCE,PHYSICAL_SOURCE,*GRIPPER_SOURCES]))
    s.update(protocol=PROTOCOL,modes=[MODE],max_actions=BUDGET,frame_interval=[BEGIN,END],
        certificate=dict(s['certificate'],verified_door_tail=metadata,door_completion=completion),
        source_sha256={f:digest(manager.root/f) for f in files})
    plan['stages'][0].update(name='原始专家开门收尾逐拍观测（不评分）',steps=BUDGET)
    plan.update(config=dict(request,category='engineering_test',max_actions=BUDGET),gpu=gpu,
        title='Task40 · 已登记专家开门收尾观测',source_files=files,
        ready=gpu['free_mb']>=plan['required_free_mb'])
    return plan


def analyze(rows):
    if [r.get('state_frame') for r in rows]!=list(range(FIRST_STATE,END+1)):
        raise ValueError('door-tail evidence is not continuous')
    for r in rows:
        if (r['action_index']+1!=r['state_frame'] or not
                all(math.isfinite(r[k]) for k in ('door_rad','gap_m','wrist_door_origin_m'))):
            raise ValueError('door-tail timestamps or physical measurements are invalid')
    if any(type(r[k]) is not bool for r in rows
           for k in ('open','finger_on_door','other_robot_microwave_contact')):
        return dict(outcome='unknown_contact_scope',release_frame=None,withdrawal_proxy_frame=None)
    opened=lambda r:r['open'] and r['door_rad']>=math.pi/2-.03
    def outcome(code,release=None,withdrawal=None):
        return dict(outcome=code,release_frame=release,withdrawal_proxy_frame=withdrawal)
    if not all(opened(r) for r in rows if VERIFIED_END-15<r['state_frame']<=VERIFIED_END):
        return outcome('original_open_hold_not_reproduced')
    i=next((i for i in range(15,len(rows)) if rows[i-1]['finger_on_door']
            and all(opened(r) for r in rows[i-15:i+1])),None)
    if i is None:return outcome('no_measured_release')
    baseline=rows[i-1]
    for j,r in enumerate(rows[i:],i):
        if not opened(r):return outcome('door_hold_lost')
        if r['other_robot_microwave_contact']:return outcome('other_contact_observed')
        if not r['finger_on_door'] and r['gap_m']-baseline['gap_m']>=.006:break
    else:return outcome('no_measured_release')
    start=rows[j]['state_frame']; streak=0
    for r in rows[j:]:
        if not opened(r):return outcome('door_hold_lost_after_release', start)
        if r['finger_on_door'] or r['other_robot_microwave_contact']:
            return outcome('contact_observed_after_release',start)
        streak=streak+1 if r['wrist_door_origin_m']-baseline['wrist_door_origin_m']>=.03 else 0
        if streak>=15:return outcome('release_and_withdrawal_proxy_observed',start,r['state_frame'])
    return outcome('release_observed_withdrawal_proxy_unresolved',start)


def observer(env,robot,microwave,door,bar,sim):
    import numpy as np
    from omnigibson.object_states import Open
    from omnigibson.utils.usd_utils import RigidContactAPI
    from benchmarks.b1k2026.evaluation.isaac_stage_backend import microwave_door_readback
    from .paired_door_speed import door_contact_state
    from .door_tail_physical import (
        NativeContactInterval, PostStepCapture, pair_contact_reader, collision_gap_lower_bound,
        collision_finger_opening_reader,
    )
    from .expert_door_se3 import R1PRO_URDF_SHA
    fingers=tuple(robot.finger_links['right'])
    wrist=robot.eef_links['right'];base=robot.links['base_link']
    child=str(robot.joints['right_arm_joint5'].body1)
    forearm=next((l for l in robot.links.values() if str(l.prim_path)==child),None)
    stove=tuple(microwave.links.values())
    if len(fingers)!=2 or forearm is None or door not in stove:
        raise ValueError('fixed native observed links unavailable')
    def collision_links(links):return tuple(link for link in links if len(link.collision_meshes)>0)
    interval=None; wrist_collision=(); read_gap=lambda:None
    try:
        native_wrist=robot.links['right_gripper_link']
        wrist_collision=(native_wrist,robot.links['right_arm_link6'],robot.links['right_arm_link7'])
        if forearm!=robot.links['right_arm_link5']:
            raise ValueError('native forearm topology differs')
        body=(*wrist_collision,forearm,*fingers)
        counter=collision_links(bar.links.values())
        fixtures=collision_links((*stove,*counter))
        native=collision_links(robot.links.values())
        adjacency={frozenset((str(j.body0),str(j.body1))) for j in robot.joints.values()}
        allowed=[(f,door) for f in fingers]
        blocked=[(l,z) for l in body for z in fixtures if (l,z) not in allowed]
        blocked.extend((l,z) for l in body for z in native if l!=z and
            frozenset((str(l.prim_path),str(z.prim_path))) not in adjacency)
        blocked=list({tuple(sorted(str(a.prim_path) for a in q)):q for q in blocked}.values())
        if door not in fixtures or not set(body)<=set(native) or not counter:
            raise ValueError('incomplete cabinet/counter/arm collision geometry')
        read_contacts,read_official=pair_contact_reader(RigidContactAPI,env.scene.idx,allowed,blocked)
        interval=NativeContactInterval(RigidContactAPI,sim,env.scene.idx,read_official)
        subscribe=sim.pi.subscribe_physics_on_step_events
    except (AttributeError,KeyError,TypeError,ValueError,RuntimeError):
        fixtures=()
        read_contacts=lambda _: (None,None)
        subscribe=lambda *a,**kw:None
    try:
        read_gap=collision_finger_opening_reader(robot,robot.links['right_gripper_link'],fingers,R1PRO_URDF_SHA)
    except (AttributeError,KeyError,TypeError,ValueError,RuntimeError,OSError):pass
    tap=PostStepCapture(subscribe,read_contacts,interval)
    def clearance(links):
        try:
            vals=[collision_gap_lower_bound(link.collision_boundary_points_world,z.collision_boundary_points_world)
                  for link in links for z in fixtures]
        except (AttributeError,TypeError,ValueError,RuntimeError):
            return None
        return min(vals) if vals and not any(v is None for v in vals) else None
    def pos(link):return link.get_position_orientation()[0].detach().cpu().numpy()
    def contact(which,other):
        try:return door_contact_state(RigidContactAPI,env.scene.idx,which,other)
        except (AttributeError,KeyError,RuntimeError,TypeError,ValueError):return None
    def read():
        try:finger_gap=read_gap()
        except (AttributeError,KeyError,TypeError,ValueError,RuntimeError):finger_gap=None
        other=[contact((wrist,forearm,base),link) for link in stove]
        other.extend(contact(fingers,link) for link in stove if link is not door)
        return dict(door_rad=float(microwave_door_readback(microwave)['angle_rad']),
                    open=bool(microwave.states[Open].get_value()),
                    gap_m=float(np.linalg.norm(pos(fingers[0])-pos(fingers[1]))),
                    finger_collision_gap_m=finger_gap,
                    wrist_door_origin_m=float(np.linalg.norm(pos(wrist)-pos(door))),
                    finger_on_door=contact(fingers,door),
                    wrist_clearance_lb_m=clearance(wrist_collision),forearm_clearance_lb_m=clearance((forearm,)),
                    other_robot_microwave_contact=True if True in other else None if None in other else False)
    return read,tap

def run(spec, output, write):
    """Recreate the native initial scene once, execute only the stamped trace."""
    import omnigibson as og
    from omnigibson.eval.utils.eval_utils import seed_everything
    from omnigibson.object_states.open_state import _get_relevant_joints
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.evaluation.task40_predicates import OBJECTS
    from . import expert_door_se3 as base, p1_recovery as p1
    from .single_arm_pilot import gpu_available
    from .official_stage_store import OfficialSceneStore
    from .stage_scene import load_raw_scene
    from .door_tail_physical import bounds_evidence
    from benchmarks.b1k2026.evaluation.stage_bundle import capture_door_completion

    if (spec['protocol'],spec['modes'],spec['max_actions'],spec['gpu'],spec['seed'],
            spec['snapshot_sha256'],spec['frame_interval'])!=(PROTOCOL,[MODE],BUDGET,0,42,SNAPSHOT,[BEGIN,END]):
        raise ValueError('capture specification changed after preview')
    report=dict(protocol=PROTOCOL,mode=MODE,phase='scene_loading',actual_physics=False,
                collection_complete=False,passed=False,official_task_score=False,
                physical_collision_certified=False,control_steps=0,scope=SCOPE)
    write(output,report)
    _,uuid=gpu_available(0,allow_shared=True)
    if uuid!=spec['simulation_gpu_uuid']:
        raise ValueError('registered idle simulator GPU no longer available')
    reg,resolved=p1.capture(p1.ROOT,spec['certificate']['sha256'])
    bundle=resolved['bundle'];raw=bundle['raw_request'];entry=bundle['entries']['skill_1']
    completion=capture_door_completion(resolved)
    if completion!=spec['certificate']['door_completion']:
        raise ValueError('original door completion calibration changed')
    if (reg!=spec['registry_sha256'] or raw!=spec['requests']['requests'][0]
            or raw.get('source_episode_id')!=8180 or raw.get('raw_sha256')!=RAW
            or bundle['behavior_revision']!=spec['behavior_revision']
            or entry['state_sha256']!=SNAPSHOT):
        raise ValueError('native archive or capture identity changed')
    seed_everything(42)
    env,robot,identity,actions,_=load_raw_scene(raw,spec['behavior_root'],reg,spec['behavior_revision'])
    proof=bind_actions(actions)
    if (proof!=spec['certificate']['verified_door_tail'] or identity!=spec['expert_runtime_identity']
            or abs(og.sim.get_sim_step_dt()-1./30)>1.e-8 or abs(og.sim.get_physics_dt()-1./120)>1.e-8
            or digest(Path(robot.usd_path))!=base.R1PRO_USD_SHA):
        raise ValueError('actual physical source, scene, timings, or robot model changed')
    class Direct(OfficialSceneStore):
        def snapshot_path(self,e):
            p=self.root/e['capture_filename']
            if p.parent!=self.root or p.resolve()!=p or digest(p)!=SNAPSHOT:
                raise ValueError('original certified native snapshot changed')
            return p
    seed_everything(42);env.reset()
    check=Direct(resolved['root'],og.sim,env,robot,identity).probe_restore(
        entry,**{k:bundle['settings'][k] for k in base.SETTINGS})
    if not (check['roundtrip']['passed'] and check['stability']['passed']):
        raise ValueError('original snapshot did not restore')
    microwave=env.scene.object_registry('name',OBJECTS['microwave'])
    side,joints,directions=_get_relevant_joints(microwave)
    if side or len(joints)!=1 or list(directions)!=[1]:
        raise ValueError('uncertified original door hinge')
    links=[link for link in microwave.links.values() if str(link.prim_path)==str(joints[0].body1)]
    if len(links)!=1:raise ValueError('original door link is not uniquely resolved')
    bar=env.scene.object_registry('name',OBJECTS['bar'])
    read,tap=observer(env,robot,microwave,links[0],bar,og.sim)
    report.update(phase='capture',actual_physics=True,verified_source=proof)
    write(output,report)
    observations=[]; artifact=output.parent/ARTIFACT
    template=robot.get_joint_positions()
    try:
        with artifact.open('x',buffering=1) as out:
            for i in range(BEGIN,END):
                observed=i+1>=FIRST_STATE
                if observed:tap.begin()
                _,_,term,trunc,_=env.step(template.new_tensor(actions[i].detach().cpu().numpy()))
                report['control_steps']+=1
                if bool(term[0] or trunc[0]):raise ValueError('native scene ended inside the fixed capture')
                if observed:
                    substeps=tap.end()
                    # Capture aligned interval before asking other object states to read back.
                    interval=tap.official_interval()
                    row=dict(read(),action_index=i,state_frame=i+1,physical_substeps=substeps,
                             official_contact_interval=interval)
                    out.write(json.dumps(row,allow_nan=False)+'\n');observations.append(row)
                if i==BEGIN or report['control_steps']%30==0:
                    write(output,report)
                    print(json.dumps({'step':report['control_steps'],'phase':report['phase']}),flush=True)
    finally:
        tap.close()
    report.update(phase='complete',collection_complete=True,passed=True,
                  proxy_only=analyze(observations),physical_evidence=bounds_evidence(observations,completion),
                  trace_sha256=digest(artifact))
    write(output,report);return 0


def verified_summary(child, spec, root):
    from benchmarks.b1k2026.data.manifest import digest
    from .door_tail_physical import bounds_evidence
    path=root/ARTIFACT
    if (child.get('mode')!=MODE or child.get('phase')!='complete'
            or child.get('collection_complete') is not True or child.get('actual_physics') is not True
            or child.get('official_task_score') is not False or child.get('physical_collision_certified') is not False
            or child.get('control_steps')!=BUDGET or child.get('verified_source')!=spec['certificate']['verified_door_tail']
            or path.is_symlink() or not path.is_file() or path.stat().st_size>1024**2
            or digest(path)!=child.get('trace_sha256')):
        return None
    try:
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        outcome=analyze(rows)
        evidence=bounds_evidence(rows,spec['certificate']['door_completion'])
        if outcome!=child.get('proxy_only') or evidence!=child.get('physical_evidence'):return None
        return dict(collection_complete=True,official_task_score=False,physical_collision_certified=False,
                    control_steps=BUDGET,outcome=evidence,proxy_only=outcome,verified_source=child['verified_source'],
                    observed_scope=SCOPE,trace_sha256=child['trace_sha256'])
    except (ValueError,TypeError,KeyError,OSError):
        return None


if __name__=='__main__':
    import sys
    print(json.dumps(read_registered_h5(json.loads(sys.stdin.read(16384)))))
