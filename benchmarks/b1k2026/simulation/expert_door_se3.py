"""Read-only seat of the original Task40 expert reference: 429 native actions."""
import hashlib
import json
import math
from pathlib import Path
import re

from benchmarks.b1k2026.simulation import p1_recovery as p1
from benchmarks.b1k2026.simulation import paired_door_speed as paired

MODE = 'task40_expert_door_se3'
PROTOCOL = 'task40-expert-door-se3-v1'
REFERENCE_SHA = '2f19af96950a37d78785290cd6fa04ebb4de8940ff39a826c05e79982013aa09'
EXPERT_CERT = '20261201-020825-0ea0060c'
R1PRO_URDF_SHA = 'b0d76760cbedfbcbe1ddc280380dd5f497bbca380313bc096d7239a2c50dae61'
R1PRO_USD_SHA = '6029617cdd3aefce981428058a1c82cffe6af20ae61dc5be1da7334342c3bc52'
SOURCE = 'benchmarks/b1k2026/simulation/expert_door_se3.py'
PAIRED_SOURCE = 'benchmarks/b1k2026/simulation/paired_door_speed.py'
PAIRED_SHA = '398137e098d4f12876fe0d15dddf536860375f693fb62e2b6c3ba97fbbddfbc8'
R_Y_PI_DIAGONAL = (-1., 1., -1.)
N = paired.STEPS
FRAME_INTERVAL = [paired.BEGIN, paired.END]
SETTINGS = ('propagation_steps', 'roundtrip_atol', 'stability_atol')


ORIGINAL_EXPERT_JOB='20261219-232653-c8aee1a3'
REPLAY_SOURCES=(
    'benchmarks/b1k2026/evaluation/task40_predicates.py',
    'benchmarks/b1k2026/evaluation/spatial_truth.py',
    'benchmarks/b1k2026/evaluation/recovery_controller.py',
    'benchmarks/b1k2026/evaluation/isaac_stage_backend.py',
    'benchmarks/b1k2026/evaluation/stage_bundle.py',
    'benchmarks/b1k2026/evaluation/evaluator.py',
    'benchmarks/b1k2026/simulation/p1_recovery.py',
    'benchmarks/b1k2026/simulation/environment.py',
    'benchmarks/b1k2026/simulation/stage_scene.py',
    'benchmarks/b1k2026/simulation/stage_states.py',
    'benchmarks/b1k2026/simulation/official_stage_store.py',
    PAIRED_SOURCE,
)


def _read_receipt(project, job, artifact):
    import os
    import stat
    # No caller-provided destination or path components.
    known={
        ORIGINAL_EXPERT_JOB:('state.json','plan.json','restore.json','restore.task40_paired_door_speed.json'),
        EXPERT_CERT:('state.json','restore.json','stage_bundle.json')}
    if job not in known or artifact not in known[job]:
        raise ValueError('unknown fixed provenance receipt')
    root=Path(project).resolve(strict=True)
    path=root/'outputs'/'benchmarks'/'web'/job/artifact
    if path.resolve(strict=True)!=path:
        raise ValueError('noncanonical fixed provenance receipt')
    flags=os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC
    directory=os.open(root,flags|os.O_DIRECTORY)
    try:
        for name in ('outputs','benchmarks','web',job):
            child_dir=os.open(name,flags|os.O_DIRECTORY,dir_fd=directory)
            os.close(directory)
            directory=child_dir
        fd=os.open(artifact,flags|os.O_NONBLOCK,dir_fd=directory)
    finally:
        os.close(directory)
    with os.fdopen(fd,'rb') as f:
        checked=os.fstat(f.fileno())
        bound=4*1024*1024
        if not stat.S_ISREG(checked.st_mode) or not 1<=checked.st_size<=bound:
            raise ValueError('invalid fixed provenance receipt size')
        raw=f.read(bound+1)
    if len(raw)!=checked.st_size:
        raise ValueError('fixed provenance receipt changed during reading')
    value=json.loads(raw)
    if not isinstance(value,dict):
        raise ValueError('invalid fixed provenance JSON')
    return value,hashlib.sha256(raw).hexdigest()


def certificate_actions(project, registry, direct, expected_sha=None):
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.simulation.stage_states import IDENTITY_FIELDS
    old=ORIGINAL_EXPERT_JOB
    read=lambda job,name:_read_receipt(project,job,name)[0]
    state,plan,outer=[read(old,x) for x in ('state.json','plan.json','restore.json')]
    child, child_sha=_read_receipt(project,old,'restore.task40_paired_door_speed.json')
    archived, historical_sha=_read_receipt(project,EXPERT_CERT,'stage_bundle.json')
    history_state,history_outer=[read(EXPERT_CERT,x) for x in ('state.json','restore.json')]
    spec=plan['stages'][0]['spec']
    archived_entry=archived['entries']['skill_1']
    original_entry=direct['bundle']['entries']['skill_1']
    referenced=child.get('reference') or {}
    outer_ref=(outer.get('paired_door_diagnostic') or {}).get('reference') or {}
    cfg=plan.get('config') or {}
    verified=archived_entry.get('verification') or {}
    # The 12/01 immutable certificate is historical provenance only. The 12/19
    # actual native replay attests the executed implementation and identities.
    if (history_state.get('status')!='complete' or history_outer.get('passed') is not True
            or history_outer.get('bundle_sha256')!=historical_sha
            or (expected_sha is not None and historical_sha!=expected_sha)
            or archived.get('official_capture_job')!=p1.CAPTURE or archived.get('source_episode_id')!=8180
            or not any(t.get('occurrence_id')=='skill_1' and t.get('stage_id')==original_entry['source']['stage_id']
                       for t in archived.get('certified', []))
            or archived_entry.get('state_sha256')!=p1.SNAPSHOT
            or archived_entry.get('restore_verified') is not True
            or any(verified.get(k) is not True for k in ('initial_precondition_true','initial_goal_false','remainder_success'))
            or not all(archived_entry['source'].get(k)==original_entry['source'].get(k) and k in original_entry['source']
                       for k in ('raw_sha256','raw_group','source_episode_id','stage_id',
                                 'start_action_index','end_action_index_exclusive'))):
        raise ValueError('historical physical provenance no longer binds the original capture')
    if (state.get('status')!='complete' or plan.get('id')!=old or cfg.get('mode')!=paired.MODE
            or cfg.get('capture_job')!=p1.CAPTURE or cfg.get('episode')!=8180 or cfg.get('seed')!=42 or cfg.get('gpu')!=0
            or spec.get('max_actions')!=paired.MAX_STEPS or spec.get('modes')!=[paired.MODE]
            or spec.get('protocol')!=paired.PROTOCOL
            or spec.get('certificate',{}).get('sha256')!=direct['sha256']
            or spec.get('snapshot_sha256')!=p1.SNAPSHOT or spec.get('registry_sha256')!=registry.sha256
            or spec.get('requests',{}).get('requests')!=[direct['bundle']['raw_request']]
            or outer.get('passed') is not True or outer.get('official_probe_mode')!=paired.MODE
            or outer.get('native_returncodes',{}).get(paired.MODE)!=0
            or sum(a.get('mode')==paired.MODE and a.get('child_report')=='restore.task40_paired_door_speed.json' and a.get('outcome')=='probe_passed'
                   for a in outer.get('attempts',[]))!=1
            or child.get('protocol')!=paired.PROTOCOL or child.get('mode')!=paired.MODE
            or child.get('phase')!='complete' or child.get('passed') is not True
            or child.get('actual_physics') is not True or child.get('execution_verified') is not True
            or child.get('episode')!=8180 or child.get('seed')!=42 or child.get('frame_interval')!=FRAME_INTERVAL
            or child.get('snapshot_sha256')!=p1.SNAPSHOT or child.get('control_steps')!=paired.MAX_STEPS
            or child.get('urdf_sha256')!=R1PRO_URDF_SHA
            or referenced!=outer_ref or referenced.get('measured_two_tcp_reference_sha256')!=REFERENCE_SHA
            or referenced.get('first_closed_finger_door_contact_tick')!=197 or referenced.get('first_target_angle_tick')!=394
            or referenced.get('contact_known') is not True or referenced.get('terminal_hold') is not True):
        raise ValueError('12/19 original physical replay evidence does not bind this reference')
    sources=child.get('source_sha256') or {}
    if (sources!=outer.get('source_sha256') or sources!=spec.get('source_sha256')
            or any(digest(Path(project)/k)!=sources.get(k) for k in REPLAY_SOURCES)):
        raise ValueError('executed physical replay source differs from the 12/19 reference')
    h=child.get('action_sha256')
    identity=child.get('identity') or {}
    if (not isinstance(h,str) or not re.fullmatch('[0-9a-f]{64}',h)
            or h!=archived_entry['source'].get('source_action_sha256')
            or set(identity)!=set(IDENTITY_FIELDS) or identity!=archived.get('identity')
            or identity!=archived_entry.get('identity')
            or not all(isinstance(v,str) and v for v in identity.values())):
        raise ValueError('original action or actual physical identity not verified')
    return h,historical_sha,identity,child_sha


def prepare(manager, request):
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.evaluation.stage_bundle import catalog_root
    from benchmarks.b1k2026.stages.registry import StageRegistry
    if not isinstance(request,dict) or request.get('mode') != MODE or request.get('gpu')!=0:
        raise ValueError('fixed original expert-only request on the original simulation device required')
    plan = p1.prepare(manager,dict(request,mode=p1.MODE))
    root = manager.root
    stage = plan['stages'][0]
    spec = stage['spec']
    if digest(root/PAIRED_SOURCE)!=PAIRED_SHA:
        raise ValueError('registered prior expert source changed')
    files = list(dict.fromkeys(plan['source_files'] + [
        SOURCE, *REPLAY_SOURCES]))
    registry = StageRegistry.load(catalog_root(root)/'task040.json')
    _, direct = p1.capture(root,spec['certificate']['sha256'])
    action_sha,cert_sha,physical_identity,prior_receipt_sha = certificate_actions(root,registry,direct)
    spec['certificate']=dict(spec['certificate'],original_native_expert_job=ORIGINAL_EXPERT_JOB,
                             original_native_expert_sha256=prior_receipt_sha)
    spec.update(protocol=PROTOCOL,modes=[MODE],max_actions=N,reference_sha256=REFERENCE_SHA,
                frame_interval=FRAME_INTERVAL,expert_certificate_sha256=cert_sha,
                expert_action_sha256=action_sha,expert_runtime_identity=physical_identity,
                source_sha256={name:digest(root/name) for name in files})
    stage.update(name='429拍原专家回放与底盘坐标正控',spec=spec,steps=N)
    plan.update(config=dict(request,category='engineering_test',max_actions=N),
                title='Task40 · 专家坐标正控：平面与完整底盘姿态',source_files=files)
    return plan


def quat_rot(values):
    import numpy as np
    q = np.asarray(values,dtype=float)
    if q.shape!=(4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1.)>1e-3:
        raise ValueError('invalid xyzw readback quaternion')
    x,y,z,w=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def rotation_error(actual, expected):
    import numpy as np
    d = actual @ np.swapaxes(expected,-1,-2)
    v = .5*np.stack((d[...,2,1]-d[...,1,2],d[...,0,2]-d[...,2,0],d[...,1,0]-d[...,0,1]),axis=-1)
    return np.arctan2(np.linalg.norm(v,axis=-1), .5*(np.trace(d,axis1=-2,axis2=-1)-1.))


def reconstructed(model, state, base, actual):
    import numpy as np
    state,base,actual = (np.asarray(u,dtype=float) for u in (state,base,actual))
    if (state.shape!=(21,) or base.shape!=(7,) or actual.shape!=(2,7)
            or not all(np.isfinite(u).all() for u in (state,base,actual))):
        raise ValueError('incomplete same-sample base, joint, or TCP readback')
    r_wb=quat_rot(base[3:])
    yaw=math.atan2(r_wb[1,0],r_wb[0,0])
    yaw_difference=math.atan2(math.sin(yaw-state[2]),math.cos(yaw-state[2]))
    if abs(yaw_difference)>1e-5 or np.linalg.norm(base[:2]-state[:2])>1e-5:
        raise ValueError('specific base_link differs from original q world frame')
    c,s=math.cos(state[2]),math.sin(state[2])
    r_yaw=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    p_2,r_2,_=model.fk(state)
    to_full=r_wb@r_yaw.T
    p_3=base[:3]+(p_2-np.r_[state[:2],0.])@to_full.T
    r_3=to_full@r_2
    absolute_rot=np.stack([quat_rot(p[3:]) for p in actual])
    e2=np.linalg.norm(p_2-actual[:,:3],axis=1)
    e3=np.linalg.norm(p_3-actual[:,:3],axis=1)
    r_y_pi=np.diag(R_Y_PI_DIAGONAL)
    return np.stack((e2,e2,e3)),np.stack((
        rotation_error(r_2,absolute_rot),rotation_error(r_2@r_y_pi,absolute_rot),
        rotation_error(r_3@r_y_pi,absolute_rot)))


def summarize(samples):
    import numpy as np
    if len(samples)!=N+1:
        raise ValueError('exact one restored and 429 post-step comparisons required')
    p,r = (np.asarray(x) for x in zip(*samples))
    out={}
    for k,name in enumerate(('se2_legacy_axes','se2_fixed_eef_axes','se3_fixed_eef_axes')):
        item={}
        for j,side in enumerate(p1.ARMS):
            a,b=p[1:,k,j],r[1:,k,j]
            item[side]=dict(
                full_peak_position_m=float(a.max()), full_peak_position_tick=int(a.argmax()),
                full_peak_orientation_rad=float(b.max()), full_peak_orientation_tick=int(b.argmax()),
                full_p95_position_m=float(np.quantile(a,.95)),
                full_p95_orientation_rad=float(np.quantile(b,.95)),
                restored_position_m=float(p[0,k,j]),restored_orientation_rad=float(r[0,k,j]),
                passes_unchanged_gate=bool(a.max()<=p1.POS_M and b.max()<=p1.ROT_RAD),
                fixed_old_pull_window=dict(action_ticks=[197,395],
                    peak_position_m=float(a[197:395].max()),
                    peak_orientation_rad=float(b[197:395].max())))
        item['both_hands_pass']=all(item[side]['passes_unchanged_gate'] for side in p1.ARMS)
        out[name]=item
    return out


def tcp_digest(poses):
    import numpy as np
    if len(poses)!=N+1:
        raise ValueError('exact one pre-action and 429 post-action TCP poses required')
    return hashlib.sha256(np.asarray(poses,dtype='<f8').tobytes(order='C')).hexdigest()


def run(spec, output, write):
    import numpy as np
    import omnigibson as og
    from omnigibson.eval.utils.eval_utils import seed_everything
    from omnigibson.object_states import Open
    from omnigibson.object_states.open_state import _get_relevant_joints
    from omnigibson.utils.usd_utils import RigidContactAPI
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.evaluation.isaac_stage_backend import microwave_door_readback
    from benchmarks.b1k2026.evaluation.recovery_controller import RecoveryController, NAMES, URDF_SHA
    from benchmarks.b1k2026.evaluation.stage_bundle import catalog_root
    from benchmarks.b1k2026.evaluation.task40_predicates import OBJECTS
    from benchmarks.b1k2026.stages.registry import StageRegistry
    from benchmarks.b1k2026.simulation.official_stage_store import OfficialSceneStore
    from benchmarks.b1k2026.simulation.single_arm_pilot import gpu_available
    from benchmarks.b1k2026.simulation.stage_scene import load_raw_scene
    from benchmarks.b1k2026.simulation.stage_states import action_digest

    root=p1.ROOT
    registry=StageRegistry.load(catalog_root(root)/'task040.json')
    registry_sha,direct=p1.capture(root,spec['certificate']['sha256'])
    bundle=direct['bundle']
    entry=bundle['entries']['skill_1']
    action_sha,cert_sha,physical_identity,prior_receipt_sha=certificate_actions(root,registry,direct,spec['expert_certificate_sha256'])
    if (spec['protocol']!=PROTOCOL or spec['modes']!=[MODE] or spec['gpu']!=0 or spec['seed']!=42
            or spec['max_actions']!=N or spec['snapshot_sha256']!=p1.SNAPSHOT
            or spec['reference_sha256']!=REFERENCE_SHA or spec['frame_interval']!=FRAME_INTERVAL
            or spec['expert_certificate_sha256']!=cert_sha or spec['expert_action_sha256']!=action_sha
            or spec['expert_runtime_identity']!=physical_identity
            or spec['certificate'].get('original_native_expert_job')!=ORIGINAL_EXPERT_JOB
            or spec['certificate'].get('original_native_expert_sha256')!=prior_receipt_sha
            or spec['registry_sha256']!=registry_sha or registry.sha256!=registry_sha
            or spec['behavior_revision']!=bundle['behavior_revision']
            or spec['requests']['requests']!=[bundle['raw_request']]
            or digest(root/PAIRED_SOURCE)!=PAIRED_SHA or spec['source_sha256'].get(PAIRED_SOURCE)!=PAIRED_SHA):
        raise ValueError('registered expert-only physical identity changed')
    _,uuid=gpu_available(spec['gpu'],allow_shared=True)
    if uuid!=spec['simulation_gpu_uuid']:
        raise ValueError('selected GPU identity changed before physical loading')
    record=dict(phase='scene_loading',protocol=PROTOCOL,mode=MODE,passed=False,
                actual_physics=True,execution_verified=False,task_success_evaluated=False,
                control_steps=0,state_count=0,frame_interval=FRAME_INTERVAL,
                snapshot_sha256=p1.SNAPSHOT,reference_sha256=REFERENCE_SHA,urdf_sha256=URDF_SHA,
                source_identity=dict(episode=8180,split='validation',seed=42,capture_job=p1.CAPTURE,
                    expert_certificate_job=EXPERT_CERT,expert_certificate_sha256=cert_sha,
                    raw_sha256=bundle['raw_request']['raw_sha256'], original_full_action_sha256=action_sha,
                    digest_bound_to_official_certification=True,registry_sha256=registry_sha,
                    original_native_expert_job=ORIGINAL_EXPERT_JOB,original_native_expert_sha256=prior_receipt_sha,
                    historical_certificate_provenance_only=True,
                    behavior_revision=spec['behavior_revision'],control_hz=30,physics_hz=120),
                criteria=dict(position_m=p1.POS_M,orientation_rad=p1.ROT_RAD,
                              original_door_hold_ticks=paired.HOLD,angle_tolerance_rad=paired.OPEN_TOL_RAD))
    write(output,record)
    seed_everything(42)
    env,robot,identity,all_actions,_=load_raw_scene(
        bundle['raw_request'],spec['behavior_root'],registry_sha,spec['behavior_revision'])
    expected=dict(base=[0,1,2],trunk=[3,4,5,6],arm_left=list(range(7,14)),gripper_left=[14],
                  arm_right=list(range(15,22)),gripper_right=[22])
    if (abs(og.sim.get_sim_step_dt()-p1.DT)>1.e-8 or abs(og.sim.get_physics_dt()-1./120)>1.e-8
            or {k:v.tolist() for k,v in robot.controller_action_idx.items()}!=expected
            or action_digest(all_actions)!=action_sha or identity!=physical_identity):
        raise ValueError('registered scene/controller/assets, action identity, or native timing changed')
    actions=all_actions[paired.BEGIN:paired.END].detach().cpu().numpy().astype(float)
    template=all_actions[paired.BEGIN]
    if (actions.shape!=(N,23) or not np.isfinite(actions).all()
            or np.any(abs(actions[:,[0,1,2,14,22]])>1.00001)):
        raise ValueError('bad frozen expert command slice')
    record['source_identity']['action_slice_sha256']=action_digest(all_actions[paired.BEGIN:paired.END])
    record['source_identity']['controller_sha256']=identity['controller_sha256']
    record['source_identity']['scene_sha256']=identity['scene_sha256']
    record['source_identity']['runtime_identity_matches_certification']=True
    usd=Path(robot.usd_path)
    if usd.name!='r1pro.usda' or usd.stat().st_size!=131100140 or digest(usd)!=R1PRO_USD_SHA:
        raise ValueError('runtime original R1Pro USD identity changed')
    record['source_identity']['runtime_usd_sha256']=R1PRO_USD_SHA
    ctl=RecoveryController.from_robot(robot,enabled=False,dt=p1.DT)
    model,base_link=ctl.model,robot.links['base_link']

    class Direct(OfficialSceneStore):
        def snapshot_path(self,e):
            path=self.root/e['capture_filename']
            if (path.parent!=self.root or path.is_symlink() or digest(path)!=p1.SNAPSHOT
                    or e['state_sha256']!=p1.SNAPSHOT):
                raise ValueError('door snapshot readback changed')
            return path

    store=Direct(direct['root'],og.sim,env,robot,identity)
    record['phase']='expert_restore'
    write(output,record)
    seed_everything(42)
    env.reset()
    proof=store.probe_restore(entry,**{k:bundle['settings'][k] for k in SETTINGS})
    record['restore']={k:bool(proof[k]['passed']) for k in ('roundtrip','stability')}
    record['restore'].update({k:bundle['settings'][k] for k in SETTINGS})
    write(output,record)
    if not record['restore']['roundtrip'] or not record['restore']['stability']:
        raise ValueError('native recovery failed before positive control')
    microwave=env.scene.object_registry('name',OBJECTS['microwave'])
    side,joints,directions=_get_relevant_joints(microwave)
    if side or len(joints)!=1 or list(directions)!=[1]:
        raise ValueError('unverified opening hinge direction')
    doors=[link for link in microwave.links.values() if str(link.prim_path)==str(joints[0].body1)]
    fingers=tuple(robot.finger_links['right'])
    if len(doors)!=1 or len(fingers)!=2 or len({str(f.prim_path) for f in fingers})!=2:
        raise ValueError('unresolved native door or right fingertip links')
    door=doors[0]

    readback_hash=hashlib.sha256()
    positions,comparisons,events=[],[],[]
    def readback(state_index,command):
        q,pose=ctl.state(robot),p1.tcp(robot)
        bp,bq=base_link.get_position_orientation()
        rp,rq=robot.get_position_orientation()
        base=np.r_[bp.detach().cpu().numpy(),bq.detach().cpu().numpy()].astype(float)
        if (np.linalg.norm(np.asarray(rp.detach().cpu().numpy())-base[:3])>1.e-5
                or rotation_error(quat_rot(rq.detach().cpu().numpy()),quat_rot(base[3:]))>1.e-5):
            raise ValueError('base_link and pinned world base readback differ')
        dq=robot.get_joint_velocities().detach().cpu().numpy()
        if dq.shape!=(28,) or not np.isfinite(dq).all():
            raise ValueError('native joint velocity missing')
        try:
            linked=paired.door_contact_state(RigidContactAPI,env.scene.idx,fingers,door)
        except (ValueError,KeyError,AttributeError,TypeError,RuntimeError):
            linked=None
        info=dict(door_rad=float(microwave_door_readback(microwave)['angle_rad']),
                  door_link_contact=linked,open=bool(microwave.states[Open].get_value()),
                  gripper_targets=command[[14,22]].tolist() if command is not None else None)
        row=dict(state_index=state_index,after_action_index=paired.BEGIN+state_index-1 if state_index else None,
                 base_world_xyz_xyzw=base.tolist(),joint_position=q[3:].tolist(),
                 joint_velocity=np.asarray(dq[ctl.indices],float).tolist(),world_two_tcp=pose.tolist(),**info)
        readback_hash.update((json.dumps(row,allow_nan=False)+'\n').encode('utf-8'))
        positions.append(pose)
        comparisons.append(reconstructed(model,q,base,pose))
        events.append(info)
        record['state_count']+=1

    # Only the digest and aggregates survive this process; no raw rows are stored.
    if abs(float(microwave_door_readback(microwave)['angle_rad']))>paired.OPEN_TOL_RAD:
        raise ValueError('original closed-door state not restored')
    readback(0,None)
    record['phase']='expert_replay'
    write(output,record)
    for tick,cmd in enumerate(actions):
        _,_,terminated,truncated,_=env.step(template.new_tensor(cmd))
        record['control_steps']+=1
        if bool(terminated[0] or truncated[0]):
            raise ValueError('native replay terminated before frozen time')
        readback(tick+1,cmd)
        if tick==0 or (tick+1)%30==0:
            write(output,record)
            print(json.dumps(dict(step=tick+1,phase='expert_replay')),flush=True)
    h=tcp_digest(positions)
    scored=events[1:]
    contacts=[i for i,r in enumerate(scored) if r['door_link_contact'] is True and r['gripper_targets'][1]<0.]
    above=[i for i,r in enumerate(scored) if r['door_rad']>=paired.TARGET_ANGLE-paired.OPEN_TOL_RAD]
    hold=all(r['open'] and r['door_rad']>=paired.TARGET_ANGLE-paired.OPEN_TOL_RAD for r in scored[-paired.HOLD:])
    contact_known=all(r['door_link_contact'] is not None for r in scored)
    reference=dict(old_tcp_sha256=REFERENCE_SHA,new_tcp_sha256=h,byte_equal_to_old_430_tcp=(h==REFERENCE_SHA),
        same_registered_sources=True,initial_door_angle_rad=events[0]['door_rad'],
        terminal_door_angle_rad=scored[-1]['door_rad'], terminal_15_tick_hold=hold,all_door_link_reads_known=contact_known,
        first_right_finger_door_link_closed_command_tick=contacts[0] if contacts else None,
        first_goal_angle_tick=above[0] if above else None,
        original_contact_and_hold_gate=bool(contact_known and hold and contacts and above and contacts[0]<above[0]),
        contact_scope='registered door rigid link only; no handle surface or clearance conclusion')
    coord=summarize(comparisons)
    record.update(passed=True,phase='complete',engineering_complete=True,
        reference=reference,coordinate_comparison=coord,
        readback_stream_sha256=readback_hash.hexdigest(),raw_trace_retained=False,
        joint_names=list(NAMES),coordinate_both_hands_gate=coord['se3_fixed_eef_axes']['both_hands_pass'],
        release_physical_pair=False,reason='same-sample coordinate positive control; no candidate or policy tested')
    write(output,record)
    print(json.dumps(dict(step=N,phase='complete')),flush=True)
    return 0
