"""Single held-out Task40 contact-pull diagnostic. No policy or training."""
import math
import json
import hashlib

from . import p1_recovery as p1

MODE = 'task40_paired_door_speed'
PROTOCOL = 'task40-paired-door-speed-v1'
BEGIN, END = 780, 1209
PREP = 84
STEPS = END - BEGIN
MAX_STEPS = STEPS + 2 * (PREP + STEPS)
DT = p1.DT
TARGET_ANGLE = 1.5495857
OPEN_TOL_RAD = .03
HOLD = 15
ANGLE_MATCH_P95_RAD = .035
CONTACT_FRACTION_LOSS = .10
# Screening only: world XY offset and world yaw; reference timestamps are unchanged.
OFFSETS = ((.05,0,0),(-.05,0,0),(0,.05,0),(0,-.05,0),
           (.08,0,0),(-.08,0,0),(0,.08,0),(0,-.08,0),
           (0,0,.07),(0,0,-.07))


def prepare(manager, request):
    from benchmarks.b1k2026.data.manifest import digest
    if not isinstance(request, dict) or request.get('mode') != MODE:
        raise ValueError('fixed paired-door-speed configuration required')
    plan = p1.prepare(manager, dict(request, mode=p1.MODE))
    stage = plan['stages'][0]
    files = list(dict.fromkeys(plan['source_files'] + [
        'benchmarks/b1k2026/simulation/paired_door_speed.py',
        'benchmarks/b1k2026/evaluation/isaac_stage_backend.py']))
    spec = stage['spec']
    spec.update(protocol=PROTOCOL, modes=[MODE], max_actions=MAX_STEPS,
                source_sha256={name:digest(manager.root/name) for name in files})
    stage.update(name='同手轨迹、同节拍、两种全身构型：真实接触拉门', spec=spec, steps=MAX_STEPS)
    plan.update(source_files=files, config=dict(request, category='engineering_test', max_actions=MAX_STEPS),
                title='Task40 · 接触段双构型驱动速度配对')
    return plan


def diff_q(previous, q):
    import numpy as np
    delta = np.asarray(q) - np.asarray(previous)
    delta[2] = math.atan2(math.sin(delta[2]), math.cos(delta[2]))
    angle = previous[2] + .5 * delta[2]
    x, y = delta[:2].copy()
    c, s = math.cos(angle), math.sin(angle)
    scale = math.sin(.5*delta[2])/(.5*delta[2]) if abs(delta[2]) > 1.e-8 else 1.
    delta[:2] = [(c*x+s*y)/scale,(-s*x+c*y)/scale]
    return delta/DT


def candidate_paths(model, path, first, last):
    """Same two 6D reference curves, same timestamps; minimize joint peak."""
    import numpy as np
    poses = [model.fk(q) for q in path]
    lower, upper = np.asarray(model.lower), np.asarray(model.upper)
    limits = np.r_[model.base_cap, model.velocity]

    def demand(trajectory):
        v = np.array([abs(diff_q(a,b))/limits for a,b in zip(trajectory[:-1],trajectory[1:])])
        return float(v[first:last,3:].max()), float(v[first:last,:].max())

    baseline = demand(path)
    receipts, feasible = [], []
    for order, offset in enumerate(OFFSETS):
        joff = np.zeros(18)
        solved = []
        for ref, goal in zip(path, poses):
            q = ref.copy()
            q[:3] += offset
            q[3:] = np.clip(q[3:]+joff, lower, upper)
            for _ in range(12):
                measured = model.fk(q)
                err = p1.relative_error(goal, measured)
                if np.linalg.norm(err) < 4.e-4:
                    break
                j = measured[2][:,3:]
                q[3:] = np.clip(q[3:]+j.T@np.linalg.solve(j@j.T+1.e-5*np.eye(12),err), lower, upper)
            if np.linalg.norm(p1.relative_error(goal,model.fk(q))) > .001:
                break
            if solved and np.any(abs(diff_q(solved[-1],q)) > 1.005*limits):
                break
            solved.append(q)
            joff = q[3:] - ref[3:]
        item = dict(offset_world_x_y_yaw=list(offset), points=len(solved), required_points=len(path))
        if len(solved) == len(path):
            trial = np.stack(solved)
            item['predicted_joint_peak'],item['predicted_all_channel_peak'] = demand(trial)
            feasible.append((item['predicted_joint_peak'],item['predicted_all_channel_peak'],order,trial))
        receipts.append(item)
    best = min(feasible,key=lambda x:x[:3]) if feasible else None
    return best, baseline, receipts


def summarize(rows, lo, hi, rated):
    import numpy as np
    window = rows[lo:hi]
    dx = np.asarray([r['joint_velocity'] for r in window])
    body = np.asarray([r['base_velocity'] for r in window])
    utilization = np.abs(np.c_[body,dx])/rated
    j = int(np.unravel_index(np.argmax(utilization[:,3:]),utilization[:,3:].shape)[1])
    any_channel = int(np.unravel_index(np.argmax(utilization),utilization.shape)[1])
    contact = [r['door_contact'] for r in window]
    measured = all(v is not None for v in contact)
    return dict(samples=len(window), joint_peak=float(utilization[:,j+3].max()),
                joint_index=j, all_channel_peak=float(utilization[:,any_channel].max()),
                all_channel_index=any_channel,
                joint_max_p95=float(np.quantile(utilization[:,3:].max(axis=1),.95)),
                all_channel_max_p95=float(np.quantile(utilization.max(axis=1),.95)),
                joints_at_or_over_limit_ticks=int((utilization[:,3:].max(axis=1)>=1).sum()),
                contact_known=measured,
                contact_fraction=sum(v is True for v in contact)/len(contact) if measured else None,
                peak_position_m=max(r['error_m'] for r in rows),
                peak_orientation_rad=max(r['error_rad'] for r in rows),
                final_door_rad=rows[-1]['door_rad'],
                goal_held=all(r['open'] and r['door_rad']>=TARGET_ANGLE-OPEN_TOL_RAD for r in rows[-HOLD:]))



def door_contact_state(api, scene, fingers, door):
    """Require reporting coverage of each named pair in at least one direction."""
    if api.get_contact_matrix_shape(scene) is None:
        return None
    d={door}
    seen=False
    for finger in fingers:
        f={finger}
        forwards=(api.get_contact_row_indices(scene,f).numel() and
                  api.get_contact_col_indices(scene,d).numel())
        reverse=(api.get_contact_row_indices(scene,d).numel() and
                 api.get_contact_col_indices(scene,f).numel())
        if not (forwards or reverse):
            return None
        actual=(str(finger.prim_path),str(door.prim_path))
        if forwards:
            seen=seen or actual in api.get_contact_pairs(scene,f,d,current_only=True)
        if reverse:
            seen=seen or actual[::-1] in api.get_contact_pairs(scene,d,f,current_only=True)
    return bool(seen)

def run(spec, output, write):
    import numpy as np
    import omnigibson as og
    from omnigibson.eval.utils.eval_utils import seed_everything
    from omnigibson.object_states import Open
    from omnigibson.object_states.open_state import _get_relevant_joints
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.evaluation.recovery_controller import RecoveryController, ACT, NAMES, URDF_SHA
    from omnigibson.utils.usd_utils import RigidContactAPI
    from benchmarks.b1k2026.evaluation.isaac_stage_backend import microwave_door_readback
    from benchmarks.b1k2026.evaluation.task40_predicates import OBJECTS
    from .stage_scene import load_raw_scene
    from .official_stage_store import OfficialSceneStore
    from .stage_states import action_digest
    from .single_arm_pilot import gpu_available

    registry,resolved = p1.capture(p1.ROOT,spec['certificate']['sha256'])
    bundle = resolved['bundle']
    entry = bundle['entries']['skill_1']
    if (spec['protocol']!=PROTOCOL or spec['max_actions']!=MAX_STEPS or spec['seed']!=42 or
            spec['registry_sha256']!=registry or spec['snapshot_sha256']!=p1.SNAPSHOT or
            spec['behavior_revision']!=bundle['behavior_revision'] or
            spec['requests']['requests']!=[bundle['raw_request']] or
            entry['source']['start_action_index']!=BEGIN or
            entry['source']['end_action_index_exclusive']!=END):
        raise ValueError('frozen contact-door protocol changed')
    _, observed_gpu_uuid=gpu_available(spec['gpu'],allow_shared=True)
    if observed_gpu_uuid!=spec['simulation_gpu_uuid']:
        raise ValueError('selected GPU identity changed before physical loading')
    record=dict(protocol=PROTOCOL,mode=MODE,passed=False,phase='scene_loading',
                simulation_gpu_identity_verified=True,
                execution_verified=False,actual_physics=True,task_success_evaluated=False,
                snapshot_sha256=p1.SNAPSHOT,urdf_sha256=URDF_SHA,control_steps=0,
                episode=8180,seed=42,frame_interval=[BEGIN,END],results={},pair=None,
                criteria=dict(position_m=p1.POS_M,orientation_rad=p1.ROT_RAD,
                              door_hold_ticks=HOLD,door_tolerance_rad=OPEN_TOL_RAD,
                              door_angle_difference_p95_rad=ANGLE_MATCH_P95_RAD,
                              contact_fraction_loss_max=CONTACT_FRACTION_LOSS),
                contact_scope='right fingertip to hinge-driven door link; handle surface not separately resolved',
                speed_semantics=dict(joint='native simulator joint velocities in verified joint order',
                                     base='measured pose SE(2) difference: body channels, not wheel motors',
                                     normalization='URDF rated joint speed and native body channel caps'),
                source_sha256=spec['source_sha256'])
    write(output,record)
    seed_everything(42)
    env,robot,identity,all_actions,_=load_raw_scene(
        bundle['raw_request'],spec['behavior_root'],registry,spec['behavior_revision'])
    expected=dict(base=[0,1,2],trunk=[3,4,5,6],arm_left=list(range(7,14)),gripper_left=[14],
                  arm_right=list(range(15,22)),gripper_right=[22])
    if (abs(og.sim.get_sim_step_dt()-DT)>1.e-8 or abs(og.sim.get_physics_dt()-1./120)>1.e-8 or
            {k:v.tolist() for k,v in robot.controller_action_idx.items()}!=expected):
        raise ValueError('invalid native timing or action order')
    ctl=RecoveryController.from_robot(robot,enabled=False,dt=DT)
    model=ctl.model
    actions=all_actions[BEGIN:END].detach().cpu().numpy().astype(float)
    template=all_actions[BEGIN]
    if actions.shape!=(STEPS,23) or not np.isfinite(actions).all():
        raise ValueError('incomplete original pull command')
    record.update(identity=identity,action_sha256=action_digest(all_actions))
    rated=np.r_[model.base_cap, model.velocity]
    trace_path=output.parent/'paired-door-speed-trace.jsonl'

    class Direct(OfficialSceneStore):
        def snapshot_path(self,e):
            path=self.root/e['capture_filename']
            if (path.parent!=self.root or path.is_symlink() or digest(path)!=p1.SNAPSHOT
                    or e['state_sha256']!=p1.SNAPSHOT):
                raise ValueError('door start identity changed')
            return path
    store=Direct(resolved['root'],og.sim,env,robot,identity)

    def restore(label):
        record['phase']=label+'_restore'
        write(output,record)
        seed_everything(42)
        env.reset()
        proof=store.probe_restore(entry,**{k:bundle['settings'][k] for k in
                                           ('propagation_steps','roundtrip_atol','stability_atol')})
        if not all(proof[k]['passed'] for k in ('roundtrip','stability')):
            raise ValueError('native restore failed before trial')
        microwave=env.scene.object_registry('name',OBJECTS['microwave'])
        side,joints,directions=_get_relevant_joints(microwave)
        if side or len(joints)!=1 or list(directions)!=[1]:
            raise ValueError('unverified opening hinge direction')
        doors=[link for link in microwave.links.values() if str(link.prim_path)==str(joints[0].body1)]
        fingers=tuple(robot.finger_links['right'])
        if len(doors)!=1 or len(fingers)!=2 or len({str(f.prim_path) for f in fingers})!=2:
            raise ValueError('unresolved native door or right fingertip links')
        if abs(microwave_door_readback(microwave)['angle_rad'])>OPEN_TOL_RAD:
            raise ValueError('restored door not in its certified near-closed pose')
        return ctl.state(robot),p1.tcp(robot),microwave,doors[0],fingers

    def consume(previous,cmd,tick,label,context,target=None):
        if (record['control_steps']>=MAX_STEPS or np.asarray(cmd).shape!=(23,) or
                not np.isfinite(cmd).all() or np.any(abs(cmd[[0,1,2,14,22]])>1.00001)):
            raise ValueError('invalid command or frozen action budget exceeded')
        _,_,terminated,truncated,_=env.step(template.new_tensor(cmd))
        record['control_steps']+=1
        if bool(terminated[0] or truncated[0]):
            raise ValueError('task or environment terminated before the registered time')
        q,pose=ctl.state(robot),p1.tcp(robot)
        microwave,door,fingers=context
        try:
            matched=door_contact_state(RigidContactAPI,env.scene.idx,fingers,door)
        except (ValueError, KeyError, AttributeError, TypeError, RuntimeError):
            matched=None
        velocities=robot.get_joint_velocities().detach().cpu().numpy()
        if velocities.shape!=(28,) or not np.isfinite(velocities).all():
            raise ValueError('native joint velocity readback unavailable')
        err=p1.errors(pose,target) if target is not None else (None,None)
        row=dict(tick=tick,phase=label,q=q.tolist(),tcp=pose.tolist(),
            joint_velocity=velocities[ctl.indices].astype(float).tolist(),
            base_velocity=diff_q(previous,q)[:3].tolist(),door_contact=matched,
            door_rad=microwave_door_readback(microwave)['angle_rad'],
            open=bool(microwave.states[Open].get_value()),finger_targets=cmd[[14,22]].tolist(),
            error_m=err[0],error_rad=err[1])
        trace.write(json.dumps(row,allow_nan=False)+'\n')
        if record['control_steps']==1 or record['control_steps']%30==0:
            write(output,record)
            print(json.dumps(dict(step=record['control_steps'],phase=label)),flush=True)
        return q,pose,row

    with trace_path.open('x',buffering=1) as trace:
        q,pose,*context=restore('expert')
        qs,poses,refrows=[q],[pose],[]
        record['phase']='expert_pull'
        write(output,record)
        for tick,cmd in enumerate(actions):
            q,pose,row=consume(q,cmd,tick,'expert',context)
            qs.append(q)
            poses.append(pose)
            refrows.append(row)
        qref,pref=np.stack(qs),np.stack(poses)
        contacts=[i for i,r in enumerate(refrows) if r['door_contact'] is True and r['finger_targets'][1]<0.]
        crossed=[i for i,r in enumerate(refrows) if r['door_rad']>=TARGET_ANGLE-OPEN_TOL_RAD]
        reference_digest=hashlib.sha256(np.asarray(pref,dtype='<f8').tobytes(order='C')).hexdigest()
        record['reference']=dict(capture_job=p1.CAPTURE, prior_expert_certification='20261201-020825-0ea0060c',
            measured_two_tcp_reference_sha256=reference_digest,first_closed_finger_door_contact_tick=contacts[0] if contacts else None,
            first_target_angle_tick=crossed[0] if crossed else None,terminal_angle_rad=refrows[-1]['door_rad'],
            contact_known=all(r['door_contact'] is not None for r in refrows),
            terminal_hold=all(r['open'] and r['door_rad']>=TARGET_ANGLE-OPEN_TOL_RAD for r in refrows[-HOLD:]))
        if (not contacts or not crossed or contacts[0]>=crossed[0] or
                not record['reference']['contact_known'] or not record['reference']['terminal_hold']):
            record.update(phase='reference_gate_failed',reason='native expert did not certify contact and registered angle hold')
            write(output,record)
            return 1
        lo,hi=contacts[0],crossed[0]+1
        record['phase']='screening_candidates'
        write(output,record)
        best,baseline,screening=candidate_paths(model,qref,lo,hi)
        record['screening']=dict(baseline_joint_peak=baseline[0],baseline_all_channel_peak=baseline[1],
            candidates=screening,chosen_index=best[2] if best is not None else None,
            rule='minimum predicted rated-joint peak on frozen contact-pull timestamps; no rollout data used')
        if best is None:
            record.update(phase='no_feasible_candidate',reason='no continuous two-hand track within bounds')
            write(output,record)
            return 1
        allrows={}
        for label,target in [('primary',qref),('alternate',best[3])]:
            q,pose,*context=restore(label)
            q0=q.copy()
            record['phase']=label+'_prepare'
            write(output,record)
            prep_rows=[]
            for i in range(PREP):
                u=min((i+1)/(PREP-20),1.)
                cmd=p1.drive(model,q,q0+(3*u*u-2*u*u*u)*(target[0]-q0))
                cmd[:3]*=.35
                cmd[[14,22]]=actions[0,[14,22]]
                q,pose,prepared=consume(q,cmd,i,label+'_prepare',context)
                prep_rows.append(prepared)
            prep_contact=any(r['door_contact'] is True for r in prep_rows)
            prep_unknown=any(r['door_contact'] is None for r in prep_rows)
            prep_hinge_peak=max(abs(r['door_rad']) for r in prep_rows)
            position,orientation=p1.errors(pose,pref[0])
            prep_valid=(position<=p1.POS_M and orientation<=p1.ROT_RAD and
                        prep_hinge_peak<=OPEN_TOL_RAD and not prep_contact and not prep_unknown)
            record['results'][label]=dict(prepared=prep_valid,start_position_m=position,
                start_orientation_rad=orientation,prep_door_rad=prepared['door_rad'],
                prepare_door_excursion_rad=prep_hinge_peak,prepare_contact=prep_contact,
                prepare_contact_unknown=prep_unknown,start_q=q.tolist())
            if not prep_valid:
                record.update(phase='invalid_pair',reason='start TCP, hinge, or pre-contact gate failed')
                write(output,record)
                return 1
            record['phase']=label+'_pull'
            write(output,record)
            rows=[]
            for tick in range(STEPS):
                cmd=p1.drive(model,q,target[tick+1])
                cmd[[14,22]]=actions[tick,[14,22]]
                q,pose,row=consume(q,cmd,tick,label,context,pref[tick+1])
                rows.append(row)
            terms=summarize(rows,lo,hi,rated)
            terms['peak_joint_name']=NAMES[terms['joint_index']]
            channels=('body_vx','body_vy','body_wz',*NAMES)
            terms['peak_channel_name']=channels[terms['all_channel_index']]
            record['results'][label].update(terms)
            allrows[label]=rows
            write(output,record)
    a,b=(record['results'][s] for s in ('primary','alternate'))
    angle_a=np.array([r['door_rad'] for r in allrows['primary']])
    angle_b=np.array([r['door_rad'] for r in allrows['alternate']])
    angle_ref=np.array([r['door_rad'] for r in refrows])
    angle_delta_p95=float(np.quantile(abs(angle_a[lo:hi]-angle_b[lo:hi]),.95))
    ref_delta_p95=[float(np.quantile(abs(arr[lo:hi]-angle_ref[lo:hi]),.95)) for arr in (angle_a,angle_b)]
    earliest=lambda rows:next((i for i,r in enumerate(rows) if r['door_contact'] is True and
                                r['finger_targets'][1]<0.),None)
    first_a,first_b=map(earliest,(allrows['primary'],allrows['alternate']))
    contact_match=(a['contact_known'] and b['contact_known'] and
                   first_a is not None and first_b is not None and abs(first_a-first_b)<=6 and
                   a['contact_fraction']>.5 and b['contact_fraction']>=a['contact_fraction']-CONTACT_FRACTION_LOSS)
    tcp_match=all(x['peak_position_m']<=p1.POS_M and x['peak_orientation_rad']<=p1.ROT_RAD for x in (a,b))
    goal_tick=lambda arr:next((i for i,v in enumerate(arr) if v>=TARGET_ANGLE-OPEN_TOL_RAD),None)
    goal_ticks=[goal_tick(arr) for arr in (angle_a,angle_b,angle_ref)]
    goal_timing=all(i is not None for i in goal_ticks) and max(goal_ticks)-min(goal_ticks)<=6
    start_diff=np.asarray(b['start_q'])-np.asarray(a['start_q'])
    base_separation=float(np.linalg.norm(start_diff[:2]))
    yaw_separation=abs(math.atan2(math.sin(start_diff[2]),math.cos(start_diff[2])))
    joints_separation=float(np.linalg.norm(start_diff[3:]))
    distinct=(base_separation>=.02 or yaw_separation>=.035) and joints_separation>=.04
    matched=(distinct and contact_match and tcp_match and goal_timing and a['goal_held'] and b['goal_held'] and
             angle_delta_p95<=ANGLE_MATCH_P95_RAD and max(ref_delta_p95)<=ANGLE_MATCH_P95_RAD)
    record.update(phase='complete',passed=True,execution_verified=True,trace_sha256=digest(trace_path),
        pair=dict(matched_door_link_contact_and_timing=matched,
                  door_link_contact_match=contact_match,handle_surface_certified=False,
                  distinct_measured_constructions=distinct,base_separation_m=base_separation,
                  yaw_separation_rad=yaw_separation,joint_separation_l2_rad=joints_separation,
                  first_closed_finger_contact_ticks=[first_a,first_b],
                  angle_p95_difference_rad=angle_delta_p95,
                  angle_p95_vs_expert_rad=ref_delta_p95,first_goal_ticks=goal_ticks,
                  goal_timing_matched=goal_timing,
                  matched_tcp=tcp_match,pull_window=[lo,hi],
                  joint_peak_reduction=a['joint_peak']-b['joint_peak'] if matched else None,
                  all_channel_peak_reduction=a['all_channel_peak']-b['all_channel_peak'] if matched else None),
        reason='single held-out scene; door-link evidence only, never substitute it for handle-surface identity')
    write(output,record)
    return 0
