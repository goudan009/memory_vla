"""Private same-process positive control followed by one kinematic candidate."""
import hashlib
import json
import math
from pathlib import Path
import re

from benchmarks.b1k2026.simulation import expert_door_se3 as positive
from benchmarks.b1k2026.simulation import p1_recovery as p1
from benchmarks.b1k2026.simulation import paired_door_speed as paired

MODE='task40_expert_se3_candidate'
PROTOCOL='task40-expert-se3-candidate-v1'
SOURCE='benchmarks/b1k2026/simulation/expert_se3_candidate.py'
SCREEN='benchmarks/b1k2026/simulation/expert_se3_candidate_screen.py'
N=positive.N
FRAME_INTERVAL=positive.FRAME_INTERVAL
REFERENCE_SHA=positive.REFERENCE_SHA
ORIGINAL_EXPERT_JOB=positive.ORIGINAL_EXPERT_JOB
EXPERT_CERT=positive.EXPERT_CERT
PAIRED_SHA=positive.PAIRED_SHA
PAIRED_SOURCE=positive.PAIRED_SOURCE
R1PRO_USD_SHA=positive.R1PRO_USD_SHA
SETTINGS=positive.SETTINGS
ABSOLUTE_CAP=.26093923662672674
PULL=(197,395)
NATIVE_PYTHON='/nvme3/envs/b1k2026-sim/bin/python'


_NUMERIC_PROBE='''import sys
try:
    import numpy as np
except (ImportError,OSError):
    sys.exit(21)
try:
    from benchmarks.b1k2026.simulation.expert_se3_candidate_screen import ensure_cpu_ready
    if ensure_cpu_ready() is not True:
        sys.exit(22)
except (ImportError,OSError,RuntimeError,ValueError,TypeError,ArithmeticError):
    sys.exit(22)
print("task40_native_numeric_ready")
'''


def probe_native_cpu(spec, root):
    """Fixed readiness command under the actual registered interpreter, without GPU."""
    import os
    import subprocess
    if spec.get('python')!=NATIVE_PYTHON:
        raise ValueError('unverified simulator interpreter for candidate readiness')
    behavior=Path(spec['behavior_root'])
    # The restore worker's trusted Python paths; no Isaac app, data, or scene.
    pythonpath=os.pathsep.join((
        str(Path(NATIVE_PYTHON).parent.parent/'lib/python3.11/site-packages'),
        str(behavior/'OmniGibson'),str(behavior),str(behavior/'bddl3'),str(behavior/'joylo'),
        str(Path(root)/'evaluation/V_1_2/runtime_compat'),
        '/nvme3/projects/GR00T/lerobot-b1k-py311/src',
        '/nvme3/envs/b1k2025-policy/lib/python3.11/site-packages',
        '/nvme3/projects/SERF-VLA/venvs/serf-official-clean/lib/python3.11/site-packages',str(root)))
    env={k:os.environ[k] for k in ('PATH','LD_LIBRARY_PATH','LANG','LC_ALL') if k in os.environ}
    env.update(PYTHONPATH=pythonpath,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
        CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='void',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    isaac=Path(os.environ.get('B1K2026_ISAAC_PATH','/opt/isaac-sim-5.1')).resolve()
    setup=isaac/'setup_python_env.sh'
    carb=isaac/'kit'/'libcarb.so'
    if not all(x.is_file() for x in (isaac/'VERSION',setup,carb)):
        raise ValueError('registered Isaac numerical environment unavailable')
    env['ISAAC_PATH']=str(isaac)
    try:
        # Match the native app's official environment setup, but do not
        # stage Kit/app files, import the simulator, or expose CUDA.
        selected=subprocess.run(['/bin/bash','-c','source "$1"; env -0','b1k2026-isaac-env',str(setup)],
            cwd=root,env=env.copy(),stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
            timeout=15,check=True)
        package_paths={}
        for row in selected.stdout.split(b'\0'):
            if b'=' in row:
                key,value=row.split(b'=',1)
                if key in (b'PYTHONPATH',b'LD_LIBRARY_PATH'):
                    package_paths[key.decode()]=value.decode()
        if 'PYTHONPATH' not in package_paths:
            raise ValueError('registered Isaac numerical environment did not return its Python path')
        env.update(package_paths,CARB_APP_PATH=str(isaac/'kit'),LD_PRELOAD=str(carb))
        env.update(CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='void')
        check=subprocess.run([NATIVE_PYTHON,'-c',_NUMERIC_PROBE],cwd=root,env=env,
                             stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                             text=True,timeout=15,check=False)
    except (OSError,UnicodeError,subprocess.SubprocessError):
        raise ValueError('actual native numerical readiness unavailable') from None
    if check.returncode==21:
        raise ValueError('actual native numeric prerequisites: NumPy import unavailable')
    if check.returncode!=0 or check.stdout.strip()!='task40_native_numeric_ready':
        raise ValueError('actual native numeric prerequisites: bounded spline projection or rotation unavailable')
    return True


def prepare(manager, request):
    from benchmarks.b1k2026.data.manifest import digest
    if not isinstance(request,dict) or request.get('mode')!=MODE:
        raise ValueError('fixed exactly-one expert-coordinate candidate request required')
    plan=positive.prepare(manager,dict(request,mode=positive.MODE))
    stage=plan['stages'][0]
    spec=stage['spec']
    probe_native_cpu(spec,manager.root)
    spec['certificate']=dict(spec['certificate'],candidate_native_cpu_ready=True)
    files=list(dict.fromkeys([*plan['source_files'],SOURCE,SCREEN]))
    spec.update(protocol=PROTOCOL,modes=[MODE],source_sha256={n:digest(manager.root/n) for n in files})
    stage.update(name='同源专家 429 拍正控 + 唯一离线候选',spec=spec,steps=N)
    plan.update(config=dict(request,category='engineering_test',max_actions=N),
                title='Task40 · 先达标再筛唯一坐标候选',source_files=files)
    return plan


def positive_qualified(reference, coordinate):
    return (reference.get('same_registered_sources') is True
        and reference.get('old_tcp_sha256')==REFERENCE_SHA==reference.get('new_tcp_sha256')
        and reference.get('byte_equal_to_old_430_tcp') is True
        and reference.get('original_contact_and_hold_gate') is True
        and reference.get('terminal_15_tick_hold') is True
        and reference.get('first_right_finger_door_link_closed_command_tick')==PULL[0]
        and reference.get('first_goal_angle_tick')==PULL[1]-1
        and coordinate.get('se3_fixed_eef_axes',{}).get('both_hands_pass') is True)


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value) and -1000.<=value<=1000.


def _index(value):
    return type(value) is int and 0<=value<=430


def _boolean(value):
    return type(value) is bool


def _paired_index(value):
    return isinstance(value,(list,tuple)) and len(value)==2 and all(_index(x) for x in value)


def _numeric_range(value):
    return isinstance(value,(list,tuple)) and len(value)==2 and all(_finite(x) for x in value)


def _digest(value):
    return isinstance(value,str) and re.fullmatch(r'[a-f0-9]{64}',value) is not None


def _allow(value, schema):
    if not isinstance(value,dict):
        return {}
    return {k:value[k] for k,check in schema.items() if k in value and check(value[k])}


def candidate_state(state,attempted=False):
    return dict(state=state,attempted=attempted,solver_attempts=int(attempted),collision_evidence=False,
                authorize_simulation_followup=False,physical_pair_released=False)


def reduce_candidate(result):
    from benchmarks.b1k2026.evaluation.recovery_controller import NAMES
    states=('input_rejected','baseline_rejected','budget_rejected','spline_rejected','ik_rejected',
            'pose_rejected','rate_rejected','kinematic_candidate_only','dependencies_unavailable')
    state=result.get('state') if isinstance(result,dict) else None
    if state not in states:
        return candidate_state('candidate_analysis_error',True)
    out=candidate_state(state,True)
    fixed_reasons=(
        'registered_numeric_runtime_missing','shape_or_nonfinite','quaternion_norm',
        'frozen_window_or_samples','missing_or_reordered_state','gripper_preframe','gripper_command_range',
        'degenerate_base_yaw','incorrect_ratings','invalid_joint_bounds','measured_joint_limits',
        'fk_model_shape','fk_nonfinite','nonpositive_measured_speed_reference','frozen_yaw_exceeds_cap',
        'net_endpoint_budget_empty','single_eight_knot_family_infeasible','invalid_or_zero_bounded_lateral_curve',
        'joint_solve_rank','joint_solve_nonfinite','bounded_continuation_pose_fail','endpoint_yaw_or_joint_envelope',
        'nonlinear_two_hand_gate_failed','required_reduction_or_full_rate_bound','no_worsening_gate',
        'physical_contact_clearance_unverified','measured_se3_does_not_reproduce_two_hands','malformed_numeric_inputs','ik_rotation_chart','fixed_spline_feasibility_unresolved','numeric_linear_algebra_unresolved')
    if result.get('reason') in fixed_reasons:
        out['reason']=result['reason']
    if state=='dependencies_unavailable':
        return out
    out.update(_allow(result,dict(candidate_sha256=_digest,max_lateral_m=_finite)))
    out['inputs']=_allow(result.get('inputs'),
        dict(samples=_index,actions=_index,scoring_action_window=_paired_index,fixed_state_endpoints=_paired_index))
    out['required']=_allow(result.get('required'),
        dict(max_rated_21=_finite,old_absolute_cap=_finite,new_relative_cap=_finite))
    out['net']=_allow(result.get('net'),
        dict(possible=_boolean,interval_m=_numeric_range,empty_actions=_index,first_blocked_action=_index))
    channels=('body_vx','body_vy','body_wz',*NAMES)
    for k in ('baseline_fd','baseline_native','candidate_fd'):
        source=result.get(k)
        if not isinstance(source,dict):
            continue
        out[k]={window:_allow(source.get(window),
            dict(peak21=_finite,p95_21=_finite,peak18=_finite,p95_18=_finite,
                 peak21_channel=lambda v: v in channels,peak21_action=_index,
                 peak18_channel=lambda v: v in channels,peak18_action=_index)) for window in ('pull','outside','full')}
    for k in ('coordinate_baseline','candidate_pose'):
        source=result.get(k)
        if isinstance(source,dict):
            out[k]={arm:_allow(source.get(arm),dict(peak_position_m=_finite,peak_position_state=_index,
                peak_orientation_rad=_finite,peak_orientation_state=_index)) for arm in ('left','right')}
    if out['state']=='kinematic_candidate_only':
        try:
            inputs=out['inputs']; req=out['required']
            cp=out['candidate_fd']['pull']; bp=out['baseline_fd']['pull']
            measured=out['baseline_native']['pull']
            # Rates compare like-for-like control differences; measured reference
            # and historical physical ratio can only make the ceiling stricter.
            cap=min(ABSOLUTE_CAP,.9*bp['peak21'],.9*measured['peak21'])
            strict=(inputs['samples']==N+1 and inputs['actions']==N and
                    tuple(inputs['scoring_action_window'])==PULL and
                    tuple(inputs['fixed_state_endpoints'])==(167,425) and
                    abs(req['max_rated_21']-cap)<1.e-7 and 0.<=out['max_lateral_m']<=.08000001
                    and _digest(out['candidate_sha256']) and cp['peak21']<=cap+1.e-8
                    and all(0.<=out['candidate_pose'][side]['peak_position_m']<=p1.POS_M
                            and 0.<=out['candidate_pose'][side]['peak_orientation_rad']<=p1.ROT_RAD
                            for side in ('left','right')))
            for window in ('pull','outside','full'):
                candidate,baseline=(out[key][window] for key in ('candidate_fd','baseline_fd'))
                metrics=('peak18','p95_18','p95_21')+(() if window=='pull' else ('peak21',))
                strict=bool(strict and all(0.<=candidate[k]<=baseline[k]+1.e-8 for k in metrics))
        except (KeyError,ValueError,TypeError):
            strict=False
        if not strict:
            out['state']='candidate_analysis_error'
            out.pop('candidate_sha256',None)
    return out


def evaluate_one(model, rows, reference, coordinate, solve):
    if not positive_qualified(reference,coordinate):
        return candidate_state('not_attempted_positive_control')
    if len(rows)!=N+1:
        return candidate_state('candidate_analysis_error')
    try:
        return reduce_candidate(solve(model,tuple(rows),pull=PULL))
    except (ArithmeticError,ImportError,ValueError,KeyError,TypeError,RuntimeError):
        return candidate_state('candidate_analysis_error',True)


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
    action_sha,cert_sha,physical_identity,prior_receipt_sha=positive.certificate_actions(root,registry,direct,spec['expert_certificate_sha256'])
    if (spec['protocol']!=PROTOCOL or spec['modes']!=[MODE] or spec['gpu']!=0 or spec['seed']!=42
            or spec['max_actions']!=N or spec['snapshot_sha256']!=p1.SNAPSHOT
            or spec['python']!=NATIVE_PYTHON or spec['certificate'].get('candidate_native_cpu_ready') is not True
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
    try:
        from benchmarks.b1k2026.simulation.expert_se3_candidate_screen import ensure_cpu_ready, screen_measured_se3
        readiness=ensure_cpu_ready()
        if readiness is not True:
            raise ImportError('native candidate runtime not available')
    except (ImportError,ValueError,RuntimeError,ArithmeticError):
        record.update(phase='candidate_runtime_unavailable',
                      candidate_screen=candidate_state('dependencies_unavailable'))
        write(output,record)
        return 1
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
    positions,comparisons,events,raw_rows=[],[],[],[]
    def readback(state_index,command):
        q,pose=ctl.state(robot),p1.tcp(robot)
        bp,bq=base_link.get_position_orientation()
        rp,rq=robot.get_position_orientation()
        base=np.r_[bp.detach().cpu().numpy(),bq.detach().cpu().numpy()].astype(float)
        if (np.linalg.norm(np.asarray(rp.detach().cpu().numpy())-base[:3])>1.e-5
                or positive.rotation_error(positive.quat_rot(rq.detach().cpu().numpy()),positive.quat_rot(base[3:]))>1.e-5):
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
        raw_rows.append(row)
        positions.append(pose)
        comparisons.append(positive.reconstructed(model,q,base,pose))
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
    h=positive.tcp_digest(positions)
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
    coord=positive.summarize(comparisons)
    record.update(phase='candidate_screening',reference=reference,coordinate_comparison=coord)
    write(output,record)
    try:
        outcome=evaluate_one(model,raw_rows,reference,coord,screen_measured_se3)
    finally:
        raw_rows.clear()
    record.update(passed=True,phase='complete',engineering_complete=True,
        reference=reference,coordinate_comparison=coord,candidate_screen=outcome,
        readback_stream_sha256=readback_hash.hexdigest(),raw_trace_retained=False,
        joint_names=list(NAMES),coordinate_both_hands_gate=coord['se3_fixed_eef_axes']['both_hands_pass'],
        release_physical_pair=False,reason='same-source coordinate positive control and at most one offline kinematic candidate; no policy executed')
    write(output,record)
    print(json.dumps(dict(step=N,phase='complete')),flush=True)
    return 0
