"""Native simulation-only fixed-body retarget pilot with actual RGB/state capture.

Initial configuration is reconstructed before rollout, not during actions.
Only a successful physical replay can be considered for dataset publication.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import numpy as np

from .behavior_earlier import certificate,ROOT
from .behavior_takeover import sha
from .single_arm_pilot import gpu_available,hold_command,execute_action
from .behavior_capture import asset_identity,ASSETS

MODE='control_scope_replay'
REPORT_ID=re.compile(r'task040-right-retarget-v[0-9]{3,6}')
SOURCE_JOB='20261207-033433-6dc3fe01'

def validate_request(r):
    if (set(r)!={'kind','mode','gpu','seed','attempt','report_id','notes'}
            or r['kind']!='b1k2026_stage_restore' or r['mode']!=MODE
            or type(r['gpu']) is not int or r['gpu'] not in (0,1)
            or type(r['seed']) is not int or r['seed']!=42
            or type(r['attempt']) is not int or not 1<=r['attempt']<=3
            or not isinstance(r['report_id'],str) or not REPORT_ID.fullmatch(r['report_id'])
            or not isinstance(r['notes'],str) or not 1<=len(r['notes'])<=500):
        raise ValueError('invalid registered control scope replay request')

def candidate(root,report_id):
    from benchmarks.b1k2026.data.control_retarget import native_trace
    if not REPORT_ID.fullmatch(report_id):raise ValueError('invalid report identity')
    path=root/'outputs/b1k2026_control_scope'/(report_id+'.json')
    if path.is_symlink() or not path.is_file():raise ValueError('registered candidate missing')
    c=json.loads(path.read_text())
    source=root/'outputs/benchmarks/web'/SOURCE_JOB/'earlier.json'
    original,samples=native_trace(source)
    if (c.get('schema')!='right-arm-retarget-candidate-v1' or c.get('kinematic_candidate') is not True
            or c.get('training_ready') is not False or c.get('execution_verified') is not False
            or c.get('source_report_sha256')!=sha(source) or c.get('source_trace_sha256')!=original['trace_sha256']
            or c.get('urdf_sha256')!=sha(ASSETS/'urdf/r1pro.urdf')
            or c.get('source_episode_id')!=8000 or c.get('start_mode')!='approach'
            or c.get('initial_target_valid') is not True or c.get('failed_steps')!=0
            or c.get('fixed_body_mode')!='grasp_anchor'):
        raise ValueError('candidate lacks verified complete kinematic identity')
    commands=np.asarray(c['commands'],dtype=float)
    errors=np.asarray(c['errors'],dtype=float)
    start=c['start_control_tick']
    if (type(start) is not int or not 0<=start<len(samples)-1
            or c['start_action_index']!=samples[start]['physical_state']['frame']
            or not .2<=c['initial_grasp_center_to_bag_origin_m']<=.3
            or commands.shape!=(c['control_steps'],8) or not 30<=len(commands)<=1200
            or errors.shape!=(len(commands),2) or not np.isfinite(commands).all()
            or not np.isfinite(errors).all() or np.any(errors<0)
            or np.any(errors[:,0]>.01) or np.any(errors[:,1]>5.)
            or c['joint_names']!=[f'right_arm_joint{i}' for i in range(1,8)]):
        raise ValueError('invalid bounded candidate trajectory')
    names=c['candidate_initial_joint_names']
    q=np.asarray(c['candidate_initial_joint_positions'],dtype=float)
    if names!=[j['name'] for j in samples[start]['physical_state']['joint_mapping']] or q.shape!=(len(names),) or not np.isfinite(q).all():
        raise ValueError('candidate physical joint mapping differs')
    idx=[names.index(n) for n in c['joint_names']]
    if np.max(np.abs(np.diff(np.vstack((q[idx],commands[:,:7])),axis=0)))>.1000001:
        raise ValueError('candidate step limit violated')
    return dict(path=str(path),sha256=sha(path),source_report=str(source),source_report_sha256=sha(source),
        start_tick=start,source_frame=c['start_action_index'],control_steps=len(commands))

def prepare(manager,request):
    validate_request(request)
    c=candidate(manager.root,request['report_id'])
    cert=certificate()
    gpu,uuid=gpu_available(request['gpu'])
    from .restore_workbench import SOURCES
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
    native=B1K2026EvaluationMixin._v12_config()
    if not native['behavior_python'].is_file():raise ValueError('registered simulator Python unavailable')
    for p in manager.runs.glob('*/control-scope-spec.json'):
        old=json.loads(p.read_text())
        if old.get('report_id')==request['report_id'] and old.get('attempt')==request['attempt']:
            raise ValueError('attempt already registered')
    files=list(dict.fromkeys(SOURCES+[
        'benchmarks/b1k2026/simulation/control_scope_replay.py',
        'benchmarks/b1k2026/simulation/behavior_earlier.py',
        'benchmarks/b1k2026/simulation/single_arm_pilot.py',
        'benchmarks/b1k2026/simulation/behavior_takeover.py',
        'benchmarks/b1k2026/simulation/behavior_capture.py',
        'benchmarks/b1k2026/data/control_retarget.py',
        'benchmarks/b1k2026/data/control_scope.py']))
    spec=dict(request,candidate=c,certificate=cert,assets=asset_identity(),
        official_score=False,training_ready=False,simulation_gpu_uuid=uuid,
        source_sha256={f:sha(manager.root/f) for f in files},
        behavior_root=str(native['behavior_root']),python=str(native['behavior_python']))
    return dict(config=dict(request,category='engineering_test'),title='Data · fixed right-arm expert replay',
        gpu=gpu,ready=gpu['free_mb']>=16000,required_free_mb=16000,source_files=files,
        stages=[dict(name='Fixed-body physical replay',argv=['python3','-m',
            'benchmarks.b1k2026.simulation.control_scope_replay','--spec','{run}/control-scope-spec.json',
            '--output','{run}/control-scope.json'],report='control-scope.json',spec=spec,spec_file='control-scope-spec.json')])

def capture_frame(env,robot,roles,action,path):
    from omnigibson.eval.utils.eval_utils import flatten_obs_dict
    obs,_=env.get_obs()
    flat=flatten_obs_dict(obs[0])
    def array(v):return v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)
    q=array(flat[f'{robot.name}::proprio'])
    direct,_=robot.get_proprioception()
    if q.shape!=(61,) or not np.isfinite(q).all() or not np.array_equal(q,array(direct)):
        raise ValueError('raw61 observation differs from robot state')
    data={'observation.state':q,'action':array(action)}
    for role,sensor in roles.items():
        rgb=array(flat[f'{robot.name}::{sensor}::rgb'])
        if rgb.ndim!=3 or rgb.shape[-1] not in (3,4) or rgb.dtype!=np.uint8:
            raise ValueError('invalid real RGB observation '+role)
        data['rgb.'+role]=rgb[...,:3].copy()
    if len(roles)!=3:raise ValueError('three native cameras required')
    np.savez_compressed(path,**data)

def worker(spec,output):
    from workbench.jobs.benchmarks import atomic_json
    report=dict(protocol=MODE,spec=spec,passed=False,valid=False,success=None,training_ready=False,
        execution_verified=False,actual_control_actions=0,errors=[])
    atomic_json(output,report)
    trace=output.with_suffix('.jsonl').open('x')
    og=None;evaluator=None;tick=0
    def event(name,**values):
        trace.write(json.dumps(dict(event=name,control_tick=tick,**values),allow_nan=False)+'\n');trace.flush()
        print(json.dumps(dict(event=name,control_tick=tick)),flush=True)
    try:
        from benchmarks.b1k2026.evaluation.evaluator import preload_cffi,preload_numba,preload_transport,configure_simulation_app
        preload_cffi();preload_numba();preload_transport();configure_simulation_app(output.parent)
        import torch
        import h5py
        import omnigibson as og
        from omegaconf import OmegaConf
        from omnigibson.eval.evaluator import BatchedEvaluator
        from omnigibson.eval.utils.eval_utils import seed_everything
        from omnigibson.eval.utils.obs_utils import create_video_writer
        from omnigibson.controllers.controller_base import IsGraspingState
        from .stage_scene import load_raw_scene
        from .stage_states import action_digest
        from .official_stage_store import OfficialSceneStore
        from .official_replay import pose_inventory,pose_errors
        from .semantic_trace import physical_observation
        from .behavior_capture import measure
        from benchmarks.b1k2026.data.control_retarget import native_trace,pose_error,pose
        from benchmarks.b1k2026.evaluation.task40_predicates import Task40Predicates
        seed_everything(spec['seed'])
        c=json.loads(Path(spec['candidate']['path']).read_text())
        original,samples=native_trace(spec['candidate']['source_report'])
        entry=spec['certificate']['entry'];source=entry['source']
        env,robot,identity,actions,roles=load_raw_scene(source,spec['behavior_root'],
            entry['identity']['registry_sha256'],entry['identity']['behavior_revision'])
        if identity!=entry['identity'] or action_digest(actions)!=source['source_action_sha256']:
            raise ValueError('native source identity changed')
        dt=dict(control=og.sim.get_sim_step_dt(),physics=og.sim.get_physics_dt(),render=og.sim.get_rendering_dt())
        if any(abs(dt[k]-v)>1e-9 for k,v in [('control',1/30),('physics',1/120),('render',1/30)]):
            raise ValueError('native time convention changed')
        store=OfficialSceneStore(Path(spec['certificate']['snapshot_path']).parent,og.sim,env,robot,identity)
        report['original_restore']=store.restore(entry)
        pred=Task40Predicates(env.scene,robot,{'goal:train':dict(stage_id=source['stage_id'])})
        frame=spec['candidate']['source_frame']
        for n in range(source['start_action_index'],frame):
            _,_,terminated,truncated,_=env.step(actions[n])
            if bool(terminated[0] or truncated[0]) or pred.goal('goal:train'):
                raise ValueError('source ended before selected approach frame')
        if not pred.precondition(dict(stage_id=source['stage_id'],goal_ref='goal:train')) or pred.goal('goal:train'):
            raise ValueError('source approach precondition failed')
        # Compare replayed source state before reconstructing the initial robot.
        actual=physical_observation(env,frame)
        ref=samples[c['start_control_tick']]['physical_state']
        if (np.max(np.abs(np.asarray(actual['joint_positions'])-np.asarray(ref['joint_positions'])))>.02
                or np.linalg.norm(np.asarray(actual['object_poses']['bag']['position'])-np.asarray(ref['object_poses']['bag']['position']))>.01):
            raise ValueError('source approach replay drift')
        before=pose_inventory(env.scene,robot)
        names=list(robot.dof_names_ordered)
        if names!=c['candidate_initial_joint_names']:raise ValueError('actual joint order differs')
        jmap=robot.controller_joint_idx;amap=robot.controller_action_idx
        if [names[i] for i in jmap['arm_right'].tolist()]!=c['joint_names']:
            raise ValueError('actual right arm ordering differs')
        idx=torch.cat([jmap[k] for k in ('trunk','arm_left','arm_right','gripper_left','gripper_right')])
        if set(idx.tolist())&set(robot.base_idx.tolist()) or len(set(idx.tolist()))!=len(idx):
            raise ValueError('nonbase initialization mapping invalid')
        q=robot.get_joint_positions().clone()
        desired=torch.as_tensor(c['candidate_initial_joint_positions'],device=q.device,dtype=q.dtype)
        # Both finger aperture states are taken from the genuine noncontact
        # source frame, never from a partially closed grasp anchor.
        for k in ('gripper_left','gripper_right'):desired[jmap[k]]=q[jmap[k]]
        target=c['candidate_initial_robot_pose']
        robot.set_position_orientation(torch.as_tensor(target['position'],device=q.device,dtype=q.dtype),
            torch.as_tensor(target['quaternion'],device=q.device,dtype=q.dtype),frame='world')
        robot.set_joint_positions(desired[idx],indices=idx,drive=False)
        robot.set_joint_velocities(torch.zeros_like(q),drive=False)
        for _ in range(8):og.sim.step_physics()
        for obj in env.scene.objects:obj.clear_states_cache()
        for _ in range(3):og.sim.render()
        after=pose_inventory(env.scene,robot)
        # Do not include the deliberately initialized robot in object drift.
        before['objects'].pop(robot.name,None);after['objects'].pop(robot.name,None)
        drift=pose_errors(before,after)
        p=physical_observation(env,frame);m=measure(env,robot)
        q0=robot.get_joint_positions().clone()
        e=pose_error(pose(p['robot_pose']),pose(target))
        finger=[f for v in m['physical_contacts'].values() for f in v['fingers']]
        g=m['grasp_frames']['right']
        if not g:raise ValueError('actual right grasp frame unavailable')
        distance=float(np.linalg.norm(np.asarray(g['position'])-np.asarray(p['object_poses']['bag']['position'])))
        report.update(initial_clearance_m=distance,initial_object_drift=drift,initial_robot_pose_error=e.tolist(),
            initial_joint_error_rad=float((q0[idx]-desired[idx]).abs().max()),runtime_dt=dt,
            initial_truth=p['truth'],initial_contacts=m['physical_contacts'])
        atomic_json(output,report)
        if (drift['max_object_position_error']>.005 or drift['max_object_quaternion_error']>.02
                or np.linalg.norm(e[:3])>.01 or np.linalg.norm(e[3:])>np.deg2rad(2)
                or (q0[idx]-desired[idx]).abs().max()>.02 or not .20<=distance<=.30
                or not finger or not all(f['known'] and not f['pairs'] for f in finger)
                or p['truth']['held'] or p['truth']['grasp_unknown'] or not p['truth']['on_bar']
                or not pred.precondition(dict(stage_id=source['stage_id'],goal_ref='goal:train'))):
            raise ValueError('reconstructed initial state not physically accepted')
        with h5py.File(source['raw_path'],'r') as h:raw_robot=json.loads(h['data'].attrs['config'])['robots'][0]
        hold=hold_command(q0,amap,jmap,raw_robot,actions[frame],robot.control_limits['position'])
        cfg=dict(num_envs=1,env_wrapper={},task=dict(name='make_microwave_popcorn'))
        class Native(BatchedEvaluator):
            def load_env(self,env_wrapper):
                self.robot_name=robot.name;self.robot_eval_config={'camera_sensor_names':roles};return env
            def _apply_robot_eval_settings(self):return None
            def load_metrics(self,accessor):return []
            def load_policy(self):return None
        evaluator=Native(OmegaConf.create(cfg));state=evaluator.instance_eval_states[0]
        state.active=True;state.instance_id=8000
        evaluator._set_video_writer(state,create_video_writer(fpath=str(output.with_suffix('.mp4')),resolution=(448,672),rate=30))
        data=output.parent/'recorded-frames';data.mkdir()
        if shutil.disk_usage(data).free<4*1024**3:raise ValueError('insufficient disk for actual observations')
        held=0;success=False;done=False;initial_z=p['object_poses']['bag']['position'][2];peak_lift=0.
        frozen=torch.cat([jmap[k] for k in ('trunk','arm_left','gripper_left')])
        qdrift=0.;base_drift=0.;base_rot=0.
        for row in c['commands']:
            action=hold.clone()
            action[amap['arm_right']]=torch.as_tensor(row[:7],dtype=action.dtype,device=action.device)
            action[amap['gripper_right']]=row[7]
            actual_action=execute_action(action,hold,amap,True)
            capture_frame(env,robot,roles,actual_action,data/f'{tick:06d}.npz')
            obs,_,terminated,truncated,_=env.step(actual_action);tick+=1
            state.obs=evaluator._preprocess_obs(obs[0],state);evaluator._write_video(state)
            p=physical_observation(env,frame+tick);qcur=robot.get_joint_positions()
            qdrift=max(qdrift,float((qcur[frozen]-q0[frozen]).abs().max()))
            e=pose_error(pose(p['robot_pose']),pose(target))
            base_drift=max(base_drift,float(np.linalg.norm(e[:3])))
            base_rot=max(base_rot,float(np.linalg.norm(e[3:])))
            peak_lift=max(peak_lift,p['object_poses']['bag']['position'][2]-initial_z)
            goal=pred.goal('goal:train') and robot.is_grasping('right',candidate_obj=pred.objects['bag'])==IsGraspingState.TRUE
            held=held+1 if goal else 0
            event('step',action=actual_action.detach().cpu().tolist(),physical_state=p,goal=bool(goal),goal_hold=held)
            report.update(actual_control_actions=tick,goal_hold=held,peak_lift_m=peak_lift,
                max_frozen_joint_drift_rad=qdrift,max_base_drift_m=base_drift,max_base_rotation_rad=base_rot)
            atomic_json(output,report)
            if qdrift>.03 or base_drift>.02 or base_rot>np.deg2rad(2):
                raise ValueError('fixed-body execution drift exceeded gate')
            done=bool(terminated[0] or truncated[0])
            if held>=3:success=True;break
            if done:break
        report.update(valid=True,passed=success,success=success,execution_verified=success,
            recording=dict(frame_count=tick,format='npz synchronized actual raw61, three RGB, physical23 pre-step',
                directory='recorded-frames'),stop_reason='goal_hold3' if success else 'environment_done' if done else 'budget')
    except Exception:
        import traceback
        report['errors'].append(traceback.format_exc());print(report['errors'][-1],flush=True)
    finally:
        if evaluator is not None:evaluator._set_video_writer(evaluator.instance_eval_states[0],None)
        event('terminal',valid=report['valid'],success=report['success']);trace.close()
        report['trace_sha256']=sha(output.with_suffix('.jsonl'))
        if output.with_suffix('.mp4').is_file():report['video_sha256']=sha(output.with_suffix('.mp4'))
        atomic_json(output,report)
    if og is not None:og.shutdown(due_to_signal=True)
    return 0 if report['passed'] else 1

def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--worker',action='store_true');a=p.parse_args()
    directory=a.spec.resolve().parent
    if (directory.parent!=(ROOT/'outputs/benchmarks/web').resolve()
            or not re.fullmatch(r'\d{8}-\d{6}-[a-f0-9]{8}',directory.name)
            or a.spec.name!='control-scope-spec.json' or a.output.resolve()!=directory/'control-scope.json'):
        raise ValueError('registered native job directory required')
    spec=json.loads(a.spec.read_text())
    validate_request({k:spec[k] for k in ('kind','mode','gpu','seed','attempt','report_id','notes')})
    if certificate()!=spec['certificate'] or candidate(ROOT,spec['report_id'])!=spec['candidate'] or asset_identity()!=spec['assets']:
        raise ValueError('replay source identity changed')
    for f,digest in spec['source_sha256'].items():
        if sha(ROOT/f)!=digest:raise ValueError('execution source changed: '+f)
    if a.worker:return worker(spec,a.output)
    from .environment import prepare_isolated_isaac_apps
    behavior=Path(spec['behavior_root'])
    env=dict(os.environ,OMNIGIBSON_DATA_PATH='/nvme3/datasets/b1k2026-assets/data',OMNIGIBSON_NO_OMNI_LOGS='True',
        CUDA_VISIBLE_DEVICES=str(spec['gpu']),NUMBA_CACHE_DIR=str(directory/'numba-cache'),MPLCONFIGDIR=str(directory/'matplotlib-cache'))
    env['PYTHONPATH']=os.pathsep.join([str(Path(spec['python']).parent.parent/'lib/python3.11/site-packages'),
        str(behavior/'OmniGibson'),str(behavior),str(behavior/'bddl3'),str(behavior/'joylo'),
        str(ROOT/'evaluation/V_1_2/runtime_compat'),'/nvme3/projects/GR00T/lerobot-b1k-py311/src',
        '/nvme3/envs/b1k2025-policy/lib/python3.11/site-packages',
        '/nvme3/projects/SERF-VLA/venvs/serf-official-clean/lib/python3.11/site-packages',str(ROOT)])
    prepare_isolated_isaac_apps(behavior,env)
    result=subprocess.run([spec['python'],'-u','-m','benchmarks.b1k2026.simulation.control_scope_replay',
        '--spec',str(a.spec),'--output',str(a.output),'--worker'],env=env,cwd=ROOT,timeout=1800)
    return 0 if result.returncode==0 and a.output.is_file() and json.loads(a.output.read_text()).get('passed') is True else 1

if __name__=='__main__':sys.exit(main())
