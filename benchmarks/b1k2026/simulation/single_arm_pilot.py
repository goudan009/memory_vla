"""Typed, bounded Task40 execution pilot on the existing Benchmark worker.

Only the previously certified, unheld TRAIN8000/frame2012 snapshot is accepted.
No caller-supplied executable, output path, controller mapping or scene data.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .behavior_takeover import ROOT, SNAP_SHA, MODELS, certificate, sha, service

MODE = 'single_arm_pilot'
PROTOCOL = 'task040-single-arm-pilot-v1'
SCHEDULE = 'base_seed_plus_control_tick_reset_zero-v1'
MODEL = 'train02120k'


def validate_request(r):
    required = {'kind', 'mode', 'phase', 'gpu', 'seed', 'max_steps',
                'snapshot_sha256', 'lock_mode', 'attempt', 'notes'}
    policy = {'model', 'port', 'positive_job'}
    allowed = required | policy | {'paired_job'}
    if (not isinstance(r, dict) or not required <= set(r) or set(r) - allowed
            or r['kind'] != 'b1k2026_stage_restore' or r['mode'] != MODE
            or r['phase'] not in ('original_control', 'model', 'locked_model', 'fixed_tracking')
            or type(r['gpu']) is not int or r['gpu'] not in (0, 1)
            or type(r['seed']) is not int or r['seed'] != 42
            or type(r['attempt']) is not int or not 1 <= r['attempt'] <= 3
            or r['snapshot_sha256'] != SNAP_SHA
            or not isinstance(r['notes'], str) or not 1 <= len(r['notes'].strip()) <= 500
            or type(r['max_steps']) is not int or not 1 <= r['max_steps'] <= 120):
        raise ValueError('invalid bounded single-arm pilot configuration')
    locked = r['phase'] != 'model'
    if r['lock_mode'] != ('initial_non_right' if locked else 'none'):
        raise ValueError('phase and non-right execution lock must match')
    if r['phase'] == 'original_control':
        if set(r) != required or r['max_steps'] > 15:
            raise ValueError('original control allows at most the certified15 recorded actions and no policy')
    elif r['phase'] == 'fixed_tracking':
        if set(r) != required or r['max_steps'] != 120:
            raise ValueError('fixed tracking requires exactly 120 control steps and no policy')
    elif (not policy <= set(r) or r['model'] != MODEL
            or type(r['port']) is not int or r['port'] != 5586
            or not isinstance(r['positive_job'], str)
            or not re.fullmatch(r'\d{8}-\d{6}-[a-f0-9]{8}', r['positive_job'])):
        raise ValueError('model requires Train02120k, seeded5586 and a real fixed positive job')
    if (r['phase'] == 'locked_model') != ('paired_job' in r):
        raise ValueError('locked model requires the completed normal-model paired_job')


def completed_receipt(manager, job_id):
    directory = manager._directory(job_id)
    state = json.loads((directory/'state.json').read_text())
    result_path = directory/'single-arm.json'
    result = json.loads(result_path.read_text())
    if (state.get('status') != 'complete' or result.get('protocol') != PROTOCOL
            or result.get('valid') is not True or result.get('passed') is not True
            or result.get('actual_control_actions', 0) <= 0
            or result.get('trace_sha256') != sha(directory/'single-arm.jsonl')):
        raise ValueError('complete valid single-arm receipt and matching trace required')
    return dict(job_id=job_id, path=str(result_path), sha256=sha(result_path)), result


def check_dependencies(manager, r):
    if r['phase'] in ('original_control', 'fixed_tracking'):
        return None, None
    positive, result = completed_receipt(manager, r['positive_job'])
    frozen = result['spec']
    if (frozen['phase'] != 'original_control' or result.get('success') is not True
            or result.get('goal_hold', 0) < 3 or frozen['snapshot_sha256'] != SNAP_SHA
            or frozen['lock_mode'] != 'initial_non_right' or frozen['seed'] != r['seed']):
        raise ValueError('fixed-configuration original positive not established; model pair blocked')
    paired = None
    if r['phase'] == 'locked_model':
        paired, normal = completed_receipt(manager, r['paired_job'])
        s = normal['spec']
        keys = ('snapshot_sha256', 'model', 'seed', 'max_steps', 'positive_job')
        if (s['phase'] != 'model' or any(s[k] != r[k] for k in keys)
                or s['policy']['checkpoint_sha256'] != MODELS[MODEL][1]):
            raise ValueError('paired normal-model source/seed/budget/checkpoint mismatch')
    return positive, paired


def seeded_service():
    job = service(MODEL)
    s = job['serve_spec']
    if (s.get('behavior_seed') != 42 or type(s.get('behavior_seed')) is not int
            or s.get('behavior_seed_schedule') != SCHEDULE or s.get('rtc') is not False
            or s.get('version') != 'V_0_0' or s.get('kinematic_runtime')):
        raise ValueError('native V0.0 original-model seeded TE service required')
    return job


def gpu_available(gpu, allow_shared=False):
    from workbench.jobs.benchmarks import local_gpus
    rows = local_gpus()
    selected = next((g for g in rows if g['index'] == gpu), None)
    if selected is None:
        raise ValueError('selected local GPU unavailable')
    ids = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid',
                                  '--format=csv,noheader'], text=True, timeout=10)
    uuid = next(row.split(',')[1].strip() for row in ids.splitlines()
                if row.split(',')[0].strip() == str(gpu))
    if not allow_shared:
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
                                       '--format=csv,noheader'], text=True, timeout=10)
        if any(row.split(',')[0].strip() == uuid for row in apps.splitlines()):
            raise ValueError('selected GPU has an existing compute consumer')
    return selected, uuid


def prepare(manager, request):
    validate_request(request)
    cert = certificate()
    positive, paired = check_dependencies(manager, request)
    # De-duplicate the typed attempt, including unsuccessful physical attempts.
    for path in manager.runs.glob('*/single-arm-spec.json'):
        prior = json.loads(path.read_text())
        keys = ('phase', 'snapshot_sha256', 'seed', 'attempt')
        if all(prior.get(k) == request[k] for k in keys):
            raise ValueError('this single-arm pilot attempt is already registered')
    policy = seeded_service() if request['phase'] in ('model', 'locked_model') else None
    gpu, uuid = gpu_available(request['gpu'])
    from .restore_workbench import SOURCES
    from .behavior_capture import asset_identity
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
    native = B1K2026EvaluationMixin._v12_config()
    if not native['behavior_python'].is_file():
        raise ValueError('registered native simulator Python missing')
    files = list(dict.fromkeys(SOURCES + [
        'benchmarks/b1k2026/simulation/single_arm_pilot.py',
        'benchmarks/b1k2026/simulation/behavior_takeover.py',
        'benchmarks/b1k2026/simulation/behavior_capture.py',
        'benchmarks/b1k2026/evaluation/behavior_diagnostics.py']))
    spec = dict(request, protocol=PROTOCOL, certificate=cert, positive=positive, paired=paired,
        policy=policy, assets=asset_identity(), source_sha256={f:sha(manager.root/f) for f in files},
        behavior_root=str(native['behavior_root']), python=str(native['behavior_python']),
        simulation_gpu_uuid=uuid, official_score=False, generalization=False,
        checkpoint_sha256=MODELS[MODEL][1] if policy else None)
    return dict(config=dict(request, category='engineering_test'),
        title='Single arm · certified short Pick pilot', gpu=gpu, ready=gpu['free_mb'] >= 16000,
        required_free_mb=16000, source_files=files,
        stages=[dict(name='Single-arm '+request['phase'],
            argv=['python3', '-m', 'benchmarks.b1k2026.simulation.single_arm_pilot',
                  '--spec', '{run}/single-arm-spec.json', '--output', '{run}/single-arm.json'],
            report='single-arm.json', spec=spec, spec_file='single-arm-spec.json')])


def hold_command(q0, action_map, joint_map, raw_robot, original, joint_limits):
    """CPU-testable physical command construction; never teleport a joint."""
    import torch
    expected = dict(base=list(range(3)), trunk=list(range(3,7)), arm_left=list(range(7,14)),
                    gripper_left=[14], arm_right=list(range(15,22)), gripper_right=[22])
    if {k:v.tolist() for k,v in action_map.items()} != expected:
        raise ValueError('runtime R1Pro controller action mapping changed')
    if raw_robot.get('action_normalize') is not False:
        raise ValueError('raw action normalization must be false')
    cfg = raw_robot['controller_config']
    for k in ('trunk', 'arm_left', 'arm_right'):
        c = cfg[k]
        if (c['name'] != 'JointController' or c.get('motor_type') != 'position'
                or c.get('use_delta_commands') is not False
                or c.get('command_input_limits') is not None or c.get('command_output_limits') is not None):
            raise ValueError('unscaled absolute joint position controller required: '+k)
    b = cfg['base']
    if (b['name'] != 'HolonomicBaseJointController' or b.get('motor_type') != 'velocity'
            or not torch.allclose(torch.as_tensor(b['command_input_limits'][0]),
                                  -torch.as_tensor(b['command_input_limits'][1]))
            or not torch.allclose(torch.as_tensor(b['command_output_limits'][0]),
                                  -torch.as_tensor(b['command_output_limits'][1]))):
        raise ValueError('zero must represent zero base velocity')
    g = cfg['gripper_left']
    fingers = joint_map['gripper_left']
    lo, hi = joint_limits
    if (g['name'] != 'MultiFingerGripperController' or g.get('mode') != 'smooth'
            or g.get('inverted', False) or g.get('command_input_limits') != 'default'
            or g.get('command_output_limits') != 'default'
            or not torch.allclose(q0[fingers], hi[fingers], atol=.002, rtol=0)
            or not torch.allclose(hi[fingers], hi[fingers][0].expand_as(hi[fingers]))
            or float(original[action_map['gripper_left']][0]) != 1.0):
        raise ValueError('left gripper initially-open normalized hold command not verified')
    out = original.clone()
    out[action_map['base']] = 0
    for k in ('trunk', 'arm_left'):
        out[action_map[k]] = q0[joint_map[k]]
    out[action_map['gripper_left']] = 1.0  # verified smooth max-open command, not metres
    return out


def execute_action(proposed, hold, action_map, locked):
    import torch
    if tuple(proposed.shape) != (23,) or not torch.isfinite(proposed).all():
        raise ValueError('finite post-TE physical23d action required')
    executed = proposed.clone()
    if locked:
        for key in ('base', 'trunk', 'arm_left', 'gripper_left'):
            executed[action_map[key]] = hold[action_map[key]]
    return executed


def fixed_tracking_summary(rows, target, dt):
    """Rows are named-arm absolute position observations in radians."""
    import math
    import statistics
    if len(rows) < 30:
        raise ValueError('insufficient tracking samples')
    result = {}
    for i, angle in enumerate(target):
        pre = [math.degrees(angle - r['pre'][i]) for r in rows[-30:]]
        post = [math.degrees(angle - r['post'][i]) for r in rows[-30:]]
        result['J'+str(i+1)] = dict(target_deg=math.degrees(angle),
            final_deg=math.degrees(rows[-1]['post'][i]),
            pre_mean_error_deg=statistics.mean(pre),
            post_mean_error_deg=statistics.mean(post),
            post_std_deg=statistics.pstdev(post),
            tail_range_deg=math.degrees(max(r['post'][i] for r in rows[-30:]) -
                                       min(r['post'][i] for r in rows[-30:])))
    return dict(steps=len(rows), dt=dt, left_arm=result)


def worker(spec, output):
    from workbench.jobs.benchmarks import atomic_json
    report = dict(protocol=PROTOCOL, spec=spec, passed=False, valid=False, success=None,
        worker_pid=os.getpid(), actual_control_actions=0, errors=[],
        semantics='TRAIN8000/frame2012 short pregrasp feasibility, not full approach or official Q')
    atomic_json(output, report)
    trace = output.with_suffix('.jsonl').open('x'); evaluator=None; tick=0; og=None
    def event(name, **fields):
        row = dict(event=name, phase=spec['phase'], control_tick=tick,
                   elapsed_control_seconds=tick/30, monotonic_s=time.monotonic(), **fields)
        trace.write(json.dumps(row, allow_nan=False)+'\n'); trace.flush()
        print(json.dumps(dict(event=name,step=tick,pid=os.getpid())),flush=True)
    try:
        from benchmarks.b1k2026.evaluation.evaluator import preload_cffi, preload_numba, preload_transport, configure_simulation_app
        preload_cffi(); preload_numba(); preload_transport(); configure_simulation_app(output.parent)
        import numpy as np
        import torch
        import omnigibson as og
        from omegaconf import OmegaConf
        from omnigibson.eval.evaluator import BatchedEvaluator
        from omnigibson.eval.utils.eval_utils import seed_everything
        from omnigibson.eval.utils.obs_utils import create_video_writer
        from .stage_scene import load_raw_scene
        from .stage_states import action_digest
        from .official_stage_store import OfficialSceneStore
        from .semantic_trace import physical_observation
        from .behavior_capture import measure
        from .behavior_takeover import policy_observation
        from benchmarks.b1k2026.evaluation.task40_predicates import Task40Predicates
        entry = spec['certificate']['entry']; source=entry['source']
        seed_everything(spec['seed'])
        env, robot, identity, all_actions, _ = load_raw_scene(source, spec['behavior_root'],
            entry['identity']['registry_sha256'], entry['identity']['behavior_revision'])
        if identity != entry['identity'] or action_digest(actions) != source['source_action_sha256']:
            raise ValueError('certified source identity changed')
        dt = dict(control=og.sim.get_sim_step_dt(),physics=og.sim.get_physics_dt(),render=og.sim.get_rendering_dt())
        if any(abs(dt[k]-v)>1e-9 for k,v in [('control',1/30),('physics',1/120),('render',1/30)]):
            raise ValueError('native30/120/30Hz changed')
        cfg=dict(num_envs=1,env_wrapper={},task=dict(name='make_microwave_popcorn'))
        if spec['policy']:
            s=spec['policy']['serve_spec']
            cfg.update(policy_name='websocket',model=dict(_target_='omnigibson.eval.policies.WebsocketPolicy',
                host=s['host'],port=s['port'],action_chunk_size=0))
        class Native(BatchedEvaluator):
            def load_env(self, env_wrapper):
                self.robot_name=robot.name;self.robot_eval_config={'camera_sensor_names':roles};return env
            def _apply_robot_eval_settings(self):return None
            def load_metrics(self, accessor):return []
            if not spec['policy']:
                def load_policy(self):return None
        evaluator=Native(OmegaConf.create(cfg));state=evaluator.instance_eval_states[0]
        state.active=True;state.instance_id=8000
        store=OfficialSceneStore(Path(spec['certificate']['snapshot_path']).parent,og.sim,env,robot,identity)
        restored=store.restore(entry)
        pred=Task40Predicates(env.scene,robot,{'goal:train':dict(stage_id=source['stage_id'])})
        if not pred.precondition(dict(stage_id=source['stage_id'],goal_ref='goal:train')) or pred.goal('goal:train'):
            raise ValueError('restored initial state must be unheld and on bar')
        q0=robot.get_joint_positions().clone();amap=robot.controller_action_idx;jmap=robot.controller_joint_idx
        import h5py
        with h5py.File(source['raw_path'],'r') as h:
            raw_robot=json.loads(h['data'].attrs['config'])['robots'][0]
        hold=hold_command(q0,amap,jmap,raw_robot,actions[2012],robot.control_limits['position'])
        # Cross-check the runtime API, not only the original HDF configuration.
        from omnigibson.controllers.controller_view import ControllerView
        runtime={}
        for name,(group,idx) in robot.controllers.items():
            kind=ControllerView.get_controller_type_str(group)
            runtime[name]=dict(type=kind,goal={k:v.cpu().tolist() for k,v in ControllerView.get_goal(group,idx).items()})
            if name in ('trunk','arm_left','arm_right'):
                if (kind!='JointController' or ControllerView.get_motor_type(group)!='position'
                        or ControllerView.get_use_delta_commands(group)
                        or ControllerView.get_command_input_limits(group) is not None):
                    raise ValueError('runtime absolute controller mismatch: '+name)
        m=measure(env,robot)
        right=set(jmap['arm_right'].tolist()+jmap['gripper_right'].tolist())
        frozen=[i for i in range(len(q0)) if i not in right]
        report.update(runtime_dt=dt,identity=identity,restore_receipt=restored,
            joint_mapping=m['joint_mapping'],initial_q=q0.cpu().tolist(),frozen_dof_indices=frozen,
            controller_action_idx={k:v.tolist() for k,v in amap.items()},
            controller_joint_idx={k:v.tolist() for k,v in jmap.items()},runtime_controllers=runtime,
            hold_command=hold.cpu().tolist(),raw_controller_config=raw_robot['controller_config'])
        atomic_json(output,report)
        if spec['phase'] == 'fixed_tracking':
            # Freeze the expert absolute targets, not the current measured state.
            # No model, no direct joint-position setter, no evaluation metrics.
            fixed = actions[2012].clone()
            fixed[amap['base']] = 0
            lo, hi = robot.control_limits['position']
            for group in ('trunk', 'arm_left', 'arm_right'):
                target = fixed[amap[group]]
                ids = jmap[group]
                if (not torch.isfinite(target).all() or
                        (target < lo[ids]).any() or (target > hi[ids]).any()):
                    raise ValueError('invalid original fixed command: '+group)
            if not torch.isfinite(fixed).all():
                raise ValueError('nonfinite original action')
            indices = jmap['arm_left']
            target = fixed[amap['arm_left']].detach().cpu().tolist()
            rows = []
            event('fixed_tracking_start', command=fixed.detach().cpu().tolist(),
                  q0=q0.detach().cpu().tolist(), dt=dt)
            for n in range(spec['max_steps']):
                pre = robot.get_joint_positions().detach().cpu().tolist()
                _, _, terminated, truncated, _ = env.step(fixed.clone())
                tick += 1
                post = robot.get_joint_positions().detach().cpu().tolist()
                row = dict(pre=[pre[i] for i in indices.tolist()],
                           post=[post[i] for i in indices.tolist()])
                rows.append(row)
                event('fixed_tracking_step', command=fixed.detach().cpu().tolist(),
                      pre_q=pre, post_q=post)
                report['actual_control_actions'] = tick
                if bool(terminated[0] or truncated[0]):
                    raise ValueError('environment terminated during fixed tracking')
            summary = fixed_tracking_summary(rows, target, dt)
            report.update(fixed_tracking=summary, passed=True, valid=True,
                          success=None, stop_reason='fixed_tracking_budget')
            atomic_json(output,report)
            print('FIXED_TRACKING_RESULT '+json.dumps(summary,allow_nan=False),flush=True)
        else:
            for _ in range(3):og.sim.render()
            obs,_=env.get_obs();state.obs=evaluator._preprocess_obs(obs[0],state)
            signatures=policy_observation(evaluator._batch_obs())
            np.savez_compressed(output.with_name('first-observation.npz'),
                **{k:v.detach().cpu().numpy() for k,v in evaluator._batch_obs().items()})
            event('restored',receipt=restored,observation_signatures=signatures,physical_state=physical_observation(env,2012))
            if spec['policy']:
                evaluator.policy.reset();metadata=evaluator.policy.policy.get_server_metadata()
                if metadata.get('behavior_seed')!=42 or metadata.get('behavior_seed_schedule')!=SCHEDULE:
                    raise ValueError('actual server metadata lacks paired flow-noise schedule')
                report['server_metadata']=metadata;atomic_json(output,report)
            evaluator._set_video_writer(state,create_video_writer(fpath=str(output.with_suffix('.mp4')),resolution=(448,672),rate=30))
            hold_count=0;success=False;maxdrift=torch.zeros_like(q0);first_held=None;peak_lift=0.
            initial=physical_observation(env,2012);initial_z=initial['object_poses']['bag']['position'][2]
            for n in range(spec['max_steps']):
                if spec['policy']:
                    current=evaluator._batch_obs();event('policy_request',signature=policy_observation(current))
                    proposed=evaluator.policy.forward(obs=current)
                    if proposed.ndim==2 and tuple(proposed.shape)==(1,23):proposed=proposed[0]
                else:proposed=actions[2012+n]
                executed=execute_action(proposed,hold,amap,spec['lock_mode']=='initial_non_right')
                event('action',proposed_action=proposed.detach().cpu().tolist(),executed_action=executed.detach().cpu().tolist())
                # Only command replacement, after native policy TE and before step.
                obs,_,terminated,truncated,_=env.step(executed);tick+=1
                report['actual_control_actions']=tick
                state.obs=evaluator._preprocess_obs(obs[0],state);evaluator._write_video(state)
                physical=physical_observation(env,2012+tick);m=measure(env,robot)
                maxdrift=torch.maximum(maxdrift,torch.abs(robot.get_joint_positions()-q0))
                peak_lift=max(peak_lift,physical['object_poses']['bag']['position'][2]-initial_z)
                if physical['truth']['held'] and first_held is None:first_held=tick
                goal=pred.goal('goal:train');hold_count=hold_count+1 if goal else 0
                event('step',physical_state=physical,grasp_frames=m['grasp_frames'],physical_contacts=m['physical_contacts'],
                    gaps=m['gaps'],goal=goal,goal_hold=hold_count,max_abs_q_drift=maxdrift.cpu().tolist())
                report.update(goal_hold=hold_count,max_abs_q_drift=maxdrift.cpu().tolist(),peak_lift_m=peak_lift,first_held_tick=first_held)
                atomic_json(output,report)
                if hold_count>=3:success=True;break
                if bool(terminated[0] or truncated[0]):break
            # passed means completed valid engineering execution, not grasp success.
            report.update(passed=True,valid=True,success=success,actual_control_actions=tick,
                stop_reason='goal_hold3' if success else 'environment_done' if bool(terminated[0] or truncated[0]) else 'budget')
    except Exception:
        import traceback
        report['errors'].append(traceback.format_exc());print(report['errors'][-1],flush=True)
    finally:
        if evaluator is not None and spec['phase'] != 'fixed_tracking':evaluator._set_video_writer(evaluator.instance_eval_states[0],None)
        event('terminal',valid=report['valid'],success=report['success']);trace.close()
        report['trace_sha256']=sha(output.with_suffix('.jsonl'))
        if output.with_suffix('.mp4').is_file():report['video_sha256']=sha(output.with_suffix('.mp4'))
        atomic_json(output,report)
    if og is not None:og.shutdown(due_to_signal=True)
    return 0 if report['valid'] else 1


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--worker',action='store_true');a=p.parse_args()
    spec=json.loads(a.spec.read_text())
    # Exact lifecycle-owned directory, not caller-supplied script/output paths.
    directory=a.spec.resolve().parent
    if (directory.parent != (ROOT/'outputs/benchmarks/web').resolve()
            or not re.fullmatch(r'\d{8}-\d{6}-[a-f0-9]{8}',directory.name)
            or a.spec.name!='single-arm-spec.json' or a.output.resolve()!=directory/'single-arm.json'):
        raise ValueError('single-arm worker requires the existing managed job directory')
    fields={'kind','mode','phase','gpu','seed','max_steps','snapshot_sha256','lock_mode','attempt','notes',
            'model','port','positive_job','paired_job'}
    validate_request({k:v for k,v in spec.items() if k in fields})
    if spec['protocol']!=PROTOCOL or certificate()!=spec['certificate']:
        raise ValueError('pilot certificate/protocol changed')
    for name,digest in spec['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('pilot execution source changed: '+name)
    from .behavior_capture import asset_identity
    if asset_identity()!=spec['assets']:raise ValueError('pilot assets changed')
    from workbench.jobs.benchmarks import BenchmarkManager
    positive,paired=check_dependencies(BenchmarkManager(ROOT),spec)
    if (positive,paired)!=(spec['positive'],spec['paired']):raise ValueError('pilot prerequisite receipt changed')
    if spec['policy']:
        current=seeded_service()
        for key in ('pid','start_ticks','checkpoint','checkpoint_sha256','port','serve_spec'):
            if current.get(key)!=spec['policy'].get(key):raise ValueError('pilot service identity changed: '+key)
    if a.worker:return worker(spec,a.output)
    # Parent is the existing host worker, not the Agent's CUDA-less shell.
    from .environment import prepare_isolated_isaac_apps
    behavior=Path(spec['behavior_root'])
    env=dict(os.environ,OMNIGIBSON_DATA_PATH='/nvme3/datasets/b1k2026-assets/data',
        OMNIGIBSON_NO_OMNI_LOGS='True',CUDA_VISIBLE_DEVICES=str(spec['gpu']),
        NUMBA_CACHE_DIR=str(directory/'numba-cache'),MPLCONFIGDIR=str(directory/'matplotlib-cache'))
    env['PYTHONPATH']=os.pathsep.join([str(Path(spec['python']).parent.parent/'lib/python3.11/site-packages'),
        str(behavior/'OmniGibson'),str(behavior),str(behavior/'bddl3'),str(behavior/'joylo'),
        str(ROOT/'evaluation/V_1_2/runtime_compat'),'/nvme3/projects/GR00T/lerobot-b1k-py311/src',
        '/nvme3/envs/b1k2025-policy/lib/python3.11/site-packages',
        '/nvme3/projects/SERF-VLA/venvs/serf-official-clean/lib/python3.11/site-packages',str(ROOT)])
    prepare_isolated_isaac_apps(behavior,env)
    argv=[spec['python'],'-u','-m','benchmarks.b1k2026.simulation.single_arm_pilot',
          '--spec',str(a.spec),'--output',str(a.output),'--worker']
    child=subprocess.Popen(argv,env=env,cwd=ROOT)
    from workbench.jobs.benchmarks import atomic_json,process_start
    atomic_json(directory/'single-arm-process.json',dict(pid=child.pid,start_ticks=process_start(child.pid),
        gpu=spec['gpu'],gpu_uuid=spec['simulation_gpu_uuid'],started_unix=time.time()))
    try:
        code=child.wait(timeout=1200)
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill();child.wait()
    return 0 if code==0 and a.output.is_file() and json.loads(a.output.read_text()).get('valid') is True else 1


if __name__=='__main__':sys.exit(main())
