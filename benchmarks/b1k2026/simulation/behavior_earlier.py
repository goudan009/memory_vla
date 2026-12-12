"""v109 bounded earlier TRAIN8000 positive control, through BenchmarkManager."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .behavior_takeover import ROOT, EVIDENCE, sha, policy_observation

MODE = 'behavior_earlier_positive'
PROOF = ROOT/'outputs/benchmarks/web/20261207-000746-88f7db47'
SNAP_SHA = 'b33405b38ab6819e2c2e0e2004c977cb132f166207be9027cab1d9a4e8ba0903'


def certificate():
    """Reconstruct the entry only from existing successful native evidence."""
    native=json.loads((PROOF/'native-8000.json').read_text())
    readback=json.loads((PROOF/'train-8000.json').read_text())
    if (not native['passed'] or not native['restore_verified'] or native['errors'] or
            sha(PROOF/'train-8000.json')!=native['readback_sha256'] or
            native['verification']['replayed_actions']!=295 or
            native['verification']['hold_steps']!=3 or not native['verification']['remainder_success'] or
            readback['candidate']['sha256']!=SNAP_SHA or
            sha(PROOF/'native-snapshots'/(SNAP_SHA+'.scene.json'))!=SNAP_SHA):
        raise ValueError('fixed earlier295step certificate changed')
    registry=json.loads((ROOT/'outputs/b1k2026_stage_registry/task040.json').read_text())
    ep=next(e for e in registry['episodes'] if e['source_episode_id']==8000)
    row=native['source'];occ=row['occurrence'];candidate=readback['candidate']
    if (row!=readback['source'] or row['episode']!=8000 or row['split']!='train' or
            (occ['start'],occ['end'])!=(1740,2146) or ep['raw_hdf5']!=row['raw'] or
            sha(row['raw']['path'])!=row['raw']['sha256']):
        raise ValueError('earlier training source changed')
    source=dict(source_episode_id=8000,raw_episode_id=ep['raw_episode_id'],
        task_instance_id=ep['task_instance_id'],raw_path=row['raw']['path'],raw_sha256=row['raw']['sha256'],
        raw_group=row['raw']['group'],stage_id=occ['stage_id'],occurrence_id=occ['occurrence_id'],
        start_action_index=1740,end_action_index_exclusive=2146,source_action_length=ep['length'],
        source_action_sha256=native['source_action_sha256'])
    entry=dict(state_ref='native-state:'+SNAP_SHA,state_sha256=SNAP_SHA,
        snapshot_format='native-scene-json-v1',identity=native['identity'],source=source,
        bindings=candidate['bindings'],pose_inventory=candidate['pose_inventory'],truth=candidate['truth'],
        restore_verified=True,verification=native['verification'])
    return dict(entry=entry,snapshot_path=str(PROOF/'native-snapshots'/(SNAP_SHA+'.scene.json')),
        native_report=str(PROOF/'native-8000.json'),native_report_sha256=sha(PROOF/'native-8000.json'),
        readback_sha256=sha(PROOF/'train-8000.json'))


LABEL_PHASES = ('label_replay_all', 'label_replay_static')


def validate_request(request):
    phase = request.get('phase', 'original_control')
    expected = {'kind','mode','gpu','seed','max_steps'}
    if phase in LABEL_PHASES:
        expected.add('phase')
    if (set(request)!=expected or
            request['kind']!='b1k2026_stage_restore' or request['mode']!=MODE or
            type(request['gpu']) is not int or request['gpu'] not in ((0,1) if phase in LABEL_PHASES else (0,)) or
            type(request['seed']) is not int or request['seed']!=42 or
            type(request['max_steps']) is not int or request['max_steps']!=295):
        raise ValueError('fixed earlier train8000 original295step positive only')


def prepare(manager,request):
    validate_request(request)
    cert=certificate()
    phase=request.get('phase','original_control')
    from .restore_workbench import SOURCES
    from .behavior_capture import asset_identity
    from workbench.jobs.benchmarks import local_gpus
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
    native=B1K2026EvaluationMixin._v12_config()
    gpu=next(g for g in local_gpus() if g['index']==request['gpu'])
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True,timeout=10)
    uuid=next(r.split(',')[1].strip() for r in rows.splitlines() if r.split(',')[0].strip()==str(request['gpu']))
    consumers=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],text=True,timeout=10)
    if any(r.split(',')[0].strip()==uuid for r in consumers.splitlines()):
        raise ValueError('selected GPU has existing compute consumer')
    files=list(dict.fromkeys(SOURCES+['benchmarks/b1k2026/simulation/behavior_earlier.py',
        'benchmarks/b1k2026/simulation/behavior_takeover.py','benchmarks/b1k2026/simulation/behavior_capture.py']))
    if phase in LABEL_PHASES:
        files.extend(['benchmarks/b1k2026/diagnostics/offline_workbench.py',
                      'benchmarks/b1k2026/data/audit.py'])
    spec=dict(request,certificate=cert,plan='v109',model='original-demonstration',
        policy=None,inference_rng_seed=None,source_episode_id=8000,split='train',start_action_index=1740,
        snapshot_sha256=SNAP_SHA,official_score=False,generalization=False,simulation_gpu_uuid=uuid,
        source_sha256={f:sha(manager.root/f) for f in files},assets=asset_identity(),
        behavior_root=str(native['behavior_root']),python=str(native['behavior_python']))
    if phase in LABEL_PHASES:
        from benchmarks.b1k2026.diagnostics.offline_workbench import dataset_view, digest
        _, manifest, _ = dataset_view(dict(dataset_id='task40_native',split='train',episode=8000))
        spec['dataset_manifest_sha256']=digest(manifest)
        spec['model']='none-label-replay'
    return dict(config=dict(request,category='engineering_test',notes='8000较早起点295步标签物理回放，非正式成绩' if phase in LABEL_PHASES else '8000较早起点原动作295步有界正控，非正式成绩'),
        title='Behavior · earlier train8000 '+phase,gpu=gpu,ready=gpu['free_mb']>=16000,
        required_free_mb=16000,source_files=files,stages=[dict(name='Earlier '+phase,
            argv=['python3','-m','benchmarks.b1k2026.simulation.behavior_earlier',
                '--spec','{run}/earlier-spec.json','--output','{run}/earlier.json'],
            report='earlier.json',spec=spec,spec_file='earlier-spec.json')])


def candidate_actions(q, a, phase, start=1740, count=295):
    """Offline label replay only. q[t+1] is the post-action state hypothesis.
    Static correction is restricted to left arm: preserve every other command.
    Both measured and commanded trajectories must be locally stationary.
    """
    import numpy as np
    if phase not in LABEL_PHASES or q.ndim!=2 or q.shape[1]!=61 or a.shape!=(len(q),23):
        raise ValueError('invalid label candidate layout')
    if start<0 or start+count+15>=len(q) or not np.isfinite(q).all() or not np.isfinite(a).all():
        raise ValueError('invalid label candidate bounds')
    groups=((53,3,4),(3,7,7),(28,15,7))
    result=a[start:start+count].copy()
    masks={}
    for s,p,d in groups:
        future=q[start+1:start+count+1,s:s+d]
        original=result[:,p:p+d].copy()
        if phase=='label_replay_all':
            mask=np.ones_like(original,dtype=bool)
        elif p==7:
            # 16-frame forward window including next measured state; no
            # correction on visibly moving or large-error joints.
            qw=np.lib.stride_tricks.sliding_window_view(q[start:start+count+16,s:s+d],17,axis=0)
            aw=np.lib.stride_tricks.sliding_window_view(a[start:start+count+15,p:p+d],16,axis=0)
            mask=(np.ptp(qw,axis=-1)<=np.deg2rad(.1)) & (np.ptp(aw,axis=-1)<=np.deg2rad(.1)) & (np.abs(future-original)<=np.deg2rad(.5))
        else:
            mask=np.zeros_like(original,dtype=bool)
        result[:,p:p+d]=np.where(mask,future,original)
        masks[str(p)]=dict(replaced_per_joint=mask.sum(axis=0).tolist(),
                          max_change_deg=float(np.max(np.abs(np.rad2deg(result[:,p:p+d]-original)))))
    return result,masks


def load_candidate(spec, actions):
    import numpy as np
    import pyarrow.parquet as pq
    from benchmarks.b1k2026.diagnostics.offline_workbench import dataset_view,digest
    from benchmarks.b1k2026.data.audit import episode_rows
    view,manifest,info=dataset_view(dict(dataset_id='task40_native',split='train',episode=8000))
    if digest(manifest)!=spec['dataset_manifest_sha256']:
        raise ValueError('dataset manifest changed')
    ep=next(e for e in episode_rows(view) if e['episode_index']==8000)
    meta=json.loads((view/'meta/info.json').read_text())
    rel=meta['data_path'].format(chunk_index=ep['data/chunk_index'],file_index=ep['data/file_index'])
    path=(view/rel).resolve(strict=True)
    if not path.is_relative_to(view) or digest(path)!=info['files'].get(rel):
        raise ValueError('parquet identity mismatch')
    t=pq.read_table(path,columns=['frame_index','task_index','observation.state','action'],
                    filters=[('episode_index','=',8000)])
    q=np.asarray(t['observation.state'].to_pylist(),dtype=np.float64)
    a=np.asarray(t['action'].to_pylist(),dtype=np.float64)
    if t['frame_index'].to_pylist()!=list(range(len(t))) or set(t['task_index'].to_pylist())!={40} or len(a)!=len(actions):
        raise ValueError('dataset frame/action alignment mismatch')
    raw=actions.detach().cpu().numpy() if hasattr(actions,'detach') else np.asarray(actions)
    ids=list(range(3,14))+list(range(15,22))
    maxdiff=float(np.max(np.abs(a[1740:2050,ids]-raw[1740:2050,ids])))
    if maxdiff>1e-5:
        raise ValueError('joint command mismatch with certified original: '+str(maxdiff))
    candidate,stats=candidate_actions(q,a,spec['phase'])
    # Keep original non-joint control channels bit-for-bit.
    result=raw[1740:2035].copy()
    result[:,ids]=candidate[:,ids]
    return result,dict(phase=spec['phase'],source_parquet_sha256=digest(path),
        max_original_joint_diff_rad=maxdiff,groups=stats,
        semantics='future measured q[t+1] as candidate target; temporal alignment hypothesis; no original data modified')


def worker(spec,output):
    from benchmarks.b1k2026.evaluation.evaluator import preload_cffi,preload_numba,preload_transport,configure_simulation_app
    preload_cffi();preload_numba();preload_transport();configure_simulation_app(output.parent)
    import numpy as np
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
    from benchmarks.b1k2026.evaluation.task40_predicates import Task40Predicates
    from workbench.jobs.benchmarks import atomic_json
    cert=certificate();entry=cert['entry'];source=entry['source'];tick=0;evaluator=None
    phase=spec.get('phase','original_control')
    report=dict(passed=False,valid=False,success=None,spec=spec,errors=[],samples=[],
        semantics='earlier1740 training-set single-state original-action control; not near-grasp15, generalization or score',
        physical_tcp=None,action_semantics='original recorded demonstration action, not policy')
    atomic_json(output,report)
    trace=output.with_suffix('.jsonl').open('x')
    def event(name,**data):
        row=dict(event=name,phase=phase,control_tick=tick,
            elapsed_control_seconds=tick/30,monotonic_s=time.monotonic(),**data)
        if name in ('restored','step'):
            physical=physical_observation(env,1740+tick);m=measure(env,robot)
            physical.update({k:m[k] for k in ('grasp_frames','physical_contacts','joint_mapping')})
            row.update(physical_state=physical,gaps=m['gaps']);report['samples'].append(row)
            atomic_json(output,report)
        trace.write(json.dumps(row,allow_nan=False)+'\n');trace.flush()
        if name in ('restored','step','terminal'):print(json.dumps(dict(event=name,control_tick=tick)),flush=True)
    try:
        seed_everything(42)
        env,robot,identity,actions,roles=load_raw_scene(source,spec['behavior_root'],entry['identity']['registry_sha256'],entry['identity']['behavior_revision'])
        if identity!=entry['identity'] or action_digest(actions)!=source['source_action_sha256']:
            raise ValueError('original scene/controller/action identity mismatch')
        dt=dict(control=og.sim.get_sim_step_dt(),physics=og.sim.get_physics_dt(),render=og.sim.get_rendering_dt())
        if any(abs(dt[k]-v)>1e-9 for k,v in [('control',1/30),('physics',1/120),('render',1/30)]):
            raise ValueError('native30/120/30Hz changed')
        report.update(runtime_dt=dt,identity=identity,source_action_sha256=action_digest(actions),worker_pid=os.getpid())
        # Reuse official observation/video methods, without constructing policy,
        # changing robot settings, env.reset, or evaluator _apply_actions.
        cfg=OmegaConf.create(dict(num_envs=1,env_wrapper={},task=dict(name='make_microwave_popcorn')))
        class RawObservation(BatchedEvaluator):
            def load_env(self,env_wrapper):
                self.robot_name=robot.name;self.robot_eval_config={'camera_sensor_names':roles};return env
            def _apply_robot_eval_settings(self):return None
            def load_metrics(self,accessor):return []
            def load_policy(self):return None
        evaluator=RawObservation(cfg);state=evaluator.instance_eval_states[0];state.active=True;state.instance_id=8000
        store=OfficialSceneStore(Path(cert['snapshot_path']).parent,og.sim,env,robot,identity)
        receipt=store.restore(entry)
        report['restore_receipt']=receipt
        atomic_json(output,report)
        goals={'goal:train':dict(stage_id=source['stage_id'])}
        predicates=Task40Predicates(env.scene,robot,goals)
        if not predicates.precondition(dict(stage_id=source['stage_id'],goal_ref='goal:train')) or predicates.goal('goal:train'):
            raise ValueError('original initial precondition/goal mismatch')
        for _ in range(3):og.sim.render()
        obs,_=env.get_obs();state.obs=evaluator._preprocess_obs(obs[0],state)
        np.savez_compressed(output.with_name('first-original-observation.npz'),**{k:v.detach().cpu().numpy() for k,v in evaluator._batch_obs().items()})
        signatures=policy_observation(evaluator._batch_obs())
        event('restored',receipt=receipt,observation_signatures=signatures,render_only_refresh=3)
        evaluator._set_video_writer(state,create_video_writer(fpath=str(output.with_suffix('.mp4')),resolution=(448,672),rate=30))
        hold=0;success=False;done=False
        # Compare candidate labels against the identical certified original replay.
        replay=actions[1740:2035]
        if phase in LABEL_PHASES:
            import torch
            candidate,stats=load_candidate(spec,actions)
            replay=torch.as_tensor(candidate,dtype=actions[1740].dtype,device=actions[1740].device)
            lo,hi=robot.control_limits['position']
            for group in ('trunk','arm_left','arm_right'):
                idx=robot.controller_action_idx[group];j=robot.controller_joint_idx[group]
                if (replay[:,idx]<lo[j]-1e-6).any() or (replay[:,idx]>hi[j]+1e-6).any():
                    raise ValueError('candidate out of joint range: '+group)
            report['label_replay']=stats
            report['action_semantics']=stats['semantics']
            print('LABEL_REPLAY_CANDIDATE '+json.dumps(stats,allow_nan=False),flush=True)
        for action in replay:
            obs,_,terminated,truncated,_=env.step(action)
            tick+=1
            state.obs=evaluator._preprocess_obs(obs[0],state);evaluator._write_video(state)
            done=bool(terminated[0] or truncated[0]);goal=predicates.goal('goal:train');hold=hold+1 if goal else 0
            event('step',action=action.detach().cpu().tolist(),source_action_index=1740+tick-1,goal=goal,goal_hold=hold,terminated=bool(terminated[0]),truncated=bool(truncated[0]))
            if hold>=3:success=True;break
            if done:break
        if phase in LABEL_PHASES:
            summary=dict(phase=phase,success=success,steps=tick,goal_hold=hold,**{'label_stats':report['label_replay']})
            report['label_replay_result']=summary
            print('LABEL_REPLAY_RESULT '+json.dumps(summary,allow_nan=False),flush=True)
        else:
            report['original_control']=dict(success=success,steps=tick,goal_hold=hold)
        report.update(passed=success if phase=='original_control' else True,valid=True,success=success,
            restore_receipt=receipt,stop_reason='goal_hold3' if success else 'environment_done' if done else 'budget295',
            actual_control_actions=tick,physics_steps_per_control=4,physics_steps_from_dt=tick*4,
            physics_step_count_semantics='derived from validated runtime dt and original native env.step; not a hardware counter')
    except Exception as exc:
        import traceback
        report['errors'].append(dict(error=str(exc),traceback=traceback.format_exc()))
    finally:
        if evaluator is not None:evaluator._set_video_writer(evaluator.instance_eval_states[0],None)
        event('terminal',valid=report['valid'],success=report['success']);trace.close()
        report['trace_sha256']=sha(output.with_suffix('.jsonl'))
        if output.with_suffix('.mp4').exists():report['video_sha256']=sha(output.with_suffix('.mp4'))
        atomic_json(output,report)
    og.shutdown(due_to_signal=True)
    return 0 if report['passed'] else 1


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--worker',action='store_true')
    a=p.parse_args();spec=json.loads(a.spec.read_text())
    validate_request({k:spec[k] for k in ('kind','mode','gpu','seed','max_steps','phase') if k in spec})
    if certificate()!=spec['certificate']:raise ValueError('certificate changed after preview')
    for f,digest in spec['source_sha256'].items():
        if sha(ROOT/f)!=digest:raise ValueError('source changed: '+f)
    from .behavior_capture import asset_identity
    if asset_identity()!=spec['assets']:raise ValueError('assets changed')
    if a.worker:return worker(spec,a.output)
    from .environment import prepare_isolated_isaac_apps
    behavior=Path(spec['behavior_root'])
    env=dict(os.environ,OMNIGIBSON_DATA_PATH='/nvme3/datasets/b1k2026-assets/data',OMNIGIBSON_NO_OMNI_LOGS='True',CUDA_VISIBLE_DEVICES=str(spec['gpu']))
    env['PYTHONPATH']=os.pathsep.join([str(Path(spec['python']).parent.parent/'lib/python3.11/site-packages'),
        str(behavior/'OmniGibson'),str(behavior),str(behavior/'bddl3'),str(behavior/'joylo'),str(ROOT/'evaluation/V_1_2/runtime_compat'),
        '/nvme3/projects/GR00T/lerobot-b1k-py311/src','/nvme3/envs/b1k2025-policy/lib/python3.11/site-packages',
        '/nvme3/projects/SERF-VLA/venvs/serf-official-clean/lib/python3.11/site-packages',str(ROOT)])
    prepare_isolated_isaac_apps(behavior,env)
    result=subprocess.run([spec['python'],'-u','-m','benchmarks.b1k2026.simulation.behavior_earlier','--spec',str(a.spec),'--output',str(a.output),'--worker'],env=env,cwd=ROOT,timeout=1200)
    return 0 if result.returncode==0 and a.output.is_file() and json.loads(a.output.read_text()).get('passed') is True else 1


if __name__=='__main__':sys.exit(main())
