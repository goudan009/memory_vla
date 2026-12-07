"""Conditional original-model takeover from v109 earlier train8000 state."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .behavior_earlier import certificate, SNAP_SHA
from .behavior_takeover import ROOT,EVIDENCE,MODELS,sha,service,policy_observation

MODE='behavior_earlier_policy'


def positive_receipt(root):
    matches=[]
    for p in (root/'outputs/benchmarks/web').glob('*/earlier.json'):
        r=json.loads(p.read_text());s=r.get('spec',{})
        if (s.get('plan')=='v109' and s.get('snapshot_sha256')==SNAP_SHA and
                s.get('start_action_index')==1740 and r.get('passed') is True and
                r.get('valid') is True and r.get('success') is True and
                1<=r.get('actual_control_actions',0)<=295 and
                r.get('original_control',{}).get('goal_hold')==3 and
                sha(p.with_suffix('.jsonl'))==r.get('trace_sha256')):
            matches.append(dict(path=str(p),sha256=sha(p),job=p.parent.name))
    if len(matches)!=1:raise ValueError('one actual successful earlier295 positive required')
    return matches[0]


def validate_request(r):
    if (set(r)!={'kind','mode','gpu','model','seed','max_steps','port'} or
            r['kind']!='b1k2026_stage_restore' or r['mode']!=MODE or
            type(r['gpu']) is not int or r['gpu']!=0 or r['model'] not in MODELS or
            type(r['seed']) is not int or r['seed']!=42 or
            type(r['max_steps']) is not int or r['max_steps']!=60 or
            type(r['port']) is not int or r['port']!=5586):
        raise ValueError('fixed earlier8000 paired original-model60tick scope')


def seeded_service(model):
    job=service(model);s=job['serve_spec']
    if type(s.get('behavior_seed')) is not int or s['behavior_seed']!=42:
        raise ValueError('registered actual behavior noise seed42 required')
    return job


def prepare(manager,request):
    validate_request(request)
    positive=positive_receipt(manager.root)
    # Each model once only; failed/partial prior policy runs also consume its
    # authorized attempt. Preview has no output and does not consume a run.
    for p in (manager.root/'outputs/benchmarks/web').glob('*/earlier-policy-spec.json'):
        old=json.loads(p.read_text())
        if old.get('plan')=='v109' and old.get('model')==request['model']:
            raise ValueError('one policy attempt per model already submitted')
    policy=seeded_service(request['model']);cert=certificate()
    from .restore_workbench import SOURCES
    from .behavior_capture import asset_identity
    from workbench.jobs.benchmarks import local_gpus
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
    native=B1K2026EvaluationMixin._v12_config();gpu=next(g for g in local_gpus() if g['index']==0)
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True,timeout=10)
    uuid=next(r.split(',')[1].strip() for r in rows.splitlines() if r.split(',')[0].strip()=='0')
    consumers=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],text=True,timeout=10)
    if any(r.split(',')[0].strip()==uuid for r in consumers.splitlines()):raise ValueError('GPU0 existing compute consumer')
    files=list(dict.fromkeys(SOURCES+['benchmarks/b1k2026/simulation/behavior_earlier.py',
        'benchmarks/b1k2026/simulation/behavior_earlier_policy.py','benchmarks/b1k2026/simulation/behavior_takeover.py',
        'benchmarks/b1k2026/simulation/behavior_capture.py']))
    spec=dict(request,plan='v109',certificate=cert,positive=positive,policy=policy,
        source_sha256={f:sha(manager.root/f) for f in files},assets=asset_identity(),
        behavior_root=str(native['behavior_root']),python=str(native['behavior_python']),
        snapshot_sha256=SNAP_SHA,source_episode_id=8000,split='train',start_action_index=1740,
        inference_rng_seed=42,inference_seed_schedule='42+tick; reset to tick0',
        official_score=False,generalization=False,simulation_gpu_uuid=uuid)
    return dict(config=dict(request,category='engineering_test',notes='8000较早训练内单态60步原模型接管，非泛化成绩'),
        title='Behavior · earlier train8000 paired takeover',gpu=gpu,ready=gpu['free_mb']>=16000,required_free_mb=16000,
        source_files=files,stages=[dict(name='Earlier single-state original-model takeover',
            argv=['python3','-m','benchmarks.b1k2026.simulation.behavior_earlier_policy',
                '--spec','{run}/earlier-policy-spec.json','--output','{run}/earlier-policy.json'],
            spec=spec,spec_file='earlier-policy-spec.json',report='earlier-policy.json')])


def worker(spec,output):
    from benchmarks.b1k2026.evaluation.evaluator import preload_cffi,preload_numba,preload_transport,configure_simulation_app
    preload_cffi();preload_numba();preload_transport();configure_simulation_app(output.parent)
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
    from benchmarks.b1k2026.evaluation.task40_predicates import Task40Predicates
    from workbench.jobs.benchmarks import atomic_json
    entry=spec['certificate']['entry'];source=entry['source'];s=spec['policy']['serve_spec'];tick=0;evaluator=None
    report=dict(passed=False,valid=False,success=None,spec=spec,errors=[],samples=[],
        semantics='earlier1740 TRAIN8000 single-state60tick feasibility; NOT near-grasp15, generalization or official score',
        physical_tcp=None,action_semantics='actual original-model post-temporal-ensemble action')
    trace=output.with_suffix('.jsonl').open('x');atomic_json(output,report)
    def event(name,**data):
        row=dict(event=name,phase='policy',control_tick=tick,elapsed_control_seconds=tick/30,monotonic_s=time.monotonic(),**data)
        if name in ('restored','step'):
            physical=physical_observation(env,1740+tick);m=measure(env,robot)
            physical.update({k:m[k] for k in ('grasp_frames','physical_contacts','joint_mapping')})
            row.update(physical_state=physical,gaps=m['gaps']);report['samples'].append(row);atomic_json(output,report)
        trace.write(json.dumps(row,allow_nan=False)+'\n');trace.flush()
        if name in ('restored','model_action','step','terminal'):print(json.dumps(dict(event=name,control_tick=tick)),flush=True)
    try:
        seed_everything(42)
        env,robot,identity,actions,roles=load_raw_scene(source,spec['behavior_root'],entry['identity']['registry_sha256'],entry['identity']['behavior_revision'])
        if identity!=entry['identity'] or action_digest(actions)!=source['source_action_sha256']:raise ValueError('original identity changed')
        dt=dict(control=og.sim.get_sim_step_dt(),physics=og.sim.get_physics_dt(),render=og.sim.get_rendering_dt())
        if any(abs(dt[k]-v)>1e-9 for k,v in [('control',1/30),('physics',1/120),('render',1/30)]):raise ValueError('native30/120/30Hz changed')
        report.update(runtime_dt=dt,identity=identity,worker_pid=os.getpid())
        cfg=OmegaConf.create(dict(num_envs=1,env_wrapper={},policy_name='websocket',task=dict(name='make_microwave_popcorn'),
            model={'_target_':'omnigibson.eval.policies.WebsocketPolicy','host':s['host'],'port':s['port'],'action_chunk_size':0}))
        class RawPolicy(BatchedEvaluator):
            def load_env(self,env_wrapper):
                self.robot_name=robot.name;self.robot_eval_config={'camera_sensor_names':roles};return env
            def _apply_robot_eval_settings(self):return None
            def load_metrics(self,accessor):return []
        evaluator=RawPolicy(cfg);state=evaluator.instance_eval_states[0];state.active=True;state.instance_id=8000
        store=OfficialSceneStore(Path(spec['certificate']['snapshot_path']).parent,og.sim,env,robot,identity)
        receipt=store.restore(entry);report['restore_receipt']=receipt;atomic_json(output,report)
        predicates=Task40Predicates(env.scene,robot,{'goal:train':dict(stage_id=source['stage_id'])})
        if not predicates.precondition(dict(stage_id=source['stage_id'],goal_ref='goal:train')) or predicates.goal('goal:train'):raise ValueError('original initial truths changed')
        for _ in range(3):og.sim.render()
        obs,_=env.get_obs();state.obs=evaluator._preprocess_obs(obs[0],state)
        event('restored',receipt=receipt,observation_signatures=policy_observation(evaluator._batch_obs()),render_only_refresh=3)
        evaluator.policy.reset()
        report['server_metadata']=evaluator.policy.policy.get_server_metadata()
        metadata=report['server_metadata']
        if (type(metadata.get('behavior_seed')) is not int or metadata['behavior_seed']!=42 or
                metadata.get('behavior_seed_schedule')!='base_seed_plus_control_tick_reset_zero-v1'):
            raise ValueError('actual serving metadata does not bind original paired noise schedule')
        evaluator._set_video_writer(state,create_video_writer(fpath=str(output.with_suffix('.mp4')),resolution=(448,672),rate=30))
        hold=0;success=False;done=False
        for _ in range(60):
            current=evaluator._batch_obs();signature=policy_observation(current)
            if tick==0:
                np.savez_compressed(output.with_name('first-policy-observation.npz'),**{k:v.detach().cpu().numpy() for k,v in current.items()})
                report['first_request_unix']=time.time();atomic_json(output,report)
            event('policy_request',signature=signature)
            action=evaluator.policy.forward(obs=current)
            if action.ndim==1:action=action.unsqueeze(0)
            if tuple(action.shape)!=(1,23) or not torch.isfinite(action).all():raise ValueError('finite original23d policy action required')
            event('model_action',action=action[0].detach().cpu().tolist())
            obs,_,terminated,truncated,_=env.step(action[0]);tick+=1
            state.obs=evaluator._preprocess_obs(obs[0],state);evaluator._write_video(state)
            done=bool(terminated[0] or truncated[0]);goal=predicates.goal('goal:train');hold=hold+1 if goal else 0
            event('step',action=action[0].detach().cpu().tolist(),goal=goal,goal_hold=hold,terminated=bool(terminated[0]),truncated=bool(truncated[0]))
            if hold>=3:success=True;break
            if done:break
        report.update(passed=True,valid=True,success=success,policy_steps=tick,goal_hold=hold,
            stop_reason='goal_hold3' if success else 'environment_done' if done else 'budget60')
    except Exception as exc:
        import traceback
        report['errors'].append(dict(error=str(exc),traceback=traceback.format_exc()))
    finally:
        if evaluator is not None:evaluator._set_video_writer(evaluator.instance_eval_states[0],None)
        event('terminal',valid=report['valid'],success=report['success']);trace.close();report['trace_sha256']=sha(output.with_suffix('.jsonl'))
        if output.with_suffix('.mp4').exists():report['video_sha256']=sha(output.with_suffix('.mp4'))
        atomic_json(output,report)
    og.shutdown(due_to_signal=True)
    return 0 if report['valid'] else 1


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--worker',action='store_true')
    a=p.parse_args();spec=json.loads(a.spec.read_text());validate_request({k:spec[k] for k in ('kind','mode','gpu','model','seed','max_steps','port')})
    if certificate()!=spec['certificate'] or positive_receipt(ROOT)!=spec['positive']:raise ValueError('earlier positive changed')
    if seeded_service(spec['model'])!=spec['policy']:raise ValueError('seeded original service changed')
    for f,digest in spec['source_sha256'].items():
        if sha(ROOT/f)!=digest:raise ValueError('source changed: '+f)
    from .behavior_capture import asset_identity
    if asset_identity()!=spec['assets']:raise ValueError('assets changed')
    if a.worker:return worker(spec,a.output)
    from .environment import prepare_isolated_isaac_apps
    behavior=Path(spec['behavior_root']);env=dict(os.environ,OMNIGIBSON_DATA_PATH='/nvme3/datasets/b1k2026-assets/data',OMNIGIBSON_NO_OMNI_LOGS='True',CUDA_VISIBLE_DEVICES='0')
    env['PYTHONPATH']=os.pathsep.join([str(Path(spec['python']).parent.parent/'lib/python3.11/site-packages'),str(behavior/'OmniGibson'),str(behavior),str(behavior/'bddl3'),str(behavior/'joylo'),str(ROOT/'evaluation/V_1_2/runtime_compat'),'/nvme3/projects/GR00T/lerobot-b1k-py311/src','/nvme3/envs/b1k2025-policy/lib/python3.11/site-packages','/nvme3/projects/SERF-VLA/venvs/serf-official-clean/lib/python3.11/site-packages',str(ROOT)])
    prepare_isolated_isaac_apps(behavior,env)
    result=subprocess.run([spec['python'],'-u','-m','benchmarks.b1k2026.simulation.behavior_earlier_policy','--spec',str(a.spec),'--output',str(a.output),'--worker'],env=env,cwd=ROOT,timeout=1200)
    return 0 if result.returncode==0 and a.output.is_file() and json.loads(a.output.read_text()).get('valid') is True else 1


if __name__=='__main__':sys.exit(main())
