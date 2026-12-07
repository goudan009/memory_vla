"""Bounded TRAIN8000 takeover, engineering feasibility only; never official Q."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT/'Output/B1k2026/engineering/behavior-diagnostics'
MODE = 'behavior_policy_takeover'
CERT_SHA = '299ffd7bc58bfd7105e56b60fe6ff52d4e0a42e4924ca011d12da2b8087e426e'
SNAP_SHA = 'ad551385823c4331aa9758992dd5edfd3c0b93a6d1a1c3b770b5f44915c894c9'
REPORT_SHA = '79ae3fb1d87f442be08ff106fa0352ee7a526a3fbd3f713d54e1b2106f3c2ee4'
MODELS = {
    'train02120k': ('v00/train021', '467be1717142b4b468fe85065c1146022a6c839565f74e5f222e34deeb93c6a2'),
    'train00120k': ('v01/train001', '925ffae399e3e129a3485d18ad9b5fe5f3bd58f96fe7a23c3016d3b7851bd1da'),
}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def certificate():
    path=EVIDENCE/'certified-pregrasp-entry-v107.json'
    if sha(path)!=CERT_SHA: raise ValueError('fixed v107 certificate changed')
    cert=json.loads(path.read_text());entry=cert['entry']
    if (cert['certified'] is not True or entry['state_sha256']!=SNAP_SHA or
            sha(cert['snapshot_path'])!=SNAP_SHA or sha(cert['native_report'])!=REPORT_SHA or
            entry['source']['source_episode_id']!=8000 or entry['source']['start_action_index']!=2012):
        raise ValueError('only certified train8000 frame2012 allowed')
    native=json.loads(Path(cert['native_report']).read_text())
    if not native['passed'] or native['errors'] or native['verification']!=entry['verification']:
        raise ValueError('successful original remainder proof required')
    return cert


def validate_request(request):
    if (set(request)!={'kind','mode','gpu','model','seed','max_steps','port'} or
            request['kind']!='b1k2026_stage_restore' or request['mode']!=MODE or
            type(request['gpu']) is not int or request['gpu']!=0 or
            request['model'] not in MODELS or type(request['seed']) is not int or request['seed']!=42 or
            type(request['max_steps']) is not int or request['max_steps']!=60 or
            type(request['port']) is not int or request['port']!=5586):
        raise ValueError('fixed train8000 paired takeover scope required')
    return request


def service(model):
    with urlopen('http://127.0.0.1:8765/api/inference/jobs?device=a100&benchmark=b1k2026',timeout=90) as response:
        rows=json.load(response)['jobs']
    path,weight_sha=MODELS[model]
    expected='/nvme3/projects/memory_vla/Output/B1k2026/v0/'+path+'/step020000/checkpoint'
    matches=[r for r in rows if r['state']=='ready' and r['port']==5586]
    if len(matches)!=1: raise ValueError('one ready registered A100:5586 service required')
    job=matches[0];s=job['serve_spec']
    if (job['checkpoint']!=expected or job['checkpoint_sha256']!=weight_sha or
            s['gpu_index']!=3 or s['host']!='172.28.62.17' or not job.get('start_ticks') or
            s['task_name']!='make_microwave_popcorn' or s.get('residual_diagnostic') is not None or
            s.get('spatial_diagnostics') or s['control_mode']!='temporal_ensemble'):
        raise ValueError('registered original-model GPU3 service identity mismatch')
    return {k:v for k,v in job.items() if k!='log_tail'}


def prepare(manager,request):
    validate_request(request)
    if request['model']=='train00120k':
        positives=[]
        for path in (manager.root/'outputs/benchmarks/web').glob('*/takeover.json'):
            prior=json.loads(path.read_text());bound=prior.get('spec',{})
            if (bound.get('plan')=='v108' and bound.get('certificate_sha256')==CERT_SHA and
                    bound.get('model')=='train02120k' and prior.get('valid') is True and
                    prior.get('original_control',{}).get('success') is True and
                    prior.get('trace_sha256')==sha(path.with_suffix('.jsonl'))):
                positives.append(path)
        if len(positives)!=1:
            raise ValueError('one bound successful original control and first-model receipt required; failed control blocks pair')
    cert=certificate();policy=service(request['model'])
    from workbench.jobs.benchmarks import local_gpus
    from .restore_workbench import SOURCES
    from .behavior_capture import asset_identity
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
    native=B1K2026EvaluationMixin._v12_config()
    gpu=next(g for g in local_gpus() if g['index']==0)
    device_rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True,timeout=10)
    uuid=next(row.split(',')[1].strip() for row in device_rows.splitlines() if row.split(',')[0].strip()=='0')
    consumers=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name',
        '--format=csv,noheader'],text=True,timeout=10)
    if any(row.split(',')[0].strip()==uuid for row in consumers.splitlines()):
        raise ValueError('GPU0 already has a compute consumer; do not claim idle ownership')
    files=list(dict.fromkeys(SOURCES+[
        'benchmarks/b1k2026/simulation/behavior_takeover.py',
        'benchmarks/b1k2026/simulation/behavior_capture.py',
        'benchmarks/b1k2026/evaluation/behavior_diagnostics.py',
        'benchmarks/b1k2026/evaluation/isaac_stage_backend.py']))
    spec=dict(request,policy=policy,certificate_sha256=CERT_SHA,assets=asset_identity(),
        source_sha256={f:sha(manager.root/f) for f in files},
        behavior_root=str(native['behavior_root']),python=str(native['behavior_python']),
        plan='v108',simulation_gpu_uuid=uuid,compute_consumers_before_start=[],source_episode_id=8000,split='train',start_action_index=2012,
        snapshot_sha256=SNAP_SHA,official_score=False,generalization=False,
        original_control=request['model']=='train02120k',
        inference_rng_seed=None,inference_rng_limitation='existing service does not expose RNG seed; seed42 binds simulation, not shared flow noise')
    return dict(config=dict(request,category='engineering_test',notes='8000认证抓前单态短程接管可行性，非正式成绩'),
        title='Behavior · train8000 certified short takeover',gpu=gpu,ready=gpu['free_mb']>=16000,
        required_free_mb=16000,source_files=files,
        stages=[dict(name='Certified train8000 short policy takeover',
            argv=['python3','-m','benchmarks.b1k2026.simulation.behavior_takeover',
                  '--spec','{run}/takeover-spec.json','--output','{run}/takeover.json'],
            report='takeover.json',spec=spec,spec_file='takeover-spec.json')])


def policy_observation(observation):
    """Reject extra fields before network call; physical truth is log-only."""
    import numpy as np
    allowed=lambda k: k=='task_id' or k.endswith(('::rgb','::proprio','::cam_rel_poses'))
    if not observation or any(not allowed(k) for k in observation):
        raise ValueError('unexpected/privileged policy input')
    rgb=[v for k,v in observation.items() if k.endswith('::rgb')]
    proprio=[v for k,v in observation.items() if k.endswith('::proprio')]
    if len(rgb)!=3 or len(proprio)!=1 or tuple(proprio[0].shape)!=(1,61):
        raise ValueError('expected actual three RGB cameras and batched61d proprio')
    signatures={}
    for k,v in observation.items():
        a=v.detach().cpu().contiguous().numpy()
        if not np.isfinite(a).all(): raise ValueError('nonfinite policy observation')
        # Pinned VisionSensor declares HxWx4 UINT8 for "rgb". The original
        # B1K wrapper and video writer take [..., :3] themselves. Accept the
        # native RGBA buffer unchanged, as well as already RGB observations.
        if k.endswith('::rgb') and (a.ndim!=4 or a.shape[0]!=1 or a.shape[-1] not in (3,4) or a.dtype!=np.uint8):
            raise ValueError('actual uint8 RGB buffer required')
        signatures[k]=dict(shape=list(a.shape),dtype=str(a.dtype),sha256=hashlib.sha256(a.tobytes()).hexdigest())
    return signatures


def worker(spec,output):
    from benchmarks.b1k2026.evaluation.evaluator import preload_cffi,preload_numba,preload_transport,configure_simulation_app
    preload_cffi();preload_numba();preload_transport();configure_simulation_app(output.parent)
    import numpy as np
    import omnigibson as og
    from omegaconf import OmegaConf
    from omnigibson.eval.evaluator import BatchedEvaluator
    from omnigibson.eval.utils.eval_utils import seed_everything
    from omnigibson.eval.utils.obs_utils import create_video_writer
    from benchmarks.b1k2026.evaluation.isaac_stage_backend import IsaacStageBackend
    from benchmarks.b1k2026.evaluation.task40_predicates import Task40Predicates
    from .stage_scene import load_raw_scene
    from .stage_states import action_digest
    from .official_stage_store import OfficialSceneStore
    from .semantic_trace import physical_observation
    from .behavior_capture import measure
    from workbench.jobs.benchmarks import atomic_json
    cert=certificate();entry=cert['entry'];source=entry['source'];s=spec['policy']['serve_spec']
    report=dict(passed=False,valid=False,success=None,spec=spec,errors=[],samples=[],
        semantics='training-set single-state engineering feasibility; NOT generalization or official score',
        physical_tcp=None,tcp_gap='measured collision-support grasp center, not factory TCP/contact point',
        action_semantics='actual post-temporal-ensemble action, not predicted chunk')
    atomic_json(output,report)
    trace=output.with_suffix('.jsonl').open('x')
    tick=0;phase='initialize'
    def event(event,**data):
        nonlocal tick
        if event=='step':tick+=1
        row=dict(event=event,phase=phase,control_tick=tick,elapsed_control_seconds=tick/30,
            monotonic_s=time.monotonic(),**data)
        if event in ('step','restored'):
            physical=physical_observation(env,tick);m=measure(env,robot)
            physical.update({k:m[k] for k in ('grasp_frames','physical_contacts','joint_mapping')})
            row.update(physical_state=physical,gaps=m['gaps'])
            report['samples'].append(row)
            atomic_json(output,report)
        trace.write(json.dumps(row,allow_nan=False)+'\n');trace.flush()
        if event in ('restored','model_action','step'):print(json.dumps({k:row[k] for k in ('event','phase','control_tick')},allow_nan=False),flush=True)
    try:
        seed_everything(spec['seed'])
        env,robot,identity,actions,roles=load_raw_scene(source,spec['behavior_root'],
            entry['identity']['registry_sha256'],entry['identity']['behavior_revision'])
        if identity!=entry['identity'] or action_digest(actions)!=source['source_action_sha256']:
            raise ValueError('certified scene/action/controller changed')
        dt=dict(control=og.sim.get_sim_step_dt(),physics=og.sim.get_physics_dt(),render=og.sim.get_rendering_dt())
        if any(abs(dt[k]-v)>1e-9 for k,v in [('control',1/30),('physics',1/120),('render',1/30)]):
            raise ValueError('actual control/physics/render frequency mismatch')
        report.update(runtime_dt=dt,identity=identity)
        store=OfficialSceneStore(Path(cert['snapshot_path']).parent,og.sim,env,robot,identity)
        goals={'goal:train':dict(stage_id=source['stage_id'])}
        prompt=s['language']['text_prompt']
        cfg=OmegaConf.create(dict(num_envs=1,env_wrapper={},policy_name='websocket',
            task=dict(name='make_microwave_popcorn'),write_video=True,
            model={'_target_':'omnigibson.eval.policies.WebsocketPolicy','host':s['host'],
                   'port':s['port'],'action_chunk_size':0}))
        class RawEvaluator(BatchedEvaluator):
            def load_env(self,env_wrapper):
                self.robot_name=robot.name;self.robot_eval_config={'camera_sensor_names':roles};return env
            def _apply_robot_eval_settings(self):return None
            def load_metrics(self,env_accessor):return []
            def __exit__(self,exc_type,exc_value,exc_tb):
                # The upstream context manager calls app.close()/exit before
                # our outer except/finally can persist the terminal receipt.
                # Keep shutdown at the worker's final line, after durable I/O.
                for current in self.instance_eval_states:
                    self._set_video_writer(current,None)
                return False
        with RawEvaluator(cfg) as evaluator:
            state=evaluator.instance_eval_states[0];state.instance_id=8000;state.active=True
            backend=IsaacStageBackend(evaluator,store,{entry['state_ref']:entry},
                Task40Predicates(env.scene,robot,goals),task_prompt=prompt,render=og.sim.render,record_event=event)
            def restore(label):
                nonlocal phase,tick
                phase=label;tick=0;seed_everything(spec['seed'])
                backend.restore(entry['state_ref'])
                if not backend.precondition(dict(stage_id=source['stage_id'],goal_ref='goal:train')) or backend.goal('goal:train'):
                    raise ValueError('original precondition/goal mismatch at restored boundary')
            def goal_hold():return backend.goal('goal:train')
            if spec['original_control']:
                restore('original_control');hold=0;positive=False
                evaluator._set_video_writer(state,create_video_writer(fpath=str(output.with_name('original-control.mp4')),resolution=(448,672),rate=30))
                for action in actions[2012:2027]:
                    done=backend.step(action);hold=hold+1 if goal_hold() else 0
                    if hold>=3:positive=True;break
                    if done:break
                evaluator._set_video_writer(state,None)
                report['original_control']=dict(success=positive,steps=tick,goal_hold=hold)
                atomic_json(output,report)
                if not positive:raise ValueError('original15step positive control failed; policy disabled')
            restore('policy');backend.reset_policy(prompt)
            report['server_metadata']=evaluator.policy.policy.get_server_metadata()
            evaluator._set_video_writer(state,create_video_writer(fpath=str(output.with_suffix('.mp4')),resolution=(448,672),rate=30))
            hold=0;success=False;terminated=False
            for _ in range(spec['max_steps']):
                current=backend.observe();signature=policy_observation(current)
                event('policy_observation',signature=signature,
                    proprio={k:v.detach().cpu().tolist() for k,v in current.items() if k.endswith('::proprio')})
                if tick==0:
                    np.savez_compressed(output.with_name('first-policy-observation.npz'),
                        **{k:v.detach().cpu().numpy() for k,v in current.items()})
                action=backend.infer_chunk(current,prompt)[0]
                terminated=backend.step(action);hold=hold+1 if goal_hold() else 0
                if hold>=3:success=True;break
                if terminated:break
            evaluator._set_video_writer(state,None)
            report.update(passed=True,valid=True,success=success,policy_steps=tick,goal_hold=hold,
                terminated=terminated,stop_reason='goal_hold3' if success else 'environment_done' if terminated else 'budget60')
    except Exception as exc:
        import traceback
        report['errors'].append(dict(error=str(exc),traceback=traceback.format_exc()))
    finally:
        event('terminal',valid=report['valid'],success=report['success'])
        trace.close();report['trace_sha256']=sha(output.with_suffix('.jsonl'))
        if output.with_suffix('.mp4').exists():report['video_sha256']=sha(output.with_suffix('.mp4'))
        atomic_json(output,report)
    og.shutdown(due_to_signal=True)
    return 0 if report['valid'] else 1


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--worker',action='store_true')
    a=p.parse_args();spec=json.loads(a.spec.read_text())
    validate_request({k:spec[k] for k in ('kind','mode','gpu','model','seed','max_steps','port')})
    certificate()
    for name,digest in spec['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('takeover source changed: '+name)
    if service(spec['model'])!=spec['policy']:raise ValueError('registered policy process changed')
    from .behavior_capture import asset_identity
    if asset_identity()!=spec['assets']:raise ValueError('takeover assets changed')
    if a.worker:return worker(spec,a.output)
    # Same registered host-worker environment preparation as behavior_acceptance.
    from .environment import prepare_isolated_isaac_apps
    behavior=Path(spec['behavior_root'])
    env=dict(os.environ,OMNIGIBSON_DATA_PATH='/nvme3/datasets/b1k2026-assets/data',
        OMNIGIBSON_NO_OMNI_LOGS='True',CUDA_VISIBLE_DEVICES='0')
    env['PYTHONPATH']=os.pathsep.join([str(Path(spec['python']).parent.parent/'lib/python3.11/site-packages'),
        str(behavior/'OmniGibson'),str(behavior),str(behavior/'bddl3'),str(behavior/'joylo'),
        str(ROOT/'evaluation/V_1_2/runtime_compat'),'/nvme3/projects/GR00T/lerobot-b1k-py311/src',
        '/nvme3/envs/b1k2025-policy/lib/python3.11/site-packages',
        '/nvme3/projects/SERF-VLA/venvs/serf-official-clean/lib/python3.11/site-packages',str(ROOT)])
    prepare_isolated_isaac_apps(behavior,env)
    result=subprocess.run([spec['python'],'-u','-m','benchmarks.b1k2026.simulation.behavior_takeover',
        '--spec',str(a.spec),'--output',str(a.output),'--worker'],env=env,cwd=ROOT,timeout=1200)
    # Isaac shutdown may exit0 despite errors; the durable report owns validity.
    return 0 if result.returncode==0 and a.output.is_file() and json.loads(a.output.read_text()).get('valid') is True else 1


if __name__=='__main__':sys.exit(main())
