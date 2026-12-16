"""Bounded successful-train playback instrumentation through existing Workbench.

This is engineering recorded-state readback, NOT a policy evaluation or native
30Hz contact-success certification. No test sample is used to build references.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
SOURCE='benchmarks/b1k2026/simulation/behavior_acceptance.py'


def save_observed_candidate(env,robot,frame,path,save,observe):
    """Read derived state BEFORE serializing; get_value refreshes dirty mirrors.

    No physics step, action, pose edit, or frequency change is introduced.
    AABB._dump_state reads VALUES_CPU directly, unlike get_value's lazy refresh.
    """
    truth=observe(env,frame)['truth']
    save(json_paths=[str(path)])
    return truth


def pregrasp_selection(row,actions):
    """Use the already fixed train8000 boundary, never select on a test run."""
    if row['episode']!=8000:
        return None
    from benchmarks.b1k2026.evaluation.behavior_batch import sha
    from .stage_states import action_digest
    path=ROOT/'Output/B1k2026/engineering/behavior-diagnostics/pregrasp-boundary-evidence-v105.json'
    evidence=json.loads(path.read_text())
    native_path=ROOT/evidence['native_report']
    expected='0700c90a3895de5aa4595be529b6b1020ba230ce6e8daf84761e8a8c6a52b889'
    if sha(native_path)!=expected or evidence['native_report_sha256']!=expected:
        raise ValueError('original successful train boundary evidence changed')
    native=json.loads(native_path.read_text())
    if (evidence['source_episode_id']!=8000 or evidence['split']!='train' or
            evidence['candidate_source_frame']!=2012 or native['source']!=row or
            native['passed'] is not True or native['restore_verified'] is not True or
            action_digest(actions)!=native['source_action_sha256']):
        raise ValueError('fixed same-source successful-train boundary required')
    return dict(frame=2012,evidence_path=str(path),evidence_sha256=sha(path),
        original_native_report_sha256=expected,
        semantics='native state after original action2011, before original close action2012; no pose injection')


def train_row(root,episode):
    from benchmarks.b1k2026.evaluation.behavior_batch import sha
    payload=json.loads((root/'outputs/b1k2026_stage_registry/task040.json').read_text())
    ep=next(e for e in payload['episodes'] if e['source_episode_id']==episode)
    if episode not in (8000,8001,8002) or ep['split']!='train':
        raise ValueError('only three prespecified original train demonstrations')
    occ=[o for o in ep['occurrences'] if o['stage_id']=='task040_1967bff4ce71']
    if len(occ)!=1 or sha(ep['raw_hdf5']['path'])!=ep['raw_hdf5']['sha256']:
        raise ValueError('train raw source changed or ambiguous grasp')
    return dict(episode=episode,raw=ep['raw_hdf5'],occurrence=occ[0],split='train')



SHARED_TACTILE_MIN_FREE_MB = 24000

def shared_tactile_gpu(gpu):
    """Explicit opt-in; retain substantial free VRAM and existing job locking."""
    from workbench.jobs.benchmarks import local_gpus
    selected=next((g for g in local_gpus() if g['index']==gpu),None)
    if selected is None or selected['free_mb']<SHARED_TACTILE_MIN_FREE_MB:
        raise ValueError('shared tactile replay requires at least 24000 MiB free VRAM')
    ids=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True,timeout=10)
    uuid=next(r.split(',')[1].strip() for r in ids.splitlines() if r.split(',')[0].strip()==str(gpu))
    return selected,uuid


def prepare_scope_source(manager,request):
    """Use the same readback and native certification for any registered split."""
    from .single_arm_pilot import gpu_available
    from .behavior_capture import asset_identity
    from benchmarks.b1k2026.data.control_scope_sources import source_row,MODE
    from benchmarks.b1k2026.evaluation.behavior_batch import sha
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
    shared = request.get('phase') == 'motion_tactile_shared'
    tactile = shared or request.get('phase') == 'motion_tactile'
    expected = {'kind','mode','gpu','episode','split','seed','notes'} | ({'phase'} if tactile else set())
    if (set(request)!=expected
            or request['kind']!='b1k2026_stage_restore' or request['mode']!=MODE
            or type(request['gpu']) is not int or request['gpu'] not in (0,1)
            or type(request['episode']) is not int
            or request['split'] not in ('train','validation')
            or type(request['seed']) is not int or request['seed']!=42
            or not isinstance(request['notes'],str) or not 1<=len(request['notes'])<=500):
        raise ValueError('invalid registered original source request')
    row=source_row(manager.root,request['episode'],request['split'])
    for path in manager.runs.glob('*/control-source-spec.json'):
        prior=json.loads(path.read_text())
        state=json.loads((path.parent/'state.json').read_text())
        if (prior.get('train')==row and prior.get('seed')==request['seed']
                and bool(prior.get('sensor'))==tactile
                and state.get('status') in ('starting','running','stopping','complete')):
            raise ValueError('source already running or certified; reuse registered result')
    native=B1K2026EvaluationMixin._v12_config()
    gpu,uuid=(shared_tactile_gpu if shared else gpu_available)(request['gpu'])
    min_free=SHARED_TACTILE_MIN_FREE_MB if shared else 16000
    files=[SOURCE,'benchmarks/b1k2026/data/control_scope_sources.py',
        'benchmarks/b1k2026/simulation/behavior_capture.py','benchmarks/b1k2026/simulation/semantic_trace.py',
        'benchmarks/b1k2026/simulation/stage_scene.py','benchmarks/b1k2026/simulation/stage_states.py',
        'benchmarks/b1k2026/simulation/official_stage_store.py','benchmarks/b1k2026/simulation/official_replay.py',
        'benchmarks/b1k2026/evaluation/task40_predicates.py','benchmarks/b1k2026/stages/registry.py',
        'benchmarks/b1k2026/evaluation/behavior_diagnostics.py']
    sensor=None
    if tactile:
        from .tactile_replay import SENSOR_COMMIT
        from benchmarks.b1k2026.evaluation.benchmark_source import pin_source,BRANCH,SENSOR
        sensor,_=pin_source(manager.root,BRANCH,SENSOR_COMMIT,[SENSOR])
        files.extend(['benchmarks/b1k2026/simulation/tactile_replay.py',
                      'benchmarks/b1k2026/simulation/behavior_earlier.py',
                      'benchmarks/b1k2026/simulation/behavior_takeover.py',
                      'benchmarks/b1k2026/evaluation/benchmark_source.py',
                      'benchmarks/b1k2026/evaluation/spatial_truth.py'])
    spec=dict(train=row,source_mode=MODE,seed=request['seed'],gpu=request['gpu'],
        source_sha256={f:sha(manager.root/f) for f in files},assets=asset_identity(),
        simulation_gpu_uuid=uuid,behavior_root=str(native['behavior_root']),python=str(native['behavior_python']))
    if tactile:spec['sensor']=sensor
    if shared:spec['shared_tactile_gpu']=True
    return dict(config=dict(request,category='engineering_test'),title='Data · motion + tactile expert source' if tactile else 'Data · original expert source',
        gpu=gpu,ready=gpu['free_mb']>=min_free,required_free_mb=min_free,source_files=files,
        stages=[dict(name=f"Original source {request['episode']} ({request['split']})",
            argv=['python3','-m','benchmarks.b1k2026.simulation.behavior_acceptance',
                  '--spec','{run}/control-source-spec.json','--output','{run}/source-readback.json'],
            report='source-trace.json',spec=spec,spec_file='control-source-spec.json')])


def write_scope_trace(output,spec,report,trace,result,entry,dest,readback_path):
    """Export only successful, aligned original native transitions for retarget."""
    from benchmarks.b1k2026.evaluation.behavior_batch import sha
    from workbench.jobs.benchmarks import atomic_json
    valid=bool(result and result.get('restore_verified') is True and not report['errors'])
    n=len(trace)-1 if trace else 0
    if valid:
        proof=result['verification']
        valid=(n==proof['replayed_actions'] and n>=3
               and [r['control_tick'] for r in trace]==list(range(n+1))
               and trace[0]['event']=='restored'
               and all(r.get('goal') is True for r in trace[-proof['hold_steps']:]))
    if spec.get('sensor'):
        valid=valid and bool(report.get('motion_tactile'))
    path=output.parent/'source-trace.json'
    trace_path=path.with_suffix('.jsonl')
    with trace_path.open('x') as stream:
        for row in trace+[dict(event='terminal',control_tick=n,success=valid,valid=valid)]:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
    cert=None
    if valid:
        cert=dict(entry=dict(result),snapshot_path=str(dest),native_report=str(output),
                  native_report_sha256=sha(output),readback_sha256=sha(readback_path))
    info=dict(source_episode_id=spec['train']['episode'],split=spec['train']['split'],
              certificate=cert if valid else None,seed=spec['seed'])
    atomic_json(path,dict(schema='control-scope-original-source-v1',spec=info,passed=valid,
        valid=valid,success=valid,actual_control_actions=n,errors=report['errors'],
        original_control=dict(goal_hold=result['verification']['hold_steps'] if valid else 0),
        trace_sha256=sha(trace_path),motion_tactile=report.get('motion_tactile'),training_ready=False))
    return valid


def prepare(manager,request):
    if request.get('mode')=='control_scope_source':
        return prepare_scope_source(manager,request)
    from workbench.jobs.benchmarks import local_gpus
    from benchmarks.b1k2026.evaluation.behavior_batch import sha
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
    from .behavior_capture import asset_identity
    if (set(request)-{'episode'}!={'kind','mode','gpu'} or
            request['kind']!='b1k2026_stage_restore' or request['mode']!='behavior_train_readback' or
            type(request['gpu']) is not int or request['gpu']!=0 or
            type(request.get('episode',8000)) is not int or request.get('episode',8000) not in (8000,8001,8002)):
        raise ValueError('fixed isolated behavior acceptance only')
    native=B1K2026EvaluationMixin._v12_config()
    gpu=next(g for g in local_gpus() if g['index']==0)
    files=[SOURCE,'benchmarks/b1k2026/simulation/behavior_capture.py',
        'benchmarks/b1k2026/simulation/official_replay.py',
        'benchmarks/b1k2026/simulation/semantic_trace.py','benchmarks/b1k2026/evaluation/behavior_diagnostics.py']
    hashes={f:sha(manager.root/f) for f in files}
    stages=[]
    for episode in (request.get('episode',8000),):
        spec=dict(train=train_row(manager.root,episode),gpu=0,source_sha256=hashes,assets=asset_identity(),
            behavior_root=str(native['behavior_root']),python=str(native['behavior_python']))
        stages.append(dict(name=f'Train {episode} recorded grasp readback',
            argv=['python3','-m','benchmarks.b1k2026.simulation.behavior_acceptance','--spec',f'{{run}}/spec-{episode}.json','--output',f'{{run}}/train-{episode}.json'],
            report=f'train-{episode}.json',spec=spec,spec_file=f'spec-{episode}.json'))
    return dict(config=dict(request,category='engineering_test',notes='三条训练示教核实夹爪几何与接触API，不计科研评估'),
        title='Behavior · real train grasp readback',gpu=gpu,ready=gpu['free_mb']>=16000,
        required_free_mb=16000,stages=stages,source_files=files)


def worker(spec,output):
    from benchmarks.b1k2026.evaluation.evaluator import preload_cffi,preload_numba,preload_transport,configure_simulation_app
    preload_cffi();preload_numba();preload_transport();configure_simulation_app(output.parent)
    import omnigibson as og
    from omnigibson.macros import gm
    from .official_replay import (EndProbe,pose_inventory,scene_bindings,
        official_scene_spec,create_official_playback)
    from .semantic_trace import physical_observation
    from .behavior_capture import measure
    from benchmarks.b1k2026.evaluation.behavior_batch import sha
    from workbench.jobs.benchmarks import atomic_json
    row=spec['train'];occ=row['occurrence']
    report=dict(passed=False,source=row,samples=[],errors=[],
        source_sha256=spec['source_sha256'],assets=spec['assets'],
        semantics='official recorded-state playback; contact readback after 1000Hz propagation, NOT native closed-loop 30Hz contact')
    atomic_json(output,report)
    scene_spec=official_scene_spec(spec['behavior_root'],40)
    gm.HEADLESS=True;gm.ENABLE_TRANSITION_RULES=False;gm.VISUAL_ONLY=False
    env=create_official_playback(scene_spec,raw_path=row['raw']['path'],
        output_path=output.with_suffix('.hdf5'),rgb=False,dynamic=True,render_iterations=0)
    import h5py
    import torch
    with h5py.File(row['raw']['path'],'r') as h5:
        demo=h5['data'][row['raw']['group']]
        transitions=json.loads(demo.attrs['transitions'])
        if any(int(frame)<=occ['end'] and any(change[k][op]
                for k in ('systems','objects') for op in ('add','remove'))
                for frame,change in transitions.items()):
            raise ValueError('exact train seek cannot skip topology transitions')
        frames=[torch.as_tensor(demo['state'][i,:int(demo['state_size'][i])])
                for i in range(occ['start'],occ['end'])]
        actions=torch.as_tensor(demo['action'][occ['start']:occ['end']])
        report['recorded_frequencies']=json.loads(h5['data'].attrs['config'])['env']
    count=0
    def callback():
        nonlocal count
        count+=1
        if count==2:
            raise EndProbe()
    try:
        try:
            env.playback_episode(episode_id=int(row['raw']['group'].split('_')[1]),record_data=False,post_state_update_callback=callback)
        except EndProbe:
            pass
        if count!=2 or env.current_episode_step_count!=0:
            raise ValueError('official initialization callback contract changed')
        for system in tuple(env.scene.active_systems.values()):
            system.reset()
        robot=env.robots[0][0]
        report['runtime_dt']=dict(control=og.sim.get_sim_step_dt(),physics=og.sim.get_physics_dt(),render=og.sim.get_rendering_dt())
        report['capture_method']='official initial lifecycle then audited contiguous grasp states; no prefix actions'
        for offset,(state,action) in enumerate(zip(frames,actions)):
            frame=occ['start']+offset
            og.sim.load_state(state.to(og.sim.device),serialized=True)
            for obj in env.scene.objects:obj.clear_states_cache()
            if offset==0:
                candidate=output.parent/'train-candidate.scene.json'
                truth=save_observed_candidate(env,robot,frame,candidate,og.sim.save,physical_observation)
                report['candidate']=dict(path=candidate.name,sha256=sha(candidate),
                    bindings=scene_bindings(env.scene,env.task),pose_inventory=pose_inventory(env.scene,robot),
                    truth=truth,restore_verified=False)
                atomic_json(output,report)
            # Same official per-frame physics propagation; not a native replay.
            env.env.step(action=action,n_render_iterations=0)
            robot=env.robots[0][0]
            physical=physical_observation(env,frame)
            measured=measure(env,robot)
            physical.update({k:measured[k] for k in ('grasp_frames','physical_contacts','joint_mapping')})
            report['samples'].append(dict(frame=frame,phase='after_action',physical_state=physical,gaps=measured['gaps'],
                indexing='recorded frame N loaded, then one 1000Hz playback action N propagated; not recorded frame N+1'))
            if len(report['samples'])%30==0:atomic_json(output,report)
    except Exception as exc:
        import traceback
        report['errors'].append(dict(error=str(exc),traceback=traceback.format_exc()))
    samples=report['samples']
    report.update(callback_count=count,measured_samples=len(samples),
        observed_recorded_held=sum(s['physical_state']['truth']['held'] for s in samples),
        verified_frames=sum(all(v is not None for v in s['physical_state']['grasp_frames'].values()) for s in samples),
        passed=len(samples)==occ['end']-occ['start'] and not report['errors'])
    atomic_json(output,report)
    og.shutdown(due_to_signal=True)
    return 0 if report['passed'] else 1


def native_worker(spec,output):
    """Fresh original-frequency remainder certification, no per-tick state loads."""
    from benchmarks.b1k2026.evaluation.evaluator import preload_cffi,preload_numba,preload_transport,configure_simulation_app
    preload_cffi();preload_numba();preload_transport();configure_simulation_app(output.parent)
    import omnigibson as og
    from omnigibson.eval.utils.eval_utils import seed_everything
    from .stage_scene import load_raw_scene
    from .official_stage_store import OfficialSceneStore,FORMAT
    from .stage_states import action_digest,certify_replay_state
    from .official_replay import scene_bindings,pose_inventory
    from .official_failure_trace import FROZEN_SETTINGS
    from .semantic_trace import physical_observation
    from .behavior_capture import measure
    from benchmarks.b1k2026.evaluation.workbench import B1K2026_BEHAVIOR_REVISION
    from benchmarks.b1k2026.evaluation.task40_predicates import Task40Predicates
    from benchmarks.b1k2026.evaluation.behavior_batch import sha
    from workbench.jobs.benchmarks import atomic_json
    import shutil
    row=spec['train'];occ=row['occurrence']
    registry=ROOT/'outputs/b1k2026_stage_registry/task040.json'
    episode=next(e for e in json.loads(registry.read_text())['episodes'] if e['source_episode_id']==row['episode'])
    request=dict(source_episode_id=row['episode'],raw_episode_id=episode['raw_episode_id'],
        task_instance_id=episode['task_instance_id'],raw_path=row['raw']['path'],raw_sha256=row['raw']['sha256'],
        raw_group=row['raw']['group'],stage_id=occ['stage_id'],occurrence_id=occ['occurrence_id'],
        start_action_index=occ['start'],end_action_index_exclusive=occ['end'],source_action_length=episode['length'])
    generic=spec.get('source_mode')=='control_scope_source'
    readback_path=output.with_name('source-readback.json' if generic else f"train-{row['episode']}.json")
    readback=json.loads(readback_path.read_text())
    if not readback['passed'] or readback['source']!=row or readback['source_sha256']!=spec['source_sha256']:
        raise ValueError('completed bound train readback required')
    candidate=readback['candidate'];src=output.parent/candidate['path']
    if src.is_symlink() or sha(src)!=candidate['sha256']:raise ValueError('train candidate changed')
    report=dict(passed=False,source=row,source_sha256=spec['source_sha256'],assets=spec['assets'],
        readback_sha256=sha(readback_path),samples=[],errors=[],settings=FROZEN_SETTINGS,
        semantics='fresh original-frequency native remainder; one initial exact-source restore, no per-control state loads',
        reference_thresholds=None,reference_scales=None,restore_verified=False)
    atomic_json(output,report)
    trace=[];result=None;entry=None;dest=None
    tactile_rows=[];sensor=None
    try:
        seed_everything(spec.get('seed',42))
        if spec.get('sensor'):
            from .tactile_replay import sensor_module,collect_row,write_episode
            from benchmarks.b1k2026.evaluation.spatial_truth import robot_spatial
            sensor=sensor_module(spec,output.parent)
        env,robot,identity,actions,_=load_raw_scene(request,spec['behavior_root'],sha(registry),B1K2026_BEHAVIOR_REVISION)
        dt=dict(control=og.sim.get_sim_step_dt(),physics=og.sim.get_physics_dt(),render=og.sim.get_rendering_dt())
        if abs(dt['control']-1/30)>1e-9 or abs(dt['physics']-1/120)>1e-9:
            raise ValueError('actual native control/physics frequency differs from audited 30/120Hz')
        report.update(runtime_dt=dt,identity=identity,source_action_sha256=action_digest(actions))
        snapshots=output.parent/'native-snapshots';snapshots.mkdir(exist_ok=False)
        dest=snapshots/(candidate['sha256']+'.scene.json')
        with src.open('rb') as reader,dest.open('xb') as writer:shutil.copyfileobj(reader,writer)
        if sha(dest)!=candidate['sha256']:raise ValueError('candidate copy differs')
        entry=dict(state_ref='native-state:'+candidate['sha256'],state_sha256=candidate['sha256'],
            snapshot_format=FORMAT,identity=identity,source=dict(request,source_action_sha256=action_digest(actions)),
            bindings=candidate['bindings'],pose_inventory=candidate['pose_inventory'],truth=candidate['truth'],restore_verified=False)
        store=OfficialSceneStore(snapshots,og.sim,env,robot,identity)
        goals={'goal:train':dict(stage_id=occ['stage_id'])}
        def predicates():return Task40Predicates(env.scene,robot,goals)
        index=occ['start']
        selection=None if generic else pregrasp_selection(row,actions)
        boundary_entry=None
        active_report,active_output,active_start=report,output,occ['start']
        def sample_tactile(physical,action=None):
            v=sensor.sample_robot(robot)
            if v.get('available') is not True:raise ValueError('tactile unavailable: '+str(v.get('reason')))
            tactile_rows.append(collect_row(index-occ['start'],physical,robot_spatial(robot),v,action,index))
        def step(action):
            nonlocal index,boundary_entry
            if generic and not trace:
                initial=physical_observation(env,index);m=measure(env,robot)
                initial.update({k:m[k] for k in ('grasp_frames','physical_contacts','joint_mapping')})
                trace.append(dict(event='restored',control_tick=0,physical_state=initial))
                if sensor is not None:sample_tactile(initial)
            _,_,terminated,truncated,_=env.step(action)
            index+=1
            physical=physical_observation(env,index)
            measured=measure(env,robot)
            physical.update({k:measured[k] for k in ('grasp_frames','physical_contacts','joint_mapping')})
            active_report['samples'].append(dict(frame=index,source_action_index=index-1,phase='after_native_action',
                elapsed_control_seconds=(index-active_start)*dt['control'],action=action.detach().cpu().tolist(),
                physical_state=physical,gaps=measured['gaps']))
            if generic:
                trace.append(dict(event='step',control_tick=index-occ['start'],source_action_index=index-1,
                    action=action.detach().cpu().tolist(),physical_state=physical,goal=bool(predicates().goal('goal:train'))))
                if sensor is not None:sample_tactile(physical,action.detach().cpu().tolist())
            if selection and active_report is report and index==selection['frame']:
                boundary_path=output.parent/'pregrasp-candidate.scene.json'
                truth=save_observed_candidate(env,robot,index,boundary_path,og.sim.save,physical_observation)
                boundary_sha=sha(boundary_path)
                with boundary_path.open('rb') as reader,(snapshots/(boundary_sha+'.scene.json')).open('xb') as writer:
                    shutil.copyfileobj(reader,writer)
                boundary_entry=dict(state_ref='native-state:'+boundary_sha,state_sha256=boundary_sha,
                    snapshot_format=FORMAT,identity=identity,
                    source=dict(request,source_action_sha256=action_digest(actions),start_action_index=index),
                    bindings=scene_bindings(env.scene,env.task),pose_inventory=pose_inventory(env.scene,robot),
                    truth=truth,restore_verified=False)
                report['pregrasp_boundary_candidate']=dict(selection=selection,entry=boundary_entry)
            if len(active_report['samples'])%30==0:atomic_json(active_output,active_report)
            return bool(terminated[0] or truncated[0])
        result=certify_replay_state(store,entry,actions=actions,start=occ['start'],end=occ['end'],
            step=step,goal=lambda:predicates().goal('goal:train'),
            precondition=lambda:predicates().precondition(dict(stage_id=occ['stage_id'],goal_ref='goal:train')),
            **{k:FROZEN_SETTINGS[k] for k in ('propagation_steps','roundtrip_atol','stability_atol','hold_steps')})
        report.update(verification=result['verification'],restore_verified=result['restore_verified'],
            passed=result['restore_verified'])
        if sensor is not None and report['passed']:
            if len(tactile_rows)!=result['verification']['replayed_actions']+1:
                raise ValueError('tactile replay length differs from native certificate')
            report['motion_tactile']=write_episode(output.parent/f"{row['split']}-{row['episode']}-original.hdf5",tactile_rows,
                dict(episode=row['episode'],split=row['split'],source='native_original_action_replay',
                     raw_path=row['raw']['path'],raw_sha256=row['raw']['sha256'],action_sha256=action_digest(actions),
                     source_start=occ['start'],sensor=spec['sensor'],terminal_success=True,joint_names=list(robot.dof_names_ordered)))
        atomic_json(output,report)
        if selection and report['passed']:
            boundary_output=output.with_name('pregrasp-native-8000.json')
            boundary_report=dict(passed=False,source=row,source_sha256=spec['source_sha256'],assets=spec['assets'],
                settings=FROZEN_SETTINGS,runtime_dt=dt,source_action_sha256=action_digest(actions),
                selection=selection,entry=boundary_entry,samples=[],errors=[],restore_verified=False,
                enabled_for_policy_diagnostic=False,reference_thresholds=None,reference_scales=None,
                semantics='native pregrasp remainder; one initial exact-source restore, original actions, no per-control state loads')
            atomic_json(boundary_output,boundary_report)
            try:
                if boundary_entry is None:
                    raise ValueError('fixed native boundary not reached; no substitute snapshot')
                active_report,active_output,active_start=boundary_report,boundary_output,selection['frame']
                index=selection['frame']
                certified=certify_replay_state(store,boundary_entry,actions=actions,
                    start=index,end=occ['end'],step=step,goal=lambda:predicates().goal('goal:train'),
                    precondition=lambda:predicates().precondition(dict(stage_id=occ['stage_id'],goal_ref='goal:train')),
                    **{k:FROZEN_SETTINGS[k] for k in ('propagation_steps','roundtrip_atol','stability_atol','hold_steps')})
                boundary_report.update(verification=certified['verification'],restore_verified=certified['restore_verified'],
                    passed=certified['restore_verified'],enabled_for_policy_diagnostic=certified['restore_verified'])
            except Exception as exc:
                import traceback
                boundary_report['errors'].append(dict(error=str(exc),traceback=traceback.format_exc()))
            atomic_json(boundary_output,boundary_report)
            report['pregrasp_boundary_result']=dict(path=boundary_output.name,sha256=sha(boundary_output),
                passed=boundary_report['passed'],enabled_for_policy_diagnostic=boundary_report['enabled_for_policy_diagnostic'])
    except Exception as exc:
        import traceback
        report['errors'].append(dict(error=str(exc),traceback=traceback.format_exc()))
    atomic_json(output,report)
    passed=write_scope_trace(output,spec,report,trace,result,entry,dest,readback_path) if generic else report['passed']
    og.shutdown(due_to_signal=True)
    return 0 if passed else 1


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path);p.add_argument('--output',type=Path);p.add_argument('--worker',action='store_true');p.add_argument('--native',action='store_true');p.add_argument('--start',action='store_true')
    a=p.parse_args()
    if a.start:
        from workbench.jobs.benchmarks import BenchmarkManager,atomic_json
        class IsolatedBehaviorManager(BenchmarkManager):
            def prepare(self,request):return prepare(self,request)
        manager=IsolatedBehaviorManager(ROOT)
        request=dict(kind='b1k2026_stage_restore',mode='behavior_train_readback',gpu=0)
        preview=manager.prepare(request)
        evidence=ROOT/'Output/B1k2026/engineering/behavior-diagnostics'
        atomic_json(evidence/'capture-preview.json',preview)
        result=manager.start(request)
        atomic_json(evidence/'capture-start.json',result)
        print(json.dumps(result,ensure_ascii=False)[:6000]);return
    spec=json.loads(a.spec.read_text())
    from benchmarks.b1k2026.evaluation.behavior_batch import sha
    for f,digest in spec['source_sha256'].items():
        if sha(ROOT/f)!=digest:raise ValueError('capture source changed: '+f)
    from .behavior_capture import asset_identity
    if asset_identity()!=spec['assets']:raise ValueError('capture assets changed')
    generic=spec.get('source_mode')=='control_scope_source'
    if generic:
        from benchmarks.b1k2026.data.control_scope_sources import source_row
        if source_row(ROOT,spec['train']['episode'],spec['train']['split'])!=spec['train']:
            raise ValueError('registered source identity changed')
    elif train_row(ROOT,spec['train']['episode'])!=spec['train']:raise ValueError('train identity changed')
    if a.native:return native_worker(spec,a.output)
    if a.worker:return worker(spec,a.output)
    # Same registered environment preparation as native restore_probe, fresh process.
    from .environment import prepare_isolated_isaac_apps
    behavior=Path(spec['behavior_root'])
    env=dict(os.environ,OMNIGIBSON_DATA_PATH='/nvme3/datasets/b1k2026-assets/data',
        OMNIGIBSON_NO_OMNI_LOGS='True',CUDA_VISIBLE_DEVICES=str(spec['gpu']))
    env['PYTHONPATH']=os.pathsep.join([str(Path(spec['python']).parent.parent/'lib/python3.11/site-packages'),
        str(behavior/'OmniGibson'),str(behavior),str(behavior/'bddl3'),str(behavior/'joylo'),
        str(ROOT/'evaluation/V_1_2/runtime_compat'),'/nvme3/projects/GR00T/lerobot-b1k-py311/src',
        '/nvme3/envs/b1k2025-policy/lib/python3.11/site-packages',
        '/nvme3/projects/SERF-VLA/venvs/serf-official-clean/lib/python3.11/site-packages',str(ROOT)])
    prepare_isolated_isaac_apps(behavior,env)
    if spec.get('shared_tactile_gpu'):
        _,uuid=shared_tactile_gpu(spec['gpu'])
        if uuid!=spec['simulation_gpu_uuid']:raise ValueError('shared GPU identity changed')
    result=subprocess.run([spec['python'],'-u','-m','benchmarks.b1k2026.simulation.behavior_acceptance',
        '--spec',str(a.spec),'--output',str(a.output),'--worker'],env=env,cwd=ROOT,timeout=1800)
    if result.returncode==0:
        if spec.get('shared_tactile_gpu'):
            _,uuid=shared_tactile_gpu(spec['gpu'])
            if uuid!=spec['simulation_gpu_uuid']:raise ValueError('shared GPU identity changed before native replay')
        result=subprocess.run([spec['python'],'-u','-m','benchmarks.b1k2026.simulation.behavior_acceptance',
            '--spec',str(a.spec),'--output',str(a.output.with_name(f"native-{spec['train']['episode']}.json")),
            '--native'],env=env,cwd=ROOT,timeout=1800)
        # Isaac can exit(0) during app.close even when the diagnostic failed.
        # The immutable native report, not shutdown's process status, owns pass.
        native_path=a.output.with_name(f"native-{spec['train']['episode']}.json")
        if not native_path.is_file() or json.loads(native_path.read_text()).get('passed') is not True:
            return 1
        if generic:
            trace_path=a.output.with_name('source-trace.json')
            if not trace_path.is_file() or json.loads(trace_path.read_text()).get('passed') is not True:
                return 1
        elif spec['train']['episode']==8000:
            boundary_path=a.output.with_name('pregrasp-native-8000.json')
            if not boundary_path.is_file() or json.loads(boundary_path.read_text()).get('passed') is not True:
                return 1
    return result.returncode


if __name__=='__main__':sys.exit(main())
