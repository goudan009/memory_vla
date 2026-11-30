"""Native reconstructed-scene replay and actual snapshot certification.

Every accepted occurrence is physically replayed twice (prefix and restored
remainder). Do not claim equivalence to legacy serialized states or public test.
"""
import json
import math
from pathlib import Path
from .stage_scene import load_raw_scene
from .stage_states import NativeStateStore,action_digest,certify_replay_state
from .semantic_trace import physical_observation
from benchmarks.b1k2026.evaluation.task40_predicates import Task40Predicates,STAGE_IDS
from benchmarks.b1k2026.data.manifest import digest

PROTOCOL='task040-reconstructed-native-v1'


def validate_settings(settings):
    fields={'seed','propagation_steps','roundtrip_atol','stability_atol',
            'position_tolerance_m','yaw_tolerance_rad','hold_steps'}
    if not isinstance(settings,dict) or set(settings)!=fields:
        raise ValueError('explicit physical calibration settings required')
    for key in ('seed','propagation_steps','hold_steps'):
        if type(settings[key]) is not int:
            raise ValueError('integer calibration field required: '+key)
    if not 0<=settings['seed']<2**32 or not 1<=settings['propagation_steps']<=100 or not 1<=settings['hold_steps']<=30:
        raise ValueError('invalid seed or bounded physics ticks')
    for key in ('roundtrip_atol','stability_atol','position_tolerance_m','yaw_tolerance_rad'):
        value=settings[key]
        if type(value) not in (int,float) or not math.isfinite(value) or value<0:
            raise ValueError('finite nonnegative calibration field required: '+key)
    if not 0<settings['position_tolerance_m']<=1 or not 0<settings['yaw_tolerance_rad']<=math.pi:
        raise ValueError('explicit bounded navigation tolerance required')
    return dict(settings)


def run_certification(spec, output, write):
    import omnigibson as og
    from omnigibson.eval.utils.eval_utils import seed_everything
    settings=validate_settings(spec['certification'])
    requests=spec['requests']['requests']
    raw=requests[0]
    if spec['max_actions']!=raw['source_action_length']:
        raise ValueError('certification requires the complete audited source action sequence')
    seed_everything(settings['seed'])
    env,robot,identity,actions,roles=load_raw_scene(raw,spec['behavior_root'],
        spec['registry_sha256'],spec['behavior_revision'])
    root=output.parent
    states=root/'snapshots'
    states.mkdir(exist_ok=True)
    store=NativeStateStore(states,og.sim,robot,identity)
    action_sha=action_digest(actions)
    starts={}
    ends={}
    for request in requests:
        starts.setdefault(request['start_action_index'],[]).append(request)
        ends.setdefault(request['end_action_index_exclusive'],[]).append(request)
    entries,goals,trace,failures={},{},{},{}
    report=dict(protocol=spec['protocol'],passed=False,execution_verified=False,
                scene_protocol=PROTOCOL,identity=identity,replayed_actions=0,
                certified_stage_ids=[],failures=failures,physical_trace=trace,
                legacy_equivalence_verified=False)
    write(output,report)
    def step(action):
        _,_,terminated,truncated,_=env.step(action)
        return bool(terminated[0] or truncated[0])
    def sample(frame):
        trace[str(frame)]=physical_observation(env,frame)
        for request in starts.get(frame,[]):
            oid=request['occurrence_id']
            try:
                entries[oid]=store.capture(dict(request,source_action_sha256=action_sha,
                    state_frame_convention='state_before_action_native_reconstruction'))
            except Exception as exc:
                failures[oid]='capture: '+str(exc)
        for request in ends.get(frame,[]):
            oid=request['occurrence_id']
            stage=request['stage_id']
            goal=dict(stage_id=stage)
            if STAGE_IDS.index(stage) in (0,2,4):
                pose=trace[str(frame)]['robot_pose']
                p,q=pose['position'],pose['quaternion']
                x,y,z,w=q
                yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
                goal['navigation']=dict(xy=p[:2],yaw=yaw,
                    position_tolerance_m=settings['position_tolerance_m'],
                    yaw_tolerance_rad=settings['yaw_tolerance_rad'],
                    calibration_verified=True,calibration_source='native_replay_boundary',
                    source_frame=frame)
            goals['goal:'+oid]=goal
        write(output,report)
    sample(0)
    for i,action in enumerate(actions,1):
        terminated=step(action)
        report['replayed_actions']=i
        if i in starts or i in ends or terminated or i==len(actions):
            sample(i)
        if terminated:
            break
    report['native_full_task_success']=bool(env.task.success[0])
    write(output,report)
    predicates=Task40Predicates(env.scene,robot,goals)
    certified=[]
    for request in requests:
        oid=request['occurrence_id']
        ref='goal:'+oid
        if oid not in entries or ref not in goals:
            failures.setdefault(oid,'source replay did not reach both boundaries')
            continue
        try:
            env.reset()
            entry=certify_replay_state(store,entries[oid],actions=actions,
                start=request['start_action_index'],end=request['end_action_index_exclusive'],
                step=step,goal=lambda:predicates.goal(ref),
                precondition=lambda:predicates.precondition(dict(stage_id=request['stage_id'],goal_ref=ref)),
                propagation_steps=settings['propagation_steps'],
                roundtrip_atol=settings['roundtrip_atol'],stability_atol=settings['stability_atol'],
                hold_steps=settings['hold_steps'])
            entries[oid]=entry
            if entry['restore_verified'] is True:
                certified.append(dict(occurrence_id=oid,stage_id=request['stage_id'],
                    goal_ref=ref,state_ref=entry['state_ref']))
            else:
                failures[oid]=entry['verification']
        except Exception as exc:
            failures[oid]='restore/remainder: '+str(exc)
        report['certified_stage_ids']=[row['stage_id'] for row in certified]
        write(output,report)
    # The native reconstruction can certify a subset even if a later skill
    # diverged. It can never be labelled as legacy-equivalent or official Q.
    bundle=dict(schema_version=1,protocol=PROTOCOL,registry_sha256=spec['registry_sha256'],
        source_episode_id=raw['source_episode_id'],raw_request=raw,
        identity=identity,settings=settings,source_sha256=spec['source_sha256'],
        native_full_task_success=report['native_full_task_success'],
        legacy_equivalence_verified=False,entries=entries,goals=goals,certified=certified)
    path=root/'stage_bundle.json'
    write(path,bundle)
    report.update(passed=bool(certified),bundle_sha256=digest(path),
                  certified_occurrences=len(certified),requested_occurrences=len(requests))
    write(output,report)
    return 0 if certified else 1
