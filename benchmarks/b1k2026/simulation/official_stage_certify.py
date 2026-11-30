"""Certify official capture candidates in native 30Hz dynamics.

Reuse existing scene restore, predicates and replay certification.
Calibration is measurement-only, never publishes an execution bundle.
"""
import json
import math
import shutil
from pathlib import Path
from .official_stage_store import OfficialSceneStore,PROTOCOL,FORMAT
from .stage_certify import validate_settings
from .stage_scene import load_raw_scene
from .stage_states import action_digest,certify_replay_state
from benchmarks.b1k2026.data.manifest import digest
from benchmarks.b1k2026.evaluation.task40_predicates import STAGE_IDS,Task40Predicates

CERTIFY='official_stage_certification'
CALIBRATE='official_stage_calibration'
MODES=(CALIBRATE,CERTIFY)
CAPTURE_SOURCES=(
    'benchmarks/b1k2026/simulation/official_raw.py',
    'benchmarks/b1k2026/simulation/official_replay.py',
    'benchmarks/b1k2026/simulation/semantic_trace.py',
    'benchmarks/b1k2026/stages/registry.py',
    'benchmarks/b1k2026/evaluation/snapshot_requests.py',
)


def read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError('missing immutable official capture evidence: '+str(path))
    return json.loads(path.read_text())


def capture_evidence(project,root,spec):
    root=Path(root).resolve(strict=True)
    job=read(root/'plan.json')
    status=read(root/'state.json')
    frozen=read(root/'restore-spec.json')
    report_path=root/'restore.official_state_capture.json'
    report=read(report_path)
    if (job.get('id')!=root.name or job['config'].get('mode')!='official_state_capture'
            or job['stages'][0]['spec']!=frozen or status.get('status')!='complete'
            or report.get('passed') is not True or report.get('mode')!='official_state_capture'
            or report.get('include_contacts') is not True or report.get('include_robot_control') is not True
            or report['official_source']!=spec['official_source']
            or frozen.get('behavior_revision')!=spec['behavior_revision']
            or frozen.get('requests')!=spec['requests']
            or report['registry_sha256']!=spec['registry_sha256']
            or report['source_sha256']!=frozen['source_sha256']):
        raise ValueError('completed exact official dynamic capture required')
    for name in CAPTURE_SOURCES:
        if digest(Path(project)/name)!=frozen['source_sha256'].get(name):
            raise ValueError('official capture implementation changed: '+name)
    if digest(Path(spec['behavior_root'])/'OmniGibson/scripts/learning/replay_obs.py')!=report['upstream_script_sha256']:
        raise ValueError('official replay script changed')
    if not spec['official_source']['same_as_audited_raw']:
        raise ValueError('official certification requires byte-identical audited raw source')
    candidates={}
    for request in spec['requests']['requests']:
        oid=request['occurrence_id']
        entry=report['snapshots'].get(oid)
        if entry is None:
            continue
        path=root/entry['path']
        if (entry['request']!=request or Path(entry['path']).name!=entry['path']
                or path.is_symlink() or digest(path)!=entry['sha256']
                or entry.get('restore_verified') is not False):
            raise ValueError('official candidate identity changed: '+oid)
        if str(request['start_action_index']) not in report['frames']:
            raise ValueError('missing official before-action readback')
        candidates[oid]=dict(entry,path=str(path))
    if not candidates:
        raise ValueError('no official candidates in capture job')
    return dict(job_id=root.name,report_sha256=digest(report_path),
        candidates=candidates,frames=report['frames'],matched_group=report['matched_group'])


def goal_for(request,frames,settings):
    stage=request['stage_id']
    goal=dict(stage_id=stage)
    if STAGE_IDS.index(stage) in (0,2,4):
        pose=frames[str(request['end_action_index_exclusive'])]['robot_pose']
        p,q=pose['position'],pose['quaternion']
        x,y,z,w=q
        yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        goal['navigation']=dict(xy=p[:2],yaw=yaw,
            position_tolerance_m=settings['position_tolerance_m'],
            yaw_tolerance_rad=settings['yaw_tolerance_rad'],
            calibration_verified=True,calibration_source='official_recorded_boundary',
            source_frame=request['end_action_index_exclusive'])
    return goal


def run(spec,output,write,mode):
    import omnigibson as og
    from omnigibson.eval.utils.eval_utils import seed_everything
    settings=validate_settings(spec['certification'])
    seed_everything(settings['seed'])
    raw=spec['requests']['requests'][0]
    packet=spec['official_capture']
    if packet['matched_group']!=raw['raw_group']:
        raise ValueError('official capture group differs from audited raw group')
    env,robot,identity,actions,_=load_raw_scene(raw,spec['behavior_root'],
        spec['registry_sha256'],spec['behavior_revision'])
    root=output.parent
    snapshots=root/'snapshots'
    snapshots.mkdir(exist_ok=False)
    store=OfficialSceneStore(snapshots,og.sim,env,robot,identity)
    action_sha=action_digest(actions)
    entries,goals,failures,certified={},{},{},[]
    report=dict(protocol=spec['protocol'],mode=mode,passed=False,
        execution_verified=False,scene_protocol=PROTOCOL,identity=identity,
        legacy_equivalence_verified=False,certified_stage_ids=[],
        official_capture_job=packet['job_id'],results={},failures=failures)
    write(output,report)
    for request in spec['requests']['requests']:
        oid=request['occurrence_id']
        if request['end_action_index_exclusive']>spec['max_actions']:
            continue
        candidate=packet['candidates'].get(oid)
        if candidate is None:
            failures[oid]='candidate missing'
            continue
        try:
            sha=candidate['sha256']
            src=Path(candidate['path'])
            if src.is_symlink() or digest(src)!=sha:
                raise ValueError('capture snapshot changed')
            dest=snapshots/(sha+'.scene.json')
            if not dest.exists():
                with src.open('rb') as reader,dest.open('xb') as writer:
                    shutil.copyfileobj(reader,writer)
            if digest(dest)!=sha:
                raise ValueError('snapshot copy digest mismatch')
            entry=dict(state_ref='native-state:'+sha,state_sha256=sha,snapshot_format=FORMAT,
                identity=identity,source=dict(request,source_action_sha256=action_sha),
                bindings=candidate['bindings'],pose_inventory=candidate['pose_inventory'],
                truth=candidate['truth'],restore_verified=False)
            entries[oid]=entry
            env.reset()
            if mode==CALIBRATE:
                report['results'][oid]=store.probe_restore(entry,propagation_steps=settings['propagation_steps'],
                    roundtrip_atol=settings['roundtrip_atol'],stability_atol=settings['stability_atol'])
            else:
                ref='goal:'+oid
                goals[ref]=goal_for(request,packet['frames'],settings)
                def predicates():
                    return Task40Predicates(env.scene,robot,goals)
                def step(action):
                    _,_,terminated,truncated,_=env.step(action)
                    return bool(terminated[0] or truncated[0])
                entry=certify_replay_state(store,entry,actions=actions,
                    start=request['start_action_index'],end=request['end_action_index_exclusive'],
                    step=step,goal=lambda:predicates().goal(ref),
                    precondition=lambda:predicates().precondition(dict(stage_id=request['stage_id'],goal_ref=ref)),
                    propagation_steps=settings['propagation_steps'],
                    roundtrip_atol=settings['roundtrip_atol'],stability_atol=settings['stability_atol'],
                    hold_steps=settings['hold_steps'])
                entries[oid]=entry
                report['results'][oid]=entry['verification']
                if entry['restore_verified']:
                    certified.append(dict(occurrence_id=oid,stage_id=request['stage_id'],
                        goal_ref=ref,state_ref=entry['state_ref']))
                else:
                    failures[oid]='roundtrip, stability, initial condition or remainder failed'
        except Exception as exc:
            failures[oid]=str(exc)
        report['certified_stage_ids']=[r['stage_id'] for r in certified]
        write(output,report)
    if mode==CALIBRATE:
        report['passed']=bool(report['results'])
        report['reason']='measurement only; no bundle or certified stage'
    elif certified:
        bundle=dict(schema_version=1,protocol=PROTOCOL,registry_sha256=spec['registry_sha256'],
            source_episode_id=raw['source_episode_id'],raw_request=raw,
            identity=identity,settings=settings,source_sha256=spec['source_sha256'],
            official_capture_job=packet['job_id'],official_capture_report_sha256=packet['report_sha256'],
            official_source=spec['official_source'],legacy_equivalence_verified=False,
            entries=entries,goals=goals,certified=certified)
        path=root/'stage_bundle.json'
        write(path,bundle)
        report.update(passed=True,bundle_sha256=digest(path),
            certified_occurrences=len(certified),requested_occurrences=len(entries))
    write(output,report)
    return 0 if report['passed'] else 1
