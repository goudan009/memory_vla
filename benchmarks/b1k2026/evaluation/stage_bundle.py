"""Verified native reconstruction bundle and immutable diagnostic plan.

A bundle is produced by a completed Workbench physical certification job,
not an arbitrary client path or a capability switch. Source frame identity
stays the original audit registry identity.
"""
import argparse
import json
from pathlib import Path
import re
from benchmarks.b1k2026.data.manifest import digest
from benchmarks.b1k2026.stages.registry import StageRegistry
from benchmarks.b1k2026.stages.planning import evaluation_plan
from benchmarks.b1k2026.simulation.stage_certify import PROTOCOL as SCENE_PROTOCOL, validate_settings
from .stage_artifacts import PROTOCOL
from benchmarks.b1k2026.simulation.official_stage_store import PROTOCOL as OFFICIAL_SCENE_PROTOCOL, FORMAT
from benchmarks.b1k2026.simulation.official_stage_certify import CERTIFY

EXECUTION_SOURCES=(
    'benchmarks/b1k2026/evaluation/stage_bundle.py',
    'benchmarks/b1k2026/evaluation/stage_native.py',
    'benchmarks/b1k2026/evaluation/stage_shards.py',
    'benchmarks/b1k2026/evaluation/isaac_stage_backend.py',
    'benchmarks/b1k2026/evaluation/stage_job.py',
    'benchmarks/b1k2026/evaluation/stage_runner.py',
    'benchmarks/b1k2026/evaluation/stage_artifacts.py',
    'benchmarks/b1k2026/stages/metrics.py',
    'benchmarks/b1k2026/evaluation/runner.py',
    'benchmarks/b1k2026/evaluation/evaluator.py',
    'benchmarks/b1k2026/simulation/environment.py',
    'benchmarks/b1k2026/evaluation/task40_predicates.py',
    'benchmarks/b1k2026/simulation/stage_scene.py',
    'benchmarks/b1k2026/simulation/stage_states.py',
    'benchmarks/b1k2026/simulation/official_stage_store.py',
    'benchmarks/b1k2026/simulation/official_stage_certify.py',
    'benchmarks/b1k2026/simulation/official_replay.py',
    'benchmarks/b1k2026/simulation/official_raw.py',
)


RECOVERY_SOURCES = (
    "benchmarks/b1k2026/evaluation/recovery_controller.py",
    "benchmarks/b1k2026/evaluation/spatial_truth.py",
)

BASE_POSE_SOURCES = ('benchmarks/b1k2026/evaluation/spatial_truth.py',
                     'benchmarks/b1k2026/inference/remote_workbench.py')


def bind_recovery(project, plan, mode):
    if mode is None:
        return
    if (mode not in ("native-v1", "feedback-v1")
            or plan["selection"]["stage_ids"] != ["task040_8f4e844fcf43"]
            or plan["selection"]["execution"] != "independent"
            or not plan["stage_budget_steps"] or not plan.get("door_completion")):
        raise ValueError("invalid Task40 recovery protocol")
    plan["recovery_mode"] = mode
    plan["source_sha256"].update({name: digest(Path(project)/name) for name in RECOVERY_SOURCES})


def read(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError('required real certification artifact missing: '+str(path))
    return json.loads(path.read_text(encoding='utf-8'))


def catalog_root(project):
    import os
    return Path(os.environ.get('B1K2026_STAGE_REGISTRY_ROOT',
        str(Path(project)/'outputs/b1k2026_stage_registry'))).resolve()


def load_bundle(project,registry,job_id,*,expected_sha=None,verify_files=True):
    project=Path(project).resolve()
    if not isinstance(job_id,str) or not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[a-f0-9]{8}',job_id):
        raise ValueError('exact native certification job ID required')
    root=project/'outputs/benchmarks/web'/job_id
    if root.resolve()!=root or not root.is_dir():
        raise ValueError('certification output missing or outside native job root')
    job=read(root/'plan.json')
    state=read(root/'state.json')
    report=read(root/'restore.json')
    path=root/'stage_bundle.json'
    bundle=read(path)
    sha=digest(path)
    official=bundle.get('protocol')==OFFICIAL_SCENE_PROTOCOL
    mode=CERTIFY if official else 'native_stage_certification'
    if (job.get('id')!=job_id or job['config'].get('kind')!='b1k2026_stage_restore'
            or job['config'].get('mode')!=mode
            or state.get('status')!='complete' or report.get('passed') is not True
            or report.get('bundle_sha256')!=sha or (expected_sha is not None and sha!=expected_sha)
            or bundle.get('protocol') not in (SCENE_PROTOCOL,OFFICIAL_SCENE_PROTOCOL) or bundle.get('registry_sha256')!=registry.sha256
            or bundle.get('legacy_equivalence_verified') is not False):
        raise ValueError('completed physical stage certification with exact bundle required')
    spec=read(root/'restore-spec.json')
    if (spec['registry_sha256']!=registry.sha256 or spec['source_sha256']!=bundle['source_sha256']
            or job['stages'][0]['spec']!=spec):
        raise ValueError('certification source identity changed')
    # Execution-relevant sources only: control-plane UI edits may not change
    # a physical snapshot. Native scene and proof implementation may not drift.
    for name in ('benchmarks/b1k2026/simulation/stage_scene.py',
                 'benchmarks/b1k2026/simulation/stage_states.py',
                 'benchmarks/b1k2026/simulation/stage_certify.py',
                 'benchmarks/b1k2026/evaluation/task40_predicates.py'):
        if digest(project/name)!=spec['source_sha256'].get(name):
            raise ValueError('physical certification source changed: '+name)
    if official:
        for name in ('benchmarks/b1k2026/simulation/official_stage_store.py',
                     'benchmarks/b1k2026/simulation/official_stage_certify.py',
                     'benchmarks/b1k2026/simulation/official_replay.py',
                     'benchmarks/b1k2026/simulation/official_raw.py'):
            if digest(project/name)!=spec['source_sha256'].get(name):
                raise ValueError('official certification source changed: '+name)
        if (bundle.get('official_capture_job')!=spec['official_capture']['job_id'] or
                bundle.get('official_capture_report_sha256')!=spec['official_capture']['report_sha256'] or
                bundle.get('official_source')!=spec['official_source']):
            raise ValueError('official certification provenance mismatch')
    validate_settings(bundle['settings'])
    if official and bundle['settings']!=spec.get('certification'):
        raise ValueError('official certification settings changed')
    eid=bundle['source_episode_id']
    requests={q['occurrence_id']:q for q in spec['requests']['requests']}
    occurrences={o.occurrence_id:o for o in registry.episodes.get(eid,())}
    if bundle['raw_request']!=spec['requests']['requests'][0] or spec['requests']['split']!='validation':
        raise ValueError('snapshot does not belong to audited held-out raw source')
    if verify_files and digest(bundle['raw_request']['raw_path'])!=bundle['raw_request']['raw_sha256']:
        raise ValueError('raw scene source changed')
    certified={}
    for row in bundle['certified']:
        oid=row['occurrence_id']
        if oid in certified or oid not in requests or oid not in occurrences:
            raise ValueError('unknown or repeated certified occurrence')
        req=requests[oid]
        o=occurrences[oid]
        entry=bundle['entries'][oid]
        proof=entry.get('verification',{})
        source=entry['source']
        goal=bundle['goals'][row['goal_ref']]
        snapshot_sha=entry['state_sha256']
        if (row['stage_id']!=o.stage_id or goal['stage_id']!=o.stage_id
                or source['source_episode_id']!=eid or source['occurrence_id']!=oid
                or source['start_action_index']!=o.start or source['end_action_index_exclusive']!=o.end
                or source['raw_sha256']!=req['raw_sha256'] or source['raw_group']!=req['raw_group']
                or entry['identity']!=bundle['identity']
                or entry.get('restore_verified') is not True
                or any(proof.get(k) is not True for k in ('initial_precondition_true','initial_goal_false','remainder_success'))
                or proof.get('roundtrip',{}).get('passed') is not True
                or proof.get('stability',{}).get('passed') is not True
                or proof.get('hold_steps')!=bundle['settings']['hold_steps']
                or (official and any(proof.get(k)!=bundle['settings'][k] for k in ('propagation_steps','roundtrip_atol','stability_atol')))
                or not re.fullmatch('[a-f0-9]{64}',snapshot_sha)
                or row['state_ref']!=entry['state_ref'] or row['state_ref']!='native-state:'+snapshot_sha):
            raise ValueError('uncertified or mismatched native stage occurrence')
        if official:
            candidate=spec['official_capture']['candidates'][oid]
            if (entry.get('snapshot_format')!=FORMAT or snapshot_sha!=candidate['sha256'] or
                    any(entry[k]!=candidate[k] for k in ('bindings','pose_inventory','truth'))):
                raise ValueError('official candidate provenance changed')
        snapshot=root/'snapshots'/(snapshot_sha+('.scene.json' if official else '.pt'))
        if (not snapshot.is_file() or snapshot.is_symlink() or not snapshot.resolve().is_relative_to(root)
                or (verify_files and digest(snapshot)!=snapshot_sha)):
            raise ValueError('native stage snapshot missing or changed')
        certified[oid]=row
    if not certified:
        raise ValueError('no physically certified native stage')
    return dict(root=root,job_id=job_id,sha256=sha,bundle=bundle,certified=certified)


def selected_bundle(project,registry,*,verify_files=True,source_episode_id=None):
    pointer=catalog_root(project)/f'task{registry.task_id:03d}.native.json'
    if source_episode_id is not None:
        if type(source_episode_id) is not int:
            raise ValueError('explicit held-out source episode ID required')
        source_pointer=catalog_root(project)/f'task{registry.task_id:03d}.episode{source_episode_id}.native.json'
        if source_pointer.is_file():
            pointer=source_pointer
    if not pointer.is_file():
        raise ValueError('stage execution not verified for this task/device')
    value=read(pointer)
    if set(value)!={'job_id','bundle_sha256'}:
        raise ValueError('invalid physical certification catalog pointer')
    resolved=load_bundle(project,registry,value['job_id'],expected_sha=value['bundle_sha256'],
                         verify_files=verify_files)
    if source_episode_id is not None and resolved['bundle']['source_episode_id']!=source_episode_id:
        raise ValueError('selected held-out source episode has no certified native snapshots')
    return resolved


# Direct diagnostic evaluation uses the recorded native scene, not a prior
# successful expert remainder. The actual restore and goal are checked online.
DIRECT_SETTINGS=dict(seed=42, propagation_steps=4, roundtrip_atol=0.002,
    stability_atol=0.003, position_tolerance_m=0.03, yaw_tolerance_rad=0.03, hold_steps=3)


def load_capture(project,registry,job_id,*,expected_sha=None,verify_files=True):
    from .snapshot_requests import requests as raw_requests
    from benchmarks.b1k2026.simulation.official_stage_certify import goal_for
    project=Path(project).resolve()
    if not isinstance(job_id,str) or not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[a-f0-9]{8}',job_id):
        raise ValueError('exact completed capture job required')
    root=project/'outputs/benchmarks/web'/job_id
    if root.resolve()!=root or not root.is_dir():
        raise ValueError('native capture output unavailable')
    job=read(root/'plan.json')
    state=read(root/'state.json')
    spec=read(root/'restore-spec.json')
    if job.get('config', {}).get('mode') == 'official_stage_failure_trace':
        return load_contiguous_capture(project, registry, job_id, job, state, spec,
                                       expected_sha=expected_sha, verify_files=verify_files)
    path=root/'restore.official_state_capture.json'
    report=read(path)
    sha=digest(path)
    if (job.get('id')!=job_id or job['config'].get('kind')!='b1k2026_stage_restore'
            or job['config'].get('mode')!='official_state_capture'
            or state.get('status')!='complete' or job['stages'][0]['spec']!=spec
            or report.get('mode')!='official_state_capture' or report.get('passed') is not True
            or report.get('include_contacts') is not True or report.get('include_robot_control') is not True
            or report.get('registry_sha256')!=registry.sha256
            or spec.get('registry_sha256')!=registry.sha256
            or report.get('source_sha256')!=spec.get('source_sha256')
            or report.get('official_source')!=spec.get('official_source')
            or not spec['official_source'].get('same_as_audited_raw')
            or (expected_sha is not None and sha!=expected_sha)):
        raise ValueError('completed native capture with matching evidence required')
    eid=job['config']['episode']
    audit=raw_requests(read(catalog_root(project)/'task040.json'),[eid])
    expected={r['occurrence_id']:r for r in audit['requests']}
    frozen=spec['requests']
    if frozen.get('split')!='validation' or frozen.get('registry_sha256')!=registry.sha256:
        raise ValueError('capture is not from the audited validation split')
    rows=frozen['requests']
    if not rows or any(expected.get(r['occurrence_id'])!=r for r in rows):
        raise ValueError('capture source boundaries changed')
    raw=rows[0]
    if verify_files and digest(raw['raw_path'])!=raw['raw_sha256']:
        raise ValueError('raw scene source changed')
    entries,goals,available={},{},{}
    for req in rows:
        oid=req['occurrence_id']
        candidate=report['snapshots'].get(oid)
        if candidate is None:
            continue
        name=candidate['path']
        snap=root/name
        snap_sha=candidate['sha256']
        if (candidate['request']!=req or Path(name).name!=name
                or snap.is_symlink() or not snap.is_file()
                or not re.fullmatch(r'[a-f0-9]{64}',snap_sha)
                or (verify_files and digest(snap)!=snap_sha)
                or str(req['start_action_index']) not in report['frames']):
            raise ValueError('capture snapshot identity changed: '+oid)
        ref='goal:'+oid
        try:
            goals[ref]=goal_for(req,report['frames'],DIRECT_SETTINGS)
        except (KeyError,ValueError,TypeError):
            # A partial recording may lack a navigation endpoint.
            continue
        entry=dict(state_ref='native-state:'+snap_sha,state_sha256=snap_sha,
                   snapshot_format=FORMAT,source=req,capture_filename=name,
                   bindings=candidate['bindings'],pose_inventory=candidate['pose_inventory'],
                   truth=candidate['truth'],restore_verified=False)
        entries[oid]=entry
        available[oid]=dict(occurrence_id=oid,stage_id=req['stage_id'],goal_ref=ref,state_ref=entry['state_ref'])
    if not available:
        raise ValueError('no native snapshots with usable goal definitions')
    bundle=dict(protocol=OFFICIAL_SCENE_PROTOCOL,source_episode_id=eid,raw_request=raw,
                behavior_revision=spec['behavior_revision'],settings=dict(DIRECT_SETTINGS),
                entries=entries,goals=goals)
    return dict(root=root,job_id=job_id,sha256=sha,bundle=bundle,available=available)


def load_contiguous_capture(project, registry, job_id, job, state, spec, *,
                            expected_sha=None, verify_files=True):
    """Consume existing physically derived carry/place candidates, never assert a grasp.

    The native 30Hz trace runs the original continuous demonstration actions.
    The original capture still defines the source boundaries and goals. Actual
    snapshot roundtrip and stable grasp remain mandatory in the native runner.
    """
    from .task40_predicates import STAGE_IDS
    root = project/'outputs/benchmarks/web'/job_id
    path = root/'restore.official_stage_failure_trace.json'
    report = read(path)
    sha = digest(path)
    packet = spec['official_capture']
    if (job.get('id') != job_id or job['config'].get('kind') != 'b1k2026_stage_restore'
            or state.get('status') != 'complete' or job['stages'][0]['spec'] != spec
            or report.get('mode') != 'official_stage_failure_trace'
            or report.get('passed') is not True
            or report.get('registry_sha256') != registry.sha256
            or spec.get('registry_sha256') != registry.sha256
            or report.get('source_sha256') != spec.get('source_sha256')
            or report.get('settings') != DIRECT_SETTINGS
            or report.get('official_capture_job') != packet['job_id']
            or report.get('official_capture_report_sha256') != packet['report_sha256']
            or (expected_sha is not None and sha != expected_sha)):
        raise ValueError('completed native contiguous trace with matching evidence required')
    base = load_capture(project, registry, packet['job_id'],
                        expected_sha=packet['report_sha256'], verify_files=verify_files)
    if base['bundle']['source_episode_id'] != job['config']['episode']:
        raise ValueError('contiguous trace source episode changed')
    bundle = dict(base['bundle'], entries={}, goals={})
    available = {}
    for oid, candidate in report.get('derived_candidates', {}).items():
        original = base['bundle']['entries'].get(oid)
        row = base['available'].get(oid)
        if original is None or row is None or row['stage_id'] not in STAGE_IDS[4:6]:
            continue
        req = original['source']
        if (candidate.get('source') != req
                or candidate.get('frame') != req['start_action_index']
                or candidate.get('origin') != 'native_contiguous_grasp_action_replay'
                or candidate.get('precondition') is not True
                or candidate.get('initial_goal_false') is not True
                or candidate.get('truth', {}).get('held') is not True):
            continue
        validate_capture_entry(row['stage_id'], candidate['truth'])
        name = candidate.get('path')
        snap_sha = candidate.get('sha256')
        if (not isinstance(name, str) or name != 'derived-'+oid+'.scene.json'
                or not isinstance(snap_sha, str) or not re.fullmatch(r'[a-f0-9]{64}', snap_sha)):
            raise ValueError('derived native snapshot identity changed')
        snap = root/name
        if snap.is_symlink() or not snap.is_file() or (verify_files and digest(snap) != snap_sha):
            raise ValueError('derived native snapshot missing or changed')
        if not candidate.get('ag_obj_constraint_params'):
            continue
        ref = row['goal_ref']
        entry = dict(state_ref='native-state:'+snap_sha, state_sha256=snap_sha,
                     snapshot_format=FORMAT, source=req, capture_filename=name,
                     bindings=candidate['bindings'], pose_inventory=candidate['pose_inventory'],
                     truth=candidate['truth'], restore_verified=False,
                     capture_origin='native_contiguous_grasp_action_replay')
        bundle['entries'][oid] = entry
        bundle['goals'][ref] = base['bundle']['goals'][ref]
        available[oid] = dict(row, state_ref=entry['state_ref'])
    if not available:
        raise ValueError('continuous expert actions did not yield a physically valid carry/place candidate')
    return dict(root=root, job_id=job_id, sha256=sha, bundle=bundle, available=available)


def selected_capture(project,registry,source_episode_id=8180,*,stage_ids=(),verify_files=True):
    # Registered benchmark directories only. No user-provided filesystem path.
    root=Path(project).resolve()/'outputs/benchmarks/web'
    candidates=[]
    for directory in sorted(root.glob('????????-??????-????????'),reverse=True):
        try:
            if directory.is_symlink():
                continue
            job=read(directory/'plan.json')
            if (job['config'].get('mode') not in ('official_state_capture', 'official_stage_failure_trace')
                    or job['config'].get('episode')!=source_episode_id):
                continue
            resolved=load_capture(project,registry,directory.name,verify_files=False)
            available = set()
            for oid, row in resolved['available'].items():
                try:
                    validate_capture_entry(row['stage_id'], resolved['bundle']['entries'][oid]['truth'])
                except ValueError:
                    continue
                available.add(row['stage_id'])
            if set(stage_ids) <= available:
                candidates.append(resolved)
        except (ValueError,OSError,KeyError,TypeError):
            continue
    if not candidates:
        raise ValueError('no completed native snapshot capture for selected stages')
    chosen=max(candidates,key=lambda r:len(r['available']))
    return load_capture(project,registry,chosen['job_id'],expected_sha=chosen['sha256'],verify_files=verify_files)


def load_plan_source(project,registry,plan):
    loader=load_capture if plan.get('snapshot_source')=='direct_capture' else load_bundle
    return loader(project,registry,plan['bundle_job'],expected_sha=plan['bundle_sha256'])


def validate_capture_entry(stage_id, truth, *, door_condition=None):
    """Check recorded object truth before spending GPU time on a restore.

    Navigation additionally needs a live calibrated robot pose; the native
    runner remains authoritative for that predicate and actual restore.
    """
    from .task40_predicates import STAGE_IDS, stage_precondition, stage_goal
    required = ("open", "inside", "held", "on_bar", "toggled_on", "grasp_unknown")
    if not isinstance(truth, dict) or any(type(truth.get(k)) is not bool for k in required):
        raise ValueError("capture missing native object/grasp truth")
    if truth["grasp_unknown"]:
        raise ValueError("capture candidate-specific grasp truth unknown")
    physical = dict(truth, at_navigation_target=False)
    if not stage_precondition(stage_id, physical):
        raise ValueError(f"capture initial precondition false: {stage_id}; truth={json.dumps(truth, sort_keys=True)}")
    if STAGE_IDS.index(stage_id) not in (0, 1, 2, 4, 6) and stage_goal(stage_id, physical):
        raise ValueError(f"capture goal already satisfied: {stage_id}; truth={json.dumps(truth, sort_keys=True)}")
    # Door goals, like navigation, require measured live joint positions;
    # a legacy Open boolean cannot establish a fully achieved door goal.
    # The grasp-door intervention is applied only after verifying the original
    # captured open-door source, so it cannot excuse an invalid source.


def capture_door_completion(resolved):
    """Use the exact demonstrated opening endpoint, not a percentage of joint travel."""
    from .task40_predicates import OBJECTS, STAGE_IDS
    import math
    entries=list(resolved["bundle"]["entries"].values())
    starts=[e for e in entries if e["source"]["stage_id"]==STAGE_IDS[1]]
    if len(starts)!=1:
        raise ValueError("one recorded open-door occurrence required")
    start=starts[0]
    end_frame=start["source"]["end_action_index_exclusive"]
    endpoints=[e for e in entries if e["source"]["start_action_index"]==end_frame]
    if len(endpoints)!=1 or endpoints[0]["truth"].get("open") is not True:
        raise ValueError("recorded open-door endpoint unavailable")
    end=endpoints[0]
    def angle(entry):
        path=resolved["root"]/entry["capture_filename"]
        if path.is_symlink() or digest(path)!=entry["state_sha256"]:
            raise ValueError("recorded door calibration snapshot changed")
        state=read(path)["state"]
        q=state.get("registry",state)["object_registry"][OBJECTS["microwave"]]["joint_pos"]
        if not isinstance(q,list) or len(q)!=1 or not math.isfinite(float(q[0])):
            raise ValueError("one finite recorded microwave hinge position required")
        return float(q[0])
    initial,target=angle(start),angle(end)
    tol=float(resolved["bundle"]["settings"]["yaw_tolerance_rad"])
    if abs(target-initial)<=tol or start["truth"].get("open") is not False:
        raise ValueError("recorded door calibration lacks actual opening")
    return dict(protocol="demonstrated-door-angle-v1",source_episode_id=resolved["bundle"]["source_episode_id"],
                start_frame=start["source"]["start_action_index"],end_frame=end_frame,
                start_rad=initial,target_rad=target,tolerance_rad=tol,
                start_sha256=start["state_sha256"],target_sha256=end["state_sha256"])


def calibrated_door(project,registry,resolved):
    if 'certified' in resolved:
        bundle=resolved['bundle']
        if not bundle.get('official_capture_job') or not bundle.get('official_capture_report_sha256'):
            raise ValueError('certified door requires its exact recorded native calibration capture')
        resolved=load_capture(project,registry,bundle['official_capture_job'],
                              expected_sha=bundle['official_capture_report_sha256'])
    return capture_door_completion(resolved)


def diagnostic_plan(project,registry,selection,source_episode_id,*,rollouts,seed,attempt,
                    record_video,checkpoint_sha256,task_prompt,seed_stride=1,environment_id=None,stage_budget_steps=None,door_condition=None,capture_job_id=None,stage_gripper_intervention=None,stage_base_pose=None,navigation_observation_mode=None,require_certificate=False):
    if task_prompt!=registry.task_prompt or selection.language!='task':
        raise ValueError('stage diagnostics require the exact original task prompt')
    if type(rollouts) is not int or not 1<=rollouts<=20:
        raise ValueError('diagnostic rollout count must be 1..20')
    if stage_budget_steps is not None and (type(stage_budget_steps) is not int or not 1 <= stage_budget_steps <= 10000 or selection.execution != 'independent' or len(selection.stage_ids) != 1):
        raise ValueError('explicit stage budget requires one independent stage, 1..10000 steps')
    if door_condition is not None and (door_condition not in ('open','closed') or selection.execution!='independent' or list(selection.stage_ids)!=['task040_1967bff4ce71']):
        raise ValueError('door intervention requires the independent Task40 grasp stage')
    from .stage_runner import validate_navigation_window, REAL_NAV_ANCHOR, REAL_NAV_SEEDS, NAVIGATION_BUDGETS
    from .stage_runner import NAVIGATION_STAGES, TASK40_CONTINUOUS_BOUNDARY
    validate_navigation_window(navigation_observation_mode,execution=selection.execution,stage_ids=selection.stage_ids)
    if navigation_observation_mode is not None and (not capture_job_id or stage_budget_steps is not None
            or door_condition is not None or stage_gripper_intervention is not None or environment_id is not None or stage_base_pose is not None):
        raise ValueError("navigation observation requires exact capture and fixed single-environment budget")
    from .stage_runner import validate_stage_gripper_scope
    intervention = validate_stage_gripper_scope(stage_gripper_intervention,
        execution=selection.execution, stage_ids=selection.stage_ids)
    from .stage_runner import validate_stage_base_pose, valid_base_pose_batch, BASE_POSE_CHECKPOINT, BASE_POSE_CAPTURE
    pose = validate_stage_base_pose(stage_base_pose, execution=selection.execution, stage_ids=selection.stage_ids)
    if pose is not None and (source_episode_id != 8180 or checkpoint_sha256 != BASE_POSE_CHECKPOINT
            or capture_job_id != BASE_POSE_CAPTURE or stage_budget_steps != 858
            or not valid_base_pose_batch(seed, rollouts) or type(seed_stride) is not int or seed_stride != 1
            or environment_id is not None or intervention is not None or door_condition is not None):
        raise ValueError('base pose requires frozen ep8180 capture/checkpoint/858 ticks/seeds42..46')
    if intervention is not None and door_condition is not None:
        raise ValueError("stage gripper intervention cannot combine a door state intervention")
    anchor=navigation_observation_mode==REAL_NAV_ANCHOR
    if anchor and (source_episode_id!=8180 or checkpoint_sha256!=BASE_POSE_CHECKPOINT or capture_job_id!=BASE_POSE_CAPTURE
            or seed not in REAL_NAV_SEEDS or rollouts!=1 or seed_stride!=1 or not record_video):
        raise ValueError("real navigation anchor requires frozen single seed and native source")
    if require_certificate:
        resolved=selected_bundle(project,registry,source_episode_id=source_episode_id)
        if capture_job_id is not None and resolved['bundle'].get('official_capture_job')!=capture_job_id:
            raise ValueError('capture does not match published physical certificate')
        available=resolved['certified']
    else:
        resolved=(load_capture(project,registry,capture_job_id) if capture_job_id is not None else
                  selected_capture(project,registry,source_episode_id,stage_ids=selection.stage_ids))
        available=resolved['available']
    if not set(selection.stage_ids) <= {r['stage_id'] for r in available.values()}:
        raise ValueError('pinned capture lacks selected stages')
    bundle=resolved['bundle']
    if source_episode_id!=bundle['source_episode_id']:
        raise ValueError('selected held-out source episode has no certified native snapshots')
    from .task40_predicates import STAGE_IDS
    door_completion=calibrated_door(project,registry,resolved) if STAGE_IDS[1] in selection.stage_ids else None
    planned=evaluation_plan(registry,selection,source_episode_id)
    if planned['route']!='diagnostic_stage':
        raise ValueError('full task must retain native route')
    occurrences={o.occurrence_id:o for o in registry.episodes[source_episode_id]}
    units=[]
    continuous_boundary_candidate=(TASK40_CONTINUOUS_BOUNDARY
        if (navigation_observation_mode is None and selection.execution=='continuous'
            and tuple(selection.stage_ids)==NAVIGATION_STAGES) else None)
    for repeat in range(rollouts):
        for raw in planned['units']:
            prefix = environment_id+'-' if environment_id else ''
            unit=dict(raw,unit_id=f"{prefix}{raw['unit_id']}-r{repeat+1:03d}-a{attempt:02d}",
                seed=(seed+repeat*seed_stride)%2**32,attempt=attempt,hold_steps=bundle['settings']['hold_steps'])
            stages=[]
            budgets={}
            previous=None
            for stage in raw['stages']:
                oid=stage['occurrence_id']
                if oid not in available:
                    raise ValueError('selected stage lacks native snapshot: '+stage['stage_id'])
                row=available[oid]
                stages.append(dict(stage,goal_ref=row['goal_ref']))
                o=occurrences[oid]
                if pose is not None and (o.start != 780 or bundle['entries'][oid]['source']['start_action_index'] != 780):
                    raise ValueError('base pose requires exact frame780 snapshot')
                gap=0 if previous is None else max(0,o.start-previous.end)
                budgets[oid]=max(unit['hold_steps'],2*(o.end-o.start+gap)) if stage_budget_steps is None else stage_budget_steps
                from .isaac_stage_backend import DOOR_OPEN_STAGE, DOOR_CLOSE_STAGE, DOOR_HOLD_TICKS
                required_hold = max(unit['hold_steps'], DOOR_HOLD_TICKS) if stage['stage_id'] in (DOOR_OPEN_STAGE, DOOR_CLOSE_STAGE) else unit['hold_steps']
                if budgets[oid] < required_hold:
                    raise ValueError('stage budget shorter than goal hold requirement')
                previous=o
            if anchor and [bundle['entries'][s['occurrence_id']]['source']['start_action_index'] for s in stages]!=[0,780]:
                raise ValueError('real navigation anchor requires actual f0 prefix and f780 target')
            first = stages[0]
            validate_capture_entry(first["stage_id"], bundle["entries"][first["occurrence_id"]]["truth"],
                                   door_condition=door_condition)
            unit.update(stages=stages,budgets=budgets,missing=[],
                state_ref=available[stages[0]['occurrence_id']]['state_ref'])
            if (continuous_boundary_candidate is not None
                    and tuple(budgets.values())==NAVIGATION_BUDGETS):
                unit['continuous_boundary_protocol']=continuous_boundary_candidate
            if navigation_observation_mode is not None:
                if tuple(budgets.values()) != NAVIGATION_BUDGETS:
                    raise ValueError("capture does not match fixed 1560+858 navigation observation budget")
                unit.update(navigation_observation_mode=navigation_observation_mode,engineering_only=True)
            if door_condition is not None:
                unit['door_condition']=door_condition
            if intervention is not None:
                unit['stage_gripper_intervention'] = dict(intervention)
            if pose is not None:
                unit['stage_base_pose'] = dict(pose)
            if record_video:
                unit['video_ref']='videos/'+unit['unit_id']+'.mp4'
            units.append(unit)
    continuous_boundary_protocol=(continuous_boundary_candidate
        if units and all(u.get('continuous_boundary_protocol')==continuous_boundary_candidate for u in units)
        else None)
    return dict(protocol=PROTOCOL,scene_protocol=bundle.get('protocol',SCENE_PROTOCOL),
                snapshot_source='certified_bundle' if require_certificate else 'direct_capture',expert_replay_required=require_certificate,
                **({'source_capture_job':bundle.get('official_capture_job')} if require_certificate else {}),stage_budget_steps=stage_budget_steps,door_condition=door_condition,
                **(dict(navigation_observation_mode=navigation_observation_mode,engineering_only=True,
                        research_denominator_eligible=False) if navigation_observation_mode is not None else {}),
                **({'door_completion':door_completion} if door_completion is not None else {}),
                **({'continuous_boundary_protocol':continuous_boundary_protocol}
                   if continuous_boundary_protocol is not None else {}),
                **({'research_denominator_eligible':False}
                   if continuous_boundary_protocol is not None else {}),
                **({'stage_gripper_intervention':intervention} if intervention is not None else {}),
                **({'stage_base_pose':pose, 'engineering_only':True, 'research_denominator_eligible':False,
                    'seed_scope':'simulator_process_only', 'policy_rng_pairing_verified':False} if pose is not None else {}),
                legacy_equivalence_verified=False,source_episode_id=source_episode_id,
                registry_sha256=registry.sha256,bundle_job=resolved['job_id'],
                bundle_sha256=resolved['sha256'],checkpoint_sha256=checkpoint_sha256,
                task_prompt=task_prompt,selection=dict(stage_ids=list(selection.stage_ids),
                    execution=selection.execution,language=selection.language),
                stage_labels={s.stage_id:s.label for s in registry.stages},
                source_sha256={name:digest(Path(project)/name) for name in EXECUTION_SOURCES + (BASE_POSE_SOURCES if pose is not None or anchor else ())},
                units=units)


def publication(project, job_id, *, preview=True, expected_revision=None):
    """Publish only a fully verified completed job, replacing stale pointers by CAS.

    Existing valid certificates cannot be displaced through this repair path.
    The previous pointer is retained alongside immutable certification evidence.
    """
    import fcntl
    import hashlib
    import os
    import tempfile

    if type(preview) is not bool:
        raise ValueError('explicit boolean preview required')
    root = catalog_root(project)
    registry = StageRegistry.load(root/'task040.json')
    resolved = load_bundle(project, registry, job_id, verify_files=True)
    episode = resolved['bundle']['source_episode_id']
    path = root/('task040.native.json' if episode == 8180 else
                 f'task040.episode{episode}.native.json')
    value = dict(job_id=job_id, bundle_sha256=resolved['sha256'])

    def prepare():
        if path.is_symlink():
            raise ValueError('catalog pointer must not be a symlink')
        prior = read(path) if path.exists() else None
        if prior is not None and (not isinstance(prior, dict)
                or set(prior) != {'job_id', 'bundle_sha256'}):
            raise ValueError('malformed previous pointer; administrator review required')
        if prior is not None and prior != value:
            try:
                old = load_bundle(project, registry, prior['job_id'],
                                  expected_sha=prior['bundle_sha256'], verify_files=True)
            except (ValueError, OSError, KeyError, TypeError) as error:
                stale_reason = str(error)
            else:
                raise ValueError('current certificate remains valid; replacement not permitted')
        else:
            stale_reason = None
        result = dict(job_id=job_id, bundle_sha256=resolved['sha256'],
                      source_episode_id=episode, registry_sha256=registry.sha256,
                      certified_stage_ids=sorted({r['stage_id'] for r in resolved['certified'].values()}),
                      previous_pointer=prior, stale_reason=stale_reason,
                      already_published=prior == value)
        revision = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
        return dict(result, expected_revision=revision)

    if preview:
        return dict(prepare(), state='preview')
    lock_path = root/'.stage-publication.lock'
    with os.fdopen(os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), 'r+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = prepare()
        if expected_revision != result['expected_revision']:
            raise ValueError('catalog or certificate changed; obtain a fresh preview')
        if result['already_published']:
            return dict(result, state='published')
        # Recheck the new bundle under the same lock before changing the pointer.
        checked = load_bundle(project, registry, job_id, expected_sha=resolved['sha256'], verify_files=True)
        if checked['bundle']['source_episode_id'] != episode:
            raise ValueError('certificate episode changed')
        prior = result['previous_pointer']
        if prior is not None:
            old_sha = hashlib.sha256(json.dumps(prior, sort_keys=True).encode()).hexdigest()
            backup = path.with_name(path.name + '.previous-' + old_sha + '.json')
            if backup.is_symlink():
                raise ValueError('catalog history must not be a symlink')
            if backup.exists():
                if read(backup) != prior:
                    raise ValueError('catalog history identity mismatch')
            else:
                with backup.open('x', encoding='utf-8') as stream:
                    json.dump(prior, stream, indent=2)
                    stream.flush()
                    os.fsync(stream.fileno())
        fd, temp = tempfile.mkstemp(prefix=path.name+'.', dir=root)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump(value, stream, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, path)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
        return dict(result, state='published')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--job',required=True)
    p.add_argument('--write',action='store_true')
    a=p.parse_args()
    root=catalog_root(a.project)
    registry=StageRegistry.load(root/'task040.json')
    resolved=load_bundle(a.project,registry,a.job)
    value=dict(job_id=a.job,bundle_sha256=resolved['sha256'])
    source_episode_id=resolved['bundle']['source_episode_id']
    path=root/('task040.native.json' if source_episode_id==8180 else
               f'task040.episode{source_episode_id}.native.json')
    if path.is_symlink() or (path.exists() and read(path)!=value):
        raise ValueError('catalog already points to different certification; explicit administrator replacement required')
    if a.write and not path.exists():
        with path.open('x',encoding='utf-8') as stream:
            json.dump(value,stream,indent=2)
    print(json.dumps(dict(pointer=str(path),state='published' if a.write else 'preview',
        source_episode_id=resolved['bundle']['source_episode_id'],
        certified_stage_ids=[r['stage_id'] for r in resolved['certified'].values()],
        scene_protocol=resolved['bundle']['protocol'],legacy_equivalence_verified=False)))


if __name__=='__main__':
    main()
