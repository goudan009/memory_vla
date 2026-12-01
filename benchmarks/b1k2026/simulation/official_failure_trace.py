"""Measure the four failed Task40 stages without changing certification.

Reuse the audited official candidates and existing 30Hz restore pipeline.
Derived carry/place scenes are engineering evidence, never a published bundle.
"""
import math
import shutil
from pathlib import Path

from benchmarks.b1k2026.data.manifest import digest
from benchmarks.b1k2026.evaluation.task40_predicates import STAGE_IDS, Task40Predicates
from .official_stage_certify import goal_for
from .official_stage_store import OfficialSceneStore, FORMAT, state_fields
from .official_replay import pose_inventory, scene_bindings
from .semantic_trace import physical_observation
from .stage_states import action_digest
from .stage_scene import load_raw_scene
from .stage_certify import validate_settings

MODE = 'official_stage_failure_trace'
FROZEN_SETTINGS = dict(seed=42, propagation_steps=4, roundtrip_atol=0.002,
    stability_atol=0.003, position_tolerance_m=0.03, yaw_tolerance_rad=0.03,
    hold_steps=3)


def navigation_errors(pose, target):
    """Read continuous XY/yaw errors without changing the production predicate."""
    p, q = pose['position'], pose['quaternion']
    x, y, z, w = q
    values = [*p, *q, *target['xy'], target['yaw']]
    if len(p) != 3 or len(q) != 4 or not all(math.isfinite(v) for v in values):
        raise ValueError('invalid native pose')
    yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    diff = yaw-target['yaw']
    return dict(position_error_m=math.hypot(p[0]-target['xy'][0], p[1]-target['xy'][1]),
                yaw_error_rad=abs(math.atan2(math.sin(diff), math.cos(diff))))


def trace_plan(requests):
    by_stage = {row['stage_id']: row for row in requests}
    if len(requests) != 8 or set(by_stage) != set(STAGE_IDS):
        raise ValueError('exact eight-stage held-out source required')
    rows = [by_stage[s] for s in STAGE_IDS]
    if any(a['end_action_index_exclusive'] > b['start_action_index'] for a,b in zip(rows, rows[1:])):
        raise ValueError('overlapping stage intervals')
    return rows


def run(spec, output, write):
    import json
    import omnigibson as og
    from omnigibson.eval.utils.eval_utils import seed_everything
    settings = validate_settings(spec['certification'])
    if settings != FROZEN_SETTINGS:
        raise ValueError('failure trace must preserve 19-report frozen settings')
    requests = trace_plan(spec['requests']['requests'])
    if spec['max_actions'] != requests[5]['end_action_index_exclusive']:
        raise ValueError('trace budget must end at audited placement boundary')
    packet = spec['official_capture']
    raw = requests[0]
    if packet['matched_group'] != raw['raw_group']:
        raise ValueError('audited demo group changed')
    seed_everything(settings['seed'])
    env, robot, identity, actions, _ = load_raw_scene(raw, spec['behavior_root'],
        spec['registry_sha256'], spec['behavior_revision'])
    root = output.parent
    snapshots = root/'trace-snapshots'
    snapshots.mkdir(exist_ok=False)
    store = OfficialSceneStore(snapshots, og.sim, env, robot, identity)
    sha_actions = action_digest(actions)
    report = dict(mode=MODE, passed=False, execution_verified=False,
        restore_verified=False, source_sha256=spec['source_sha256'],
        registry_sha256=spec['registry_sha256'], identity=identity,
        official_capture_job=packet['job_id'],
        official_capture_report_sha256=packet['report_sha256'],
        settings=settings, navigation={}, carry={}, derived_candidates={},
        errors={})
    write(output, report)

    def restore(row):
        oid = row['occurrence_id']
        candidate = packet['candidates'][oid]
        sha = candidate['sha256']
        source = Path(candidate['path'])
        if source.is_symlink() or digest(source) != sha:
            raise ValueError('official snapshot changed')
        dest = snapshots/(sha+'.scene.json')
        if not dest.exists():
            with source.open('rb') as reader, dest.open('xb') as writer:
                shutil.copyfileobj(reader, writer)
        if digest(dest) != sha:
            raise ValueError('snapshot copy mismatch')
        entry = dict(state_ref='native-state:'+sha, state_sha256=sha, snapshot_format=FORMAT,
            identity=identity, source=dict(row, source_action_sha256=sha_actions),
            bindings=candidate['bindings'], pose_inventory=candidate['pose_inventory'],
            truth=candidate['truth'], restore_verified=False)
        env.reset()
        return store.probe_restore(entry, propagation_steps=settings['propagation_steps'],
            roundtrip_atol=settings['roundtrip_atol'], stability_atol=settings['stability_atol'])

    def step(index):
        _, _, terminated, truncated, _ = env.step(actions[index])
        return bool(terminated[0] or truncated[0])

    for idx in (0, 2):
        row = requests[idx]
        oid = row['occurrence_id']
        result = report['navigation'][oid] = dict(samples=[], completed=False)
        try:
            proof = restore(row)
            result['restore'] = proof
            if not proof['roundtrip']['passed'] or not proof['stability']['passed']:
                raise ValueError('original restoration gate failed')
            ref = 'goal:'+oid
            goal = goal_for(row, packet['frames'], settings)
            result['goal'] = goal
            def sample(frame):
                pos, quat = robot.get_position_orientation()
                pose = dict(position=pos.tolist(), quaternion=quat.tolist())
                predicate = Task40Predicates(env.scene, robot, {ref: goal})
                truth = predicate.truth(ref)
                result['samples'].append(dict(frame=frame, pose=pose, truth=truth,
                    goal=predicate.goal(ref), **navigation_errors(pose,goal['navigation'])))
            start, end = row['start_action_index'], row['end_action_index_exclusive']
            sample(start)
            stable = peak = 0
            for i in range(start,end):
                done = step(i)
                sample(i+1)
                stable = stable+1 if result['samples'][-1]['goal'] else 0
                peak = max(peak, stable)
                if (i-start+1)%30==0:
                    write(output,report)
                if done:
                    result['terminated_at'] = i+1
                    break
            result.update(completed=result['samples'][-1]['frame']==end,
                maximum_consecutive_goal_ticks=peak,
                original_goal_passed=peak>=settings['hold_steps'])
        except Exception as exc:
            report['errors'][oid] = str(exc)
        write(output,report)

    # The audited grasp candidate can physically establish assisted-grasp.
    # Execute the original contiguous actions, including annotation gaps,
    # without reset, snapshot injection or manually creating a joint.
    result = report['carry']
    row = requests[3]
    start, end = row['start_action_index'], requests[5]['end_action_index_exclusive']
    result.update(source_occurrence=row['occurrence_id'], start=start,end=end,
                  samples=[], completed=False)
    try:
        proof = restore(row)
        result['restore'] = proof
        if not proof['roundtrip']['passed'] or not proof['stability']['passed']:
            raise ValueError('grasp start did not pass existing restore gate')
        goals = {'goal:'+r['occurrence_id']:goal_for(r,packet['frames'],settings)
                 for r in requests[3:6]}
        starts = {r['start_action_index']:r for r in requests[4:6]}
        def sample(frame):
            observation = physical_observation(env,frame)
            result['samples'].append(dict(frame=frame, robot_pose=observation['robot_pose'],
                bag_pose=observation['object_poses']['bag'], truth=observation['truth'],
                grasp_by_arm=observation['grasp_by_arm']))
            if frame not in starts:
                return
            candidate_row = starts[frame]
            oid = candidate_row['occurrence_id']
            ref = 'goal:'+oid
            predicate = Task40Predicates(env.scene,robot,goals)
            precondition = predicate.precondition(dict(stage_id=candidate_row['stage_id'],goal_ref=ref))
            # Never present a missing grasp as a valid candidate.
            candidate = dict(frame=frame, source=candidate_row, precondition=precondition,
                initial_goal_false=not predicate.goal(ref), truth=observation['truth'],
                restore_verified=False, origin='native_contiguous_grasp_action_replay')
            if precondition and candidate['initial_goal_false'] and observation['truth']['held']:
                path = root/('derived-'+oid+'.scene.json')
                if path.exists():
                    raise ValueError('derived snapshot already exists')
                og.sim.save(json_paths=[str(path)])
                fields = state_fields(json.loads(path.read_text()),robot.name)
                candidate.update(path=path.name,sha256=digest(path),
                    bindings=scene_bindings(env.scene,env.task),
                    pose_inventory=pose_inventory(env.scene,robot),
                    ag_obj_constraint_params=fields['ag_obj_constraint_params'])
            report['derived_candidates'][oid] = candidate
            write(output,report)
        sample(start)
        for i in range(start,end):
            done = step(i)
            sample(i+1)
            if (i-start+1)%30==0:
                write(output,report)
            if done:
                result['terminated_at'] = i+1
                break
        result['completed'] = result['samples'][-1]['frame']==end
    except Exception as exc:
        report['errors']['carry'] = str(exc)
    # A completed measurement can still reveal a failed skill. Never publish
    # or set restore_verified on the derived boundary states.
    report['passed'] = (not report['errors'] and len(report['navigation'])==2
        and all(v['completed'] for v in report['navigation'].values())
        and result['completed'])
    write(output,report)
    return 0 if report['passed'] else 1
