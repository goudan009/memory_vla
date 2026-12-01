"""Certification-side reuse of native AG scenes from an official failure trace.

This module has no launcher. The owning Workbench adapter must freeze its
inputs and obtain the coordinator's GPU slot before calling run(). Original
capture evidence, bundles and navigation thresholds remain unchanged.
"""
from pathlib import Path

from benchmarks.b1k2026.data.manifest import digest
from benchmarks.b1k2026.evaluation.task40_predicates import (
    navigation_reached, stage_goal, stage_precondition,
)
from .official_failure_trace import MODE, FROZEN_SETTINGS, navigation_errors, trace_plan
from .official_stage_certify import capture_evidence, goal_for, read
from .official_stage_store import state_fields

# Only the producer's physical/data dependencies, not unrelated UI/scheduling.
TRACE_SOURCES = (
    'benchmarks/b1k2026/simulation/official_failure_trace.py',
    'benchmarks/b1k2026/simulation/official_stage_store.py',
    'benchmarks/b1k2026/simulation/official_stage_certify.py',
    'benchmarks/b1k2026/simulation/stage_scene.py',
    'benchmarks/b1k2026/simulation/stage_states.py',
    'benchmarks/b1k2026/simulation/stage_certify.py',
    'benchmarks/b1k2026/evaluation/task40_predicates.py',
)


def remainder_measurement(request, samples, goal, settings):
    """Read existing contiguous physical samples using production predicates.

    A positive result is an original-run measurement, never a restore receipt.
    Include state-before-action[start], but count hold ticks only after actions.
    """
    start, end = request['start_action_index'], request['end_action_index_exclusive']
    rows = [s for s in samples if start <= s['frame'] <= end]
    if [s['frame'] for s in rows] != list(range(start, end + 1)):
        raise ValueError('complete contiguous state-before-action samples required')
    truths, errors = [], []
    for row in rows:
        truth = dict(row['truth'])
        if truth.get('grasp_unknown'):
            raise ValueError('unknown grasp in physical trace')
        if 'navigation' in goal:
            pose = row.get('robot_pose', row.get('pose'))
            truth['at_navigation_target'] = navigation_reached(
                pose['position'], pose['quaternion'], goal['navigation'])
            errors.append(dict(frame=row['frame'], **navigation_errors(pose, goal['navigation'])))
        truths.append(truth)
    values = [bool(stage_goal(request['stage_id'], t)) for t in truths]
    stable = peak = 0
    first = None
    for row, value in zip(rows[1:], values[1:]):
        stable = stable + 1 if value else 0
        peak = max(peak, stable)
        if stable >= settings['hold_steps'] and first is None:
            first = row['frame']
    result = dict(start=start, end=end, action_count=end-start,
        initial_precondition_true=bool(stage_precondition(request['stage_id'], truths[0])),
        initial_goal_false=not values[0], maximum_consecutive_goal_ticks=peak,
        goal_ticks=sum(values[1:]), first_stable_goal_frame=first,
        original_remainder_goal_passed=first is not None,
        held_samples=sum(t['held'] for t in truths),
        inside_samples=sum(t['inside'] for t in truths),
        final_truth=truths[-1], restore_verified=False)
    if errors:
        result['navigation'] = dict(
            best_xy=min(errors, key=lambda v: v['position_error_m']),
            best_yaw=min(errors, key=lambda v: v['yaw_error_rad']),
            final=errors[-1],
            xy_ticks=sum(v['position_error_m'] <= goal['navigation']['position_tolerance_m'] for v in errors[1:]),
            yaw_ticks=sum(v['yaw_error_rad'] <= goal['navigation']['yaw_tolerance_rad'] for v in errors[1:]))
    return result


def derived_evidence(project, trace_root, spec, occurrence_ids, *, report_sha256):
    """Validate existing native candidates; return the usual certification packet.

    Explicitly selecting only skill_4/5 avoids re-certifying the four previously
    accepted stages. AG is read from saved native JSON, never created/repaired.
    """
    root = Path(trace_root).resolve(strict=True)
    job, status = read(root/'plan.json'), read(root/'state.json')
    frozen = read(root/'restore-spec.json')
    report_path = root/'restore.official_stage_failure_trace.json'
    if digest(report_path) != report_sha256:
        raise ValueError('failure trace report differs from pinned evidence')
    report = read(report_path)
    if (job.get('id') != root.name or job['config'].get('mode') != MODE
            or job['stages'][0]['spec'] != frozen or status.get('status') != 'complete'
            or report.get('mode') != MODE or report.get('passed') is not True
            or report.get('restore_verified') is not False
            or report.get('execution_verified') is not False or report.get('errors')
            or report['settings'] != FROZEN_SETTINGS or spec['certification'] != FROZEN_SETTINGS
            or spec['requests'].get('split') != 'validation'
            or frozen['certification'] != FROZEN_SETTINGS
            or report['source_sha256'] != frozen['source_sha256']
            or report['registry_sha256'] != spec['registry_sha256']):
        raise ValueError('completed frozen official failure trace required')
    for key in ('requests', 'official_source', 'behavior_revision'):
        if frozen[key] != spec[key]:
            raise ValueError('derived source differs from requested '+key)
    for name in TRACE_SOURCES:
        if digest(Path(project)/name) != frozen['source_sha256'].get(name):
            raise ValueError('physical trace producer changed: '+name)
    capture_root = root.parent/report['official_capture_job']
    packet = capture_evidence(project, capture_root, spec)
    if (packet != frozen['official_capture']
            or packet['report_sha256'] != report['official_capture_report_sha256']
            or digest(Path(spec['official_source']['path'])) != spec['official_source']['sha256']):
        raise ValueError('upstream capture or raw bytes changed')
    rows = trace_plan(spec['requests']['requests'])
    allowed = {r['occurrence_id']: r for r in rows[4:6]}
    ids = tuple(occurrence_ids)
    if not ids or len(set(ids)) != len(ids) or any(oid not in allowed for oid in ids):
        raise ValueError('explicit unique carry/place occurrences required')
    carry = report['carry']
    if (carry.get('completed') is not True or carry['start'] != rows[3]['start_action_index']
            or carry['end'] != rows[5]['end_action_index_exclusive']
            or not all(carry['restore'][k]['passed'] is True for k in ('roundtrip', 'stability'))
            or [s['frame'] for s in carry['samples']] != list(range(carry['start'], carry['end']+1))):
        raise ValueError('contiguous native grasp replay proof required')
    candidates, measurements = {}, {}
    for oid in ids:
        request = allowed[oid]
        candidate = report['derived_candidates'][oid]
        if (candidate['source'] != request or candidate['frame'] != request['start_action_index']
                or candidate.get('origin') != 'native_contiguous_grasp_action_replay'
                or candidate.get('restore_verified') is not False
                or candidate.get('precondition') is not True or candidate.get('initial_goal_false') is not True
                or Path(candidate['path']).name != candidate['path']):
            raise ValueError('derived candidate source/precondition mismatch: '+oid)
        path = root/candidate['path']
        scene = read(path)
        if digest(path) != candidate['sha256']:
            raise ValueError('derived snapshot bytes changed: '+oid)
        robot = candidate['bindings']['agent.n.01_1']['name']
        bag = candidate['bindings']['popcorn__bag.n.01_1']['name']
        ag = state_fields(scene, robot)['ag_obj_constraint_params']
        sample = carry['samples'][candidate['frame']-carry['start']]
        if (ag != candidate['ag_obj_constraint_params']
                or not any(v and v.get('target_obj') == bag for v in ag.values())
                or sample['truth'] != candidate['truth'] or sample['truth'].get('held') is not True
                or sample['truth'].get('grasp_unknown') is not False):
            raise ValueError('candidate lacks recorded native bag grasp: '+oid)
        goal = goal_for(request, packet['frames'], FROZEN_SETTINGS)
        measurement = remainder_measurement(request, carry['samples'], goal, FROZEN_SETTINGS)
        if not measurement['initial_precondition_true'] or not measurement['initial_goal_false']:
            raise ValueError('derived initial physical gate failed: '+oid)
        candidates[oid] = dict(candidate, request=request, path=str(path))
        measurements[oid] = measurement
    return dict(packet, candidates=candidates, derivation=dict(
        trace_job=root.name, trace_report_sha256=digest(report_path),
        trace_spec_sha256=digest(root/'restore-spec.json'),
        identity=report['identity'], occurrence_ids=list(ids),
        original_remainder_measurements=measurements, restore_verified=False))


def run(spec, output, write, *, project, trace_root, occurrence_ids, trace_report_sha256):
    """Called ONLY by the existing Workbench worker after preview/slot approval.

    Revalidate evidence at execution time, then reuse the existing native
    roundtrip/stability/precondition/remainder certification without overrides.
    All output is in the worker's fresh directory; nothing is auto-published.
    """
    from .official_stage_certify import CERTIFY, run as certify
    packet = derived_evidence(project, trace_root, spec, occurrence_ids,
        report_sha256=trace_report_sha256)
    selected = [r for r in spec['requests']['requests'] if r['occurrence_id'] in packet['candidates']]
    narrowed = dict(spec, official_capture=packet,
        requests=dict(spec['requests'], requests=selected))

    def write_with_origin(path, value):
        if 'identity' in value and value['identity'] != packet['derivation']['identity']:
            raise ValueError('derived native scene identity changed')
        write(path, dict(value, derived_evidence=packet['derivation']))

    return certify(narrowed, output, write_with_origin, CERTIFY)
