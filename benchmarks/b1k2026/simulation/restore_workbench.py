"""Held-out raw restore preflight on the existing Benchmark job lifecycle."""
from importlib import import_module
import json
from pathlib import Path
import re
import shlex
import subprocess

from benchmarks.b1k2026.evaluation.snapshot_requests import requests
from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin, B1K2026_BEHAVIOR_REVISION
from benchmarks.b1k2026.data.manifest import digest
from .official_replay import MODES as OFFICIAL_MODES, CAPTURE, SMOKE
from .official_stage_certify import MODES as OFFICIAL_CERT_MODES, CERTIFY, CALIBRATE

from .official_failure_trace import MODE as FAILURE_TRACE, FROZEN_SETTINGS
from .door_tail_capture import MODE as DOOR_TAIL
from .geometry_capture import MODE as GEOMETRY_CAPTURE
from .runtime_pool import WARM_AA_MODE

KIND = 'b1k2026_stage_restore'
MODES = ('legacy_initial_state', 'native_scene_action_rebuild')
CERTIFY_MODE = 'native_stage_certification'
FRAME0_MODE = 'native_frame0_full_replay'
FRAME0_PREFIX_MODE = 'native_frame0_prefix_replay'
FRAME0_MODES = (FRAME0_MODE, FRAME0_PREFIX_MODE)
PREFIX_SOURCES = (
    'benchmarks/b1k2026/evaluation/spatial_truth.py',
    'benchmarks/b1k2026/evaluation/common_motion.py',
    'benchmarks/b1k2026/simulation/task40_load_readback.py',
    'workbench/artifacts/r1pro_control_pose.py',
    'benchmarks/b1k2026/simulation/single_arm_pilot.py',
)
SOURCES = [
    'benchmarks/b1k2026/simulation/restore_workbench.py',
    'benchmarks/b1k2026/simulation/restore_probe.py',
    'benchmarks/b1k2026/simulation/heldout_exact.py',
    'benchmarks/b1k2026/simulation/official_failure_trace.py',
    'benchmarks/b1k2026/simulation/official_raw.py',
    'benchmarks/b1k2026/simulation/official_replay.py',
    'benchmarks/b1k2026/simulation/official_stage_store.py',
    'benchmarks/b1k2026/simulation/official_stage_certify.py',
    'benchmarks/b1k2026/simulation/semantic_trace.py',
    'benchmarks/b1k2026/simulation/stage_scene.py',
    'benchmarks/b1k2026/simulation/stage_states.py',
    'benchmarks/b1k2026/simulation/stage_certify.py',
    'benchmarks/b1k2026/evaluation/stage_runner.py',
    'benchmarks/b1k2026/evaluation/task40_predicates.py',
    'benchmarks/b1k2026/simulation/environment.py',
    'benchmarks/b1k2026/evaluation/snapshot_requests.py',
    'benchmarks/b1k2026/evaluation/evaluator.py',
    'benchmarks/b1k2026/evaluation/workbench.py',
    'benchmarks/b1k2026/stages/registry.py',
    'workbench/jobs/benchmarks.py', 'workbench/jobs/benchmark_worker.py',
]

FRAME0_CAPTURE_SOURCE_SHA256 = {
    'benchmarks/b1k2026/simulation/restore_workbench.py':
        '99cfcea57df3cf2f1ca1dce26ef7761bb392dfdaf46c82b214c73aac67d5588f',
    'benchmarks/b1k2026/simulation/restore_probe.py':
        '309eca35b91492b446439d4f53a9f63a6ed18de269e81b9255569504af539ddf',
}


def frame0_capture_evidence(project, directory, spec):
    """Bind the frame-zero candidate to the strict official capture certificate."""
    import re
    from .official_stage_certify import capture_evidence
    directory = Path(directory).resolve(strict=True)
    parent_path = directory/'restore.json'
    if parent_path.is_symlink() or not parent_path.is_file():
        raise ValueError('completed official capture parent receipt required')
    parent = json.loads(parent_path.read_text())
    report_path = directory/'restore.official_state_capture.json'
    if (parent.get('passed') is not True
            or parent.get('official_probe_mode') != CAPTURE
            or type(parent.get('native_returncodes', {}).get(CAPTURE)) is not int
            or parent['native_returncodes'][CAPTURE] != 0
            or not any(row.get('mode') == CAPTURE and row.get('outcome') == 'probe_passed'
                       and row.get('child_report') == report_path.name
                       for row in parent.get('attempts', []))):
        raise ValueError('completed official capture parent receipt/child return code required')
    certified = capture_evidence(project, directory, spec)
    report = json.loads(report_path.read_text())
    recorded_sources = report.get('source_sha256', {})
    prefix=spec.get('modes')==[FRAME0_PREFIX_MODE]
    sources=(*SOURCES,*PREFIX_SOURCES) if prefix else SOURCES
    for name in sources:
        current = digest(project/name)
        accepted = {current}
        historical = FRAME0_CAPTURE_SOURCE_SHA256.get(name)
        if historical is not None and not prefix:
            accepted.add(historical)
        if recorded_sources.get(name) not in accepted:
            raise ValueError('frame-0 capture compatibility source changed: '+name)
    candidate = certified['candidates'].get('skill_0')
    row = spec['requests']['requests'][0]
    if not isinstance(candidate, dict) or candidate.get('request') != row:
        raise ValueError('frame-0 capture request mismatch')
    # capture_evidence already rejects non-relative paths and symlinks before
    # returning an absolute, resolved candidate path.
    if row.get('start_action_index') != 0:
        raise ValueError('frame-0 capture is not the exact skill_0 boundary')
    path = directory/candidate['path']
    if '0' not in certified['frames'] or candidate.get('restore_verified') is not False:
        raise ValueError('capture is not an uncertified before-action frame-zero candidate')
    if not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[a-f0-9]{8}', directory.name):
        raise ValueError('invalid official capture job identity')
    packet=dict(job_id=directory.name, report_sha256=certified['report_sha256'],
                parent_report_sha256=digest(parent_path),
                report_source_sha256=recorded_sources, matched_group=certified['matched_group'],
                candidate=candidate)
    if prefix:
        from .restore_probe import validate_prefix_reference
        reference=report.get('frame0_prefix_reference')
        frozen=json.loads((directory/'restore-spec.json').read_text())
        if frozen.get('frame0_prefix_reference') is not True or frozen.get('max_actions')!=spec['max_actions']:
            raise ValueError('fresh source-matched official prefix capture required')
        rows=validate_prefix_reference(reference,spec['max_actions'])
        reference_sha=_frame0_contract_sha256(reference)
        if (parent.get('prefix_reference_sha256')!=reference_sha
                or parent.get('prefix_reference_rows')!=len(rows)
                or parent.get('full_source_action_sha256')!=reference["full_source_action_sha256"]
                or parent.get('prefix_capture_child_sha256')!=certified['report_sha256']):
            raise ValueError('official prefix reference parent/child receipt differs')
        packet.update(prefix_reference_sha256=reference_sha,prefix_reference_rows=len(rows),
                      full_source_action_sha256=reference["full_source_action_sha256"])
    return packet


def _frame0_contract_sha256(spec):
    import hashlib
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


# (fixed module, exported preparer, extra source bindings).
_PREPARERS = {
    DOOR_TAIL: ('door_tail_capture', 'prepare', ()),
    'task40_expert_se3_candidate': ('expert_se3_candidate', 'prepare', ()),
    'task40_expert_door_se3': ('expert_door_se3', 'prepare', ()),
    'task40_paired_door_speed': ('paired_door_speed', 'prepare', ()),
    'task40_in_situ_hold_v1': ('task40_in_situ_hold', 'prepare', ()),
    'p1_recovery': ('p1_recovery', 'prepare', ()),
    'motion_tactile_replay': ('tactile_replay', 'prepare', ()),
    'control_scope_source': ('behavior_acceptance', 'prepare_scope_source', ()),
    'control_scope_replay': ('control_scope_replay', 'prepare', ()),
    'parameterized_stage_eval': ('parameterized_stage', 'prepare', ()),
    'grasp_follow_v007': ('grasp_follow_v007', 'prepare', ()),
    'visual_pathway_v005': ('..diagnostics.visual_pathway_v005', 'prepare', ()),
    'target_shift_v004': ('target_shift_v004', 'prepare', ()),
    'single_arm_pilot': ('single_arm_pilot', 'prepare', ()),
    'behavior_earlier_policy': ('behavior_earlier_policy', 'prepare', ()),
    'behavior_earlier_positive': ('behavior_earlier', 'prepare', ()),
    'behavior_policy_takeover': ('behavior_takeover', 'prepare', ()),
    'behavior_train_readback': ('behavior_acceptance', 'prepare', ()),
    'native_spatial_capture': ('spatial_capture', 'prepare', (SOURCES,)),
    GEOMETRY_CAPTURE: ('geometry_capture', 'prepare', (SOURCES,)),
}


def prepare(manager, request, *, identity_only=False):
    mode = request.get('mode')
    if 'isaac_performance_profile' in request:
        from benchmarks.b1k2026.evaluation.fast_evaluator import PROFILES

        profile = request['isaac_performance_profile']
        if mode != 'p1_recovery' or profile not in PROFILES[1:]:
            raise ValueError('Isaac performance profile requires P1 recovery and a registered opt-in profile')
    if mode in ('task40_load_readback_v1', WARM_AA_MODE):
        if identity_only and mode == WARM_AA_MODE:
            raise ValueError("same-scene engineering validation is not an A3 waitable")
        if Path(manager.root).resolve() == Path('/nvme3/projects/memory_vla'):
            from .task40_load_gateway import prepare as prepare_load_readback
        elif mode == WARM_AA_MODE:
            from .task40_load_readback import prepare_same_scene_batch as prepare_load_readback
        else:
            from .task40_load_readback import prepare as prepare_load_readback
        return (prepare_load_readback(manager, request, identity_only=True) if identity_only
                else prepare_load_readback(manager, request))
    if identity_only:
        raise ValueError("only A3 mass diagnostics have a resource wait identity preview")
    route = _PREPARERS.get(mode) if isinstance(mode, str) else None
    if route:
        module, name, extra = route
        adapter = import_module(module if module.startswith('.') else '.' + module, __package__)
        prepare_native = getattr(adapter, name)
        if 'isaac_performance_profile' not in request:
            return prepare_native(manager, request, *extra)
        baseline = dict(request)
        del baseline['isaac_performance_profile']
        plan = prepare_native(manager, baseline, *extra)
        stage, = plan['stages']
        spec = stage['spec']
        source = 'benchmarks/b1k2026/evaluation/fast_evaluator.py'
        spec['source_sha256'][source] = digest(manager.root / source)
        plan['source_files'].append(source)
        spec['isaac_performance_profile'] = plan['config']['isaac_performance_profile'] = profile
        return plan
    from workbench.jobs.benchmarks import local_gpus
    if set(request) - {'kind', 'gpu', 'notes', 'episode', 'max_actions', 'mode', 'certification',
                       'capture_job', 'expected_frame0_contract_sha256', 'frame0_prefix_reference'}:
        raise ValueError('unsupported stage restoration preflight fields')
    episode = request.get('episode')
    if type(episode) is not int:
        raise ValueError('explicit held-out episode ID required')
    mode = request.get('mode', 'both')
    expected_frame0 = request.get('expected_frame0_contract_sha256')
    prefix_capture='frame0_prefix_reference' in request
    if prefix_capture and (mode!=CAPTURE or request['frame0_prefix_reference'] is not True or episode!=8180):
        raise ValueError('dense reference is only an explicit official Task40 8180 capture')
    frame0_bound=mode in FRAME0_MODES or prefix_capture
    if expected_frame0 is not None and (not frame0_bound or not isinstance(expected_frame0, str)
            or not re.fullmatch(r'[0-9a-f]{64}', expected_frame0)):
        raise ValueError('expected frame-0 contract SHA256 only valid for native frame-0 replay')
    # The audited registry below verifies validation membership and exact raw
    # identity; each new grasp source still needs fresh physical certification.
    exact = episode != 8180 and mode in (CAPTURE, CERTIFY)
    if episode != 8180 and mode != CERTIFY_MODE and not exact:
        raise ValueError('additional held-out sources require native stage certification')
    if mode not in ('both', *MODES, CERTIFY_MODE, *FRAME0_MODES, *OFFICIAL_MODES, *OFFICIAL_CERT_MODES, FAILURE_TRACE):
        raise ValueError('unknown native restore mode')
    limit = request.get('max_actions', 1)
    maximum = 3322 if episode == 8180 else 10000
    if type(limit) is not int or not 1 <= limit <= maximum:
        raise ValueError(f'explicit raw replay budget must be 1..{maximum} control actions')
    if mode==FRAME0_PREFIX_MODE or prefix_capture:
        from .restore_probe import prefix_reference_limit
        prefix_reference_limit(limit)
    gpu = request.get('gpu')
    if type(gpu) is not int or gpu < 0:
        raise ValueError('explicit local GPU index required')
    device = next((row for row in local_gpus() if row['index'] == gpu), None)
    if device is None:
        raise ValueError('selected local GPU not found')
    simulation_gpu_uuid = None
    if frame0_bound:
        from .single_arm_pilot import gpu_available
        device, simulation_gpu_uuid = gpu_available(gpu, allow_shared=False)
        if device.get('free_mb', 0) < 16000:
            raise ValueError('frame-0 replay requires at least 16000 MiB free on an idle GPU')
    registry_path = manager.root / 'outputs/b1k2026_stage_registry/task040.json'
    raw = requests(json.loads(registry_path.read_text()), [episode])
    if exact:
        raw = dict(raw, requests=[r for r in raw['requests'] if r['occurrence_id']=='skill_3'])
        if len(raw['requests']) != 1:
            raise ValueError('one audited grasp occurrence required')
    row = raw['requests'][0]
    if exact and limit != row['end_action_index_exclusive']:
        raise ValueError('exact boundary capture/certification budget must end at original grasp boundary')
    if mode == FRAME0_MODE and limit != row['source_action_length']:
        raise ValueError('frame-0 expert replay requires the exact full raw action budget')
    if (mode==FRAME0_PREFIX_MODE or prefix_capture) and (
            row.get('start_action_index')!=0 or limit>row.get('end_action_index_exclusive',0)):
        raise ValueError('frame-zero prefix must end inside the recorded first navigation occurrence')
    if mode in (CERTIFY_MODE,*OFFICIAL_CERT_MODES,FAILURE_TRACE):
        from .stage_certify import validate_settings
        settings = validate_settings(request.get('certification'))
        if mode == FAILURE_TRACE:
            from .official_failure_trace import trace_plan
            if settings != FROZEN_SETTINGS or limit != trace_plan(raw['requests'])[5]['end_action_index_exclusive']:
                raise ValueError('failure trace requires frozen 19-report settings and placement end frame')
        if mode == CERTIFY_MODE and limit != row['source_action_length']:
            raise ValueError('legacy reconstruction certification requires full recorded action budget')
    elif 'certification' in request:
        raise ValueError('calibration only belongs to native stage certification')
    if digest(row['raw_path']) != row['raw_sha256']:
        raise ValueError('held-out raw HDF5 digest changed')
    native = B1K2026EvaluationMixin._v12_config()
    revision = subprocess.check_output(['git', '-C', str(native['behavior_root']),
                                        'rev-parse', 'HEAD'], text=True, timeout=10).strip()
    if revision != B1K2026_BEHAVIOR_REVISION:
        raise ValueError('fixed BEHAVIOR revision changed')
    if not native['behavior_python'].is_file():
        raise ValueError('registered B1K-2026 simulator environment unavailable')
    notes = request.get('notes', '')
    if not isinstance(notes, str) or not notes.strip() or len(notes) > 500:
        raise ValueError('engineering preflight notes required, up to 500 characters')
    spec = dict(schema_version=1, protocol='task040-raw-restore-preflight-v1',
                requests=raw, registry_sha256=raw['registry_sha256'],
                behavior_revision=revision, behavior_root=str(native['behavior_root']),
                python=str(native['behavior_python']), gpu=gpu, max_actions=limit,
                modes=list(MODES) if mode == 'both' else [mode],
                source_sha256={name: digest(manager.root/name) for name in SOURCES})
    if mode in (CERTIFY_MODE,*OFFICIAL_CERT_MODES,FAILURE_TRACE):
        spec['certification'] = settings
    if mode in (*OFFICIAL_MODES,*OFFICIAL_CERT_MODES,FAILURE_TRACE,*FRAME0_MODES):
        if exact:
            from .heldout_exact import local_source as source
            spec['local_exact_boundaries'] = True
        else:
            from .official_raw import source
        spec['official_source'] = source(manager.root,row)
    if frame0_bound:
        spec['seed'] = 42
        spec['simulation_gpu_uuid'] = simulation_gpu_uuid
        gpu_gate_source = 'benchmarks/b1k2026/simulation/single_arm_pilot.py'
        spec['source_sha256'][gpu_gate_source] = digest(manager.root/gpu_gate_source)
    if prefix_capture or mode==FRAME0_PREFIX_MODE:
        spec['source_sha256'].update({name:digest(manager.root/name) for name in PREFIX_SOURCES})
        if prefix_capture:spec['frame0_prefix_reference']=True
    if mode == SMOKE:
        job_id=request.get('capture_job')
        if not isinstance(job_id,str) or not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[a-f0-9]{8}',job_id):
            raise ValueError('exact completed official capture job ID required')
        directory=manager._directory(job_id)
        state=json.loads((directory/'state.json').read_text())
        plan=json.loads((directory/'plan.json').read_text())
        report=json.loads((directory/'restore.official_state_capture.json').read_text())
        if (state.get('status')!='complete' or plan['config'].get('mode')!=CAPTURE or
                report.get('passed') is not True or report['official_source']!=spec['official_source'] or
                report['registry_sha256']!=raw['registry_sha256'] or report['source_sha256']!=spec['source_sha256']):
            raise ValueError('official capture job evidence or source mismatch')
        from benchmarks.b1k2026.evaluation.task40_predicates import STAGE_IDS
        selected=[q for q in raw['requests'] if q['stage_id']==STAGE_IDS[1]]
        if len(selected)!=1 or limit!=selected[0]['end_action_index_exclusive']:
            raise ValueError('smoke probe is pinned to actual door skill end frame')
        entry=report['snapshots'][selected[0]['occurrence_id']]
        path=directory/entry['path']
        if (entry['request']!=selected[0] or Path(entry['path']).name!=entry['path'] or
                path.is_symlink() or digest(path)!=entry['sha256']):
            raise ValueError('candidate scene identity changed')
        spec['capture']=dict(job_id=job_id,path=str(path),snapshot=entry)
    elif mode in FRAME0_MODES:
        job_id=request.get('capture_job')
        if not isinstance(job_id,str) or not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[a-f0-9]{8}',job_id):
            raise ValueError('exact completed official capture job ID required')
        spec['frame0_capture']=frame0_capture_evidence(
            manager.root, manager._directory(job_id), spec)
    elif mode in (*OFFICIAL_CERT_MODES,FAILURE_TRACE):
        job_id=request.get('capture_job')
        if not isinstance(job_id,str) or not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[a-f0-9]{8}',job_id):
            raise ValueError('exact completed official capture job ID required')
        from .official_stage_certify import capture_evidence
        spec['official_capture']=capture_evidence(manager.root,manager._directory(job_id),spec)
    elif 'capture_job' in request:
        raise ValueError('capture_job only valid for official snapshot testing or certification')
    if frame0_bound:
        contract_sha256 = _frame0_contract_sha256(spec)
        if expected_frame0 is not None and expected_frame0 != contract_sha256:
            raise ValueError('frame-0 capture/source contract changed after preview')
        spec['frame0_contract_sha256'] = contract_sha256
    argv = ['python3', '-m', 'benchmarks.b1k2026.simulation.restore_probe',
            '--spec', '{run}/restore-spec.json', '--output', '{run}/restore.json']
    return dict(config=dict(kind=KIND, benchmark='b1k2026', gpu=gpu,
                category='engineering_test', episode=episode, max_actions=limit, mode=mode, notes=notes,
                **({'frame0_prefix_reference':True} if prefix_capture else {})),
                title='Task40 · held-out native restore preflight', gpu=device,
                required_free_mb=16000, ready=device['free_mb'] >= 16000,
                stages=[dict(name=f'{episode} initial scene / legacy state / raw replay',
                    argv=argv, report='restore.json', spec=spec, spec_file='restore-spec.json')],
                commands=[shlex.join(argv)], source_files=list(spec['source_sha256']) if prefix_capture or mode==FRAME0_PREFIX_MODE else SOURCES)
