"""Held-out raw restore preflight on the existing Benchmark job lifecycle."""
import json
import shlex
import subprocess

from benchmarks.b1k2026.evaluation.snapshot_requests import requests
from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin, B1K2026_BEHAVIOR_REVISION
from benchmarks.b1k2026.data.manifest import digest
from .official_replay import MODES as OFFICIAL_MODES, CAPTURE, SMOKE
from .official_stage_certify import MODES as OFFICIAL_CERT_MODES, CERTIFY, CALIBRATE

from .official_failure_trace import MODE as FAILURE_TRACE, FROZEN_SETTINGS

KIND = 'b1k2026_stage_restore'
MODES = ('legacy_initial_state', 'native_scene_action_rebuild')
CERTIFY_MODE = 'native_stage_certification'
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


def prepare(manager, request, *, identity_only=False):
    if request.get('mode') == 'task40_load_readback_v1':
        from pathlib import Path
        if Path(manager.root).resolve()==Path('/nvme3/projects/memory_vla'):
            from .task40_load_gateway import prepare as prepare_load_readback
        else:
            from .task40_load_readback import prepare as prepare_load_readback
        if identity_only:
            return prepare_load_readback(manager, request, identity_only=True)
        return prepare_load_readback(manager, request)
    if identity_only:
        raise ValueError("only A3 mass diagnostics have a resource wait identity preview")
    from .door_tail_capture import MODE as DOOR_TAIL
    if request.get('mode') == DOOR_TAIL:
        from .door_tail_capture import prepare as prepare_door_tail
        return prepare_door_tail(manager,request)
    if request.get('mode') == 'task40_expert_se3_candidate':
        from .expert_se3_candidate import prepare as prepare_expert_se3_candidate
        return prepare_expert_se3_candidate(manager, request)
    if request.get('mode') == 'task40_expert_door_se3':
        from .expert_door_se3 import prepare as prepare_expert_door_se3
        return prepare_expert_door_se3(manager, request)
    if request.get('mode') == 'task40_paired_door_speed':
        from .paired_door_speed import prepare as prepare_paired_door
        return prepare_paired_door(manager, request)
    if request.get('mode') == 'p1_recovery':
        from .p1_recovery import prepare as prepare_recovery
        return prepare_recovery(manager, request)
    if request.get('mode') == 'motion_tactile_replay':
        from .tactile_replay import prepare as prepare_tactile
        return prepare_tactile(manager,request)
    if request.get('mode') == 'control_scope_source':
        from .behavior_acceptance import prepare_scope_source
        return prepare_scope_source(manager,request)
    if request.get('mode') == 'control_scope_replay':
        from .control_scope_replay import prepare as prepare_scope
        return prepare_scope(manager,request)
    if request.get('mode') == 'parameterized_stage_eval':
        from .parameterized_stage import prepare as prepare_frame
        return prepare_frame(manager, request)
    if request.get('mode') == 'grasp_follow_v007':
        from .grasp_follow_v007 import prepare as prepare_follow
        return prepare_follow(manager, request)
    if request.get('mode') == 'visual_pathway_v005':
        from benchmarks.b1k2026.diagnostics.visual_pathway_v005 import prepare as prepare_pathway
        return prepare_pathway(manager, request)
    if request.get('mode') == 'target_shift_v004':
        from .target_shift_v004 import prepare as prepare_shift
        return prepare_shift(manager, request)
    if request.get('mode') == 'single_arm_pilot':
        from .single_arm_pilot import prepare as prepare_single_arm
        return prepare_single_arm(manager, request)
    if request.get('mode') == 'behavior_earlier_policy':
        from .behavior_earlier_policy import prepare as prepare_earlier_policy
        return prepare_earlier_policy(manager, request)
    if request.get('mode') == 'behavior_earlier_positive':
        from .behavior_earlier import prepare as prepare_earlier
        return prepare_earlier(manager, request)
    if request.get('mode') == 'behavior_policy_takeover':
        from .behavior_takeover import prepare as prepare_takeover
        return prepare_takeover(manager, request)
    if request.get('mode') == 'behavior_train_readback':
        from .behavior_acceptance import prepare as prepare_behavior
        return prepare_behavior(manager, request)
    if request.get('mode') == 'native_spatial_capture':
        from .spatial_capture import prepare as prepare_spatial
        return prepare_spatial(manager,request,SOURCES)
    from .geometry_capture import MODE as GEOMETRY_CAPTURE
    if request.get('mode') == GEOMETRY_CAPTURE:
        from .geometry_capture import prepare as prepare_geometry_capture
        return prepare_geometry_capture(manager, request, SOURCES)
    from workbench.jobs.benchmarks import local_gpus
    if set(request) - {'kind', 'gpu', 'notes', 'episode', 'max_actions', 'mode', 'certification', 'capture_job'}:
        raise ValueError('unsupported stage restoration preflight fields')
    episode = request.get('episode')
    if type(episode) is not int:
        raise ValueError('explicit held-out episode ID required')
    mode = request.get('mode', 'both')
    # The audited registry below verifies validation membership and exact raw
    # identity; each new grasp source still needs fresh physical certification.
    exact = episode != 8180 and mode in (CAPTURE, CERTIFY)
    if episode != 8180 and mode != CERTIFY_MODE and not exact:
        raise ValueError('additional held-out sources require native stage certification')
    if mode not in ('both', *MODES, CERTIFY_MODE, *OFFICIAL_MODES, *OFFICIAL_CERT_MODES, FAILURE_TRACE):
        raise ValueError('unknown native restore mode')
    limit = request.get('max_actions', 1)
    maximum = 3322 if episode == 8180 else 10000
    if type(limit) is not int or not 1 <= limit <= maximum:
        raise ValueError(f'explicit raw replay budget must be 1..{maximum} control actions')
    gpu = request.get('gpu')
    if type(gpu) is not int or gpu < 0:
        raise ValueError('explicit local GPU index required')
    device = next((row for row in local_gpus() if row['index'] == gpu), None)
    if device is None:
        raise ValueError('selected local GPU not found')
    registry_path = manager.root / 'outputs/b1k2026_stage_registry/task040.json'
    raw = requests(json.loads(registry_path.read_text()), [episode])
    if exact:
        raw = dict(raw, requests=[r for r in raw['requests'] if r['occurrence_id']=='skill_3'])
        if len(raw['requests']) != 1:
            raise ValueError('one audited grasp occurrence required')
    row = raw['requests'][0]
    if exact and limit != row['end_action_index_exclusive']:
        raise ValueError('exact boundary capture/certification budget must end at original grasp boundary')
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
    if mode in (*OFFICIAL_MODES,*OFFICIAL_CERT_MODES,FAILURE_TRACE):
        if exact:
            from .heldout_exact import local_source as source
            spec['local_exact_boundaries'] = True
        else:
            from .official_raw import source
        spec['official_source'] = source(manager.root,row)
    if mode == SMOKE:
        from pathlib import Path
        import re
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
    elif mode in (*OFFICIAL_CERT_MODES,FAILURE_TRACE):
        import re
        job_id=request.get('capture_job')
        if not isinstance(job_id,str) or not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[a-f0-9]{8}',job_id):
            raise ValueError('exact completed official capture job ID required')
        from .official_stage_certify import capture_evidence
        spec['official_capture']=capture_evidence(manager.root,manager._directory(job_id),spec)
    elif 'capture_job' in request:
        raise ValueError('capture_job only valid for official snapshot testing or certification')
    argv = ['python3', '-m', 'benchmarks.b1k2026.simulation.restore_probe',
            '--spec', '{run}/restore-spec.json', '--output', '{run}/restore.json']
    return dict(config=dict(kind=KIND, benchmark='b1k2026', gpu=gpu,
                category='engineering_test', episode=episode, max_actions=limit, mode=mode, notes=notes),
                title='Task40 · held-out native restore preflight', gpu=device,
                required_free_mb=16000, ready=device['free_mb'] >= 16000,
                stages=[dict(name=f'{episode} initial scene / legacy state / raw replay',
                    argv=argv, report='restore.json', spec=spec, spec_file='restore-spec.json')],
                commands=[shlex.join(argv)], source_files=SOURCES)
