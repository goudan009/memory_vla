"""Held-out raw restore preflight on the existing Benchmark job lifecycle."""
import json
import shlex
import subprocess

from benchmarks.b1k2026.evaluation.snapshot_requests import requests
from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin, B1K2026_BEHAVIOR_REVISION
from benchmarks.b1k2026.data.manifest import digest

KIND = 'b1k2026_stage_restore'
MODES = ('legacy_initial_state', 'native_scene_action_rebuild')
CERTIFY_MODE = 'native_stage_certification'
SOURCES = [
    'benchmarks/b1k2026/simulation/restore_workbench.py',
    'benchmarks/b1k2026/simulation/restore_probe.py',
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


def prepare(manager, request):
    from workbench.jobs.benchmarks import local_gpus
    if set(request) - {'kind', 'gpu', 'notes', 'episode', 'max_actions', 'mode', 'certification'}:
        raise ValueError('unsupported stage restoration preflight fields')
    if request.get('episode') != 8180:
        raise ValueError('this engineering preflight is pinned to held-out episode 8180')
    mode = request.get('mode', 'both')
    if mode not in ('both', *MODES, CERTIFY_MODE):
        raise ValueError('unknown native restore mode')
    limit = request.get('max_actions', 1)
    if type(limit) is not int or not 1 <= limit <= 3322:
        raise ValueError('explicit raw replay budget must be 1..3322 control actions')
    gpu = request.get('gpu')
    if type(gpu) is not int or gpu < 0:
        raise ValueError('explicit local GPU index required')
    device = next((row for row in local_gpus() if row['index'] == gpu), None)
    if device is None:
        raise ValueError('selected local GPU not found')
    registry_path = manager.root / 'outputs/b1k2026_stage_registry/task040.json'
    raw = requests(json.loads(registry_path.read_text()), [8180])
    row = raw['requests'][0]
    if mode == CERTIFY_MODE:
        from .stage_certify import validate_settings
        settings = validate_settings(request.get('certification'))
        if limit != row['source_action_length']:
            raise ValueError('certification requires full recorded action budget')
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
    if mode == CERTIFY_MODE:
        spec['certification'] = settings
    argv = ['python3', '-m', 'benchmarks.b1k2026.simulation.restore_probe',
            '--spec', '{run}/restore-spec.json', '--output', '{run}/restore.json']
    return dict(config=dict(kind=KIND, benchmark='b1k2026', gpu=gpu,
                category='engineering_test', episode=8180, max_actions=limit, mode=mode, notes=notes),
                title='Task40 · held-out native restore preflight', gpu=device,
                required_free_mb=16000, ready=device['free_mb'] >= 16000,
                stages=[dict(name='8180 initial scene / legacy state / raw replay',
                    argv=argv, report='restore.json', spec=spec, spec_file='restore-spec.json')],
                commands=[shlex.join(argv)], source_files=SOURCES)
