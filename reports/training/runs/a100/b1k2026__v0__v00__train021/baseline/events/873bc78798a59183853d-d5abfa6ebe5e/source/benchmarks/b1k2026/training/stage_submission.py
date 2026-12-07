"""Control-plane normalization until stage-specific execution is accepted.

No native/model imports: the Workbench server has no GR00T dependencies.
Only complete tasks reach the original worker. A dedicated, bounded stage
engineering worker is separately bound to audited target-device data.
"""
import json

from benchmarks.b1k2026.stages.catalog import _load, sampling_preview
from benchmarks.b1k2026.stages.request import resolve_stage_request

STAGE_TRAINING_PROTOCOL = 'n17-stage-preflight-v1'
STAGE_SOURCE_FILES = (
    'benchmarks/b1k2026/training/acceptance.py',
    'benchmarks/b1k2026/training/stage_acceptance.py',
    'benchmarks/b1k2026/training/stage_worker.py',
    'benchmarks/b1k2026/training/stage_binding.py',
    'benchmarks/b1k2026/training/stage_sampling.py',
    'benchmarks/b1k2026/training/stage_resume.py',
    'benchmarks/b1k2026/training/stage_submission.py',
    'benchmarks/b1k2026/training/stage_validation.py',
    'benchmarks/b1k2026/training/validation.py',
    'benchmarks/b1k2026/training/validation_workbench.py',
    'benchmarks/b1k2026/stages/registry.py',
    'benchmarks/b1k2026/stages/request.py',
    'benchmarks/b1k2026/stages/planning.py',
)


def normalize_training_stage_request(project, request, manifest, *, device):
    if 'stage_selection' not in request:
        return request
    views = manifest['views']
    tasks = views['train']['tasks']
    if len(tasks) != 1 or views['validation']['tasks'] != tasks:
        raise ValueError('stage selection requires one matching training/validation task')
    catalog, registry = _load(project, tasks[0], device)
    if registry is None:
        raise ValueError('stage registry unavailable for this task/device')
    # Deliberately no capability override. CPU reports and the legacy full-task
    # receipt do not certify a partial-stage worker, checkpoint or validation.
    resolve_stage_request(registry, request['stage_selection'], task_id=tasks[0],
                          kind='train', execution_verified=False)
    # All/task/continuous is exactly the old recipe, including its preflight
    # fingerprint. Do not make an informational full selection a new lineage.
    return {key: value for key, value in request.items() if key != 'stage_selection'}


def require_native_validation_plan(plan):
    if (plan.get('stage_binding') is not None or 'stage_selection' in plan
            or 'stage_selection' in plan.get('request', {})):
        raise ValueError('stage-specific validation preflight is not verified; refusing full-task validation fallback')


def prepare_stage_preflight(project, request, manifest, manifest_sha256, *, device, formal=False):
    """Explicit bounded engineering route; never grants production capability.

    Full selection is normalized before this function. The target-device CPU
    receipt establishes data availability, not accepted GPU execution.
    """
    if formal:
        if (request.get('engineering_only') is not False or request.get('preflight_only', False) is not False
                or not request.get('accept_preflight') or request.get('stop_after_steps') is not None
                or request.get('pause_after_steps') is not None):
            raise ValueError('formal stage training requires exact completed preflight and no engineering stop')
    elif (request.get('engineering_only') is not True or request.get('preflight_only') is not True
            or type(request.get('stop_after_steps')) is not int
            or not 2 < request['stop_after_steps'] <= 100
            or type(request.get('pause_after_steps')) is not int
            or not 0 < request['pause_after_steps'] < request['stop_after_steps']):
        raise ValueError('partial stages require an explicit bounded engineering preflight with strict pause/resume')
    tasks = manifest['views']['train']['tasks']
    if len(tasks) != 1 or manifest['views']['validation']['tasks'] != tasks:
        raise ValueError('stage selection requires one matching training/validation task')
    catalog, registry = _load(project, tasks[0], device)
    if registry is None:
        raise ValueError('stage registry unavailable for this task/device')
    selected = resolve_stage_request(registry, request['stage_selection'], task_id=tasks[0],
                                     kind='train', execution_verified=True)
    if selected is None:
        raise ValueError('full selection must retain the original native route')
    if (manifest.get('language_mode') != 'task_description' or any(
            manifest['views'][name].get('task_prompts', {}).get(str(tasks[0])) != registry.task_prompt
            for name in ('train', 'validation'))):
        raise ValueError('stage engineering requires the frozen original task language on both splits')
    from .stage_binding import freeze_stage_binding, validate_sampling
    stride, _ = validate_sampling(request)
    audit = sampling_preview(project, tasks[0], device, selected.stage_ids, registry.sha256, stride)
    if (not audit.get('available') or audit.get('data_manifest_sha256') != manifest_sha256
            or any(audit['splits'][name]['effective_anchors'] < 1 for name in ('train', 'validation'))):
        raise ValueError('matching target-device stage sampling audit required for engineering preflight')
    payload = json.loads((catalog / f'task{tasks[0]:03d}.json').read_text())
    return freeze_stage_binding(request, payload, manifest, manifest_sha256)


def validate_stage_training_plan(plan, manifest):
    """Reject a stage request routed into a full-task plan, including resume."""
    from .stage_binding import _validate_binding
    if (plan.get('training_protocol') != STAGE_TRAINING_PROTOCOL
            or not set(STAGE_SOURCE_FILES) <= set(plan.get('adapter_source_sha256', {}))):
        raise ValueError('frozen stage-specific execution/source plan required')
    request = plan['request']
    if request.get('paired_baseline') is not None:
        from .paired_baseline import verify_reference
        verify_reference(plan)
    if request.get('engineering_only') is False:
        if plan.get('version')=='V_0_1':
            from .geometry_submission import validate_geometry_stage
            validate_geometry_stage(plan)
        elif plan.get('continuation'):
            from .continuation import validate_stage_continuation
            validate_stage_continuation(plan, manifest)
        else:
            from .stage_acceptance import verify_stage_acceptance
            verify_stage_acceptance(plan)
    elif request.get('engineering_only') is not True or request.get('preflight_only') is not True:
        raise ValueError('stage production execution has not been accepted')
    registry = _validate_binding(request, manifest, plan['data_manifest_sha256'], plan.get('stage_binding'))
    if resolve_stage_request(registry, request['stage_selection'], task_id=registry.task_id,
                             kind='train', execution_verified=True) is None:
        raise ValueError('full selection must retain the original native route')
    return plan['stage_binding']
