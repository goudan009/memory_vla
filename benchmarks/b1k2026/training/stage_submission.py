"""Control-plane normalization until stage-specific execution is accepted.

No native/model imports: the Workbench server has no GR00T dependencies.
Only an explicitly selected complete task can reach the existing worker.
"""
from benchmarks.b1k2026.stages.catalog import _load
from benchmarks.b1k2026.stages.request import resolve_stage_request


def normalize_training_stage_request(project, request, manifest, *, device):
    if 'stage_selection' not in request:
        return request
    views = manifest['views']
    tasks = views['train']['tasks']
    if len(tasks) != 1 or views['validation']['tasks'] != tasks:
        raise ValueError('stage selection requires one matching training/validation task')
    _, registry = _load(project, tasks[0], device)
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
