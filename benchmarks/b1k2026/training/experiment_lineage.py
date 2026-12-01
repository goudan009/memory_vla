"""Scientific identity for additive training, separate from execution IDs."""
import copy
import json
from pathlib import Path

_OPERATIONAL = {'notes', 'initiator', 'enqueue', 'accept_preflight',
    'pause_after_steps', 'stop_after_steps', 'auto_resume_preflight',
    'cleanup_preflight', 'depends_on', 'gpu_index', 'gpus',
    'microbatch', 'effective_batch', 'formal_training_number'}

def scientific_recipe(plan):
    request = copy.deepcopy(plan['request'])
    for key in _OPERATIONAL:
        request.pop(key, None)
    for key in ('max_steps', 'save_steps'):
        request['finetune'].pop(key, None)
    for key in ('save_total_limit', 'logging_steps'):
        request['training'].pop(key, None)
    return dict(request=request, batch=plan['batch'],
        version=plan.get('version'), source_revision=plan.get('source_revision'),
        data_manifest_sha256=plan.get('data_manifest_sha256'),
        stage_binding=plan.get('stage_binding'), tasks=plan.get('tasks'))

def differences(a, b, prefix=''):
    if isinstance(a, dict) and isinstance(b, dict):
        result = []
        for key in sorted(a.keys() | b.keys()):
            name = prefix + '.' + key if prefix else key
            if key not in a or key not in b:
                result.append(name)
            else:
                result.extend(differences(a[key], b[key], name))
        return result
    return [] if a == b else [prefix]

def continuation_lineage(plan, parent):
    phase = plan.get('continuation')
    if not phase:
        return None
    result = dict(parent_run=plan['run_id'], parent_checkpoint=phase.get('parent_checkpoint'),
        parent_step=phase.get('parent_step'), same_parameters=None, changed_parameters=[],
        experiment_training_number=plan.get('experiment_training_number'))
    if not isinstance(parent, dict) or parent.get('continuation') or (
            parent.get('run_id') != plan['run_id']
            or parent.get('recipe_sha256') != phase.get('parent_recipe_sha256')
            or parent.get('optimizer_steps') != phase.get('parent_step')):
        return result
    try:
        changed = differences(scientific_recipe(parent), scientific_recipe(plan))
    except (KeyError, TypeError, AttributeError):
        return result
    result.update(same_parameters=not changed, changed_parameters=changed)
    return result

def recorded_lineage(plan, directory):
    if not plan.get('continuation'):
        return None
    parent = None
    try:
        parent = json.loads((Path(directory).parents[1] / 'job.json').read_text())
    except (OSError, ValueError, IndexError):
        pass
    return continuation_lineage(plan, parent)
