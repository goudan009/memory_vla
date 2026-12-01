"""Published training scope; never infer a stage from run number or notes."""
import json
from pathlib import Path


def plan_scope(plan):
    binding = plan.get('stage_binding')
    if binding is None:
        if plan.get('request', {}).get('stage_selection') or str(plan.get('training_protocol', '')).startswith('n17-stage'):
            return {'kind': 'unknown', 'label': '阶段待核实'}
        return {'kind': 'full', 'label': '完整任务'}
    try:
        from benchmarks.b1k2026.training.stage_binding import binding_digest
        if binding['binding_sha256'] != binding_digest(binding):
            raise ValueError('stage binding changed')
        selection = binding['stage_selection']
        ids = selection['stage_ids']
        labels = {s['stage_id']: s['label'] for s in binding['registry_payload']['stages']}
        if not ids or len(set(ids)) != len(ids) or any(i not in labels for i in ids):
            raise ValueError('invalid frozen stage selection')
        if selection['registry_sha256'] != binding['registry_sha256']:
            raise ValueError('registry changed')
        return dict(kind='stage', label=' / '.join(labels[i] for i in ids), stage_ids=ids,
                    task_id=binding['registry_payload']['task_id'], registry_sha256=binding['registry_sha256'],
                    language=selection['language'], binding_sha256=binding['binding_sha256'])
    except (ValueError, KeyError, TypeError, AttributeError):
        return {'kind': 'unknown', 'label': '阶段待核实'}


def checkpoint_scope(checkpoint, identity):
    """Read the exact run/append plan; do not modify historical manifests."""
    marker = Path(checkpoint).resolve().parent.parent / 'job.json'
    if marker.is_file():
        try:
            plan = json.loads(marker.read_text())
            if (plan['run_id'] != identity['run_id']
                    or plan['data_manifest_sha256'] != identity['data_manifest_sha256']):
                raise ValueError('checkpoint plan mismatch')
            scope = plan_scope(plan)
            if scope['kind'] == 'stage' and scope['binding_sha256'] != identity.get('stage_binding_sha256'):
                raise ValueError('checkpoint stage mismatch')
            if scope['kind'] == 'full' and identity.get('stage_binding_sha256'):
                raise ValueError('checkpoint stage missing')
            return scope
        except (OSError, ValueError, KeyError, TypeError):
            return {'kind': 'unknown', 'label': '阶段待核实'}
    if identity.get('stage_binding_sha256') or str(identity.get('training_protocol', '')).startswith('n17-stage'):
        return {'kind': 'unknown', 'label': '阶段待核实'}
    # Missing source plan is not proof of full-task training.
    return {'kind': 'unknown', 'label': '阶段待核实'}


def enforce_scope(scope, selection, task_id):
    if not scope or scope.get('kind') == 'unknown':
        raise ValueError('训练数据范围未核实，禁止启动评估')
    if scope.get('kind') == 'full':
        return
    if (scope.get('kind') != 'stage' or task_id != scope.get('task_id')
            or not selection or not set(selection.get('stage_ids', []))
            or not set(selection['stage_ids']) <= set(scope['stage_ids'])
            or selection.get('registry_sha256') != scope['registry_sha256']
            or selection.get('language') != scope['language']):
        raise ValueError('专项权重仅允许评估其训练阶段：' + scope.get('label', '未核实'))
