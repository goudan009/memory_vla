"""Bounded, read-only workbench view of experiment submission receipts."""

from .submissions import SubmissionRegister, submission_path
from datetime import datetime, timedelta, timezone


def _safe_fields(source, names):
    if not isinstance(source, dict):
        return {}
    return {key: value[:160] if isinstance(value, str) else value
            for key in names if type(value := source.get(key)) in (str, int)}


def submission_view(root, scope='all', pipeline=None):
    rows = SubmissionRegister(submission_path(root)).list_records()
    scoped = [row for row in rows if scope == 'all'
              or not (row.get('context') or {}).get('benchmark')
              or (row.get('context') or {}).get('benchmark') == scope]
    cut = datetime.now(timezone.utc) - timedelta(minutes=15)
    visible_pipelines = {r.get('native', {}).get('pipeline_id') for r in scoped if r.get('native')}
    pipeline_rows = {}
    if pipeline and visible_pipelines:
        for benchmark in ({'b1k', 'b1k2026'} if scope == 'all' else {scope}):
            for item in pipeline.snapshot(benchmark):
                if item.get('id') in visible_pipelines:
                    pipeline_rows[item['id']] = item

    def lifecycle(row):
        return pipeline_rows.get((row.get('native') or {}).get('pipeline_id'), {})

    def needs_attention(row):
        actual = lifecycle(row)
        if actual.get('state') == 'failed' and actual.get('evaluation_start_attempted') is True:
            return True
        if row['state'] == 'submission_unknown':
            return True
        if row['state'] != 'dispatching':
            return False
        try:
            return datetime.fromisoformat(row.get('updated_at', '')) < cut
        except (TypeError, ValueError):
            return True
    pending, recent = [], []
    for row in scoped:
        (pending if needs_attention(row) else recent).append(row)
    views = []
    for row in (pending + recent)[:50]:
        actual = lifecycle(row)
        native = _safe_fields(row.get('native'), ('id', 'run', 'run_id', 'plan_id',
                                                 'pipeline_id', 'evaluation_id', 'job_id'))
        native.update(_safe_fields(actual, ('evaluation_id',)))
        views.append({
            **_safe_fields(row, ('registration_id', 'kind', 'state', 'created_at', 'updated_at')),
            'needs_verification': needs_attention(row),
            'pipeline_state': actual.get('state'),
            'context': _safe_fields(row.get('context'), (
                'benchmark', 'run', 'run_id', 'version', 'task', 'task_id', 'step',
                'checkpoint_step', 'optimizer_step', 'expected_evaluation_id', 'operation',
                'device', 'plan_id', 'stage', 'comparison_id')),
            'native': native,
        })
    return {'pending_count': len(pending), 'records': views}
