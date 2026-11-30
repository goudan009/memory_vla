"""The 2025 accumulator must remain isolated, cumulative and explicitly nullable."""
from types import SimpleNamespace

from benchmarks.b1k2026.evaluation.legacy_progress import LegacyProgress, environment_view
from benchmarks.b1k2026.evaluation.progress import native_episode_metrics


def accessor(value=False):
    task = SimpleNamespace(activity_name='fixture', object_instance_to_category={})
    return SimpleNamespace(shared_env=SimpleNamespace(task=task),
                           object_scope={'object': SimpleNamespace(value=value)})


def scorer(access):
    return LegacyProgress(access, {'fixture': lambda env: {
        'opened': env.task.object_scope['object'].unwrapped.value,
        'closed': not env.task.object_scope['object'].unwrapped.value}})


def test_ever_checks_match_2025_formula_and_reset_does_not_leak():
    access = accessor()
    metric = scorer(access)
    assert metric.snapshot()['legacy_task_progress'] is None
    metric.step()
    assert metric.snapshot()['legacy_task_progress'] == 50
    access.object_scope['object'].value = True
    metric.step()
    access.object_scope['object'].value = False
    metric.step()
    assert metric.snapshot()['legacy_task_progress'] == 100
    assert metric.snapshot()['legacy_task_checks'][0] == dict(
        label='opened', satisfied=False, ever_satisfied=True)
    metric.reset()
    metric.step()
    assert metric.snapshot()['legacy_task_progress'] == 50


def test_logical_environment_scope_and_accumulators_are_independent():
    a, b = accessor(), accessor(True)
    # Both logical environments share the task, but never its object scope.
    b.shared_env = a.shared_env
    x, y = scorer(a), scorer(b)
    x.step(); y.step()
    a.object_scope['object'].value = True
    x.step()
    assert x.snapshot()['legacy_task_progress'] == 100
    assert y.snapshot()['legacy_task_progress'] == 50
    assert environment_view(b).task.object_scope['object'].unwrapped is b.object_scope['object']


def test_failed_or_unsupported_checks_do_not_publish_partial_or_zero_score():
    access = accessor()
    metric = scorer(access)
    metric.step()
    del access.object_scope['object']
    metric.step()
    result = metric.snapshot()
    assert result['legacy_task_progress'] is None
    assert result['legacy_task_progress_status'] == 'incompatible'
    assert 'KeyError' in result['legacy_task_progress_error']
    assert result['legacy_task_checks'] == []
    unknown = LegacyProgress(access, {})
    unknown.step()
    assert unknown.snapshot()['legacy_task_progress_status'] == 'unsupported'
    assert unknown.snapshot()['legacy_task_progress'] is None


def test_historical_native_result_stays_missing_and_input_is_unchanged():
    raw = {'success': False, 'q_score': {'final': 0.25},
           'workbench': {'task_progress': 50, 'current_task_progress': 0}}
    expected = {'success': False, 'q_score': {'final': 0.25},
                'workbench': {'task_progress': 50, 'current_task_progress': 0}}
    adapted = native_episode_metrics(raw)
    assert raw == expected
    assert adapted['legacy_task_progress'] is None
    assert adapted['task_progress'] == 50
    assert adapted['q_score'] == 0.25
