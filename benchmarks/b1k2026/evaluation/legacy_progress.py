"""Compatibility view for the unchanged GR00T 2025 progress checks.

The scorer observes only the logical environment assigned to the metric.
No policy observation, action, reward or native termination is changed.
"""
from types import SimpleNamespace

DEFINITION = 'groot_2025_ever_checks_v1'
SOURCE_BLOB = '8851047071b98866e51a0d061dcb7f91b280a308'


class EntityView:
    def __init__(self, entity):
        self.entity = entity

    @property
    def exists(self):
        return self.entity is not None and bool(getattr(self.entity, 'exists', True))

    @property
    def unwrapped(self):
        return getattr(self.entity, 'unwrapped', self.entity)


def environment_view(accessor):
    task = accessor.shared_env.task
    scope = accessor.object_scope
    return SimpleNamespace(task=SimpleNamespace(
        activity_name=task.activity_name,
        object_scope={key: EntityView(value) for key, value in scope.items()},
        object_instance_to_category=task.object_instance_to_category))


class LegacyProgress:
    """One accumulator per rollout; no partial score after a failed check."""
    def __init__(self, accessor, registry=None):
        self.accessor = accessor
        self.registry = registry
        self.reset()

    def reset(self):
        self.ever = None
        self.current = None
        self.error = None
        self.status = 'pending'

    def step(self):
        if self.status in ('unsupported', 'incompatible'):
            return
        try:
            if self.registry is None:
                from .task_progress_2025_upstream import CHALLENGE_TASKS_PROGRESS_APPROXIMATION
                self.registry = CHALLENGE_TASKS_PROGRESS_APPROXIMATION
            view = environment_view(self.accessor)
            check = self.registry.get(view.task.activity_name)
            if check is None:
                self.status = 'unsupported'
                return
            current = {key: bool(value) for key, value in check(view).items()}
            if not current or (self.ever is not None and current.keys() != self.ever.keys()):
                raise ValueError('empty or changing progress checks')
            if self.ever is None:
                self.ever = dict.fromkeys(current, False)
            self.current = current
            self.ever = {key: old or current[key] for key, old in self.ever.items()}
            self.status = 'recorded'
        except Exception as error:
            self.status = 'incompatible'
            self.error = f'{type(error).__name__}: {error}'
            self.ever = self.current = None
            print(f'LEGACY_PROGRESS_UNAVAILABLE {self.error}', flush=True)

    def snapshot(self):
        return dict(
            legacy_task_progress=(100 * sum(self.ever.values()) / len(self.ever)
                                  if self.status == 'recorded' else None),
            legacy_task_progress_definition=DEFINITION,
            legacy_task_progress_source=SOURCE_BLOB,
            legacy_task_progress_status=self.status,
            legacy_task_progress_error=self.error,
            legacy_task_checks=[dict(label=key, satisfied=self.current[key], ever_satisfied=value)
                                for key, value in (self.ever or {}).items()])
