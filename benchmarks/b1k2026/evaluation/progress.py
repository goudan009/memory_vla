"""Display metrics from existing goal-status info; official Q scoring is untouched."""
import json
from pathlib import Path
import time
from .legacy_progress import LegacyProgress

TIMEOUT_MULTIPLIER = 1.5
PROGRESS_DEFINITION = 'ever_satisfied_task_conditions_v1'


class TaskProgressMetric:
    """Duck-types the native metric interface, one instance per logical environment."""

    def __init__(self, env_accessor, state, output, rollout, human_steps):
        self.env_accessor = env_accessor
        self.episode = state
        self.output = Path(output)
        self.rollout = rollout
        self.human_steps = human_steps
        self.legacy = LegacyProgress(env_accessor)

    def reset(self, env=None):
        task = self.env_accessor.shared_env.task
        self.labels = list(task.activity_natural_language_goal_conditions)
        self.legacy.reset()
        self.ever = set()
        self.current = None
        self.steps = 0
        self.started = time.monotonic()
        self.termination_reason = None
        self.max_steps = task._termination_config.get('max_steps')
        self.timeline = f'progress/{self.episode.instance_id}_{self.rollout()}.jsonl'
        self.last_event = None

    def snapshot(self):
        total = len(self.labels)
        return dict(
            task_progress=100 * len(self.ever) / total if total and self.current is not None else None,
            current_task_progress=100 * len(self.current) / total if total and self.current is not None else None,
            task_conditions=[dict(id=i, label=str(label), satisfied=i in self.current,
                                  ever_satisfied=i in self.ever) for i, label in enumerate(self.labels)]
                            if self.current is not None else [],
            task_progress_definition=PROGRESS_DEFINITION,
            **self.legacy.snapshot(),
            action_steps=self.steps, duration_s=time.monotonic() - self.started,
            termination_reason=self.termination_reason,
            evaluation_protocol=dict(timeout_multiplier=TIMEOUT_MULTIPLIER, max_steps=self.max_steps,
                                     human_demo_mean_steps=self.human_steps),
            progress_timeline=self.timeline,
        )

    def step(self, env=None, action=None, obs=None, reward=None, terminated=None, truncated=None, info=None):
        self.steps += 1
        self.legacy.step()
        goal = (info or {}).get('done', {}).get('goal_status')
        if goal is not None and self.labels:
            self.current = {int(i) for i in goal['satisfied']}
            self.ever.update(self.current)
        if getattr(self.env_accessor, 'success', False):
            self.termination_reason = 'success'
        elif truncated:
            self.termination_reason = 'timeout'
        elif terminated:
            self.termination_reason = 'terminated'
        # Record transitions, including lost conditions, rather than thousands of identical frames.
        event_key = (tuple(sorted(self.current)) if self.current is not None else None, self.termination_reason,
                     self.legacy.status, tuple((self.legacy.current or {}).items()))
        if event_key != self.last_event:
            self.last_event = event_key
            path = self.output / self.timeline
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(self.snapshot(), ensure_ascii=False) + '\n')
            except OSError as error:
                print(f'TASK_PROGRESS_WRITE_ERROR path={path} error={error}', flush=True)

    def aggregate(self, env=None):
        return {'workbench': self.snapshot()}


def native_episode_metrics(result):
    """Keep native efficiency fields and explicit missing values for legacy episodes."""
    extra = result.get('workbench') or {}
    return dict(instance_id=result.get('instance_id'), rollout_id=result.get('rollout_id'),
                steps=result.get('steps'), success=result.get('success'),
                q_score=(result.get('q_score') or {}).get('final'),
                time=result.get('time'), agent_distance=result.get('agent_distance'),
                normalized_agent_distance=result.get('normalized_agent_distance'),
                **{key: extra.get(key) for key in (
                    'task_progress', 'current_task_progress', 'task_progress_definition',
                    'task_conditions', 'duration_s', 'termination_reason', 'evaluation_protocol',
                    'progress_timeline', 'legacy_task_progress', 'legacy_task_progress_definition',
                    'legacy_task_progress_source', 'legacy_task_progress_status',
                    'legacy_task_progress_error', 'legacy_task_checks')})
