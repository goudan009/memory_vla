"""Task progress uses existing per-environment info, without stepping the simulator."""
import json
from types import SimpleNamespace

from benchmarks.b1k2026.evaluation.progress import TaskProgressMetric, native_episode_metrics


def metric(tmp_path, index=0):
    task = SimpleNamespace(activity_natural_language_goal_conditions=['Open door', 'Put bag inside'],
                           _termination_config={'max_steps': 150})
    access = SimpleNamespace(env_idx=index, shared_env=SimpleNamespace(task=task))
    state = SimpleNamespace(instance_id=301 + index)
    return TaskProgressMetric(access, state, tmp_path, lambda: 2, human_steps=100)


def test_lost_condition_lowers_current_but_keeps_cumulative_and_records_timeline(tmp_path):
    m = metric(tmp_path)
    m.reset()
    # OmniGibson Task.step nests termination info under "done".
    m.step(info={'reward': {}, 'done': {'goal_status': {'satisfied': [0], 'unsatisfied': [1]}}})
    m.step(info={'done': {'goal_status': {'satisfied': [0], 'unsatisfied': [1]}}})
    m.step(info={'done': {'goal_status': {'satisfied': [1], 'unsatisfied': [0]}}}, truncated=True)
    result = m.aggregate()['workbench']
    assert result['task_progress'] == 100
    assert result['current_task_progress'] == 50
    assert result['termination_reason'] == 'timeout'
    assert result['evaluation_protocol'] == dict(timeout_multiplier=1.5, max_steps=150, human_demo_mean_steps=100)
    assert result['task_conditions'][0] == dict(id=0, label='Open door', satisfied=False, ever_satisfied=True)
    events = [json.loads(line) for line in (tmp_path / result['progress_timeline']).read_text().splitlines()]
    assert [e['action_steps'] for e in events] == [1, 3]


def test_environment_and_rollout_progress_are_isolated(tmp_path):
    a, b = metric(tmp_path), metric(tmp_path, 1)
    a.reset(); b.reset()
    a.step(info={'done': {'goal_status': {'satisfied': [0, 1], 'unsatisfied': []}}}, terminated=True)
    b.step(info={'done': {'goal_status': {'satisfied': [], 'unsatisfied': [0, 1]}}})
    assert a.aggregate()['workbench']['task_progress'] == 100
    assert b.aggregate()['workbench']['task_progress'] == 0
    a.reset()
    assert a.snapshot()['task_progress'] is None
    a.step(info={})
    assert a.snapshot()['task_progress'] is None
    a.step(info={'done': {}})
    assert a.snapshot()['task_progress'] is None


def test_native_adapter_preserves_official_metrics_and_missing_progress():
    raw = dict(instance_id=301, steps=150, success=False, q_score={'final': 0.0},
               time={'simulator_steps': 150, 'simulator_time': 5, 'normalized_time': 2/3},
               agent_distance={'base': 3, 'left': 4, 'right': 5},
               normalized_agent_distance={'base': 2, 'left': 3, 'right': 4})
    adapted = native_episode_metrics(raw)
    assert adapted['valid'] is None
    assert adapted['task_progress'] is None
    assert adapted['q_score'] == 0
    assert adapted['time'] == raw['time']
    assert adapted['agent_distance'] == raw['agent_distance']
    raw['workbench'] = dict(task_progress=50, current_task_progress=0, duration_s=12,
                            termination_reason='timeout', task_conditions=[], evaluation_protocol={'max_steps':150})
    raw['valid'] = True
    adapted = native_episode_metrics(raw)
    assert adapted['valid'] is True
    assert adapted['task_progress'] == 50 and adapted['current_task_progress'] == 0
    assert adapted['duration_s'] == 12 and adapted['termination_reason'] == 'timeout'


def test_native_metric_hook_preserves_q_and_isolates_four_environments(tmp_path, monkeypatch):
    from benchmarks.b1k2026.evaluation.evaluator import configure_recording
    import groot_live_preview
    monkeypatch.setattr(groot_live_preview, 'INTERVAL_SECONDS', 0)
    class Scalar:
        def item(self): return 40
    class OfficialMetric:
        def reset(self): pass
        def step(self, **kwargs): pass
        def aggregate(self): return {'q_score': {'final': 0.125}}
    class Evaluator:
        robot_camera_names = {}
        human_stats = {'length': 100}
        def __init__(self):
            self.steps = 0
            self.instance_eval_states = [SimpleNamespace(instance_id=301+i, obs={'task_id':Scalar()}) for i in range(4)]
            for i, state in enumerate(self.instance_eval_states):
                task = SimpleNamespace(activity_natural_language_goal_conditions=['a', 'b', 'c', 'd'],
                                       _termination_config={'max_steps':150})
                state.env_accessor = SimpleNamespace(env_idx=i, success=False, shared_env=SimpleNamespace(task=task))
                state.metrics = self.load_metrics(state.env_accessor)
        def load_metrics(self, accessor): return [OfficialMetric()]
        def _write_video(self, state): raise AssertionError('No recording requested')
        def _step_fn(self, active):
            self.steps += 1
            for i in active:
                for m in self.instance_eval_states[i].metrics:
                    m.step(info={'done': {'goal_status':{'satisfied':list(range(i+1)), 'unsatisfied':list(range(i+1,4))}}})
            return [False]*4, [False]*4
        def run(self, instances, **kwargs):
            for state in self.instance_eval_states:
                for m in state.metrics:m.reset()
            self._step_fn(list(range(4)))
            return [{k:v for m in state.metrics for k,v in m.aggregate().items()} for state in self.instance_eval_states]
    configure_recording(Evaluator,steps_per_frame=24,seed=42,seed_stride=4,seed_everything=lambda seed:None,output=tmp_path)
    evaluator=Evaluator()
    results=evaluator.run([301,302,303,304],rollout_id=0)
    assert evaluator.steps == 1
    assert [r['workbench']['task_progress'] for r in results] == [25,50,75,100]
    assert all(r['q_score']['final'] == 0.125 for r in results)
    live=groot_live_preview.read_preview(tmp_path)['environments']
    assert [r['task_progress'] for r in live] == [25,50,75,100]
    assert all(r['evaluation_protocol']['max_steps']==150 for r in live)


def test_full_task_validity_requires_verified_initialization_and_normal_terminal(tmp_path):
    m = metric(tmp_path)
    m.initial_scene_valid = lambda: True
    m.reset()
    m.step(info={}, truncated=True)
    assert m.aggregate()['workbench']['valid'] is True

    m.reset()
    m.step(info={}, terminated=True)
    assert m.aggregate()['workbench']['valid'] is False

    m.initial_scene_valid = lambda: False
    m.reset()
    m.step(info={}, truncated=True)
    assert m.aggregate()['workbench']['valid'] is False


def test_historical_task40_validity_is_derived_only_from_matching_passed_receipt(tmp_path):
    from benchmarks.b1k2026.evaluation.progress import derive_task40_validity
    result = dict(instance_id=301, rollout_id=0, steps=100, success=False,
                  workbench=dict(termination_reason='timeout'))
    receipt = tmp_path/'initial-scene-checks.jsonl'
    rows = [
        dict(event='rollout', rollout_id=0, instance_ids=[301], seed=123),
        dict(event='initial_scene', rollout_id=0, passed=True,
             checks=[dict(instance_id=301, passed=True)]),
    ]
    receipt.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    assert derive_task40_validity(result, tmp_path) is True
    result['workbench']['termination_reason'] = 'terminated'
    assert derive_task40_validity(result, tmp_path) is False
    result['workbench']['termination_reason'] = 'timeout'
    receipt.unlink()
    assert derive_task40_validity(result, tmp_path) is None
    result['workbench']['valid'] = False
    assert derive_task40_validity(result, tmp_path) is False
