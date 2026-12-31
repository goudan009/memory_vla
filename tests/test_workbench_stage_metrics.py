"""CPU read adapter tests: stage units must not become zero full-task results."""
import asyncio
from workbench.mcp.workbench_client import WorkbenchClient, _normalise_result, _normalise_evaluation_job


def test_stage_records_override_empty_full_task_metrics():
    job = dict(state='complete', stage_protocol='diagnostic-stage-v1', native_metrics=[],
        stage_summary=dict(planned_units=3, recorded_units=3, remaining_units=1, invalid_attempts=1),
        stage_records=[
            dict(valid=True, sequence_success=True, stages=[dict(status='success')]),
            dict(valid=True, sequence_success=False, stages=[dict(status='failed', reason='stage_timeout')]),
            dict(valid=False, sequence_success=False, stages=[])])
    result = _normalise_result(job)
    assert result['state'] == 'complete'
    assert result['metrics'] == dict(episodes_total=3, episodes_valid=2,
        episodes_successful=1, episodes_invalid=1, success_rate=.5,
        episodes_validity_unknown=0, episodes_outcome_unknown=0,
        mean_q_score=None, mean_task_progress=None,
        termination_reasons={'stage_success': 1, 'stage_timeout': 1},
        protocol='diagnostic-stage-v1', invalid_attempts=1)
    assert _normalise_evaluation_job(job)['progress'] == dict(
        recorded_episodes=3, completed_episodes=2, requested_episodes=3)


def test_stage_summary_only_and_unknown_do_not_invent_full_task_score():
    job = dict(stage_summary=dict(recorded_units=2, units=[dict(valid=2,success=1,invalid=0)]),
               native_metrics=[])
    assert _normalise_result(job)['metrics']['episodes_successful'] == 1
    assert _normalise_result(job)['metrics']['success_rate'] == .5
    missing = _normalise_result(dict(stage_protocol='diagnostic-stage-v1', native_metrics=[]))
    assert missing['metrics']['episodes_valid'] is None
    assert missing['metrics']['success_rate'] is None
    pending = _normalise_result(dict(stage_summary=dict(recorded_units=0, units=[])))
    assert pending['metrics']['episodes_valid'] == 0
    assert pending['metrics']['success_rate'] is None


def test_full_task_metrics_are_unchanged():
    metrics = _normalise_result(dict(native_metrics=[dict(success=True, q_score=.75)]))['metrics']
    assert metrics['episodes_valid'] == 0 and metrics['episodes_validity_unknown'] == 1
    assert metrics['success_rate'] is None and metrics['mean_q_score'] is None
    assert 'protocol' not in metrics


def test_native_episode_summary_requires_explicit_validity_and_known_outcomes():
    metrics = _normalise_result(dict(native_metrics=[
        dict(valid=True, success=True, q_score=.75),
        dict(valid=True, q_score=.25),
        dict(success=False, q_score=1.0),
        dict(valid=False, success=True, q_score=1.0),
    ]))['metrics']
    assert metrics['episodes_total'] == 4
    assert metrics['episodes_valid'] == 2
    assert metrics['episodes_invalid'] == 1
    assert metrics['episodes_validity_unknown'] == 1
    assert metrics['episodes_outcome_unknown'] == 1
    assert metrics['success_rate'] is None
    assert metrics['mean_q_score'] == .5


def test_stale_results_snapshot_does_not_resurrect_completed_job():
    folder = 'Output/B1k2026/v0/v00/train008/step012000/eval/task040/eval003'

    class Client(WorkbenchClient):
        async def _request(self, path, *, params=None, timeout=None):
            if path == '/api/launch/jobs':
                return dict(jobs=[dict(id='live-id', output='/project/'+folder,
                    state='complete', stage_protocol='diagnostic-stage-v1',
                    stage_records=[dict(valid=True, sequence_success=True, stages=[])])])
            return dict(runs=[dict(folder=folder, status='running', benchmark='b1k2026'),
                dict(folder=folder+'-other', status='complete', benchmark='b1k2026')])

    result = asyncio.run(Client('http://unused').get_results())
    assert len(result['evaluations']) == 2
    assert result['active_evaluations'] == []
    assert result['evaluations'][0]['metrics']['episodes_successful'] == 1


def test_compact_stage_metrics_match_full_and_missing_stays_unknown():
    rows=[dict(valid=True,sequence_success=True,stages=[]),
          dict(valid=True,sequence_success=False,stages=[dict(status="failed",reason="stage_timeout")]),
          dict(valid=False,sequence_success=False,stages=[])]
    base=dict(stage_protocol="diagnostic-stage-v1",stage_summary=dict(recorded_units=3,invalid_attempts=1))
    assert _normalise_result(dict(base,stage_metric_records=rows))["metrics"]==_normalise_result(dict(base,stage_records=rows))["metrics"]
    missing=_normalise_result(dict(stage_protocol="diagnostic-stage-v1",stage_metric_records=None))
    assert missing["metrics"]["episodes_valid"] is None
