from workbench.experiments.evaluation_ledger import coverage, historical_reference


JOB_ID = 'old-evaluation-id'


def plan(state='failed', job_id=JOB_ID):
    return {'id': 'plan', 'run': 'b1k2026__v0__v02__train005', 'config': {'episodes': 10},
            'items': {'20000': {'step': 20000, 'state': state, 'evaluation_id': job_id,
                                 'message': '查看原始结果'}}}


def test_terminal_queue_reference_has_no_result_metrics():
    actual = historical_reference([plan()], JOB_ID)
    assert actual == {'job_id': JOB_ID, 'run': 'b1k2026__v0__v02__train005',
                      'step': 20000, 'state': 'failed',
                      'message': '仅保留调度记录，原始评估结果不可读。'}
    cell = coverage([], [plan()])[0]
    assert cell['queue_state'] == 'history_missing'
    assert cell['message'] == actual['message']
    assert cell['valid'] is None
    assert cell['job_id'] is None
    assert cell['historical_job_id'] == JOB_ID


def test_exact_id_only_and_never_infer_history_for_active_or_ambiguous_refs():
    assert historical_reference([plan(job_id='other')], JOB_ID) is None
    assert historical_reference([plan('running')], JOB_ID) is None
    assert historical_reference([plan(), plan()], JOB_ID) is None
    assert historical_reference([plan(), plan('running')], JOB_ID) is None


def test_registered_result_is_not_marked_missing():
    row = {'id': JOB_ID, 'state': 'complete', 'valid_episodes': 10}
    cell = coverage([row], [plan('complete')])[0]
    assert cell['queue_state'] == 'complete'
    assert cell['valid'] == 10

def test_partial_device_inventory_does_not_classify_as_confirmed_historical():
    cell = coverage([], [plan()], inventory_complete=False)[0]
    assert cell['queue_state'] == 'history_unverified'
    assert cell['job_id'] is None and cell['historical_job_id'] is None
