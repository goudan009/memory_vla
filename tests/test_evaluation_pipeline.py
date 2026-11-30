"""Test the server-owned submission with fake policy and evaluation managers; no GPU calls."""
import json
import threading
import time

import pytest

from workbench.jobs.evaluation_pipeline import EvaluationPipeline


class Policy:
    bind_host = 'policy.test'

    def __init__(self, states=('loading', 'ready'), sha='expected'):
        self.states = iter(states)
        self.state = 'loading'
        self.sha = sha
        self.starts = 0

    def prepare(self, request):
        return {'serve_spec': {'task_name': request['task'], 'method': 'self_trained',
                               'language': {'mode': 'task_description'}, 'checkpoint_sha256': self.sha}}

    def start(self, request):
        self.starts += 1
        return {'host': self.bind_host, 'port': request['port'], 'pid': 42, 'start_ticks': 123, 'checkpoint': request['checkpoint']}

    def snapshot(self):
        self.state = next(self.states, self.state)
        return {'jobs': [{'pid': 42, 'port': 8033, 'start_ticks': 123, 'state': self.state}]}


class Evaluation:
    def __init__(self, policy=None):
        self.policy = policy
        self.starts = 0

    def prepare(self, request):
        if self.policy is not None:
            assert self.policy.state == 'ready'
        return {}

    def start(self, request):
        self.starts += 1
        return {'id': 'eval123', 'state': 'running'}


def request(new=True):
    return {'id': 'pipe_test_12345', 'benchmark': 'b1k2026', 'device': 'local',
            'inference_device': 'local' if new else None,
            'inference': {'checkpoint': '/checkpoint', 'port': 8033, 'task': 'make_microwave_popcorn'} if new else None,
            'evaluation': {'benchmark': 'b1k2026', 'use_existing_policy': True, 'task': 'make_microwave_popcorn',
                           'model_role': 'self_trained', 'language_mode': 'task_description',
                           'checkpoint_sha256': 'expected', 'policy_host': 'policy.test', 'policy_port': 8033}}


def build(tmp_path, policy, evaluator):
    return EvaluationPipeline(tmp_path, threading.RLock(), lambda *_: policy, lambda *_: evaluator,
                              lambda: None, timeout=.5, interval=.01)


def finished(pipeline):
    end = time.monotonic() + 2
    while time.monotonic() < end:
        rows = pipeline.snapshot('b1k2026')
        if rows and rows[0]['state'] in ('failed', 'submitted', 'interrupted'):
            return rows[0]
        time.sleep(.01)
    raise AssertionError('pipeline did not terminate')


def test_one_click_waits_for_service_and_deduplicates(tmp_path):
    policy = Policy()
    ev = Evaluation(policy)
    pipe = build(tmp_path, policy, ev)
    req = request()
    pipe.submit(req)
    pipe.submit(req)
    job = finished(pipe)
    assert job['state'] == 'submitted', job
    assert job['evaluation_id'] == 'eval123'
    assert (policy.starts, ev.starts) == (1, 1)
    assert json.loads((tmp_path / (req['id'] + '.json')).read_text())['state'] == 'submitted'


def test_reuse_does_not_start_another_service(tmp_path):
    policy, ev = Policy(), Evaluation()
    pipe = build(tmp_path, policy, ev)
    pipe.submit(request(False))
    assert finished(pipe)['state'] == 'submitted'
    assert (policy.starts, ev.starts) == (0, 1)


@pytest.mark.parametrize('states,sha,expected_starts', [(('failed',), 'expected', 1), (('loading',), 'wrong', 0), (('loading',), 'expected', 1)])
def test_failed_loading_or_identity_never_starts_evaluation(tmp_path, states, sha, expected_starts):
    policy = Policy(states, sha)
    ev = Evaluation(policy)
    pipe = build(tmp_path, policy, ev)
    pipe.submit(request())
    assert finished(pipe)['state'] == 'failed'
    assert policy.starts == expected_starts
    assert ev.starts == 0


def test_restart_does_not_replay_pending_request(tmp_path):
    req = request()
    (tmp_path / (req['id'] + '.json')).write_text(json.dumps({'id': req['id'], 'benchmark': req['benchmark'], 'state': 'loading', 'request': req}))
    policy, ev = Policy(), Evaluation()
    pipe = build(tmp_path, policy, ev)
    assert finished(pipe)['state'] == 'interrupted'
    assert pipe.submit(req)['state'] == 'interrupted'
    assert (policy.starts, ev.starts) == (0, 0)


def test_rejects_wrong_endpoint(tmp_path):
    pipe = build(tmp_path, Policy(), Evaluation())
    req = request()
    req['evaluation']['policy_port'] = 8034
    with pytest.raises(ValueError):
        pipe.submit(req)
