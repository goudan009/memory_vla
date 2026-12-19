"""Start/resume through the same HTTP handler used by Workbench and MCP."""
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from workbench.api import server
from workbench.experiments.research_graph import ResearchGraph
from workbench.experiments.submissions import SubmissionRegister, submission_path


class Training:
    host = 'localhost'

    def __init__(self, register):
        self.register = register
        self.starts = []
        self.resumes = []
        self.previews = []
        self.fail_start = False
        self.resume_step = 500

    def prepare(self, request):
        self.previews.append(request)
        if self.starts and request.get('run_id') == self.starts[-1].get('run_id'):
            raise ValueError('native uniqueness check')
        return dict(run_id=request.get('run_id') or 'b1k2026__act__task40__engineering005',
                    arm=request.get('arm') or 'baseline')

    def start(self, request):
        pending = self.register.list_records(kind='training')
        match = [r for r in pending if r['state'] == 'dispatching'
                 and r['context']['run_id'] == request['run_id']]
        assert len(match) == 1
        assert 'research_scheme' not in request
        self.starts.append(request)
        if self.fail_start:
            raise TimeoutError('no acknowledgement from native host')
        if request.get('method_family') == 'ACT':
            return {'job': {'id': 'engineering005', 'run': request['run_id']},
                    'run_id': request['run_id'], 'state': 'starting'}
        return {'run_id': request['run_id'], 'state': 'queued'}

    def resume(self, request):
        if request.get('preview'):
            return {'run': request['run'], 'checkpoint': f'/checkpoints/{self.resume_step}',
                    'optimizer_step': self.resume_step, 'steps': 2000}
        assert any(r['context']['run_id'] == request['run'] and r['state'] == 'dispatching'
                   for r in self.register.list_records(kind='training_resume'))
        self.resumes.append(request)
        return {'run_id': request['run'], 'state': 'queued', 'resume_step': self.resume_step}


@contextmanager
def listen(training):
    class Handler(server.Handler):
        training_manager = training
        b1k2026_training = training
        act_training = training

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as httpd:
        worker = threading.Thread(target=httpd.serve_forever, daemon=True)
        worker.start()
        def post(action, data):
            req = Request(f'http://127.0.0.1:{httpd.server_port}/api/training/{action}',
                          data=json.dumps(data).encode(), headers={'Content-Type': 'application/json'})
            try:
                with urlopen(req, timeout=4) as response:
                    return response.status, json.load(response)
            except HTTPError as error:
                return error.code, json.load(error)
        try:
            yield post
        finally:
            httpd.shutdown()
            worker.join(timeout=4)


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    register = SubmissionRegister(submission_path(tmp_path))
    graph = ResearchGraph(tmp_path / 'graph.json')
    monkeypatch.setattr(server, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(server, 'RESEARCH_GRAPH', graph)
    return Training(register), graph


def test_preview_does_not_register_and_queued_retry_round_trips(fixture):
    manager, _ = fixture
    request = dict(run_id='b1k2026__v0__v04__train008', benchmark='b1k2026', enqueue=True)
    with listen(manager) as post:
        assert post('preview', request)[0] == 200
        assert manager.register.list_records() == []
        first = post('start', request)
        assert first[0] == 202 and first[1]['state'] == 'queued'
    with listen(manager) as post:
        assert post('start', request) == first
        assert post('start', dict(request, enqueue=False))[0] == 400
    assert len(manager.starts) == 1
    assert manager.register.list_records()[0]['native']['run_id'] == request['run_id']


def test_registry_error_prevents_native_launch(fixture):
    manager, _ = fixture
    manager.register.path.mkdir(parents=True)
    with listen(manager) as post:
        status, receipt = post('start', {'run_id': 'run001'})
    assert status == 400
    assert '登记' in receipt['error']
    assert not manager.starts and not manager.previews


def test_uncertain_dispatch_survives_server_restart_and_blocks_resume(fixture):
    manager, _ = fixture
    request = dict(run_id='run101')
    manager.fail_start = True
    with listen(manager) as post:
        first = post('start', request)
        assert first[0] == 503 and first[1]['state'] == 'submission_pending'
    with listen(manager) as post:
        assert post('start', request) == first
        assert post('resume', {'run': request['run_id']}) == first
    assert len(manager.starts) == 1 and not manager.resumes
    assert manager.register.list_records()[0]['state'] == 'submission_unknown'


def test_exact_id_from_act_native_plan_and_automatic_retry(fixture):
    manager, _ = fixture
    request = dict(method_family='ACT', benchmark='b1k2026')
    with listen(manager) as post:
        first = post('start', request)
        assert first[0] == 202
        assert post('start', request) == first
    assert len(manager.starts) == 1
    record, = manager.register.list_records()
    assert record['native']['job_id'] == manager.starts[0]['run_id']
    assert record['native']['job_id'] != first[1]['job']['id']


def test_later_resume_uses_new_checkpoint_but_retries_do_not_dispatch(fixture):
    manager, _ = fixture
    request = dict(run='run501')
    with listen(manager) as post:
        assert post('resume', dict(request, preview=True))[0] == 202
        assert manager.register.list_records() == []
        first = post('resume', request)
        assert first[1]['resume_step'] == 500
        assert post('resume', request) == first
        manager.resume_step = 1000
        second = post('resume', request)
        assert second[1]['resume_step'] == 1000
    assert len(manager.resumes) == 2
    assert not manager.register.list_records(kind='training')
    assert len(manager.register.list_records(kind='training_resume')) == 2


def test_scheme_is_registered_before_launch_and_does_not_restore_user_removed_link(fixture):
    manager, graph = fixture
    props = dict(scope='b1k2026', note='', color=None, status='待验证', conclusion='')
    graph.save(dict(graph.read(), items=[
        dict(props, id='rg-topic', kind='topic', parent='["version","V_0_4"]', title='问题'),
        dict(props, id='rg-scheme', kind='scheme', parent='rg-topic', title='方案')]))
    run = 'b1k2026__v0__v04__train008'
    scheme = dict(id='rg-scheme', scope='b1k2026')
    request = dict(run_id=run, benchmark='b1k2026', research_scheme=scheme, version='V_0_4')
    with listen(manager) as post:
        assert post('start', dict(request, research_scheme={**scheme, 'id': 'rg-missing'}))[0] == 400
        assert post('start', dict(request, version='V_0_0'))[0] == 400
        first = post('start', request)
        assert first[1]['research_scheme_registration']['state'] == 'linked'
        assert graph.read()['links'] == [dict(record=json.dumps(['train', 'a100', run, 'baseline'],
            separators=(',', ':')), scheme='rg-scheme', scope='b1k2026')]
        graph.save(dict(graph.read(), links=[]))
        assert post('start', request) == first
    assert graph.read()['links'] == []
    assert len(manager.starts) == 1
    record, = manager.register.list_records()
    assert record['context']['research_scheme'] == scheme
