import json
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.request import urlopen
from types import SimpleNamespace

import pytest
from workbench.api import server as api
from workbench.experiments import submission_view
from workbench.experiments import submissions
from workbench.jobs import benchmarks
from workbench.jobs.registered_benchmarks import RegisteredBenchmarkManager


def test_benchmark_registration_failure_never_creates_job(monkeypatch, tmp_path):
    manager = RegisteredBenchmarkManager(tmp_path)
    monkeypatch.setattr(manager, 'prepare', lambda request: dict(
        ready=True, config={'kind':'n17_validation', 'gpu':0}, stages=[]))
    monkeypatch.setattr(submissions.SubmissionRegister, 'submit',
                        lambda *_args, **_kw: (_ for _ in ()).throw(OSError('registry offline')))
    monkeypatch.setattr(benchmarks.subprocess, 'Popen',
                        lambda *_args, **_kw: pytest.fail('started despite registration failure'))
    with pytest.raises(OSError, match='registry offline'):
        manager.start({})
    assert not manager.runs.exists()


def test_benchmark_replay_uses_exact_native_receipt(monkeypatch, tmp_path):
    manager = RegisteredBenchmarkManager(tmp_path)
    monkeypatch.setattr(manager, 'prepare', lambda request: dict(
        ready=True, config={'kind':'n17_validation', 'gpu':0}, title='test', stages=[]))
    launched = []

    def spawn(*_args, **_kw):
        launched.extend(submissions.SubmissionRegister(submissions.submission_path(tmp_path)).list_records())
        return SimpleNamespace(pid=123, wait=lambda: None)

    monkeypatch.setattr(benchmarks, 'process_start', lambda pid: '321')
    monkeypatch.setattr(benchmarks.subprocess, 'Popen', spawn)
    request = {'gpu':0}
    first = manager.start(request, submission_key='test.retry')
    second = manager.start(request, submission_key='test.retry')
    assert first == second
    assert len(launched) == 1 and launched[0]['state'] == 'dispatching'
    row = submissions.SubmissionRegister(submissions.submission_path(tmp_path)).list_records()[0]
    assert row['state'] == 'submitted' and row['native']['id'] == first['job']['id']


def test_submission_view_scope_pending_order_and_safe_projection(monkeypatch, tmp_path):
    def entry(i, state='submitted', benchmark='b1k2026'):
        return dict(registration_id=str(i), kind='evaluation', state=state,
                    context={'benchmark':benchmark, 'task':40, 'untrusted_field':'private'},
                    native={'evaluation_id':f'eval{i}', 'private_path':'/private/file'},
                    request_key='internal-token', request_sha256='internal-digest')

    class Register:
        def __init__(self, path):
            assert path.parent.is_relative_to(tmp_path)

        def list_records(self):
            return [entry(i) for i in range(60)] + [
                entry(81, 'submission_unknown', 'b1k2026'),
                entry(82, 'submission_unknown', 'libero'),
            ]

    monkeypatch.setattr(submission_view, 'SubmissionRegister', Register)
    monkeypatch.setattr(api, 'EVALUATION_ROOT', tmp_path / 'evaluation')
    with ThreadingHTTPServer(('127.0.0.1', 0), api.Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f'http://127.0.0.1:{server.server_port}'
            with urlopen(base + '/api/research-graph/submissions?benchmark=b1k2026') as response:
                assert response.headers['Cache-Control'] == 'no-store'
                result = json.load(response)
            assert len(result['records']) == 50 and result['pending_count'] == 1
            first = result['records'][0]
            assert first['registration_id'] == '81'
            assert first['context'] == {'benchmark':'b1k2026', 'task':40}
            assert first['native'] == {'evaluation_id':'eval81'}
            assert 'request_key' not in first and 'request_sha256' not in first
            with urlopen(base + '/workbench_experiment_submissions.js') as response:
                assert response.headers.get_content_type() == 'application/javascript'
        finally:
            server.shutdown()
            thread.join(timeout=5)
