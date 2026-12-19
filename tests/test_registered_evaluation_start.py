"""Isolated native HTTP/MCP and pipeline startup: no simulator or real inference."""
import asyncio
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import httpx
import pytest

from workbench.api import server as wb
from workbench.experiments.submissions import SubmissionRegister
from workbench.jobs.evaluation_pipeline import EvaluationPipeline
from workbench.mcp.job_control import JobControl
from workbench.mcp.workbench_client import WorkbenchClient

SHA = 'e' * 64


def request():
    return dict(benchmark='b1k2026', protocol='b1k2026_websocket', use_existing_policy=True,
                gpu_index=0, task='turning_on_radio', rollouts=10, seed=42,
                policy_host='test-model', policy_port=5580, checkpoint_sha256=SHA)


@pytest.fixture
def listener(tmp_path, monkeypatch):
    register = SubmissionRegister(tmp_path / 'submissions.sqlite3')
    launcher = wb.LaunchManager(tmp_path, log_root=tmp_path / 'logs')
    prepared_outputs, starts = [], []

    def prepare(_request):
        output = tmp_path / f'Output/B1k2026/v0/v04/train002/step020000/eval/task000/eval{len(prepared_outputs):03}'
        prepared_outputs.append(output)
        plan = dict(kind='b1k2026_websocket', output=str(output), gpus=[0], task_id=0,
                    version='V_0_4', protocol='b1k2026_websocket', checkpoint_sha256=SHA,
                    artifact_path=output.relative_to(tmp_path).as_posix(),
                    policy_identity=dict(checkpoint={'path': '/checkpoint'},
                        training_identity={'run_id': 'b1k2026__v0__v04__train002', 'optimizer_step': 20000}))
        return dict(plan=plan, argv=[sys.executable, '-c', 'assert False'], command='stub')

    def popen(*args, **kwargs):
        output = prepared_outputs[-1]
        plan = json.loads((output / 'job.json').read_text())
        evidence = json.loads((output / 'evaluation.json').read_text())
        receipt = register.list_records()[0]
        assert evidence['state'] == 'starting' and evidence['metrics'] is None
        assert evidence['workbench_job_id'] == plan['job_id']
        assert receipt['state'] == 'dispatching'
        assert receipt['context']['expected_evaluation_id'] == plan['job_id']
        assert receipt['context']['task_id'] == 0
        assert evidence['checkpoint_sha256'] == SHA
        starts.append(plan['job_id'])
        return SimpleNamespace(pid=999999, poll=lambda: 0)

    monkeypatch.setattr(launcher, 'prepare', prepare)
    monkeypatch.setattr(launcher, '_status', lambda job: {'id': job['id'], 'checkpoint_sha256': SHA})
    monkeypatch.setattr('groot_web_launch.subprocess.Popen', popen)

    class Handler(wb.Handler):
        launch_manager = launcher
        evaluation_submission_register = register
        root = tmp_path / 'evaluation'

    with wb.ThreadingHTTPServer(('127.0.0.1', 0), Handler) as service:
        worker = threading.Thread(target=service.serve_forever, daemon=True)
        worker.start()
        try:
            yield f'http://127.0.0.1:{service.server_port}', register, prepared_outputs, starts
        finally:
            service.shutdown()
            worker.join(timeout=3)


def test_http_preview_retry_conflict_and_intentional_repeat(listener):
    url, register, prepared, starts = listener
    with httpx.Client(base_url=url, trust_env=False) as client:
        preview = client.post('/api/launch/preview', json=request())
        assert preview.status_code == 200
        assert not register.path.exists() and not starts
        first = client.post('/api/launch/start', json=request(), headers={'Idempotency-Key': 'http-one'})
        assert first.status_code == 202
        replay = client.post('/api/launch/start', json=request(), headers={'Idempotency-Key': 'http-one'})
        assert replay.status_code == 202 and replay.json() == first.json()
        assert len(starts) == 1 and len(prepared) == 2  # no second preflight
        conflict = client.post('/api/launch/start', json={**request(), 'seed': 7},
                               headers={'Idempotency-Key': 'http-one'})
        assert conflict.status_code == 400
        repeat = client.post('/api/launch/start', json=request(), headers={'Idempotency-Key': 'http-two'})
        assert repeat.status_code == 202 and repeat.json()['id'] != first.json()['id']
        assert len(starts) == 2
        assert {row['native']['evaluation_id'] for row in register.list_records()} == set(starts)


def test_mcp_uses_same_registered_native_route(listener, monkeypatch):
    url, register, _, starts = listener
    control = JobControl(WorkbenchClient(url))

    async def ready(_request):
        pass  # existing service identity gate already covered by MCP adapter tests
    monkeypatch.setattr(control, '_check_policy', ready)

    async def submit():
        config = request()
        preview = await control.preview('evaluation', config)
        return await control.start('evaluation', config, preview['preview_sha256'])
    first = asyncio.run(submit())
    assert first['job_id'] == starts[0]
    rows = register.list_records()
    assert len(rows) == 1 and rows[0]['native']['evaluation_id'] == first['job_id']


def test_ledger_failure_never_spawns_or_writes_native_output(listener, monkeypatch):
    url, register, prepared, starts = listener

    def deny(*args, **kwargs):
        raise OSError('read-only receipt filesystem')
    monkeypatch.setattr(register, 'submit', deny)
    with httpx.Client(base_url=url, trust_env=False) as client:
        reply = client.post('/api/launch/start', json=request(), headers={'Idempotency-Key': 'fail-no-spawn'})
    assert reply.is_error and not starts and len(prepared) == 1 and not prepared[0].exists()


def test_pipeline_register_before_enqueue_and_no_duplicate_after_retry(tmp_path, monkeypatch):
    register = SubmissionRegister(tmp_path / 'submissions.sqlite3')
    pipe = EvaluationPipeline(tmp_path / 'pipeline', threading.RLock(), lambda *_: None,
                              lambda *_: None, lambda: None, submission_register=register)
    seen = []

    def dispatcher(key, request):
        seen.append(key)
        assert register.list_records()[0]['context']['checkpoint_sha256'] == SHA
        assert (pipe.directory / (key + '.json')).exists()
    monkeypatch.setattr(pipe, '_run', dispatcher)
    config = dict(id='pipeline_test_123', benchmark='b1k2026', device='local',
                  inference_device=None, inference=None, evaluation=request())
    assert pipe.submit(config)['id'] == config['id']
    assert pipe.submit(config)['id'] == config['id']
    assert pipe.submit(dict(config, id='equivalent_test_123'))['id'] == config['id']
    assert register.list_records()[0]['native']['pipeline_id'] == config['id']
    for t in threading.enumerate():
        if '(dispatcher)' in t.name:
            t.join(timeout=2)
    assert seen == [config['id']]

    def deny(*args, **kwargs):
        raise OSError('read-only receipt filesystem')
    monkeypatch.setattr(register, 'submit', deny)
    with pytest.raises(OSError):
        pipe.submit(dict(config, id='fail_pipeline_123', evaluation={**request(), 'seed': 43}))
    assert not (pipe.directory / 'fail_pipeline_123.json').exists()
    assert seen == [config['id']]
