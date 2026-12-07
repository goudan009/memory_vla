"""Continuation evaluations must be readable through the same public routes."""
import json
import threading
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pytest

from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin, v12_artifacts
from workbench.api.server import Handler, ThreadingHTTPServer
from evaluation.scripts.groot_web_launch import LaunchManager


@pytest.fixture
def native_record(tmp_path):
    def create(relative, version='v00'):
        output = tmp_path / 'Output/B1k2026/v0' / version / relative
        output.mkdir(parents=True)
        plan = dict(kind='b1k2026_websocket', version='V_0_1' if version=='v01' else 'V_0_0', output=str(output), job_id='fixture')
        (output / 'job.json').write_text(json.dumps(plan))
        video = output / 'env01/videos/popcorn_301_0.mp4'
        video.parent.mkdir(parents=True)
        video.write_bytes(b'0123456789-complete-video')
        metric = output / 'env01/json/popcorn_301_0.json'
        metric.parent.mkdir()
        metric.write_text('{"success": false}')
        (output / 'env01/evaluator.log').write_text('episode complete')
        return output, plan
    return tmp_path, create


def test_v01_jobs_advertise_canonical_video_reference(native_record):
    root,create=native_record
    output,plan=create('train001/step012000/eval/task040/eval001',version='v01')
    launch=LaunchManager(root,log_root=root/'logs')
    log=root/'fixture.log'
    log.touch()
    status=launch._status(dict(id='fixture',plan=plan,process=SimpleNamespace(pid=0,poll=lambda:0),
                              gpus={0},log_path=log,command='fixture',started_at='fixture'))
    from urllib.parse import parse_qs,urlparse
    video=next(a for a in status['artifacts'] if a['path'].endswith('.mp4'))
    assert parse_qs(urlparse(video['url']).query)['run']==[output.relative_to(root).as_posix()]


@pytest.mark.parametrize('relative', [
    'train009/step020000/eval/task040/eval001',
    'train009/continuations/append001/step025000/eval/task040/eval001',
    'train009/continuations/append002/step030000/eval/task040/eval002',
    'train006/continuations/correction001/step009000/eval/task040/eval001',
    'train_official/step150000/eval/task000/eval001',
    'official/step000000/eval/task000/eval001',
])
def test_native_controls_and_checkpoint_discovery_accept_continuations(native_record, relative):
    root, create = native_record
    output, plan = create(relative)
    checkpoint = output.parents[2] / 'checkpoint'
    plan['policy_identity'] = dict(checkpoint=str(checkpoint), host='policy.test',
                                   training_identity=dict(run_id='fixture-training'))
    (output / 'job.json').write_text(json.dumps(plan))
    manager = B1K2026EvaluationMixin()
    manager.root, manager.jobs = root, []
    reference = output.relative_to(root).as_posix()
    assert manager.native_run(reference) == (output, plan)
    assert manager.checkpoint_evaluations(str(checkpoint), 'policy.test', 'fixture-training') == [
        dict(folder=reference, id='fixture', task_id=None)]
    # The jobs API must advertise the same controls that native_run accepts.
    launch = LaunchManager(root, log_root=root / 'logs')
    log = root / 'fixture.log'
    log.touch()
    status = launch._status(dict(id='fixture', plan=plan, process=SimpleNamespace(pid=0, poll=lambda: 0),
                                 gpus={0}, log_path=log, command='fixture', started_at='fixture'))
    assert status['management'] == dict(append=True, delete=True, pause=True)


@pytest.mark.parametrize('relative', [
    'train009/step025000/checkpoint',
    'train009/continuations/append001/step025000/checkpoint',
    'train009/continuations/append001/../../step025000/eval/task040/eval001',
    'train009/continuations/append001/continuations/append002/step025000/eval/task040/eval001',
    'train009/step025000/eval/task040/eval001/more',
])
def test_shared_layout_does_not_accept_unrelated_directories(relative):
    from benchmarks.b1k2026.artifact_paths import is_evaluation_directory
    assert not is_evaluation_directory(relative)
    assert not is_evaluation_directory(relative, allow_legacy=True)


@pytest.mark.parametrize('relative', [
    'train009/preflight001/step000004/eval001',
    'train009/step025000/eval001',
])
def test_historical_artifact_layouts_do_not_enable_controls(relative):
    from benchmarks.b1k2026.artifact_paths import is_evaluation_directory
    assert is_evaluation_directory(relative, allow_legacy=True)
    assert not is_evaluation_directory(relative)


@pytest.mark.parametrize('relative', [
    'train009/step020000/eval/task040/eval001',
    'train009/continuations/append001/step025000/eval/task040/eval001',
    'train009/continuations/append002/step030000/eval/task040/eval002',
    'train006/continuations/correction001/step009000/eval/task040/eval001',
    'train009/preflight001/step000004/eval001',
    'train_official/step150000/eval/task000/eval001',
    'official/step000000/eval/task000/eval001',
])
def test_all_published_artifacts_are_fetchable_and_videos_support_seeking(native_record, relative):
    root, create = native_record
    output, _ = create(relative)
    reference = output.relative_to(root).as_posix()

    class LocalHandler(Handler):
        launch_manager = SimpleNamespace(root=root)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), LocalHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        for artifact in v12_artifacts(output, artifact_reference=reference):
            with urlopen(base + artifact['url'], timeout=3) as response:
                assert response.status == 200
                assert response.read() == (output / artifact['path']).read_bytes()
        url = base + '/api/launch/artifact?' + urlencode(dict(run=reference, path='env01/videos/popcorn_301_0.mp4'))
        with urlopen(Request(url, headers={'Range': 'bytes=2-5'}), timeout=3) as response:
            assert response.status == 206
            assert response.headers['Content-Range'] == 'bytes 2-5/25'
            assert response.read() == b'2345'
        for invalid in ('../job.json', 'env01/videos/missing.mp4'):
            with pytest.raises(HTTPError) as error:
                urlopen(base + '/api/launch/artifact?' + urlencode(dict(run=reference, path=invalid)), timeout=3)
            assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
