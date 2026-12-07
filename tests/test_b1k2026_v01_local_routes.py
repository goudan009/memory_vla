"""Minimal coverage for local V0.1 result discovery/video route extensions."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from http.server import ThreadingHTTPServer
import threading
from urllib.request import Request, urlopen
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation/scripts'))
from view_results import Handler, restore_evaluation_jobs
from groot_web_launch import LaunchManager


def test_v01_shared_launch_dispatches_native_prepare(tmp_path, monkeypatch):
    manager = LaunchManager(tmp_path)
    monkeypatch.setattr(manager, '_v12_prepare', lambda request: {'v01': True})
    assert manager.prepare({'version': 'V_0_1', 'benchmark': 'b1k2026'}) == {'v01': True}


def test_v01_terminal_discovery_and_video_range(tmp_path):
    output = tmp_path / 'Output/B1k2026/v0/v01/train001/step012000/eval/task040/eval001'
    (output / 'env01/videos').mkdir(parents=True)
    plan = dict(kind='b1k2026_websocket', version='V_0_1', output=str(output),
                job_id='v01-fixture', gpus=[0], started_at='fixture', task_id='make_microwave_popcorn')
    (output / 'job.json').write_text(json.dumps(plan))
    (output / 'runner.json').write_text(json.dumps(dict(state='complete', evaluator_argv=['fixture'])))
    video = output / 'env01/videos/fixture.mp4'
    video.write_bytes(b'0123456789')
    manager = LaunchManager(tmp_path)
    restore_evaluation_jobs(manager, [])
    assert [j['id'] for j in manager.jobs] == ['v01-fixture']
    assert manager.native_run(output.relative_to(tmp_path).as_posix())[1]['version'] == 'V_0_1'
    class LocalHandler(Handler):
        launch_manager = SimpleNamespace(root=tmp_path)
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), LocalHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        query = urlencode(dict(run=output.relative_to(tmp_path).as_posix(), path='env01/videos/fixture.mp4'))
        with urlopen(Request(f'http://127.0.0.1:{server.server_port}/api/launch/artifact?{query}', headers={'Range':'bytes=2-5'}), timeout=3) as response:
            assert response.status == 206
            assert response.read() == b'2345'
    finally:
        server.shutdown()
        server.server_close()
