import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from urllib.request import urlopen

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation/scripts'))
from groot_web_launch import LaunchManager
from workbench.api import server as api


@pytest.fixture
def evaluation_http(tmp_path):
    output = tmp_path / 'evaluation'
    output.mkdir()
    checkpoint = 'a' * 64
    plan = dict(kind='b1k2026_websocket', output=str(output), version='V_0_2',
                task_id='make_microwave_popcorn', rollouts=1,
                checkpoint_sha256=checkpoint, request={}, policy_port=5511)
    record = dict(schema='b1k2026-evaluation-v1', workbench_job_id='terminal-http',
                  state='starting', task_id=40, checkpoint_sha256=checkpoint,
                  research_denominator_eligible=True)
    log = tmp_path / 'launch.log'
    log.touch()
    manager = LaunchManager.__new__(LaunchManager)
    manager.root, manager.evaluation, manager.lock = tmp_path, output, threading.RLock()
    manager.jobs = [dict(id='terminal-http', plan=plan, log_path=log, command=[],
                         started_at='2026-12-30 00:00:00', gpus={0},
                         process=SimpleNamespace(pid=123, poll=lambda: 0))]

    class Handler(api.Handler):
        launch_manager = manager
        a6000_evaluation = None
        auto_evaluation = None

    with api.ThreadingHTTPServer(('127.0.0.1', 0), Handler) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()

        def get(view):
            query = '&view=catalog' if view == 'catalog' else '&job_id=terminal-http'
            with urlopen(f'http://127.0.0.1:{http.server_port}/api/launch/jobs?benchmark=b1k2026&coverage=0{query}', timeout=5) as response:
                payload = json.load(response)
            assert payload['device_errors'] == {}
            return payload['jobs'][0]

        try:
            yield output, plan, record, get
        finally:
            http.shutdown()
            thread.join(timeout=5)


def file_identity(path):
    stat = path.stat()
    return path.read_bytes(), stat.st_ino, stat.st_mtime_ns


@pytest.mark.parametrize('first', ['catalog', 'detail'])
@pytest.mark.parametrize('source', ['request', 'frozen', 'manifest'])
def test_http_engineering_exclusion_survives_either_terminal_publisher(evaluation_http, first, source):
    output, plan, record, get = evaluation_http
    if source == 'request':
        plan.update(engineering_only=False, request={'engineering_only': True})
    elif source == 'frozen':
        plan.update(engineering_only=False, research_denominator_eligible=True)
        (output / 'job.json').write_text(json.dumps(dict(plan, job_id='terminal-http',
            engineering_only=True, research_denominator_eligible=False)))
    else:
        record['research_denominator_eligible'] = False
    manifest = output / 'evaluation.json'
    manifest.write_text(json.dumps(record))
    episode = output / 'env01/json/popcorn_301_0.json'
    episode.parent.mkdir(parents=True)
    episode.write_text(json.dumps(dict(instance_id=301, rollout_id=0, seed=42,
                                      valid=True, success=True, steps=7, q_score={'final': 0.5})))
    video = output / 'env01/videos/popcorn_301_0.mp4'
    video.parent.mkdir()
    video.touch()

    for view in (first, 'detail' if first == 'catalog' else 'catalog'):
        row = get(view)
        assert row['evaluation_category'] == 'engineering'
        assert row['research_denominator_eligible'] is False
        assert row['completed_episodes'] == 1
    sealed = json.loads(manifest.read_text())
    assert sealed['research_denominator_eligible'] is False
    assert sealed['artifacts'] == ['env01/json/popcorn_301_0.json', 'env01/videos/popcorn_301_0.mp4']
    before = file_identity(manifest)
    episode.unlink()
    video.unlink()
    for view in ('catalog', 'detail'):
        row = get(view)
        assert row['evaluation_category'] == 'engineering'
        assert row['completed_episodes'] == row['valid_episodes'] == 1
        assert row['archived_artifact_paths'] == sealed['artifacts']
    assert file_identity(manifest) == before


@pytest.mark.parametrize('conflict', [None, 'job', 'checkpoint', 'task', 'starting-checkpoint'])
def test_http_manifest_only_uses_sealed_metrics_only_for_bound_identity(evaluation_http, conflict):
    output, _, record, get = evaluation_http
    record.update(state='complete', completed_at='sealed-time', engineering_only=True,
                  native_episode_keys=['env01/json/popcorn_301_0.json'],
                  artifacts=['env01/json/popcorn_301_0.json'],
                  metrics=[dict(instance_id=301, rollout_id=0, seed=42, valid=True,
                                success=True, steps=7, q_score=0.5)])
    if conflict == 'job':
        record['workbench_job_id'] = 'different-job'
    elif conflict in ('checkpoint', 'starting-checkpoint'):
        record['checkpoint_sha256'] = 'b' * 64
        if conflict == 'starting-checkpoint':
            record['state'] = 'starting'
    elif conflict == 'task':
        record['task_id'] = 39
    manifest = output / 'evaluation.json'
    manifest.write_text(json.dumps(record))
    before = file_identity(manifest)
    for view in ('detail', 'catalog'):
        row = get(view)
        if conflict is None:
            assert row['evaluation_category'] == 'engineering'
            assert row['result_ready'] is True
            assert row['recorded_episodes'] == row['completed_episodes'] == 1
            assert row['native_metrics'][0]['q_score'] == 0.5
        else:
            assert not row['result_ready']
            assert row['native_metrics'] == []
            assert row['evaluation_category'] != 'engineering'
    assert file_identity(manifest) == before


@pytest.mark.parametrize('mode, completed, ambiguous', [('same', 1, 0), ('conflict', 0, 1), ('no-seed', 2, 0)])
def test_http_progress_and_valid_denominator_share_episode_identity(evaluation_http, mode, completed, ambiguous):
    output, _, record, get = evaluation_http
    manifest = output / 'evaluation.json'
    manifest.write_text(json.dumps(record))
    episodes = []
    for index in (1, 2):
        path = output / f'env{index:02d}/json/task_301_0.json'
        path.parent.mkdir(parents=True)
        episode = dict(instance_id=301, rollout_id=0, success=mode != 'conflict' or index == 1,
                       steps=7, workbench={'valid': True})
        if mode != 'no-seed':
            episode['seed'] = 42
        path.write_text(json.dumps(episode))
        episodes.append(path)
    for view in ('catalog', 'detail', 'catalog', 'detail'):
        row = get(view)
        assert row['completed_episodes'] == completed
        assert row['valid_episodes'] == completed
        assert len(row['native_metrics']) == completed
        assert row['progress_identity_ambiguous_episodes'] == ambiguous
        if view == 'detail':
            for path in episodes:
                path.unlink(missing_ok=True)
