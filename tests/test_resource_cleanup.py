import importlib

import pytest

cleanup = importlib.import_module('workbench.resources.cleanup')


def service(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    (repo / 'outputs/overnight_memory_task40_20261114').mkdir(parents=True)
    (repo / 'Output/test_01/experiment_01/checkpoints').mkdir(parents=True)
    (repo / 'Output/test_01/experiment_07/scripts').mkdir(parents=True)
    (repo / 'Output/B1k2026').mkdir(parents=True)
    result = cleanup.CleanupService(repo)
    result.live_check = lambda: {'ok': True}
    result.process_check = lambda inventory: {'retire_processes': [], 'blockers': []}
    return result


def test_inventory_keeps_sources_anchor_and_b1k2026(tmp_path, monkeypatch):
    target = service(tmp_path)
    monkeypatch.setattr(cleanup.CleanupService, '_tracked', lambda self: set())
    old = target.project / 'outputs/overnight_memory_task40_20261114'
    (old / 'result.json').write_text('{}')
    (old / 'watch_and_sync.py').write_text('# source')
    (target.project / 'Output/test_01/experiment_01/checkpoints/sim_checkpoint.pt').write_bytes(b'anchor')
    (target.project / 'Output/test_01/experiment_07/scripts/helper.py').write_text('# source')
    (target.project / 'Output/B1k2026/keep.bin').write_bytes(b'keep')
    manifest = target.inventory()
    names = {row[0] for row in manifest['files']}
    assert names == {'outputs/overnight_memory_task40_20261114/result.json'}
    assert {row['path'] for row in manifest['kept']} >= {
        'Output/test_01/experiment_01/checkpoints/sim_checkpoint.pt',
        'Output/test_01/experiment_07/scripts/helper.py',
    }


def test_execute_only_deletes_matching_reviewed_regular_file(tmp_path, monkeypatch):
    target = service(tmp_path)
    monkeypatch.setattr(cleanup.CleanupService, '_tracked', lambda self: set())
    artifact = target.project / 'outputs/overnight_memory_task40_20261114/result.json'
    artifact.write_text('old result')
    preview = target.preview()
    result = target.execute(preview['job_id'], preview['digest'])
    assert result['state'] == 'complete'
    assert not artifact.exists()
    assert target.status(preview['job_id'])['deleted_bytes'] == len('old result')


def test_changed_preview_is_rejected_without_deletion(tmp_path, monkeypatch):
    target = service(tmp_path)
    monkeypatch.setattr(cleanup.CleanupService, '_tracked', lambda self: set())
    artifact = target.project / 'outputs/overnight_memory_task40_20261114/result.json'
    artifact.write_text('before')
    preview = target.preview()
    artifact.write_text('changed after preview')
    result = target.execute(preview['job_id'], preview['digest'])
    assert result['state'] == 'failed'
    assert '发生变化' in result['error']
    assert artifact.read_text() == 'changed after preview'


def test_preview_requires_live_workbench_state(tmp_path):
    target = cleanup.CleanupService(tmp_path)
    target.live_check = lambda: (_ for _ in ()).throw(ValueError('active job'))
    with pytest.raises(ValueError, match='active job'):
        target.preview()


def test_symlink_to_dataset_and_symlinked_root_are_never_followed(tmp_path, monkeypatch):
    target = service(tmp_path)
    monkeypatch.setattr(cleanup.CleanupService, '_tracked', lambda self: set())
    dataset = tmp_path / 'dataset'; dataset.mkdir()
    important = dataset / 'important.bin'; important.write_bytes(b'dataset')
    root = target.project / 'outputs/overnight_memory_task40_20261114'
    (root / 'dataset').symlink_to(dataset, target_is_directory=True)
    preview = target.preview()
    assert preview['file_count'] == 0
    target.execute(preview['job_id'], preview['digest'])
    assert important.read_bytes() == b'dataset'


def test_tracked_metadata_and_shared_runtime_are_retained(tmp_path, monkeypatch):
    target = service(tmp_path)
    relative = 'outputs/overnight_memory_task40_20261114/config.json'
    monkeypatch.setattr(cleanup.CleanupService, '_tracked', lambda self: {relative})
    (target.project / relative).write_text('{}')
    shared = target.project / 'outputs/shared'
    shared.mkdir()
    (shared / 'job.json').write_text('{"running":true}')
    manifest = target.inventory()
    assert not manifest['files']
    assert (shared / 'job.json').exists()


def test_real_open_artifact_blocks_cleanup(tmp_path, monkeypatch):
    target = service(tmp_path)
    del target.process_check
    monkeypatch.setattr(cleanup.CleanupService, '_tracked', lambda self: set())
    artifact = target.project / 'outputs/overnight_memory_task40_20261114/result.json'
    artifact.write_text('active')
    import subprocess
    process = subprocess.Popen(['sleep', '30'], stdin=artifact.open('r'))
    try:
        result = target.process_check(target.inventory())
        assert any(row['pid'] == process.pid for row in result['blockers'])
    finally:
        process.terminate()
        process.wait()


def test_symlink_swap_after_preview_is_rejected(tmp_path, monkeypatch):
    target = service(tmp_path)
    monkeypatch.setattr(cleanup.CleanupService, '_tracked', lambda self: set())
    root = target.project / 'outputs/overnight_memory_task40_20261114'
    (root / 'result.json').write_text('old')
    preview = target.preview()
    outside = tmp_path / 'outside'; outside.mkdir()
    (outside / 'result.json').write_text('private')
    root.rename(root.with_name(root.name + '.saved'))
    root.symlink_to(outside, target_is_directory=True)
    result = target.execute(preview['job_id'], preview['digest'])
    assert result['state'] == 'failed'
    assert (outside / 'result.json').read_text() == 'private'


def test_http_cleanup_preview_status_and_origin_guard(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    from http.server import ThreadingHTTPServer
    import threading
    import json
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError
    source = Path(__file__).resolve().parents[1] / 'evaluation/scripts/view_results.py'
    spec = importlib.util.spec_from_file_location('cleanup_http_test', source)
    viewer = importlib.util.module_from_spec(spec); spec.loader.exec_module(viewer)
    target = service(tmp_path)
    monkeypatch.setattr(cleanup.CleanupService, '_tracked', lambda self: set())
    monkeypatch.setattr(viewer, 'CleanupService', lambda *args: target)
    class Handler(viewer.Handler):
        def log_message(self, *args): pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    base = 'http://127.0.0.1:' + str(server.server_port)
    try:
        with urlopen(base + '/api/resources/cleanup?action=preview') as response:
            preview = json.load(response)
        with urlopen(base + '/api/resources/cleanup?action=status&job_id=' + preview['job_id']) as response:
            assert json.load(response)['state'] == 'preview'
        request = Request(base + '/api/resources/cleanup', data=b'{"action":"start"}',
                          headers={'Content-Type': 'application/json', 'Origin': 'https://other.example'})
        with pytest.raises(HTTPError) as rejected:
            urlopen(request)
        assert rejected.value.code == 400
        request = Request(base + '/api/resources/cleanup', data=json.dumps({
            'action': 'start', 'job_id': preview['job_id'], 'digest': preview['digest'],
            'confirm': 'wrong'}).encode(), headers={'Content-Type': 'application/json'})
        with pytest.raises(HTTPError) as rejected:
            urlopen(request)
        assert rejected.value.code == 400
    finally:
        server.shutdown(); server.server_close(); thread.join()
