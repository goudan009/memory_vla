"""Transfer contracts use actual hashes and subprocess-free fixture endpoints."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation/scripts'))
from resource_transfers import TransferService, check_tree, target_operation, source_layout


def recipe(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'model.bin').write_bytes(b'known model bytes')
    row = dict(path='model.bin', bytes=17, sha256=hashlib.sha256(b'known model bytes').hexdigest())
    return dict(id='fixture', source_host='4090', source=str(source), target_host='A100',
                target=str(tmp_path / 'target'), files=[row], job_id='abc123', kind='weights', revision='a'*40)


def test_corrupt_source_fails_before_destination_mutation(tmp_path):
    r = recipe(tmp_path)
    (Path(r['source']) / 'model.bin').write_bytes(b'corrupt content!!')
    with pytest.raises(ValueError, match='摘要'):
        check_tree(r['source'], r['files'])
    assert not Path(r['target']).exists()


def test_partial_resume_hash_verification_and_atomic_publish(tmp_path):
    r = recipe(tmp_path)
    assert target_operation(r, 'preview')['remaining_estimate_bytes'] == 17
    stage = Path(target_operation(r, 'allocate')['staging'])
    (stage / 'model.bin').write_bytes(b'corrupt content!!')
    with pytest.raises(ValueError, match='摘要'):
        target_operation(r, 'publish')
    assert not Path(r['target']).exists()
    (stage / 'model.bin').write_bytes(b'known model bytes')
    assert target_operation(r, 'preview')['remaining_estimate_bytes'] == 0
    assert target_operation(r, 'publish')['verified_bytes'] == 17
    assert target_operation(r, 'existing')['status'] == 'existing'
    with pytest.raises(ValueError, match='exists'):
        target_operation(r, 'allocate')


def test_manifest_symlink_and_path_escape_are_rejected(tmp_path):
    r = recipe(tmp_path)
    source = Path(r['source'])
    (source / 'alias.bin').symlink_to(source / 'model.bin')
    with pytest.raises(ValueError, match='symbolic'):
        check_tree(str(source), [dict(r['files'][0], path='alias.bin')])
    linked = source / 'linked'
    linked.mkdir()
    (linked / 'model.bin').write_bytes(b'known model bytes')
    internal = linked / 'alias.bin'
    internal.symlink_to(linked / 'model.bin')
    row = dict(r['files'][0], path='linked/alias.bin',
               resolved_source=str(internal.resolve()))
    assert check_tree(str(source), [row], source=True)['verified_files'] == 1
    (source / 'linked-dir').symlink_to(linked, target_is_directory=True)
    row = dict(r['files'][0], path='linked-dir/model.bin',
               resolved_source=str((source / 'linked-dir/model.bin').resolve()))
    assert check_tree(str(source), [row], source=True)['verified_files'] == 1

    outside = tmp_path / 'outside.bin'
    outside.write_bytes(b'known model bytes')
    escape = source / 'escape.bin'
    escape.symlink_to(outside)
    row = dict(r['files'][0], path='escape.bin', resolved_source=str(escape))
    with pytest.raises(ValueError, match='symbolic'):
        check_tree(str(source), [row], source=True)
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(resources=[dict(name='fixture', files=[
        dict(r['files'][0], path='../escape')])])) )
    (tmp_path / 'configs/workbench_transfers.json').write_text(json.dumps(dict(recipes=[dict(
        id='fixture', kind='weights', source_host='4090', target_host='A100', source=r['source'], target=r['target'],
        manifest='manifest.json', resource='fixture')])))
    with pytest.raises(ValueError, match='manifest file'):
        TransferService(tmp_path, dict(a100=dict(host='fixture.invalid'))).recipes()


def test_source_checkout_restores_symlinks_and_empty_gitlinks(tmp_path):
    r=recipe(tmp_path)
    r['kind']='source'
    stage=Path(target_operation(r,'allocate')['staging'])
    (stage/'model.bin').write_bytes(b'known model bytes')
    (stage/'AGENTS.md').write_bytes(b'known model bytes')
    r['files'].append(dict(r['files'][0],path='AGENTS.md',symlink_target='model.bin'))
    r['directories']=['external_dependencies/LIBERO']
    target_operation(r,'publish')
    assert (Path(r['target'])/'AGENTS.md').is_symlink()
    assert (Path(r['target'])/'external_dependencies/LIBERO').is_dir()
    assert target_operation(r,'existing')['verified_files']==2


def test_remote_rpc_source_is_self_contained_without_repository_checkout(tmp_path, monkeypatch):
    import resource_transfers

    r = recipe(tmp_path)
    manager = TransferService(tmp_path, {'a100': {'host': 'fixture.invalid'}})
    real_run = subprocess.run
    captured = {}

    def emulate_ssh(argv, *, input, **kwargs):
        captured['command'] = argv[-1]
        command = shlex.split(argv[-1])
        assert command[:2] == ['python3', '-c']
        environment = {'PATH': os.environ.get('PATH', ''), 'PYTHONNOUSERSITE': '1'}
        return real_run([sys.executable, '-c', command[2]], input=input, text=True,
                        capture_output=True, cwd=tmp_path, env=environment, timeout=kwargs.get('timeout', 30))

    monkeypatch.setattr(resource_transfers.subprocess, 'run', emulate_ssh)
    response = manager.rpc('A100', r, 'preview')
    assert response['remaining_estimate_bytes'] == 17
    assert 'resource_downloads' in captured['command']


def test_worker_extends_timeout_for_large_archive(tmp_path, monkeypatch):
    import resource_transfers

    r = recipe(tmp_path)
    r['job_id'] = 'large'
    r['files'][0]['bytes'] = 8 * 1024 ** 3
    manager = object.__new__(TransferService)
    manager.project = tmp_path
    manager.records = tmp_path / 'records'
    manager.recipes = lambda: {'fixture': r}
    manager.host = lambda host: host
    manager.rpc = lambda host, value, action: {
        'source': {},
        'allocate': {'staging': str(tmp_path / 'staging')},
        'publish': {'verified_files': 1, 'verified_bytes': r['files'][0]['bytes']},
    }[action]
    observed = {}

    def run(argv, **kwargs):
        observed['timeout'] = kwargs['timeout']
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(resource_transfers.subprocess, 'run', run)
    (manager.records / 'large').mkdir(parents=True)
    with (manager.records / 'large.lock').open('a+') as lock:
        manager.worker('fixture', os.dup(lock.fileno()))
    assert observed['timeout'] >= 8 * 1024
