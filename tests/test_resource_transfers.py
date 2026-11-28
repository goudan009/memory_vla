"""Transfer contracts use actual hashes and subprocess-free fixture endpoints."""
import hashlib
import json
from pathlib import Path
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
