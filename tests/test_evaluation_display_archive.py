"""Exercise the manual visibility overlay without a live Workbench or GPU."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from threading import RLock, Thread
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from workbench.experiments import display_archive as da


class Process:
    def __init__(self, code):
        self.code = code

    def poll(self):
        return self.code


def job(key, code=0, **extra):
    return dict(id=key, plan={'kind': da.NATIVE}, process=Process(code), **extra)


def managers(local=(), remote=()):
    return (SimpleNamespace(jobs=list(local), lock=RLock()),
            SimpleNamespace(records={r['id']: r for r in remote}, lock=RLock()))


def request(*ids, op='archive', reason='operator selected'):
    return {'operation': op, 'job_ids': list(ids), 'reason': reason}


def test_idempotent_batch_restart_reversal_and_native_noninterference(tmp_path):
    root = tmp_path/'results'
    root.mkdir()
    files = [root/name for name in ('job.json', 'evaluation.json', 'registry.json',
                                      'evaluation_display_ledger.json', 'video.mp4', 'checkpoint.bin')]
    for f in files:
        f.write_bytes(b'original')
    store = da.DisplayArchive(tmp_path)
    assert store.listing() == {'entries': [], 'total': 0} and not store.path.exists()
    local, remote = managers([job('old'), job('also-old', 1), job('future'), job('live', None)])
    payload = request('old', 'old', 'also-old', 'missing', 'live')
    r = store.apply(payload, local=local, remote=remote)
    assert r['changed'] == ['old', 'also-old'] and r['total'] == 2
    assert r['skipped'] == {'missing': 'not_registered', 'live': 'active'}
    data = store.path.read_bytes()
    r = store.apply({**payload, 'reason': 'must not overwrite'}, local=local)
    assert r['unchanged'] == ['old', 'also-old'] and r['changed'] == []
    assert store.path.read_bytes() == data
    historic = dict(id='old', state='complete', evaluation_category='complete', evaluation_archive_reason=None,
                    research_denominator_eligible=True, evaluation_number=3, paper_eligible=True,
                    metrics={'episodes_valid': 10}, output=str(root))
    rows = [historic, dict(historic, id='future'), dict(historic, id='created-later')]
    original = deepcopy(rows)
    restarted = da.DisplayArchive(tmp_path)
    archival = restarted.listing()['entries']
    assert all(set(e) == {'job_id', 'reason', 'archived_at', 'archived_by'} for e in archival)
    assert all(datetime.fromisoformat(e['archived_at']).utcoffset().total_seconds() == 0 for e in archival)
    projected = restarted.project(rows)
    assert [(r['display_archived'], r['display_archive_reason']) for r in projected] == [
        (True, 'operator selected'), (False, None), (False, None)]
    assert rows == original == [{k:v for k,v in r.items() if k not in ('display_archived','display_archive_reason')}
                                for r in projected]
    undo = request('missing', 'old', 'also-old', op='unarchive')
    assert restarted.apply(undo)['changed'] == ['old', 'also-old']
    assert restarted.apply(undo)['total'] == 0 and not restarted.project(rows)[0]['display_archived']
    assert all(f.read_bytes() == b'original' for f in files)


@pytest.mark.parametrize('patch', [
    {'state': s} for s in ('running','starting','stopping','queued','syncing','unknown','submitted')
] + [{'process_state': 'running'}, {'worker_alive': True}, {'status':'starting'},
     {'progress':{'worker_alive':True}}, {'queue':{'supervisor_alive':True}}, {'active':True},
     {'identity_ambiguous':True}, {'archive_state_conflict':{'manifest':'complete'}}, {'detail_error':'bad'}])
def test_resumed_uncertain_or_active_rows_never_hidden(tmp_path, patch):
    store = da.DisplayArchive(tmp_path)
    local, _ = managers([job('one')])
    store.apply(request('one'), local=local)
    row = {'id':'one', 'state':'complete', **patch}
    assert not store.project([row])[0]['display_archived']
    local, remote = managers([], [{'id':'one', 'plan':{'kind':da.NATIVE}, **row}])
    assert store.apply(request('one'), local=local, remote=remote)['skipped']['one']
    assert store.apply(request('one', op='unarchive'))['changed'] == ['one']


def test_registrations_are_read_only_and_fail_closed(tmp_path):
    store = da.DisplayArchive(tmp_path)
    local, remote = managers([job('duplicate'), job('duplicate'), job('both'), job('live', None, state='complete')],
                             [{'id': v, 'plan': {'kind': da.NATIVE}, 'state': state}
                              for v,state in [('both','running'), ('remote','paused'), ('unknown','lost')]])
    local.jobs.append({'id':'foreign','plan':{'kind':'legacy'},'process':Process(0)})
    r = store.apply(request('duplicate', 'both', 'live', 'remote', 'unknown', 'foreign'), local=local, remote=remote)
    assert r['changed'] == ['remote']
    assert r['skipped'] == dict(duplicate='ambiguous', both='active', live='active', unknown='unverified', foreign='not_registered')
    with pytest.raises(RuntimeError):
        store.apply(request('unseen'), local=None)


def _parallel_writer(path, key):
    local, _ = managers([job(key)])
    return da.DisplayArchive('/', path=path).apply(request(key), local=local)['changed']


def test_atomic_multiprocess_no_lost_updates_and_preserve_corruption(tmp_path, monkeypatch):
    path = tmp_path/'display.json'
    monkeypatch.setenv('WORKBENCH_EVALUATION_DISPLAY_ARCHIVE', str(path))
    store = da.DisplayArchive(tmp_path)
    with ProcessPoolExecutor(max_workers=4) as pool:
        pending=[pool.submit(_parallel_writer, path, f'id{i}') for i in range(12)]
        assert all(p.result(timeout=10) for p in pending)
    assert store.listing()['total'] == 12
    before = path.read_bytes()
    def fail_replace(source, dest):
        assert json.loads(Path(source).read_bytes())['entries']['next']
        assert Path(dest).read_bytes() == before
        raise OSError('replace failed')
    monkeypatch.setattr(da.os, 'replace', fail_replace)
    local, _ = managers([job('next')])
    with pytest.raises(OSError, match='replace failed'):
        store.apply(request('next'), local=local)
    assert path.read_bytes() == before
    assert set(tmp_path.iterdir()) == {path, path.with_suffix('.json.lock')}
    path.write_text('{')
    with pytest.raises(ValueError):
        store.apply(request('next'), local=local)
    assert path.read_text() == '{'


@pytest.mark.parametrize('payload',[{}, request(), request('*'), request('../oops'), request('valid',reason='   '),
                                    request('x',op='delete'), {**request('x'), 'archived_by':'client'},
                                    {**request('x'), 'job_ids':'all'}, request(*['x']*1001)])
def test_reject_implicit_and_malformed_requests(tmp_path, payload):
    with pytest.raises(ValueError):
        da.DisplayArchive(tmp_path).apply(payload)
    assert not list(tmp_path.iterdir())


def test_http_archive_catalog_detail_undo_on_mock_service(tmp_path, monkeypatch):
    from workbench.api import server as api
    monkeypatch.setattr(api, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setenv('WORKBENCH_EVALUATION_DISPLAY_ARCHIVE', str(tmp_path/'overlay.json'))
    local, _ = managers([job('a'), job('b'), job('c', None)])
    local.root = tmp_path
    rows = [dict(id=k, kind=da.NATIVE, state=s, research_denominator_eligible=True) for k,s in
            [('a','complete'), ('b','complete'), ('c','running')]]
    local.snapshot_native = lambda catalog=False: deepcopy(rows)
    local.snapshot_for = lambda key, **kw: next((dict(r) for r in rows if r['id'] == key),None)
    class Handler(api.Handler):
        launch_manager=local
        a6000_evaluation=None
        auto_evaluation=None
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as srv:
        t = Thread(target=srv.serve_forever, daemon=True)
        t.start()
        base = f'http://127.0.0.1:{srv.server_port}'
        def http(path, payload=None, headers=None):
            data=None if payload is None else json.dumps(payload).encode()
            with urlopen(Request(base+path, data=data, headers=headers or {}), timeout=5) as r:
                return json.load(r)
        try:
            assert http(da.ROUTE)['total'] == 0
            with pytest.raises(HTTPError) as err:
                http(da.ROUTE, request('a'), {'Origin':'https://invalid.example'})
            assert err.value.code == 400 and http(da.ROUTE)['entries'] == []
            catalog='/api/launch/jobs?benchmark=b1k2026&view=catalog'
            baseline_coverage=http(catalog)['evaluation_coverage']
            r = http(da.ROUTE,request('a','c'))
            assert r['changed'] == ['a'] and r['skipped'] == {'c':'active'}
            assert http(da.ROUTE)['entries'][0]['job_id'] == 'a'
            path = '/api/launch/jobs?benchmark=b1k2026&coverage=0&view=catalog'
            assert [(j['id'],j['display_archived']) for j in http(path)['jobs']]==[('a',True),('b',False),('c',False)]
            assert http(catalog)['evaluation_coverage'] == baseline_coverage
            detail = http(path+'&job_id=a')['jobs'][0]
            assert detail['display_archived'] and detail['research_denominator_eligible'] and not detail['evaluation_archive_reason']
            assert http(da.ROUTE,request('a',op='unarchive'))['changed'] == ['a']
            assert not http(path)['jobs'][0]['display_archived']
            # Parsing failures never suppress the original catalog or rewrite the bad file.
            (tmp_path/'overlay.json').write_text('{')
            broken=http(catalog)
            assert len(broken['jobs'])==3 and broken['display_archive_error'] and broken['device_errors']=={}
            assert broken['evaluation_coverage']==baseline_coverage
            assert not any(j['display_archived'] for j in broken['jobs'])
        finally:
            srv.shutdown()
            t.join()
