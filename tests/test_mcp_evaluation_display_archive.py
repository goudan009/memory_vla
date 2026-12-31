"""Exercise the public MCP routes against the same overlay used by HTTP, without hardware."""
import asyncio
import json
from threading import RLock
from types import SimpleNamespace

import httpx
import pytest

from workbench.experiments import display_archive as domain
from workbench.mcp import display_archive as client
from workbench.mcp import server
from workbench.mcp.workbench_client import WorkbenchClient


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    path = tmp_path/'overlay'/'archive.json'
    store = domain.DisplayArchive(tmp_path, path=path)
    codes = {'archive-me': 0, 'running': None, 'second': 0}
    local = SimpleNamespace(lock=RLock(), jobs=[
        dict(id=key, plan={'kind':domain.NATIVE}, process=SimpleNamespace(poll=lambda k=key:codes[k]))
        for key in codes])
    calls = []
    def serve(req):
        assert req.url.path == domain.ROUTE
        calls.append(req.method)
        if req.method == 'GET':
            return httpx.Response(200, json=store.listing())
        payload = json.loads(req.content)
        try:
            result = store.apply(payload, local=local)
        except domain.PreviewConflict as exc:
            return httpx.Response(409, json={'error':str(exc)})
        return httpx.Response(200, json=result)
    actual_client = httpx.AsyncClient
    def transport(**kwargs):
        return actual_client(transport=httpx.MockTransport(serve), **kwargs)
    monkeypatch.setattr(client.httpx, 'AsyncClient', transport)
    monkeypatch.setattr(server, 'workbench', WorkbenchClient('http://127.0.0.1:8765'))
    monkeypatch.setattr(server, 'REPO_ROOT', tmp_path)
    monkeypatch.setattr(server, 'ledger', server.RequestLedger(tmp_path/'mcp'/'requests.json'))
    return store, codes, calls


def invoke(op='display_archive', ids=('archive-me','running'), reason='history', **kwargs):
    params = dict(job_ids=list(ids))
    if reason is not None:
        params['reason'] = reason
    return asyncio.run(server.job_action('evaluation', op, parameters=params, **kwargs))


def test_preview_and_submit_are_scoped_idempotent_and_reversible(fixture):
    store, codes, calls = fixture
    read = lambda **kw: asyncio.run(server.experiments_query(view='display_archive', kind='evaluation', **kw))
    assert read()['entries'] == [] and calls == ['GET']
    p = invoke()
    assert p['status'] == 'preview' and p['changed'] == ['archive-me'] and p['skipped'] == {'running':'active'}
    assert p['current_total'] == 0 and p['projected_total'] == 1 and not store.path.parent.exists()
    args = dict(preview=False, preview_sha256=p['preview_sha256'], request_id='archive-request-1')
    done = invoke(**args)
    assert done['status'] == 'applied' and done['total'] == 1 and done['changed'] == ['archive-me']
    prev = len(calls)
    assert invoke(**args)['status'] == 'duplicate_replayed' and len(calls) == prev
    assert read(limit=1)['entries'][0]['job_id'] == 'archive-me' and not read(offset=1)['entries']
    assert invoke()['unchanged'] == ['archive-me'] and store.project([{'id':'running','state':'running'}])[0]['display_archived'] is False
    # A restored/running evaluation remains visible and can always be unarchived.
    codes['archive-me'] = None
    assert invoke()['skipped'] == {'archive-me':'active','running':'active'}
    undo_args = dict(op='display_unarchive', ids=['archive-me'], reason=None)
    undo = invoke(**undo_args)
    assert undo['changed'] == ['archive-me'] and read()['total'] == 1
    assert invoke(**undo_args, preview=False, preview_sha256=undo['preview_sha256'],
                  request_id='unarchive-request-1')['total'] == 0


def test_stale_or_substituted_plan_fails_closed(fixture):
    store, codes, calls = fixture
    p = invoke()
    assert invoke(preview=False)['error']['code'] == 'preview_required'
    assert not invoke(preview=False, preview_sha256=p['preview_sha256'])['ok']
    for i, kw in enumerate(({'ids':['second']},{'reason':'different'},{'op':'display_unarchive'})):
        result = invoke(**kw, preview=False, preview_sha256=p['preview_sha256'], request_id=f'bad-plan-{i}')
        assert result['error']['code'] == 'preview_mismatch'
    # No newly eligible target can slip through between preview and commit.
    codes['running'] = 0
    stale = invoke(preview=False, preview_sha256=p['preview_sha256'], request_id='became-terminal')
    assert stale['error']['code'] == 'preview_mismatch' and not store.path.exists()
    verified = invoke()
    codes['second'] = None  # unrelated registration must not invalidate the plan
    assert invoke(preview=False, preview_sha256=verified['preview_sha256'], request_id='good-plan')['total'] == 2


def test_tool_schema_nested_submit_and_unknown_writes_rejected(fixture):
    store, codes, calls = fixture
    schema = {t.name:t.inputSchema for t in asyncio.run(server.mcp.list_tools())}
    assert 'display_archive' in schema['get_experiments']['properties']['view']['enum']
    assert {'display_archive','display_unarchive'} <= set(schema['control_job']['properties']['operation']['enum'])
    assert schema['control_job']['properties']['preview']['default'] is True
    for kind, job_id, params in (('training','',{'job_ids':['second']}),('evaluation','x',{}),
            ('evaluation','',{'job_ids':['*']}),('evaluation','',{'job_ids':['second'],'preview':False}),
            ('evaluation','',{'job_ids':['second'],'reason':'x','force':True})):
        assert not asyncio.run(server.job_action(kind,'display_archive',job_id=job_id,parameters=params))['ok']
    assert not asyncio.run(server.experiments_query(view='display_archive',kind='training'))['ok']
    assert not asyncio.run(server.experiments_query(view='display_archive',kind='evaluation',limit=101))['ok']
    assert not calls and not store.path.parent.exists()
