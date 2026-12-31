"""Validate the installable app assets through the actual HTTP handler."""
import json
import re
from pathlib import Path
import struct
import sys
import threading
from urllib.request import urlopen
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evaluation/scripts'))
import view_results as viewer
from workbench.ui.training_page import render_training_page


def test_app_identity_and_assets_are_served_on_each_entry_page():
    with viewer.ThreadingHTTPServer(('127.0.0.1', 0), viewer.Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_port}'
        try:
            with urlopen(base + '/workbench.webmanifest') as response:
                assert response.headers.get_content_type() == 'application/manifest+json'
                assert response.headers['Cache-Control'] == 'no-cache'
                manifest = json.load(response)
            assert manifest['name'] == manifest['short_name'] == '4090 工作台'
            assert manifest['id'] == manifest['start_url'] == manifest['scope'] == '/'
            assert manifest['display'] == 'standalone'
            for icon in manifest['icons']:
                with urlopen(base + icon['src']) as response:
                    assert response.headers.get_content_type() == 'image/png'
                    body = response.read()
                assert body[:8] == b'\x89PNG\r\n\x1a\n'
                width, height = struct.unpack('>II', body[16:24])
                assert icon['sizes'] == f'{width}x{height}'
            with urlopen(base + '/workbench_install.js') as response:
                assert response.headers.get_content_type() == 'application/javascript'
                assert 'beforeinstallprompt' in response.read().decode()
            with urlopen(base + '/workbench_theme.css') as response:
                assert response.headers.get_content_type() == 'text/css'
                assert response.headers['Cache-Control'] == 'no-cache'
            for route, mime in [('/workbench_shell.js', 'application/javascript'), ('/workbench_shell.css', 'text/css')]:
                with urlopen(base + route) as response:
                    assert response.headers.get_content_type() == mime
            for route in ['/', '/workbench']:
                with urlopen(base + route) as response:
                    page = response.read().decode()
                assert '<title>4090 工作台</title>' in page
                assert 'rel="manifest" href="/workbench.webmanifest"' in page
                assert 'src="/workbench_install.js" defer' in page
                # Version numbers advance when static assets change. Verify
                # cache-busting and that the actual versioned URL is served.
                for attribute, asset, mime in (
                    ('href', 'workbench_theme.css', 'text/css'),
                    ('src', 'workbench_shell.js', 'application/javascript'),
                ):
                    match = re.search(rf'{attribute}="(/{re.escape(asset)}\?ui=[1-9][0-9]*)"', page)
                    assert match, f'{asset} lacks a versioned reference'
                    with urlopen(base + match.group(1)) as response:
                        assert response.headers.get_content_type() == mime
                        assert response.headers['Cache-Control'] == 'no-cache'
            ui = ROOT / 'workbench/ui'
            with urlopen(base + '/benchmarks.js') as response:
                script=response.read()
                assert script.index((ui / 'benchmark_results_shared.js').read_bytes()) < script.index(
                    (ui / 'benchmark_workbench.js').read_bytes())
            with urlopen(base + '/training.html') as response:
                assert response.headers.get_content_type() == 'text/html'
                template = response.read().decode()
                assert template == render_training_page()
                assert '@shared-training-style' not in template and '@training-view' not in template
                assert '<style>' in template and 'train-form' in template
            with urlopen(base + '/training.js') as response:
                expected = ('window.__grootTrainingPageHTML = ' +
                            json.dumps(template) + ';\n').encode()
                expected += (ui / 'training/dashboard_shared.js').read_bytes()
                expected += (ui / 'training/dashboard.js').read_bytes()
                assert response.read() == expected
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_legacy_training_template_uses_the_shared_css_and_keeps_its_own_rules():
    legacy = render_training_page(legacy=True)
    modern = render_training_page()
    for template in (legacy, modern):
        assert '#page-training .train-sidebar-actions' in template
        assert '@shared-training-style' not in template and '@training-view' not in template
    assert 'border-left:1px solid #e8edf4;padding-left:18px' in legacy
    assert 'border-left:1px solid #e8edf4;padding-left:18px' not in modern
    assert 'border-left:0;padding-left:0' in modern
    assert 'source segmented control only' in modern
    assert 'no sidebar filters' in legacy


def test_legacy_summary_skips_expensive_media_and_notes(tmp_path, monkeypatch):
    from workbench.api import server as api
    run=tmp_path/"V_1"/"baseline"/"run001"
    run.mkdir(parents=True)
    (run/"results.json").write_text(json.dumps(dict(task_id=40,evaluation_mode="official-eval",requested_episodes=1,recorded_episodes=1,official_episodes=1)))
    (run/"episodes.jsonl").write_text(json.dumps(dict(episode_index=1,valid=True,success=True,q_score=0.5,task_progress=0.8))+"\n")
    full=api.load_runs(tmp_path)[0]
    def unexpected(*args,**kwargs):
        raise AssertionError("summary touched expensive detail")
    monkeypatch.setattr(api,"video_files",unexpected)
    monkeypatch.setattr(api.human_review,"all_reviews",unexpected)
    monkeypatch.setattr(api.episode_notes,"read",unexpected)
    compact=api.load_runs(tmp_path,summary=True)[0]
    for key in ("mean_q_score","mean_task_progress","official_episodes","recorded_episodes","_folder","b1k_metrics"):
        assert compact[key]==full[key]
    assert "_episodes" not in compact and "_logs" not in compact


def test_exact_evaluation_route_does_not_load_full_inventory(tmp_path):
    from workbench.api import server as api
    from urllib.request import urlopen
    from types import SimpleNamespace
    calls=[]
    class Manager:
        root=tmp_path
        def snapshot_for(self,run,*,kind=None,catalog=False):
            calls.append((run,kind,catalog))
            return dict(id=run,kind=kind,state="complete",folder="Output/B1k2026/eval001",catalog_only=catalog)
        def snapshot_native(self,**kwargs):
            raise AssertionError("full inventory must not be read")
    class Other(Manager):
        def snapshot_for(self,run,*,kind=None):
            calls.append((run,kind))
            return None
    class Handler(api.Handler):
        launch_manager=Manager()
        a6000_evaluation=Other()
        auto_evaluation=SimpleNamespace(snapshot=lambda: (_ for _ in ()).throw(AssertionError("coverage read")))
    with api.ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{server.server_port}/api/launch/jobs?benchmark=b1k2026&job_id=abc") as response:
                data=json.load(response)
            assert [row["id"] for row in data["jobs"]]==["abc"]
            assert data["device_errors"]=={}
            assert "evaluation_coverage" not in data
            assert calls==[("abc","b1k2026_websocket",False),("abc","b1k2026_websocket")]
            with urlopen(f"http://127.0.0.1:{server.server_port}/api/launch/jobs?benchmark=b1k2026&job_id=abc&view=catalog") as response:
                assert json.load(response)["jobs"][0]["catalog_only"] is True
            assert calls[-2:]==[("abc","b1k2026_websocket",True),("abc","b1k2026_websocket")]
        finally:
            server.shutdown()
            thread.join(timeout=5)


@pytest.mark.parametrize("a6000_seed, expected_count, ambiguous", [
    (42, 1, False),
    (43, 2, True),
    (None, 2, True),
])
def test_registered_duplicate_sources_require_matching_seed_in_list_and_detail(
        tmp_path, a6000_seed, expected_count, ambiguous):
    from workbench.api import server as api
    from urllib.request import urlopen
    from types import SimpleNamespace

    row = dict(id="duplicate01", kind="b1k2026_websocket", state="failed",
               output=str(tmp_path / "eval001"), checkpoint_sha256="a" * 64,
               task_id="make_microwave_popcorn", version="V_0_4",
               seed=42,
               result_ready=True, native_metrics=[], evaluation_category="engineering")

    class Manager:
        root = tmp_path
        def __init__(self, device):
            self.device = device
        def snapshot_native(self, **kwargs):
            seed = a6000_seed if self.device == "a6000" else row["seed"]
            return [dict(row, seed=seed, device=self.device)]
        def snapshot_for(self, run, *, kind=None):
            seed = a6000_seed if self.device == "a6000" else row["seed"]
            return dict(row, seed=seed, device=self.device) if run == row["id"] else None

    class Handler(api.Handler):
        launch_manager = Manager("local")
        a6000_evaluation = Manager("a6000")
        auto_evaluation = SimpleNamespace(snapshot=lambda: {"plans": []})

    with api.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}/api/launch/jobs?benchmark=b1k2026"
            with urlopen(base + "&view=catalog&coverage=0") as response:
                listed = json.load(response)["jobs"]
            with urlopen(base + "&job_id=duplicate01") as response:
                detail = json.load(response)["jobs"]
            for rows in (listed, detail):
                assert len(rows) == expected_count
                if ambiguous:
                    assert all(row["identity_ambiguous"] is True for row in rows)
                    assert all(row["sources"] == ["a6000", "local"] for row in rows)
                else:
                    assert rows[0]["sources"] == ["a6000", "local"]
                    assert rows[0]["identity_ambiguous"] is False
        finally:
            server.shutdown()
            thread.join(timeout=5)



def test_legacy_catalog_caches_parsing_and_refreshes_only_changed_run(tmp_path, monkeypatch):
    from workbench.api import server as api

    def add(name, progress):
        folder = tmp_path / 'V_1' / 'baseline' / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'results.json').write_text(json.dumps({
            'task_id': 40, 'configuration': {'fixture': name},
            'evaluation_mode': 'official-eval',
        }))
        (folder / 'episodes.jsonl').write_text(json.dumps({
            'episode_index': 1, 'valid': True, 'task_progress': progress,
        })+'\n')
        return folder

    left, right = add('first', .1), add('second', .3)
    original = api._read_legacy_result
    opened = []
    def observed(root, result, parts, *, summary):
        opened.append(result.parent.name)
        return original(root, result, parts, summary=summary)
    monkeypatch.setattr(api, '_read_legacy_result', observed)
    first = api.load_runs(tmp_path, summary=True)
    assert sorted(opened) == ['first', 'second']
    first[0]['configuration']['fixture'] = 'caller-mutated'
    assert all(r['configuration']['fixture'] != 'caller-mutated' for r in api.load_runs(tmp_path, summary=True))
    assert len(opened) == 2
    with (left / 'episodes.jsonl').open('a') as journal:
        journal.write(json.dumps({'episode_index':2,'valid':True,'task_progress':.5})+'\n')
    (right / 'results.json').unlink()
    [current] = api.load_runs(tmp_path, summary=True)
    assert opened.count('first') == 2 and opened.count('second') == 1
    assert current['mean_task_progress'] == .3 and current['task_progress_episodes'] == 2


def test_exact_legacy_result_reads_same_detail_and_rejects_other_directories(tmp_path, monkeypatch):
    from urllib.error import HTTPError
    from urllib.parse import urlencode
    from workbench.api import server as api

    folder = 'V_1/baseline/run001'
    run = tmp_path / folder
    run.mkdir(parents=True)
    (run / 'results.json').write_text(json.dumps({'task_id':40, 'configuration':{}}))
    (run / 'episodes.jsonl').write_text(json.dumps({'episode_index':1,'valid':True})+'\n')
    (run / 'videos').mkdir()
    (run / 'videos' / 'episode_s1.mp4').write_bytes(b'fixture')
    (run / 'gpu0.log').write_text('read the original log')
    actual_listing = api.load_runs
    [expected] = actual_listing(tmp_path)
    def no_bulk(*args, **kwargs):
        raise AssertionError('exact route rescanned or loaded neighbouring runs')
    monkeypatch.setattr(api, 'load_runs', no_bulk)
    outside = tmp_path.parent / (tmp_path.name + '-outside')
    outside.mkdir()
    (outside / 'results.json').write_text('{}')
    (tmp_path / 'not-a-run-here').symlink_to(outside, target_is_directory=True)
    (tmp_path / 'foreign-result-file').mkdir()
    (tmp_path / 'foreign-result-file' / 'results.json').symlink_to(outside / 'results.json')
    assert actual_listing(tmp_path) == [expected]
    class Handler(api.Handler):
        root = tmp_path
    with api.ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            base = f'http://127.0.0.1:{server.server_port}/api/results?'
            def query(path):
                return json.load(urlopen(base+urlencode({'view':'detail','folder':path})))
            assert query(folder) == {'run':expected}
            assert expected['_videos'] and expected['_logs'] and expected['_episodes']
            for name, expected_code in (('../elsewhere',400),('diagnostics/known',400),('missing-run',404),('not-a-run-here',404),('foreign-result-file',404)):
                try:
                    query(name)
                except HTTPError as error:
                    assert error.code == expected_code
                else:
                    raise AssertionError(f'unexpectedly read {name}')
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_agent_experiment_catalog_skips_documents_and_runtime(tmp_path, monkeypatch):
    from workbench.api import server as api

    path = tmp_path / 'test_01' / 'experiment_01'
    path.mkdir(parents=True)
    class Handler(api.Handler):
        agent_experiment_root = tmp_path
        def _agent_live_jobs(self, *_):
            raise AssertionError('catalog touched live devices')
    def not_read(*args):
        raise AssertionError('catalog read experiment report')
    monkeypatch.setattr(api,'experiment_record',not_read)
    with api.ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            base = f'http://127.0.0.1:{server.server_port}'
            assert json.load(urlopen(base+'/api/agent-experiments?view=catalog')) == {
                'experiments':['experiment_01'],
            }
        finally:
            server.shutdown()
            thread.join(timeout=5)



def test_legacy_result_discovery_only_walks_public_containers_once(tmp_path, monkeypatch):
    from workbench.api import server as api

    for folder in ['.', 'version/a/b', 'version/c', 'version/a/b/too-far',
                   'version/diagnostics/unrelated', 'version/.runtime/active']:
        directory = tmp_path / folder
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'results.json').write_text('{}')
    original = api.os.scandir
    opened = []
    def scan(directory):
        opened.append(directory.relative_to(tmp_path).as_posix())
        return original(directory)
    monkeypatch.setattr(api.os, 'scandir', scan)
    assert {row['_folder'] for row in api.load_runs(tmp_path, summary=True)} == {
        '.', 'version/a/b', 'version/c',
    }
    assert sorted(opened) == ['.', 'version', 'version/a', 'version/a/b', 'version/c']


def test_saved_training_report_has_same_identity_as_evidence_download(tmp_path):
    from types import SimpleNamespace
    from workbench.jobs.training import TrainingManager

    directory = tmp_path / 'reports/training/runs/a100/run1/baseline'
    directory.mkdir(parents=True)
    (directory / 'training_report.md').write_text('# archived through the existing report path')
    record = dict(run='run1', arm='baseline', device='a100', event='ab-cd',
                  job={'step':2000,'status':'paused'})
    latest = directory / 'latest.json'
    latest.write_text(json.dumps(record))
    manager = SimpleNamespace(root=tmp_path,device_id='a100',_remote=lambda *args: {
        'run':'run1','arm':'baseline',
    })
    assert TrainingManager.detail(manager, {})['analysis_report'] == {
        'text':'# archived through the existing report path','event':'ab-cd','step':2000,'status':'paused',
    }
    latest.write_text(json.dumps(dict(record, device='a6000')))
    assert 'analysis_report' not in TrainingManager.detail(manager, {})
    try:
        TrainingManager.archive_evidence(tmp_path, 'a100', 'run1', 'baseline')
    except ValueError as error:
        assert '身份不匹配' in str(error)
    else:
        raise AssertionError('download should fail closed on the same misattribution')
