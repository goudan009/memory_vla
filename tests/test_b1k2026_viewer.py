"""The default benchmark must expose real 2026 rollouts, independently of 2025."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evaluation/scripts'))
import view_results as viewer


def test_native_benchmark_jobs_do_not_mix_legacy_or_query_unrelated_devices():
    class Local:
        def snapshot(self):
            return [dict(id='radio', kind='b1k2026_websocket', state='complete'),
                    dict(id='legacy', version='V_2_1', state='complete')]

    class UnrelatedRemote:
        def snapshot(self):
            raise AssertionError('2026 local results must not wait for a legacy device')

    class Handler(viewer.Handler):
        launch_manager = Local()
        evaluation_devices = {'a6000': UnrelatedRemote()}

    with viewer.ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f'http://127.0.0.1:{server.server_port}/api/launch/jobs?benchmark=b1k2026') as response:
                data = json.load(response)
            assert [job['id'] for job in data['jobs']] == ['radio']
            assert data['device_errors'] == {}
        finally:
            server.shutdown()
            thread.join(timeout=5)


# Shared UI, video playback and benchmark switching are covered by
# tests/workbench_layout_browser.cjs against the complete page.


def test_2026_refresh_does_not_read_legacy_result_summaries():
    from test_groot_viewer_ui import run_viewer

    run_viewer(r"""
(async()=>{
  let nativeRefreshes=0;
  window.benchmarkWorkbench={current:()=> 'b1k2026',isNative:()=>false,
    refresh:async()=>{nativeRefreshes++}};
  const calls=[];
  global.fetch=async url=>{calls.push(url);return {ok:true,json:async()=>({})}};
  await refresh();
  assert.equal(nativeRefreshes,1);
  assert.ok(!calls.some(url=>url==='/api/results'));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
