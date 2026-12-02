"""Startup → native evaluation feedback and controls, with isolated HTTP writes."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from inference_evaluation_browser import Browser

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'evaluation/scripts')]
from workbench.api import server


def main():
    writes, jobs, services = [], [], []
    unavailable = False
    folder = 'Output/B1k2026/v0/v00/train007/step004000/eval/task040/eval001'
    pipe = dict(id='pipe-fixture-4ewggb', benchmark='b1k2026', state='loading',
                message='正在准备推理服务', request=dict(device='local', evaluation=dict(task=40)))
    failed = dict(id='pipe-failed', benchmark='b1k2026', state='failed', stage='loading',
                  message='fixture: 推理服务加载失败', request=dict(evaluation={}))
    interrupted = dict(id='pipe-interrupted', benchmark='b1k2026', state='interrupted',
                       message='fixture: 提交状态待核对', request=dict(evaluation={}))
    pipelines = [pipe, failed, interrupted]
    job = dict(id='evaluation-fixture', kind='b1k2026_websocket', benchmark='b1k2026',
               version='V_0_0', state='running', device='local', gpus=[1],
               folder=folder, environment_count=2, rollouts=10, native_metrics=[],
               management=dict(delete=True, pause=True, append=False, resume_remaining=False),
               stage_protocol='diagnostic-stage-v1',
               stage_summary=dict(protocol='diagnostic-stage-v1', recorded_units=0, planned_units=10),
               artifacts=[dict(path=f'env0{n}/evaluator.log',
                               url=f'/api/launch/artifact?run={folder}&path=env0{n}/evaluator.log')
                          for n in (1, 2)])

    class Handler(server.Handler):
        root = ROOT / 'evaluation'

        def log_message(self, *args):
            pass

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if not u.path.startswith('/api/'):
                return super().do_GET()
            data = {}
            if u.path == '/api/launch/pipeline':
                data = dict(management=dict(delete=True), jobs=pipelines if q.get('benchmark') == ['b1k2026'] else [])
            elif u.path == '/api/launch/jobs':
                if unavailable:
                    return self._json({'error': 'fixture: 状态接口暂不可用'}, status=503)
                data = dict(jobs=jobs if q.get('benchmark') == ['b1k2026'] else [])
            elif u.path == '/api/launch/artifact':
                self.send_response(200)
                self.end_headers()
                text = '{"control_tick":37}\n' if q['path'][0].endswith('.jsonl') else '\x1b[0mImported scene 0.\x1b[0m\n' + q['path'][0]
                self.wfile.write(text.encode())
                return
            elif u.path == '/api/services':
                data = {k: dict(ok=True, processes=[], gpus=[]) for k in ('local', 'remote', 'a6000')}
            elif u.path == '/api/results':
                data = dict(runs=[])
            elif u.path == '/api/research-graph':
                data = dict(revision=0, items=[], links=[], styles=[])
            elif u.path == '/api/inference/jobs':
                data = dict(jobs=services if q.get('device') == ['a100'] and q.get('benchmark') == ['b1k2026'] else [])
            elif u.path.endswith('/jobs'):
                data = dict(jobs=[])
            elif u.path.endswith('/options'):
                data = dict(ready=True, tasks=[], gpus=[], versions={}, model_versions={}, checkpoints=[], suites=[], libero={})
            self._json(data)

        def do_POST(self):
            value = json.loads(self.rfile.read(int(self.headers.get('Content-Length', '0'))))
            route = urlparse(self.path).path
            writes.append((route, value))
            if route == '/api/launch/pipeline/delete':
                row = next(p for p in pipelines if p['id'] == value['id'])
                assert value['benchmark'] == row['benchmark'] == 'b1k2026'
                assert row['state'] in ('failed', 'interrupted') and not row.get('evaluation_id')
                if value.get('preview'):
                    data = dict(id=row['id'], benchmark=row['benchmark'], expected_revision='fixture-revision',
                                message='仅删除此启动记录，保留推理服务、权重及评估结果')
                else:
                    assert value['confirm'] is True and value['expected_revision'] == 'fixture-revision'
                    pipelines.remove(row)
                    data = dict(id=row['id'], benchmark=row['benchmark'], deleted=True)
            elif self.path == '/api/launch/pause':
                job['state'] = 'paused'
                data = dict(state='paused', message='评估已暂停')
            elif self.path == '/api/launch/delete':
                if value.get('preview'):
                    data = dict(expected_output=folder, expected_cleanup_digest='fixture-digest')
                else:
                    assert value['confirm'] and value['expected_output'] == folder
                    assert value['expected_cleanup_digest'] == 'fixture-digest'
                    jobs.clear()
                    data = dict(state='deleted', message='评估已删除')
            elif route == '/api/inference/stop':
                service = services[0]
                assert all(value[k] == service[k] for k in ('pid', 'start_ticks', 'port', 'checkpoint'))
                service['state'] = 'stopped'
                data = dict(state='stopped')
            else:
                return self.send_error(405)
            self._json(data)

    http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{http.server_port}'
    with tempfile.TemporaryDirectory(prefix='startup-feedback-browser-') as profile:
        firefox = subprocess.Popen(['/usr/bin/firefox', '--headless', '--no-remote', '--marionette', '--profile', profile],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    b = Browser()
                    break
                except OSError:
                    time.sleep(.1)
            b.command('WebDriver:NewSession', {'capabilities': {}})
            b.command('WebDriver:Navigate', {'url': base + '/?benchmark=b1k2026&page=launch'})
            b.wait("return !!document.querySelector('[data-live-key=\"pipeline:pipe-fixture-4ewggb\"]')")
            b.js("document.querySelector('[data-live-action=detail][data-live-key=\"pipeline:pipe-fixture-4ewggb\"]').click()")
            assert b.js("return document.querySelectorAll('#launch-unified-detail [data-launch-detail-tab]').length") == 3
            assert b.js("return document.querySelectorAll('#launch-unified-detail .launch-status-flow [data-phase=current]').length") == 1
            b.js("document.querySelector('[data-launch-detail-tab=logs]').click()")
            assert '正在准备推理服务' in b.js("return document.getElementById('launch-unified-detail').textContent")
            assert b.js("return !!document.querySelector('#launch-live-issues [data-live-key=\"pipeline:pipe-failed\"]')")
            assert not b.js("return !!document.querySelector('[data-launch-section=history] [data-launch-key^=\"pipeline:\"]')")
            b.js("launchSelectedKey='pipeline:pipe-failed';launchDetailTab='overview';renderUnifiedLaunch()")
            assert '推理服务加载失败' in b.js("return document.querySelector('#launch-unified-detail [role=status]').textContent")
            b.js("launchSelectedKey='pipeline:pipe-fixture-4ewggb';launchDetailTab='logs';renderUnifiedLaunch()")
            pipe.update(state='submitted', evaluation_id=job['id'], message='评估已提交')
            jobs.append(job)
            b.js("void refreshLaunchJobs()")
            b.wait("return launchSelectedKey==='eval:evaluation-fixture'")
            b.wait("return document.getElementById('launch-unified-detail').textContent.includes('env02/evaluator.log')")
            assert '完整日志' in b.js("return document.getElementById('launch-unified-detail').textContent")
            assert b.js("return document.querySelector('[data-evaluation-action=delete]').disabled")
            assert not b.js("return document.querySelector('[data-evaluation-action=pause]').disabled")
            b.js("document.querySelector('[data-launch-detail-tab=overview]').click()")
            text = b.js("return document.getElementById('launch-unified-detail').textContent")
            assert '4ewggb' in text and '0 / 10' in text and '0 / 20' not in text, text
            assert '场景已载入' in text and '先暂停' in text, text
            job['stage_plan'] = dict(units=[dict(unit_id='unit-1', seed=42,
                stages=[dict(stage_id='door', occurrence_id='door')], budgets=dict(door=100))])
            job['artifacts'].append(dict(path='env01/progress/unit-1.jsonl',
                url=f'/api/launch/artifact?run={folder}&path=env01/progress/unit-1.jsonl'))
            b.js("void refreshLaunchJobs()")
            b.wait("return !launchOverviewBusy")
            b.js("void readEvaluationRuntime(launchJobSnapshot[0],true)")
            b.wait("return document.getElementById('launch-unified-detail').textContent.includes('37 / 100')")
            assert '首个回合进行中' in b.js("return document.getElementById('launch-unified-detail').textContent")
            unavailable = True
            b.js("void refreshLaunchJobs()")
            b.wait("return document.getElementById('launch-overview-message').textContent.includes('保留上次记录')")
            assert b.js("return launchJobSnapshot.some(j=>j.id==='evaluation-fixture')")
            unavailable = False
            b.js("void refreshLaunchJobs()")
            b.wait("return !launchOverviewBusy")
            assert not b.js("return document.getElementById('launch-overview-message').textContent.includes('状态更新失败')")
            # Both pages share log components and sources.
            b.js("selectPage('results');void window.benchmarkWorkbench.selectRun({run:'evaluation-fixture'})")
            b.wait("return window.workbenchResults.current()?._raw?.id==='evaluation-fixture'")
            b.js("document.querySelector('[data-result-extra=log]').click()")
            b.wait("return document.querySelectorAll('#log [data-log-source]').length===2")
            b.js("document.querySelectorAll('#log [data-log-source]')[1].click()")
            assert 'env02' in b.js("return document.querySelector('#log [data-log-full]').href"), 'exact second environment log remains accessible'
            b.js("selectPage('launch');launchSelectedKey='eval:evaluation-fixture';renderUnifiedLaunch()")
            for width in (1440, 1024, 768, 390, 320):
                b.command('WebDriver:SetWindowRect', {'width': width, 'height': 1000})
                assert b.js("return document.documentElement.scrollWidth<=innerWidth+2"), width
            b.js("window.confirm=()=>true;document.querySelector('[data-evaluation-action=pause]').click()")
            b.wait("return !evaluationActionBusy && !document.querySelector('[data-evaluation-action=delete]').disabled")
            assert not b.js("return !!document.querySelector('[data-evaluation-action=resume]')"), 'Unsupported stage resume must not be invented'
            b.js("document.querySelector('[data-evaluation-action=delete]').click()")
            b.wait("return !evaluationActionBusy && !launchJobSnapshot.length")
            assert not b.js("return !!document.querySelector('[data-launch-key=\"pipeline:pipe-fixture-4ewggb\"]')"), 'Deleted evaluation must not reappear from its receipt'
            assert [route for route, _ in writes] == ['/api/launch/pause', '/api/launch/delete', '/api/launch/delete']
            assert all(value.get('benchmark') == 'b1k2026' for _, value in writes)
            # Real inference rows have no evaluation folder. An empty action
            # notice must not be treated as a matching evaluation notification.
            b.js("""
              evaluationActionNotice=null;
              allInferenceJobs=[{_device:'a100',benchmark:'b1k2026',state:'ready',
                pid:123,start_ticks:456,host:'fixture.test',port:8033,
                checkpoint:'/fixture/checkpoint',gpu_index:0}];
              launchSelectedKey=launchServiceKey(allInferenceJobs[0]);
              renderUnifiedLaunch();
            """)
            b.js("void refreshLaunchJobs()")
            b.wait("return !launchOverviewBusy")
            assert not b.js("return Object.keys(launchDeviceErrors).length"), b.js("return launchDeviceErrors")
            assert not b.js("return !!serviceStopReason(allInferenceJobs[0])")
            b.js("launchSelectedKey='pipeline:pipe-failed';document.getElementById('launch-unified-detail').dataset.liveOpen='1';renderUnifiedLaunch()")
            assert not b.js("return document.querySelector('[data-pipeline-delete]').disabled")
            # Cancelling the preview does not delete the record.
            b.js("window.confirm=()=>false;document.querySelector('[data-pipeline-delete]').click()")
            b.wait("return !pipelineDeleteBusy")
            assert failed in pipelines and len(writes) == 4
            b.js("window.confirm=()=>true;document.querySelector('[data-pipeline-delete]').click()")
            b.wait("return !pipelineDeleteBusy && !launchPipelineJobs.some(j=>j.id==='pipe-failed')")
            assert failed not in pipelines
            # A fresh browser session can no longer fetch the deleted record.
            b.command('WebDriver:Refresh')
            b.wait("return typeof launchOverviewBusy!=='undefined' && !launchOverviewBusy && launchPipelineJobs.length>0")
            assert not b.js("return !!document.querySelector('[data-launch-key=\"pipeline:pipe-failed\"]')"), 'Deleted startup record reappeared after refresh'
            b.js("window.confirm=()=>true;launchSelectedKey='pipeline:pipe-interrupted';document.getElementById('launch-unified-detail').dataset.liveOpen='1';renderUnifiedLaunch();document.querySelector('[data-pipeline-delete]').click()")
            b.wait("return !pipelineDeleteBusy && !launchPipelineJobs.some(j=>j.id==='pipe-interrupted')")
            assert interrupted not in pipelines
            assert len(writes) == 8
            pipe.update(state='loading', evaluation_id=None)
            b.js("void checkPipelineCapability(true)")
            b.wait("return launchPipelineJobs.some(j=>j.id==='pipe-fixture-4ewggb'&&j.state==='loading')")
            b.js("launchSelectedKey='pipeline:pipe-fixture-4ewggb';document.getElementById('launch-unified-detail').dataset.liveOpen='1';renderUnifiedLaunch()")
            assert not b.js("return !!document.querySelector('[data-pipeline-delete]')"), 'Active startup must not be deleted'
            pipe.update(state='submitted', evaluation_id=job['id'])
            services.append(dict(benchmark='b1k2026', state='ready', pid=123, start_ticks=456,
                                 host='fixture.test', port=8033, checkpoint='/fixture/checkpoint', gpu_index=0))
            b.js("void Promise.all([refreshLaunchJobs(),refreshAllInference()]).then(()=>window.serviceReady=true)")
            b.wait("return !!window.serviceReady")
            b.js("window.confirm=()=>true;launchSelectedKey=launchServiceKey(allInferenceJobs[0]);document.getElementById('launch-unified-detail').dataset.liveOpen='1';renderUnifiedLaunch();document.querySelector('[data-launch-action=stop]').click()")
            b.wait("return !launchServiceBusy.size && allInferenceJobs[0]?.state==='stopped'")
            assert writes[-1][0] == '/api/inference/stop' and len(writes) == 9, writes
            print('PASS: startup feedback, empty notice, service stop, pause/delete, failed/interrupted record deletion, cancel, refresh and five widths')
        finally:
            firefox.terminate()
            firefox.wait(timeout=15)
            http.shutdown()


if __name__ == '__main__':
    main()
