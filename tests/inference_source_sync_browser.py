"""Inference deployment flow in real Firefox; isolated API, no GPU or live writes."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'evaluation/scripts')]
from workbench.api import server
from n17_training_browser import Browser


def main():
    writes = []
    state = dict(synced=False, fail=None, gate=None, jobs=[])
    entered = threading.Event()
    options = dict(host='fixture.test', gpus=[dict(index=0, used_mb=0, total_mb=81920)],
        checkpoints=[dict(path='/fixture/train001/step006000/checkpoint', label='N1.7',
                         tasks=[40], model_role='self_trained', version='V_0_0')],
        sources=['/fixture/source'], source_dir='/fixture/source', python_path='/fixture/python')

    class Handler(server.Handler):
        root = ROOT/'evaluation'
        def log_message(self, *args): pass
        def do_GET(self):
            route = urlparse(self.path).path
            if not route.startswith('/api/'): return super().do_GET()
            data = {}
            if route == '/api/inference/options': data = options
            elif route == '/api/inference/jobs': data = {'jobs': state['jobs'] if 'device=a100' in self.path else []}
            elif route.endswith('/jobs'): data = {'jobs': []}
            elif route == '/api/results': data = {'runs': []}
            elif route == '/api/services': data = {k:dict(ok=True,gpus=[],processes=[]) for k in ('local','remote','a6000')}
            elif route == '/api/launch/options': data = dict(ready=True,tasks=[],gpus=[],model_versions={})
            elif route == '/api/benchmarks/options': data = dict(suites=[],gpus=[],libero={})
            elif route == '/api/checkpoint-notes': data = dict(notes={},devices={})
            elif route == '/api/preview': data = dict(supported=False,environments=[])
            self._json(data)
        def do_POST(self):
            route = urlparse(self.path).path
            value = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            writes.append((route, value))
            if route == '/api/training/sync':
                entered.set()
                gate = state['gate']
                if gate is not None: gate.wait(20)
            if state['fail'] == route:
                return self._json({'error': 'fixture failure'}, 400)
            if route == '/api/training/sync':
                state['synced'] = True
                return self._json(dict(state='synced',digest='fixture',enabled=False,error=None))
            if route == '/api/inference/start' and value['benchmark'] == 'b1k2026' and value['device'] == 'a100' and not state['synced']:
                return self._json({'error': '请先通过工作台同步 N1.7 源码，再预览并启动推理'}, 400)
            if route == '/api/inference/start':
                job = dict(value,pid=501,start_ticks=10,state='loading',host='fixture.test',
                    log_tail='fixture: loading checkpoint',label='train001 / step006000',
                    started_at=time.strftime('%Y-%m-%d %H:%M:%S'))
                state['jobs'] = [job]
                return self._json(job)
            self._json(dict(command='fixture command',log='/fixture/log',port=value.get('port'),host='fixture.test'))

    http = server.ThreadingHTTPServer(('127.0.0.1',0), Handler)
    thread = threading.Thread(target=http.serve_forever,daemon=True); thread.start()
    with tempfile.TemporaryDirectory(prefix='inference-source-sync-') as profile:
        firefox = subprocess.Popen(['/usr/bin/firefox','--headless','--no-remote','--marionette','--profile',profile],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try: browser = Browser(); break
                except OSError: time.sleep(.1)
            else: raise RuntimeError('Firefox did not start')
            browser.command('WebDriver:NewSession',{'capabilities':{}})
            browser.command('WebDriver:Navigate',{'url':f'http://127.0.0.1:{http.server_port}/?page=launch&benchmark=b1k2026'})
            browser.wait("return window.benchmarkWorkbench?.current()==='b1k2026'&&typeof submitInference==='function'")
            browser.js("$('launch-inference-tab').click();")
            browser.wait("return !!inferenceOptions&&!inferenceLoading")
            assert browser.js("return !$('model-config').hidden&&!$('eval-config').hidden"), 'compact workspace keeps both configurations visible'
            assert not writes, 'page loading must not sync or submit'
            assert browser.js("return $('inference-port').required&&!$('inference-port').closest('#inference-advanced')&&$('inference-port').getClientRects().length>0"), 'port must be visible and required'

            def reset(benchmark='b1k2026', device='a100'):
                writes.clear(); state.update(synced=False,fail=None,gate=None,jobs=[]); entered.clear()
                browser.js("""
                  $('benchmark-choice').value=%s;$('benchmark-choice').dispatchEvent(new Event('change'));
                  $('inference-device').value=%s;
                  $('inference-checkpoint').value='/fixture/train001/step006000/checkpoint';
                  $('inference-source').value='/fixture/source';$('inference-python').value='/fixture/python';
                  $('inference-gpu').innerHTML='<option value="0">GPU 0</option>';
                  $('inference-native-task').innerHTML='<option value="make_microwave_popcorn">Task40</option>';
                  $('inference-port').value='8033';
                  window.fixtureDone=false;
                  if($('inference-status-dialog').open)$('inference-status-dialog').close();
                  selectLaunchView('inference');
                """ % (json.dumps(benchmark), json.dumps(device)))

            def submit(start):
                browser.js(f"void submitInference({str(start).lower()}).finally(()=>window.fixtureDone=true);")

            def finished():
                browser.wait('return window.fixtureDone===true')

            reset(); submit(True); finished()
            assert [p for p,_ in writes] == ['/api/training/sync','/api/inference/start'], writes
            assert writes[0][1] == dict(device='a100',benchmark='b1k2026',once=True,if_changed=True)
            assert writes[1][1]['port']==8033
            assert browser.js("return $('inference-message').classList.contains('good')")
            browser.js("$('inference-status-open').click()")
            assert browser.js("return launchView==='new'&&$('inference-status-dialog').open&&$('inference-status-state').textContent.includes('加载')&&$('inference-status-log').textContent.includes('loading checkpoint')")
            browser.js("$('inference-status-dialog').close()")
            state['jobs'][0].update(state='ready',log_tail='fixture: ready')
            browser.js("void refreshAllInference().then(()=>window.fixtureRefreshed=true)")
            browser.wait('return !!window.fixtureRefreshed')
            browser.wait("return $('inference-status-state').textContent.includes('就绪')&&!$('inference-status-next').hidden")
            assert browser.js("return launchView==='new'&&!$('inference-status-dialog').open")
            browser.js("$('inference-status-next').click();")
            assert browser.js("return launchView==='new'&&!$('eval-config').hidden&&!!document.querySelector('[data-live-node][data-kind=service]')"), 'ready service remains available in live topology'
            browser.js("$('inference-status-open').click();")
            assert browser.js("return $('inference-status-dialog').open&&$('inference-status-log').textContent.includes('fixture: ready')")
            state['jobs'][0].update(state='failed',log_tail='fixture: CUDA out of memory')
            browser.js("window.fixtureRefreshed=false;void refreshAllInference().then(()=>window.fixtureRefreshed=true)")
            browser.wait('return !!window.fixtureRefreshed')
            browser.wait("return $('inference-status-state').textContent.includes('失败')&&$('inference-status-log').textContent.includes('out of memory')&&$('inference-status-diagnostics').open")
            print('PASS: stale source synchronized before preview/start', flush=True)

            reset(); submit(False); finished()
            assert [p for p,_ in writes] == ['/api/training/sync','/api/inference/preview']
            assert browser.js("return $('inference-message').textContent.includes('尚未启动')")

            for failed, expected in (('/api/training/sync',['/api/training/sync']),
                    ('/api/inference/start',['/api/training/sync','/api/inference/start'])):
                reset(); state['fail']=failed; submit(True); finished()
                assert [p for p,_ in writes] == expected
                assert browser.js("return $('inference-message').classList.contains('error')")
                if failed.endswith('sync'):
                    assert browser.js("return $('inference-status-detail').textContent.includes('同步失败')")

            for edit in ("$('inference-port').value='8034';$('inference-port').dispatchEvent(new Event('input',{bubbles:true}));",
                         "$('inference-port').dispatchEvent(new Event('change',{bubbles:true}));",
                         "$('inference-device').value='local';",
                         "$('benchmark-choice').value='libero';$('benchmark-choice').dispatchEvent(new Event('change'));",
                         "$('benchmark-choice').value='b1k';$('benchmark-choice').dispatchEvent(new Event('change'));$('benchmark-choice').value='b1k2026';$('benchmark-choice').dispatchEvent(new Event('change')); "):
                reset(); gate=threading.Event(); state['gate']=gate; submit(True)
                assert entered.wait(5)
                assert browser.js("return launchView==='new'&&!$('inference-status-dialog').open&&$('inference-status-state').textContent.includes('同步')")
                browser.js(edit); gate.set(); finished()
                assert [p for p,_ in writes] == ['/api/training/sync'], writes
            print('PASS: failures and edited config/device/benchmark cannot start', flush=True)

            reset(); gate=threading.Event(); state['gate']=gate; submit(True)
            assert entered.wait(5)
            browser.js('void submitInference(true);'); gate.set(); finished()
            assert [p for p,_ in writes] == ['/api/training/sync','/api/inference/start']

            for benchmark,device in (('b1k2026','local'),('b1k','a100')):
                reset(benchmark,device); submit(False); finished()
                assert [p for p,_ in writes] == ['/api/inference/preview'], writes
            reset()
            # Clear and submit in one event turn: an options response may fill an
            # empty checkpoint between separate WebDriver calls.
            browser.js("$('inference-checkpoint').value='';void submitInference(true).finally(()=>window.fixtureDone=true);")
            finished()
            assert not writes, ('invalid form must not deploy or submit', writes)
            reset()
            browser.js("$('inference-port').value='';void submitInference(true).finally(()=>window.fixtureDone=true);")
            finished()
            assert not writes, 'missing port must prevent all writes'
            print('PASS: duplicate lock, local/legacy isolation, required port and inline startup; no real writes or GPU jobs', flush=True)
        finally:
            if state['gate'] is not None: state['gate'].set()
            firefox.terminate(); firefox.wait(timeout=15)
            http.shutdown(); http.server_close(); thread.join(3)


if __name__ == '__main__': main()
