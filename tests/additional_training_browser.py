"""Additional-training clicks with real Firefox and isolated APIs; no GPU jobs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'evaluation/scripts'), str(ROOT/'train')]
from workbench.api import server
from n17_training_browser import Browser


def main():
    run = 'b1k2026__v0__v00__train007'
    job = dict(run=run, benchmark='b1k2026', arm='baseline', version='V_0_0',
        state='complete', step=6000, max_steps=6000, gpus=[0, 1], category='formal_training')
    capability = dict(available=True, checkpoint='/fixture/step006000/checkpoint',
        parent_step=6000, default_additional_steps=9000, gpus=[0, 1],
        gpu_selection='phase-topology', batch_editable=True,
        batch=dict(world_size=2, microbatch=8, accumulation=4, effective=64),
        checkpoint_interval=2000, checkpoint_policies=['interval', 'steps'])
    template = json.loads((ROOT/'configs/b1k2026_task40_two_gpu.example.json').read_text())
    options = dict(request_template=template, datasets=[], checkpoints=[],
        gpus=[dict(index=i, name='A100', total_mb=81920, used_mb=0) for i in range(4)],
        model_versions={'V_0_0': dict(backend='b1k2026')}, training_reservations=[],
        sync=dict(enabled=False, state='synced'))
    writes, reads = [], []
    gate = threading.Event()
    gate.set()
    preview_error = []

    class Handler(server.Handler):
        root = ROOT/'evaluation'

        def log_message(self, *args): pass

        def do_GET(self):
            route = urlparse(self.path).path
            if not route.startswith('/api/'): return super().do_GET()
            reads.append(route)
            data = {}
            if route == '/api/training/options': data = options
            elif route == '/api/training/jobs': data = {'jobs': [job]}
            elif route == '/api/training/detail':
                data = dict(job=dict(job, additional_training=capability),
                    configuration={'request': template}, metrics=[], checkpoints=[])
            elif route.endswith('/jobs'): data = {'jobs': []}
            elif route == '/api/services': data = {k: dict(ok=True, gpus=[], processes=[]) for k in ('local', 'remote', 'a6000')}
            elif route == '/api/checkpoint-notes': data = {'notes': {}, 'devices': {}}
            elif route == '/api/results': data = {'runs': []}
            elif route == '/api/benchmarks/options': data = {'suites': [], 'gpus': []}
            elif route == '/api/launch/options': data = {'ready': False, 'tasks': [], 'gpus': [], 'model_versions': {}}
            elif route == '/api/b1k2026/stages/options': data = {'available': False}
            self._json(data)

        def do_POST(self):
            route = urlparse(self.path).path
            value = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            writes.append((route, value))
            assert route == '/api/training/resume' and value['mode'] == 'additional'
            if value.get('preview'):
                gate.wait(30)
                if preview_error: return self._json({'error': preview_error[0]}, 400)
            self._json(dict(configuration={'optimizer_steps': 15000}, job_id=run, state='running'))

    http = server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    with tempfile.TemporaryDirectory(prefix='additional-training-browser-') as profile:
        firefox = subprocess.Popen(['/usr/bin/firefox', '--headless', '--no-remote',
            '--marionette', '--profile', profile], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try: browser = Browser(); break
                except OSError: time.sleep(.1)
            else: raise RuntimeError('Firefox did not start')
            browser.command('WebDriver:NewSession', {'capabilities': {}})
            browser.command('WebDriver:Navigate', {'url': f'http://127.0.0.1:{http.server_port}/?benchmark=b1k2026&page=training'})
            browser.wait("return !!document.querySelector('#train-additional-open')&&!$('train-additional-open').hidden")
            browser.js("""
                $('train-additional-open').click();
                window.fixtureSubmit=()=>$('train-additional-check').click();
                if(!$('train-additional-start').disabled)throw Error('Start enabled before preview');
                fixtureSubmit();
                if(!$('train-additional-message').textContent.includes('请检查配置'))throw Error('Invalid input has no visible explanation');
                $('train-additional-lr').value='0.00001';
                $('train-additional-scheduler').value='constant';
                $('train-additional-scheduler').dispatchEvent(new Event('change'));
            """)
            assert not writes, 'invalid form reached backend'
            for width in (1440, 1024, 768, 390, 320):
                browser.command('WebDriver:SetWindowRect', {'width': width, 'height': 1050})
                browser.js("""
                    if(document.documentElement.scrollWidth>innerWidth+1)throw Error('Additional form overflows');
                    if(!$('train-additional-panel').querySelector('button[type=submit]').getClientRects().length)throw Error('Submit button hidden');
                """)
            # A periodic list refresh replaces the detail-enriched selected job.
            before_reads = reads.count('/api/training/jobs')
            browser.wait("return $('train-additional-panel').hidden===false")
            deadline = time.monotonic() + 15
            while reads.count('/api/training/jobs') == before_reads and time.monotonic() < deadline:
                time.sleep(.1)
            assert reads.count('/api/training/jobs') > before_reads, 'automatic refresh did not run'
            gate.clear()
            browser.js('fixtureSubmit();')
            for _ in range(20):
                if writes: break
                time.sleep(.05)
            assert len(writes) == 1, 'click after automatic refresh did not reach preview API'
            browser.wait("return $('train-additional-panel').getAttribute('aria-busy')==='true'")
            browser.js("""
                if(!$('train-additional-message').textContent.includes('检查'))throw Error('Missing preview feedback');
                if(!$('train-additional-panel').querySelector('button[type=submit]').disabled)throw Error('Duplicate submit enabled');
                fixtureSubmit();
            """)
            assert len(writes) == 1 and writes[0][1]['preview']
            gate.set()
            browser.wait("return !$('train-additional-start').disabled")
            assert len(writes) == 1, 'check button started training'
            browser.js("""
                if(!$('train-additional-message').textContent.includes('尚未启动'))throw Error('Missing checked status');
                $('train-additional-lr').value='0.00002';$('train-additional-lr').dispatchEvent(new Event('input',{bubbles:true}));
                if(!$('train-additional-start').disabled)throw Error('Edited configuration retained approval');
                $('train-additional-start').click();
                $('train-additional-lr').value='0.00001';$('train-additional-lr').dispatchEvent(new Event('input',{bubbles:true}));
                fixtureSubmit();
            """)
            browser.wait("return !$('train-additional-start').disabled")
            assert len(writes) == 2 and all(v.get('preview') for _, v in writes)
            browser.js("$('train-additional-start').click();$('train-additional-start').click();")
            browser.wait("return $('train-additional-panel').hidden")
            assert len(writes) == 3 and 'preview' not in writes[2][1]
            assert {k: v for k, v in writes[1][1].items() if k != 'preview'} == writes[2][1]
            request = writes[2][1]
            assert request['run'] == run and request['expected_checkpoint'] == capability['checkpoint']
            assert request['additional_steps'] == 9000 and request['learning_rate'] == 1e-5
            assert request['scheduler'] == 'constant' and request['warmup_ratio'] == 0
            assert request['gpus'] == [0, 1] and request['effective_batch'] == 64
            assert request['microbatch'] == 8 and request['gradient_accumulation_steps'] == 4
            assert request['checkpoint_interval'] == 2000
            browser.js("if($('train-action-dialog').open)throw Error('Unexpected second confirmation');")
            print('PASS: refresh preserves capability; check only previews, edits invalidate it, separate start submits once', flush=True)

            browser.js("$('train-additional-open').click();$('train-additional-lr').value='0.00001';$('train-additional-scheduler').value='constant';$('train-additional-scheduler').dispatchEvent(new Event('change'));")
            preview_error.append('GPU 不可用，请更换 GPU')
            browser.js('fixtureSubmit();')
            browser.wait("return $('train-additional-message').textContent.includes('GPU 不可用')")
            assert len(writes) == 4, 'failed preview started training'
            browser.js("if(!$('train-additional-start').disabled)throw Error('Failed preview enabled start');")
            browser.js("if($('train-additional-panel').querySelector('button[type=submit]').disabled)throw Error('Cannot retry after failed preview');")
            preview_error.clear()

            gate.clear()
            browser.js('fixtureSubmit();')
            browser.wait("return $('train-additional-panel').getAttribute('aria-busy')==='true'")
            browser.js("$('benchmark-choice').value='libero';$('benchmark-choice').dispatchEvent(new Event('change'));")
            browser.wait("return $('benchmark-choice').value==='libero'")
            gate.set()
            browser.wait("return $('train-additional-panel').getAttribute('aria-busy')!=='true'")
            assert len(writes) == 5, 'stale preview started training after benchmark switch'
            for benchmark in ('b1k', 'b1k2026'):
                browser.js("$('benchmark-choice').value='"+benchmark+"';$('benchmark-choice').dispatchEvent(new Event('change'));")
                browser.wait("return $('benchmark-choice').value==='"+benchmark+"'")
            browser.js("if(!$('train-additional-panel').hidden||!$('train-additional-start').disabled)throw Error('Old form/check restored after scope switch');")
            print('PASS: preview failure and retry, duplicate clicks, three-benchmark isolation; all writes mocked', flush=True)
        finally:
            gate.set()
            firefox.terminate()
            firefox.wait(timeout=15)
            http.shutdown()
            http.server_close()
            thread.join(3)


if __name__ == '__main__': main()
