"""December UI acceptance using real Firefox, isolated API fixtures, and exact CSS viewports.

--live uses a GET-only forwarding server: no write can reach port 8765.
"""
import argparse
import base64
from collections import Counter
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'evaluation/scripts')]
from ui_acceptance_runner import Fixture
from n17_training_browser import Browser

CHECKPOINT = '/fixture/Output/B1k2026/v0/v00/train001/step006000/checkpoint'
RUN = 'b1k2026__v0__v00__train001'
LEGACY_PATH='/fixture/Output/v2_1/test02/experiment01/run003/checkpoint-6000'
LEGACY_TRAIN=dict(run='v2_1__test02__exp01__run003', arm='baseline', version='V_2_1',
                  status='complete', step=6000, max_steps=6000, gpus='0', method='baseline')
TRAIN = dict(run=RUN, benchmark='b1k2026', arm='baseline', version='V_0_0',
             state='complete', step=6000, max_steps=6000, gpus=[0, 1], formal_training_number=1)
POINT = dict(path=CHECKPOINT, step=6000, sha='a' * 64, checkpoint_sha256='a' * 64,
             tasks=[40], language_mode='task_description', run_id=RUN, complete=True)
JOBS = [dict(id=f'acceptance-eval-{n}', benchmark='b1k2026', version='V_0_0',
             kind='b1k2026_websocket', state='complete' if n == 1 else 'running',
             task_id='make_microwave_popcorn', task=40, device='local',
             folder=f'Output/B1k2026/v0/v00/train001/step006000/eval/task040/eval{n:03d}',
             requested_episodes=2, rollouts=2, policy_host='fixture.test', policy_port=8033,
             checkpoint_sha256='a' * 64, management=dict(pause=True, append=True, delete=True),
             policy_identity=dict(checkpoint=CHECKPOINT, checkpoint_sha256='a' * 64,
                                  host='fixture.test', port=8033,
                                  training_identity=dict(run_id=RUN, device='a100', optimizer_step=6000)),
             native_episode_keys=['json/episode_301_0.json', 'json/episode_302_0.json'],
             native_metrics=[dict(instance_id=i, rollout_index=0, success=False, q_score=0, steps=100)
                             for i in (301, 302)], artifacts=[]) for n in (1, 2)]
SERVICE = dict(pid=123, start_ticks=456, benchmark='b1k2026', device='a100', state='ready',
               host='fixture.test', port=8033, gpu_index=0, checkpoint=CHECKPOINT,
               checkpoint_sha256='a' * 64, task_name='make_microwave_popcorn',
               serve_spec=dict(training_identity=dict(run_id=RUN, tasks=[40])),
               session_isolation='connection-v1', max_envs_per_service=4)


class AcceptanceFixture(Fixture):
    reads = []
    writes = []
    failures = set()
    graph = dict(revision=0, items=[
        dict(id='acceptance-topic', kind='topic', scope='b1k2026', parent='["version","V0.0"]',
             title='交互验收', note='', color=None, status='待验证', conclusion=''),
        dict(id='acceptance-scheme', kind='scheme', scope='b1k2026', parent='acceptance-topic',
             title='隔离测试方案', note='', color=None, status='待验证', conclusion='')], links=[], styles=[])

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        self.reads.append(self.path)
        if not u.path.startswith('/api/'):
            return super().do_GET()
        if u.path in self.failures:
            return self._json({'error': 'Fixture HTTP 404: state unknown'}, 404)
        native = q.get('benchmark') == ['b1k2026']
        data = {}
        if u.path == '/api/services':
            data = {k: dict(ok=True, gpus=[dict(index=0, total_mb=81920, used_mb=8000,
                                               utilization=10)], processes=[])
                    for k in ('local', 'remote', 'a6000')}
        elif u.path == '/api/research-graph':
            data = self.graph
        elif u.path == '/api/training/jobs':
            data = {'jobs': ([TRAIN, dict(TRAIN, run='b1k2026__v0__v00__train002', formal_training_number=2, state='training')] if native else [LEGACY_TRAIN]) if q.get('device') == ['a100'] else []}
        elif u.path == '/api/training/detail':
            data = dict(job=dict(TRAIN, run=q.get('run', [RUN])[0]), configuration={'tasks': [40]}, metrics=[dict(step=6000, loss=.2)],
                        checkpoints=[POINT], checkpoint_index=POINT)
            if not native:
                data=dict(job=LEGACY_TRAIN, config={}, checkpoints=[dict(path=LEGACY_PATH, step=6000)], epochs=[], validation=[], curve=[])
        elif u.path == '/api/training/options':
            template = json.loads((ROOT / 'configs/b1k2026_task40_two_gpu.example.json').read_text())
            template.pop('agent_plan', None)
            data = dict(request_template=template, registered_model_versions={'V_0_0': {'backend': 'b1k2026'}},
                        model_versions={'V_0_0': {'backend': 'b1k2026'}}, datasets=[dict(task=40, ready=True)],
                        gpus=[dict(index=i, total_mb=81920, used_mb=0) for i in range(4)],
                        queue_capabilities=dict(enqueue=True))
        elif u.path == '/api/inference/jobs':
            data = {'jobs': [SERVICE] if native and q.get('device') == ['a100'] else []}
        elif u.path == '/api/inference/options':
            data = dict(host='fixture.test', gpus=[dict(index=0, total_mb=81920, used_mb=0)],
                        checkpoints=[dict(POINT, label='验收权重', model_role='self_trained', version='V_0_0')],
                        sources=['/fixture/source'], source_dir='/fixture/source', python_path='/fixture/python')
        elif u.path == '/api/launch/jobs':
            data = {'jobs': JOBS if native else [], 'device_errors': {}}
        elif u.path == '/api/launch/options':
            data = dict(ready=True, tasks=[dict(id=40, name='make_microwave_popcorn')],
                        gpus=[dict(index=0, total_mb=49152, used_mb=0)], model_versions={'V_0_0': {}})
        elif u.path == '/api/results':
            data = {'runs': []}
        elif u.path == '/api/checkpoint-notes':
            data = dict(notes={}, devices={'a100': {'host': 'fixture-a100'}})
        elif u.path == '/api/registry':
            data = dict(items=[dict(id='weight-a100', host='A100', path=CHECKPOINT, kind='weights', name='验收权重'),
                               dict(id='weight-local', host='4090', path=CHECKPOINT, kind='weights', name='同路径另一设备')],
                        hosts=[], experiments=[])
        elif u.path == '/api/registry/annotations':
            data = {}
        elif u.path == '/api/registry/storage':
            data = dict(hosts=[], disks=[], type='directory', path=CHECKPOINT, entries=[], total=0, can_delete=False)
        elif u.path.endswith('/jobs'):
            data = {'jobs': []}
        elif u.path.endswith('/options'):
            data = dict(available=False, ready=True, suites=[], gpus=[], tasks=[], libero={})
        self._json(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', '0'))))
        self.writes.append((self.path, body))
        if self.path == '/api/research-graph':
            if body['revision'] != self.graph['revision']:
                return self._json({'error': 'revision conflict'}, 409)
            self.graph.update(body)
            self.graph['revision'] += 1
            return self._json(self.graph)
        self._json({'error': 'Acceptance fixture rejects real actions'}, 405)


class ReadOnlyProxy(Fixture):
    reads = []
    writes = []
    starts = []

    def do_GET(self):
        if self.path == '/__acceptance__':
            return super().do_GET()
        started = time.monotonic()
        self.starts.append(dict(path=self.path, started=started))
        request = Request('http://127.0.0.1:8765' + self.path,
                          headers={k: v for k, v in self.headers.items()
                                   if k.lower() in ('range', 'if-none-match', 'if-modified-since', 'accept')})
        try:
            response = urlopen(request, timeout=45)
        except HTTPError as error:
            response = error
        except Exception as error:
            self.reads.append(dict(path=self.path, status=502, seconds=time.monotonic()-started, error=str(error)))
            return self._json({'error': str(error)}, 502)
        with response:
            self.send_response(response.status)
            for key, value in response.headers.items():
                if key.lower() not in ('transfer-encoding', 'connection', 'server', 'date'):
                    self.send_header(key, value)
            self.end_headers()
            size = 0
            try:
                while chunk := response.read(65536):
                    size += len(chunk)
                    self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.reads.append(dict(path=self.path, status=response.status, bytes=size,
                                   seconds=round(time.monotonic()-started, 4)))

    def do_POST(self):
        self.writes.append(self.path)
        self._json({'error': 'Read-only acceptance: writes blocked before 8765'}, 405)

    do_PUT = do_DELETE = do_PATCH = do_POST


def screenshot(browser, path):
    value = browser.command('WebDriver:TakeScreenshot', {})['value']
    path.write_bytes(base64.b64decode(value))


def ready(browser, page):
    if page == 'experiment':
        browser.wait("return document.getElementById('source-state')?.textContent.includes('已同步')||document.getElementById('source-state')?.textContent.includes('部分来源')")
    elif page == 'training':
        browser.wait("return !!document.getElementById('train-new')&&!document.getElementById('train-refresh').disabled")
        browser.wait("return !!document.querySelector('[data-job]')")
        deadline=time.monotonic()+60
        while not browser.js("return document.getElementById('train-detail-loading')?.hidden===true"):
            if time.monotonic()>=deadline:raise AssertionError('Training detail not ready within 60s')
            time.sleep(.1)
    elif page == 'launch':
        browser.wait("return typeof launchOverviewBusy!=='undefined'&&!launchOverviewBusy&&!inferenceOverviewBusy&&!inferenceLoading&&!!launchOptions")
    elif page == 'registry':
        browser.wait("return document.getElementById('registry-frame')?.contentDocument?.readyState==='complete'&&!!document.getElementById('registry-frame')?.contentDocument?.getElementById('res-rows')")
        browser.wait("return document.getElementById('registry-frame').contentWindow.eval('D!==null')")
    else:
        browser.wait("return !!window.workbenchResults?.current()||document.getElementById('run-count')?.textContent==='0'")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--pages',nargs='+',choices=['experiment','training','launch','results','registry'],
                        default=['experiment','training','launch','results','registry'])
    parser.add_argument('--output', default='/tmp/memory-vla-ui-acceptance/targeted')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    handler = ReadOnlyProxy if args.live else AcceptanceFixture
    http = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{http.server_port}'
    checks = []
    errors = []
    samples = []
    try:
        with tempfile.TemporaryDirectory(prefix='ui-acceptance-firefox-') as profile:
            firefox = subprocess.Popen(['/usr/bin/firefox', '--headless', '--no-remote', '--marionette',
                                        '--profile', profile, '--width', '1440', '--height', '1000'],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                for _ in range(100):
                    try:
                        b = Browser()
                        break
                    except OSError:
                        time.sleep(.1)
                b.command('WebDriver:NewSession', {'capabilities': {}})
                if not args.live:
                    b.command('WebDriver:Navigate', {'url': base + '/?benchmark=b1k2026&page=launch'})
                    ready(b, 'launch')
                    # Historical records must remain reachable in compact layout.
                    b.js("renderUnifiedLaunch();")
                    assert b.js("return !!document.querySelector('#launch-tree [data-launch-key=\"eval:acceptance-eval-1\"]')"), 'Compact mode lost history'
                    assert b.js("return getComputedStyle(document.getElementById('launch-tree')).display!=='none'"), 'Compact history hidden'
                    checks.append('compact history reachable')
                    target = dict(type='checkpoint', benchmark='b1k2026', device='a100', run=RUN,
                                  path=CHECKPOINT, checkpoint_sha256='a' * 64, tasks=[40])
                    b.js('window.targetDone=false;window.targetError=null;window.workbenchNavigation.select('+json.dumps(target)+').catch(e=>targetError=e.message).finally(()=>targetDone=true)')
                    b.wait('return window.targetDone')
                    assert not b.js('return window.targetError'), b.js('return window.targetError')
                    assert b.js("return document.getElementById('inference-weight').value") == CHECKPOINT
                    assert b.js("return document.getElementById('inference-device').value") == 'a100'
                    assert b.js("return nativeCheckpointIdentity.checkpoint_sha256") == 'a' * 64
                    screenshot(b, output / 'checkpoint-handoff.png')
                    checks.append('N1.7 exact checkpoint hash task device handoff')
                    b.js("document.getElementById('open-device-dialog').click()")
                    b.wait("return document.querySelectorAll('#device-dialog a.wb-device-job').length>=3")
                    links=b.js("return [...document.querySelectorAll('#device-dialog a.wb-device-job')].map(a=>({href:a.href,target:JSON.parse(new URL(a.href).searchParams.get('lineage_target'))}))")
                    for kind in ('train','launch-job','launch-service'):
                        link=next(x for x in links if x['target']['type']==kind)
                        b.command('WebDriver:Navigate',{'url':link['href']})
                        if kind=='train':
                            b.wait('return document.getElementById("train-detail-title")?.title==='+json.dumps(link['target']['run']))
                        elif kind=='launch-job':
                            b.wait('return launchSelectedKey==='+json.dumps('eval:'+link['target']['run']))
                        else:
                            b.wait("return launchTreeRows.find(r=>r.key===launchSelectedKey)?.j.pid===123")
                            assert link['target']['port']==8033 and link['target']['start_ticks']==456 and link['target']['device']=='a100'
                        assert not b.js("return !!document.getElementById('lineage-navigation-error')")
                    checks.append('device dialog links resolve exact training, evaluation, and service identities')
                    b.js("window.targetDone=false;window.workbenchNavigation.select({type:'launch-service',benchmark:'b1k2026',device:'a100',host:'fixture.test',port:8033,pid:123,start_ticks:456}).finally(()=>targetDone=true)")
                    b.wait('return window.targetDone')
                    assert b.js("return launchTreeRows.find(r=>r.key===launchSelectedKey)?.j.pid") == 123
                    checks.append('exact service device PID port start_ticks')
                    b.js("window.targetDone=false;window.workbenchNavigation.select({type:'launch-job',benchmark:'b1k2026',run:'acceptance-eval-2'}).finally(()=>targetDone=true)")
                    b.wait('return window.targetDone')
                    JOBS[1]['state'] = 'complete'
                    b.js('window.targetDone=false;refreshLaunchJobs().finally(()=>targetDone=true)')
                    b.wait('return window.targetDone')
                    assert b.js('return launchSelectedKey') == 'eval:acceptance-eval-2'
                    assert b.js("return !document.getElementById('launch-unified-detail').hidden")
                    checks.append('running selection retained on completion')
                    b.command('WebDriver:Navigate', {'url': base + '/?benchmark=b1k2026&page=results'})
                    ready(b, 'results')
                    b.js('chooseEpisode(1)')
                    selected_key = b.js("return JSON.parse(new URL(location.href).searchParams.get('lineage_target'))")
                    b.command('WebDriver:Refresh')
                    b.wait("return syncMedia(selected)?.episode?._annotation_key==="+json.dumps(selected_key['episode_key']))
                    checks.append('exact episode annotation_key restored after reload')
                    b.command('WebDriver:Navigate',{'url':base+'/?benchmark=b1k&page=training'})
                    b.wait("return !!document.querySelector('[data-job]')")
                    legacy=dict(type='checkpoint',benchmark='b1k',device='a100',run=LEGACY_TRAIN['run'],arm='baseline',path=LEGACY_PATH)
                    b.js('window.legacyDone=false;window.legacyError=null;workbenchNavigation.select('+json.dumps(legacy)+').catch(e=>legacyError=String(e)).finally(()=>legacyDone=true)')
                    b.wait('return window.legacyDone')
                    assert not b.js('return window.legacyError'),b.js('return window.legacyError')
                    assert b.js("return document.getElementById('inference-checkpoint').value")==LEGACY_PATH
                    assert b.js("return document.getElementById('inference-device').value")=='a100'
                    checks.append('B1K-2025 saved checkpoint compatibility handoff')
                    assert not handler.writes, handler.writes
                    # The resource path is identical on two real fixture devices.
                    resource=dict(type='resource',benchmark='b1k2026',path=CHECKPOINT)
                    b.command('WebDriver:Navigate', {'url':base+'/?benchmark=b1k2026&page=registry&lineage_target='+__import__('urllib.parse',fromlist=['quote']).quote(json.dumps(resource))})
                    ready(b,'registry')
                    b.wait("return document.getElementById('registry-frame').contentDocument.querySelectorAll('[data-resource]').length===2")
                    assert b.js("return document.getElementById('registry-frame').contentDocument.querySelectorAll('[data-resource][aria-current=true]').length") == 0
                    b.js("document.getElementById('registry-frame').contentDocument.getElementById('res-q').dispatchEvent(new Event('input'))")
                    assert b.js("return document.getElementById('registry-frame').contentDocument.querySelectorAll('[data-resource][aria-current=true]').length") == 0
                    b.js("document.getElementById('registry-frame').contentDocument.querySelectorAll('[data-resource]')[1].click()")
                    b.wait("return !!JSON.parse(new URL(location.href).searchParams.get('lineage_target')).host")
                    screenshot(b,output/'resource-device-choice.png')
                    b.command('WebDriver:Refresh')
                    ready(b,'registry')
                    b.wait("return document.getElementById('registry-frame').contentDocument.querySelectorAll('[data-resource][aria-current=true]').length===1")
                    checks.append('ambiguous resource candidates survive rerender; explicit device restores after reload')
                    # Observe the actual iframe lifecycle rather than counting source occurrences.
                    b.command('WebDriver:Navigate',{'url':base+'/?benchmark=b1k2026&page=launch'})
                    ready(b,'launch')
                    b.js("window.observers=[];const Original=window.ResizeObserver;window.ResizeObserver=class extends Original{constructor(cb){super(cb);this.active=false;observers.push(this)}observe(n){this.active=true;super.observe(n)}disconnect(){this.active=false;super.disconnect()}};selectPage('registry')")
                    ready(b,'registry')
                    for _ in range(3):
                        b.js("document.getElementById('registry-frame').contentWindow.location.reload()")
                        b.wait('return observers.length>='+str(_+2))
                        assert b.js('return observers.filter(o=>o.active).length') == 1
                    checks.append('resource iframe reload disconnects old ResizeObserver (3 reloads)')
                    b.js("selectPage('launch');window.fixtureFetch=window.fetch;window.fetch=async(url,...args)=>{if(String(url).startsWith('/api/launch/jobs'))throw new TypeError('fixture offline');return fixtureFetch(url,...args)};window.failedRead=false;refreshLaunchJobs().finally(()=>failedRead=true)")
                    b.wait('return window.failedRead')
                    assert b.js("return Object.keys(launchDeviceErrors).length>0")
                    assert b.js("return [...document.querySelectorAll('[data-live-action=pause],[data-evaluation-action=delete],[data-evaluation-action=pause]')].every(n=>n.disabled)")
                    assert b.js("return document.getElementById('launch-overview-message').textContent.includes('保留上次记录')")
                    b.js('window.fetch=fixtureFetch')
                    checks.append('offline state remains unknown and lifecycle actions disabled')
                    for failure in ('404', 'timeout'):
                        if failure=='404':
                            handler.failures.add('/api/launch/jobs')
                        else:
                            b.js("window.fetch=async(url,...args)=>{if(String(url).startsWith('/api/launch/jobs'))throw new DOMException('fixture timeout','TimeoutError');return fixtureFetch(url,...args)}")
                        b.js('window.failedRead=false;refreshLaunchJobs().finally(()=>failedRead=true)')
                        b.wait('return window.failedRead')
                        assert b.js("return Object.keys(launchDeviceErrors).length>0&&[...document.querySelectorAll('[data-live-action=pause],[data-evaluation-action]')].every(n=>n.disabled)")
                        assert b.js("return document.getElementById('launch-overview-message').textContent.includes('保留上次记录')")
                        handler.failures.clear()
                        b.js('window.fetch=fixtureFetch')
                        checks.append(failure+' retains unknown state and disables lifecycle actions')
                # Capture the five pages at all five requested widths using true iframe CSS viewports.
                for page in args.pages:
                    path = '/workbench?benchmark=b1k2026' if page == 'experiment' else '/?benchmark=b1k2026&page=' + page
                    for width in (1440, 1280, 1024, 768, 390):
                        b.command('WebDriver:Navigate', {'url': base + '/__acceptance__'})
                        b.js("const f=document.createElement('iframe');f.id='viewport';f.style='display:block;border:0;width:"+str(width)+"px;height:1000px';f.src="+json.dumps(path)+";document.body.appendChild(f)")
                        b.wait("return !!document.getElementById('viewport').contentDocument?.body?.children.length&&document.getElementById('viewport').contentDocument.readyState==='complete'")
                        frame = b.command('WebDriver:FindElement', {'using':'css selector','value':'#viewport'})['value']
                        b.command('WebDriver:SwitchToFrame', {'id': frame})
                        ready(b, page)
                        time.sleep(.2)
                        b.command('WebDriver:SwitchToFrame', {'id':None})
                        overflow = b.js("const w=document.getElementById('viewport').contentWindow;return {width:w.innerWidth,scroll:w.document.documentElement.scrollWidth}")
                        if overflow['scroll'] > width + 2:
                            offenders=b.js("const w=document.getElementById('viewport').contentWindow,d=w.document;return [...d.querySelectorAll('body *')].filter(n=>n.getClientRects().length&&n.getBoundingClientRect().right>"+str(width+2)+").slice(0,15).map(n=>{const s=w.getComputedStyle(n),p=n.parentElement,ps=w.getComputedStyle(p);return {tag:n.tagName,id:n.id,right:n.getBoundingClientRect().right,left:n.getBoundingClientRect().left,width:s.width,minWidth:s.minWidth,position:s.position,parent:p.id,pwidth:ps.width,display:ps.display,direction:ps.flexDirection,align:ps.alignItems,wrap:ps.flexWrap}})")
                            errors.append(dict(page=page, width=width, overflow=overflow,offenders=offenders))
                        element = b.command('WebDriver:FindElement', {'using': 'css selector', 'value': '#viewport'})['value']
                        value = b.command('WebDriver:TakeScreenshot', {'id': next(iter(element.values()))})['value']
                        (output / f'{page}-{width}.png').write_bytes(base64.b64decode(value))
                        if page=='launch' and width in (1440,390):
                            b.js("const w=document.getElementById('viewport').contentWindow;w.document.getElementById('launch-unified-submit').scrollIntoView({block:'end'})")
                            time.sleep(.1)
                            value=b.command('WebDriver:TakeScreenshot',{'id':next(iter(element.values()))})['value']
                            (output/f'launch-{width}-footer.png').write_bytes(base64.b64decode(value))
                    checks.append(page + ': five viewport screenshots')
                print(json.dumps(dict(checks=checks, errors=errors), ensure_ascii=False), flush=True)
            finally:
                firefox.terminate()
                firefox.wait(timeout=20)
    finally:
        http.shutdown()
        (output / 'evidence.json').write_text(json.dumps(dict(live=args.live, checks=checks, errors=errors,
                reads=handler.reads, writes=handler.writes, samples=samples), ensure_ascii=False, indent=2))
    assert not errors, errors
    assert not handler.writes, handler.writes


if __name__ == '__main__':
    main()
