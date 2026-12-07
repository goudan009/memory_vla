"""Shared device/results presentation; isolated HTTP, no GPU or live writes."""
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

UI = Path(__file__).resolve().parents[1] / 'workbench/ui'
sys.path[:0] = [str(UI.parents[1]), str(UI.parents[1] / 'evaluation/scripts')]
from workbench.api import server
from workbench.experiments.research_graph import ResearchGraph


def main():
    writes = []
    graph = dict(revision=0, items=[
        dict(id='rg-topic', kind='topic', scope='b1k2026', parent='["version","V0.0"]', title='阶段拆解'),
        dict(id='rg-scheme', kind='scheme', scope='b1k2026', parent='rg-topic', title='专项训练'),
        dict(id='rg-other', kind='scheme', scope='b1k2026', parent='rg-topic', title='对照实验')], links=[
        dict(scope='b1k2026', record='["train","a100","b1k2026__v0__v00__train005","baseline"]', scheme='rg-scheme')], styles=[])
    for item in graph['items']:
        item.update(note='', color=None, status='待验证', conclusion='')
    notes = {}
    device_training = []
    service_gate = threading.Event()
    service_gate.set()
    train = dict(run='b1k2026__v0__v00__train005', benchmark='b1k2026', arm='baseline',
                 version='V_0_0', category='formal_training', formal_training_number=5,
                 state='complete', step=6000, max_steps=6000, gpus=[0])
    checkpoint = '/fixture/Output/B1k2026/v0/v00/train005/step006000/checkpoint'
    job = dict(id='evaluation-fixture', benchmark='b1k2026', version='V_0_0',
               kind='b1k2026_websocket', state='complete', task_id='make_microwave_popcorn',
               folder='Output/B1k2026/v0/v00/train005/step006000/eval/task040/eval003',
               notes='V0.0 / N1.7：训练 checkpoint b1k2026 v0 v00；' + '这是一条很长的评估说明' * 30, requested_episodes=1,
               policy_identity={'checkpoint': checkpoint, 'training_identity': dict(run_id=train['run'], device='a100')},
               native_metrics=[dict(instance_id=301, success=False, q_score=0, steps=30,
                                    task_progress=0, duration_s=3)], artifacts=[])

    class Handler(server.Handler):
        root = UI.parents[1] / 'evaluation'

        def log_message(self, *args):
            pass

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if not u.path.startswith('/api/'):
                return super().do_GET()
            data = {}
            if u.path == '/api/services':
                data = {k: dict(ok=True, checked_at='12:00:00', processes=[],
                                gpus=[dict(index=0, name='fixture', total_mb=49152, used_mb=10000, utilization=30)])
                        for k in ('local', 'remote', 'a6000')}
            elif u.path == '/api/inference/jobs':
                service_gate.wait(5)
                data = {'jobs': [dict(id='service-fixture', pid=904962, state='ready', port=8068,
                                     checkpoint=checkpoint)] if q.get('benchmark') == ['b1k2026'] and q.get('device') == ['a100'] else []}
            elif u.path == '/api/launch/jobs':
                data = {'jobs': [job] if q.get('benchmark') == ['b1k2026'] else []}
            elif u.path == '/api/launch/artifact':
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"event":"step","control_tick":116}\n')
                return
            elif u.path == '/api/results':
                data = {'runs': []}
            elif u.path == '/api/research-graph':
                data = graph
            elif u.path == '/api/checkpoint-notes':
                data = dict(notes=notes, devices={'a100': {'host': 'fixture-a100', 'label': 'A100'}})
            elif u.path == '/api/training/jobs':
                data = {'jobs': [train] if q.get('benchmark') == ['b1k2026'] and q.get('device') == ['a100'] else device_training if q.get('benchmark') == ['b1k'] and q.get('device') == ['a100'] else []}
            elif u.path == '/api/training/detail':
                data = dict(job=train, configuration={}, checkpoints=[dict(path=checkpoint, step=6000)], metrics=[dict(step=6000, loss=.2)])
            elif u.path == '/api/workbench/annotations':
                data = {'annotations': {}}
            elif u.path.endswith('/jobs'):
                data = {'jobs': []}
            elif u.path.endswith('/options'):
                data = dict(ready=True, tasks=[], gpus=[], versions={}, model_versions={}, checkpoints=[], suites=[], libero={})
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        def do_POST(self):
            value = json.loads(self.rfile.read(int(self.headers.get('Content-Length', '0'))))
            writes.append((self.path, value))
            if self.path == '/api/research-graph':
                ResearchGraph.validate(value)
                assert value['revision'] == graph['revision']
                graph.update(value)
                graph['revision'] += 1
                data = graph
            elif self.path == '/api/checkpoint-notes':
                notes[json.dumps([value['device'], value['checkpoint']], separators=(',', ':'))] = value
                data = value
            else:
                return self.send_error(405, 'Only isolated note writes are permitted')
            self._json(data)

    http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{http.server_port}'
    with tempfile.TemporaryDirectory(prefix='presentation-browser-') as profile:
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
            panels = []
            for page in ('/?benchmark=b1k2026&page=results', '/workbench?benchmark=b1k2026'):
                b.command('WebDriver:Navigate', {'url': base + page})
                b.wait("return !!document.getElementById('open-device-dialog')")
                b.js("document.getElementById('open-device-dialog').click()")
                b.wait("return !!document.querySelector('#device-dialog .wb-device-job')")
                assert '8068' in b.js("return document.getElementById('device-dialog').textContent")
                assert b.js("return document.querySelectorAll('#device-dialog .wb-device-job').length") == 1
                panels.append(b.js("return document.getElementById('device-dialog').innerHTML"))
                b.js("document.getElementById('close-device-dialog').click()")
            assert panels[0] == panels[1], 'Every page must use one device component'
            b.js("document.getElementById('open-device-dialog').click()")
            b.js("window.deviceInitialDone=false;window.workbenchShell.devices.refresh().finally(()=>deviceInitialDone=true)")
            b.wait('return window.deviceInitialDone')
            for state, label in [('training', '训练中'), ('waiting_for_gpus', '等待GPU释放'), ('resuming', '正在恢复')]:
                device_training[:] = [dict(run='legacy-training', status=state, gpus=[1])]
                b.js("window.deviceRefreshDone=false;window.workbenchShell.devices.refresh().then(()=>window.deviceRefreshDone=true)")
                b.wait('return window.deviceRefreshDone')
                assert label in b.js("return document.getElementById('remote-services').textContent"), state
            device_training.clear()
            service_gate.clear()
            b.js("window.deviceRefreshDone=false;window.workbenchShell.devices.refresh().then(()=>window.deviceRefreshDone=true)")
            assert '8068' in b.js("return document.getElementById('remote-services').textContent"), 'Refreshing must not blank known services'
            service_gate.set()
            b.wait('return window.deviceRefreshDone')
            b.command('WebDriver:Navigate', {'url': base + '/?benchmark=b1k2026&page=results'})
            try:
                b.wait("return window.workbenchResults?.current()?._raw?.id==='evaluation-fixture'")
            except AssertionError:
                print(b.js("return {text:document.body.innerText.slice(-6000),current:window.workbenchResults?.current()}"))
                raise
            assert b.js("return document.getElementById('detail-subtitle').textContent.length") <= 100
            card = b.js("return document.querySelector('#runs .result-record').innerText")
            assert len(card) <= 60 and 'N1.7' not in card and 'checkpoint' not in card, card
            assert b.js("return document.querySelector('#runs .result-record').children.length") == 2, 'Cards contain only identity/status and score'
            assert not b.js("return !!document.querySelector('#runs .result-record-purpose,#runs .result-record-id')")
            assert 'N1.7' in b.js("return document.querySelector('#runs .result-record').title"), 'Keep complete context available on hover'
            assert 'checkpoint' in b.js("return document.getElementById('configuration-details').textContent"), 'Full notes remain in details'
            assert 'N1.7' not in b.js("return document.getElementById('detail-subtitle').textContent")
            assert b.js("return document.querySelectorAll('#configuration-details .result-config-section').length") >= 2
            assert b.js("return !!document.querySelector('#configuration-details details')"), 'technical context remains available in folded details'
            assert not b.js("return document.getElementById('summary').textContent.includes('2025')")
            assert b.js("return resultStageName({_raw:{stage_plan:{stage_labels:{a:'open door · microwave_hjjxmi_0'}}}},'a')") == '打开门 · 微波炉'
            assert b.js("return resultNatureOf({_raw:{engineering_smoke:true}})") == 'engineering'
            assert b.js("return resultNatureOf({_raw:{notes:'工程测试',step:3}})") == 'unknown'
            # Membership belongs inside configuration, and must survive a refresh there.
            b.wait("return !!resultGraph")
            assert b.js("return document.getElementById('result-membership').hidden")
            b.js("document.querySelector('[data-result-extra=config]').click()")
            assert b.js("return !document.getElementById('result-config-panel').hidden&&!document.getElementById('result-membership').hidden"), 'Configuration must expose research membership'
            b.js("renderDetails(selected)")
            assert b.js("return !document.getElementById('result-membership').hidden"), 'Refresh must retain the configuration membership editor'
            b.js("document.querySelector('[data-result-extra=config]').click()")
            b.js("renderResultMembership(selected)")
            b.wait("return document.getElementById('result-research-select').selectedOptions[0]?.textContent.includes('阶段拆解 / 专项训练')")
            assert b.js("return resultNatureOf(window.workbenchResults.current())") == 'research'
            assert 'train005' in b.js("return document.getElementById('result-research-manage').href")
            b.js("const s=document.getElementById('result-research-select');s.value='rg-other';s.dispatchEvent(new Event('change'))")
            b.js("renderDetails(window.workbenchResults.current())")
            assert b.js("return document.getElementById('result-research-select').value") == 'rg-other', 'Refresh retains unsaved membership'
            b.js("document.querySelector('.result-config-technical').open=true;renderDetails(window.workbenchResults.current())")
            assert b.js("return document.querySelector('.result-config-technical').open"), 'Refresh must preserve open configuration'
            for width in (1440, 1024, 768, 390, 320):
                b.js(f"const f=document.createElement('iframe');f.id='layout-probe';f.style='width:{width}px;height:900px;border:0';f.src='/?benchmark=b1k2026&page=results';document.body.append(f);")
                b.wait("return !!document.getElementById('layout-probe').contentWindow.workbenchResults?.current()")
                assert b.js("const d=document.getElementById('layout-probe').contentDocument;return d.documentElement.scrollWidth<=d.documentElement.clientWidth+1"), width
                assert b.js("const d=document.getElementById('layout-probe').contentDocument;return d.querySelector('#runs .result-record').getBoundingClientRect().height<=76"), width
                assert b.js("const d=document.getElementById('layout-probe').contentDocument;return d.defaultView.getComputedStyle(d.querySelector('#episode-analysis-grid>.media-grid')).gridTemplateColumns.split(' ').filter(Boolean).length===1"), 'Video and controls must share one column at width ' + str(width)
                b.js("document.getElementById('layout-probe').remove()")
            assert not writes, writes
            b.js("document.getElementById('result-research-save').click()")
            b.wait("return document.getElementById('result-research-message').textContent==='已保存归属'")
            assert len(graph['links']) == 1 and graph['links'][0]['scheme'] == 'rg-other'
            assert json.loads(graph['links'][0]['record'])[0] == 'train', 'Only supported real training associations are saved'
            b.js("renderResultMembership(selected)")
            b.js("const s=document.getElementById('result-research-select');s.value='';s.dispatchEvent(new Event('change'));document.getElementById('result-research-save').click()")
            b.wait("return document.getElementById('result-research-message').textContent==='已保存归属'")
            assert not graph['links'], 'Explicit unassign removes only the selected training link'
            b.js("renderResultMembership(selected)")
            b.js("const s=document.getElementById('result-research-select');s.value='rg-scheme';s.dispatchEvent(new Event('change'));document.getElementById('result-research-save').click()")
            b.wait("return document.getElementById('result-research-message').textContent==='已保存归属'")
            assert len(graph['links']) == 1 and graph['links'][0]['scheme'] == 'rg-scheme'
            assert b.js("return resultNatureOf(window.workbenchResults.current())") == 'research'
            job.update(state='running', stage_protocol='diagnostic-stage-v1', environment_count=2, rollouts=10,
                       native_metrics=[], stage_records=[],
                       stage_summary=dict(protocol='diagnostic-stage-v1', units=[], stages=[], transitions=[],
                                          planned_units=10, recorded_units=0, remaining_units=10, invalid_attempts=0),
                       stage_plan=dict(stage_labels={'switch': 'turn on switch · microwave_hjjxmi_0'}, units=[
                           dict(unit_id='env01-first', seed=42, stages=[dict(stage_id='switch', occurrence_id='skill_7')], budgets={'skill_7': 534})]),
                       artifacts=[dict(path='env01/progress/env01-first.jsonl', url='/api/launch/artifact?run=fixture&path=env01/progress/env01-first.jsonl')])
            b.js("window.workbenchResults.set([window.workbenchBenchmarks.get('b1k2026').results.normalize(" + json.dumps(job) + ")])")
            b.wait("return document.getElementById('result-environments')?.textContent.includes('116 / 534')")
            summary = b.js("return document.getElementById('summary').textContent")
            assert '0 / 10' in summary, summary
            assert '打开开关' in b.js("return document.getElementById('result-environments').textContent")
            assert '0.0%' not in summary, 'No fabricated success rate before a completed stage unit'
            for width in (390, 320):
                b.js(f"const f=document.createElement('iframe');f.id='stage-layout';f.style='width:{width}px;height:900px;border:0';f.src='/?benchmark=b1k2026&page=results';document.body.append(f)")
                b.wait("return document.getElementById('stage-layout').contentDocument.getElementById('result-environments')?.textContent.includes('116 / 534')")
                assert b.js("const d=document.getElementById('stage-layout').contentDocument;return d.documentElement.scrollWidth<=d.documentElement.clientWidth+1"), width
                b.js("document.getElementById('stage-layout').remove()")
            b.command('WebDriver:Navigate', {'url': base + '/workbench?benchmark=b1k2026'})
            b.wait("return document.querySelector('.rg-save')?.textContent.includes('已同步')")
            for _ in range(4):
                if b.js("return !!document.querySelector('#tree [data-kind=train]')"):
                    break
                b.js("document.querySelectorAll('#tree .tree-row').forEach(row=>{const node=row.querySelector('[data-kind]'),toggle=row.querySelector('[data-expand]');if(['research','family','version'].includes(node?.dataset.kind)&&toggle?.getAttribute('aria-expanded')==='false')toggle.click();})")
            b.js("document.querySelector('#tree [data-kind=train]').click()")
            b.wait("return !!document.querySelector('.rg-training-annotation textarea:not(:disabled)')")
            b.js("document.querySelector('.rg-note-edit').click()")
            b.js("const t=document.querySelector('.rg-training-annotation textarea');t.value='检查开门专项的学习效果';t.dispatchEvent(new Event('input',{bubbles:true}));document.getElementById('refresh').click()")
            b.wait("return !document.getElementById('refresh').disabled")
            assert b.js("return document.querySelector('.rg-training-annotation textarea').value") == '检查开门专项的学习效果'
            b.wait("return !document.querySelector('.rg-note-actions button:not(.rg-note-cancel)').disabled")
            b.js("document.querySelector('.rg-note-actions button:not(.rg-note-cancel)').click()")
            try:
                b.wait("return document.querySelector('.rg-note-preview')?.textContent==='检查开门专项的学习效果'")
            except AssertionError:
                print(b.js("return {status:document.querySelector('.rg-save')?.textContent,editor:document.querySelector('.rg-note-actions')?.outerHTML,preview:document.querySelector('.rg-note-preview')?.outerHTML,inspector:document.getElementById('inspector').innerText}"))
                print('writes:',writes,'graph:',graph)
                raise
            assert graph['styles'][0]['note'] == '检查开门专项的学习效果'
            b.wait("return !!document.querySelector('#tree [data-kind=checkpoint]')")
            b.js("document.querySelector('#tree [data-kind=checkpoint]').click()")
            b.wait("return !!document.querySelector('#experiment-checkpoint-note textarea:not(:disabled)')")
            assert b.js("return document.querySelector('#experiment-checkpoint-note details').open")
            assert not b.js("return !!document.querySelector('#inspector .rg-editor textarea[data-field=note]')"), 'Do not offer a competing checkpoint note store'
            b.js("const t=document.querySelector('#experiment-checkpoint-note textarea');t.value='用于比较阶段能力';t.dispatchEvent(new Event('input',{bubbles:true}));document.querySelector('#experiment-checkpoint-note button').click()")
            b.wait("return document.querySelector('#experiment-checkpoint-note [role=status]').textContent.includes('已保存')")
            assert list(notes.values())[0]['notes'] == '用于比较阶段能力'
            assert [route for route, _ in writes] == ['/api/research-graph'] * 4 + ['/api/checkpoint-notes']
            print('PASS: shared devices, registered service, grouped results and five viewport widths')
        finally:
            firefox.terminate()
            firefox.wait(timeout=15)
            http.shutdown()


if __name__ == '__main__':
    main()
