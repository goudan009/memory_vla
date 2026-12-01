"""Exercise the shared experiment browser with isolated fixtures and intercepted writes."""
import base64
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from inference_evaluation_browser import Browser

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / 'workbench/ui'


def main():
    run = 'b1k2026__v0__v00__train001'
    base_path = '/fixture/Output/B1k2026/v0/v00/train001'
    job = dict(run=run, benchmark='b1k2026', version='V_0_0', arm='baseline',
               state='complete', formal_training_number=1, step=6000,
               can_delete_checkpoint=True, task=40, gpus=[0, 1])
    checkpoints = [dict(step=s, path=f'{base_path}/step{s:06d}/checkpoint')
                   for s in (6000, 2000, 4000, 1000, 5000)]
    native = [dict(id=f'evaluation-{n}', version='V_0_0', kind='b1k2026_websocket',
                   folder=f'Output/B1k2026/v0/v00/train001/step006000/eval/task040/eval{n:03d}',
                   task_id='make_microwave_popcorn', state='complete' if n != 5 else 'running',
                   management={'delete': True}, notes=f'evaluation {n}', seed=n,
                   policy_identity={'checkpoint': checkpoints[0]['path'],
                                    'training_identity': {'run_id': run, 'optimizer_step': 6000, 'complete': True}},
                   native_metrics=[{'success': False, **({'task_progress': 75, 'legacy_task_progress': 50 if n == 3 else 0} if n in (3, 7) else {})}]) for n in (7, 1, 5, 3)]
    legacy = dict(_folder='V_2_1/baseline/history-no-sequence', version='V_2_1',
                  task_id=40, status='complete', evaluation_mode='official-eval',
                  policy_identity={'training_id': 'legacy-train', 'checkpoint': '/legacy/step6000',
                                   'checkpoint_step': 6000})
    writes = []
    reads = []
    notes = {}
    graph = {'revision': 0, 'items': [], 'links': [], 'styles': []}
    state = {'reject': False, 'delay': False, 'append': False}
    append_run = run + '__append001'
    append_path = base_path + '/continuations/append001'
    append_checkpoint = append_path + '/step012000/checkpoint'
    append_job = {**job, 'run': append_run, 'training_run_id': run, 'category': 'additive_training',
                  'formal_training_number': None, 'output': append_path, 'max_steps': 12000, 'step': 12000}
    release = threading.Event()

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(UI), **kwargs)

        def log_message(self, *args):
            pass

        def reply(self, data, status=200):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if not u.path.startswith('/api/'):
                if u.path in ('/', '/workbench'):
                    self.path = '/unified_workbench.html'
                if u.path == '/unified_workbench.js':
                    # Capture the real scheduled callback so the test need not wait 45s.
                    prefix = "const originalInterval=window.setInterval;window.setInterval=(fn,ms,...args)=>{if(ms===45000)window.testRefreshTick=fn;return originalInterval(fn,ms,...args);};\n"
                    body = (prefix + (UI / 'unified_workbench.js').read_text()).encode()
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/javascript')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                return super().do_GET()
            reads.append((u.path,q))
            data = {}
            if u.path == '/api/training/jobs':
                if q.get('device') == ['a100'] and q.get('benchmark') == ['b1k2026']:
                    data = {'jobs': [job, {**job, 'run': run.replace('train001', 'train003'),
                                          'formal_training_number': 3},
                                     {**job, 'run': run.replace('train001', 'train008'),
                                      'formal_training_number': 8, 'state': 'running', 'step': 314}]}
                    if state['append']:
                        data['jobs'][0] = {**job, 'output': base_path, 'max_steps': 6000, 'category': 'formal_training'}
                        data['jobs'].insert(0, append_job)  # phase may arrive before parent
                elif q.get('device') == ['a100'] and not q.get('benchmark'):
                    data = {'jobs': [dict(run='legacy-train', training_id='legacy-train',
                                         version='V_2_1', arm='baseline', train_number=4,
                                         status='complete')]}
                else:
                    data = {'jobs': []}
            elif u.path == '/api/training/detail':
                published = checkpoints if q.get('benchmark') == ['b1k2026'] else [{'path': '/legacy/step6000', 'step': 6000}]
                if q.get('run') == [append_run]:
                    published = [{'step': 12000, 'path': append_checkpoint}]
                data = {'job': append_job if q.get('run') == [append_run] else job, 'checkpoints': published,
                        'configuration': {'tasks': [40], 'optimizer_steps': 6000},
                        'analysis_report': {'text': '# fixture report', 'step': 6000, 'status': 'complete'}}
            elif u.path == '/api/launch/jobs':
                data = {'jobs': native if q.get('benchmark') == ['b1k2026'] else []}
            elif u.path == '/api/results':
                data = {'runs': [legacy]}
            elif u.path == '/api/benchmarks/jobs':
                data = {'jobs': [dict(id='libero-history', kind='libero_eval', state='complete',
                                      version='V_0_0', config={'suite': 'libero_spatial'})]}
            elif u.path == '/api/agent-experiments':
                data = {'experiments': []}
            elif u.path == '/api/engineering-catalog':
                data = {'jobs': [dict(eng_id=f'eng{n:03d}', tested_version='V0.0', status='complete',
                                     purpose='检查阶段评估能否正确录像、暂停和恢复') for n in range(1, 26)]}
            elif u.path == '/api/research-graph':
                data = graph
            elif u.path == '/api/checkpoint-notes':
                data = {'notes': notes, 'devices': {'a100': {'host': 'fixture-a100', 'label': 'A100'}}}
            self.reply(data)

        def do_POST(self):
            value = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            route = urlparse(self.path).path
            writes.append((route, value))
            if route == '/api/research-graph':
                if value['revision'] != graph['revision']:
                    return self.reply({'error': 'revision conflict'}, 409)
                graph.update(value)
                graph['revision'] += 1
                return self.reply(graph)
            if route == '/api/checkpoint-notes':
                notes[json.dumps([value['device'], value['checkpoint']], separators=(',', ':'))] = value
                return self.reply(value)
            if value.get('preview') and state['delay']:
                release.wait(10)
            if route == '/api/training/checkpoint-delete':
                if state['reject']:
                    return self.reply({'error': '该 checkpoint 正被推理服务使用'}, 409)
                if value.get('preview'):
                    children = [e for e in native if e['policy_identity']['checkpoint']==value['checkpoint']]
                    return self.reply({'expected_checkpoint': 'checkpoint-token', 'warning': 'fixture dependency check',
                        'include_evaluations': value.get('include_evaluations',False), 'expected_subtree':'subtree-token',
                        'evaluations':[{'folder':e['folder'],'task':e['task_id']} for e in children]})
                assert value['confirm'] is True and value['expected_checkpoint'] == 'checkpoint-token'
                if value.get('include_evaluations'):
                    assert value['expected_subtree']=='subtree-token' and value['permanent'] is True
                    native[:] = [e for e in native if e['policy_identity']['checkpoint']!=value['checkpoint']]
                checkpoints[:] = [c for c in checkpoints if c['path'] != value['checkpoint']]
                return self.reply({'status': 'deleted' if value['permanent'] else 'trashed', 'token': 'trash-token'})
            if route == '/api/registry/storage':
                assert value['host'] == 'A100' and value['token'] == 'trash-token'
                checkpoints.append({'step': 2000, 'path': value['path']})
                return self.reply({'status': 'restored'})
            if route == '/api/launch/delete':
                if value.get('benchmark') == 'b1k2026':
                    if value.get('preview'):
                        return self.reply({'expected_output': '/fixture/' + value['run'],
                                           'expected_cleanup_digest': 'eval-token'})
                    assert value['confirm'] is True and value['expected_cleanup_digest'] == 'eval-token'
                    native[:] = [e for e in native if e['folder'] != value['run']]
                else:
                    assert value == {'run': legacy['_folder']}, 'legacy preview must never be sent'
                return self.reply({'state': 'deleted', 'message': 'fixture evaluation deleted'})
            raise AssertionError(f'Unexpected write: {route}')

    http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{http.server_port}/workbench'
    with tempfile.TemporaryDirectory(prefix='experiment-browser-') as profile:
        firefox = subprocess.Popen(['/usr/bin/firefox', '--headless', '--no-remote', '--marionette',
                                    '--profile', profile], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    b = Browser()
                    break
                except OSError:
                    time.sleep(.1)
            b.command('WebDriver:NewSession', {'capabilities': {'alwaysMatch': {'acceptInsecureCerts': True}}})

            def js(code):
                return b.js(code)

            def wait():
                b.wait("return !document.getElementById('refresh').disabled && document.getElementById('source-state').textContent.includes('已同步')")

            def click(selector):
                js(f'document.querySelector({json.dumps(selector)}).click();return true')

            def pick(kind, title):
                code = f"[...document.querySelectorAll('#tree [data-kind={kind}]')].find(x=>x.querySelector('.tree-name').textContent==={json.dumps(title)})"
                for _ in range(4):
                    if js('return !!' + code):
                        break
                    js("document.querySelectorAll('#tree .tree-row').forEach(row=>{const node=row.querySelector('[data-kind]'),toggle=row.querySelector('[data-expand]');if(['research','family','version'].includes(node?.dataset.kind)&&toggle?.getAttribute('aria-expanded')==='false')toggle.click();});return true")
                b.wait('return !!' + code)
                js(code + '.click();return true')

            def graph_pick(kind, title):
                code = f"[...document.querySelectorAll('#lineage-graph [data-kind={kind}]')].find(x=>x.querySelector('b').textContent==={json.dumps(title)})"
                b.wait('return !!' + code)
                js(code + '.click();return true')

            def content():
                return js("return [...document.querySelectorAll('#content .folder-entry b')].map(x=>x.textContent)")

            def switch(benchmark):
                js(f"const el=document.getElementById('benchmark-choice');el.value={json.dumps(benchmark)};el.dispatchEvent(new Event('change'));return true")

            def screenshot(name):
                image = b.command('WebDriver:TakeScreenshot', {})['value']
                Path(f'/tmp/experiment-management-{name}.png').write_bytes(base64.b64decode(image))

            b.command('WebDriver:Navigate', {'url': base + '?benchmark=b1k2026'})
            wait()
            b.wait("return document.querySelector('.rg-save')?.textContent.includes('已同步')")
            assert js("return !!document.querySelector('.rg-canvas svg')")
            assert js("const svg=document.querySelector('.rg-canvas svg'),canvas=svg.parentElement;return Math.abs(svg.clientHeight-canvas.clientHeight)<=1 && Math.abs(svg.clientWidth-canvas.clientWidth)<=1"), 'the research SVG must fill its canvas before fitting the graph'
            js("document.querySelector('[data-rg-kind=version]').dispatchEvent(new MouseEvent('click',{bubbles:true}));return true")
            click('[data-edit=starter]')
            b.wait("return document.querySelectorAll('[data-rg-kind=topic]').length===3")
            js("document.querySelector('[data-rg-kind=topic]').dispatchEvent(new MouseEvent('click',{bubbles:true}));return true")
            click('[data-edit=add]')
            b.wait("return !!document.querySelector('[data-attach]')")
            js("const el=document.querySelector('[data-attach]');el.value=el.options[1].value;el.dispatchEvent(new Event('change'));return true")
            b.wait("return document.querySelector('.rg-save')?.textContent.includes('已保存')")
            assert len(graph['links']) == 2
            pick('train', 'train_001')
            b.wait("return !!document.querySelector('[data-action=training]')")
            assert js("return document.querySelector('[data-rg-kind=train][aria-pressed=true]')!==null")
            click('[data-depth="2"]')
            assert js("return [...document.querySelectorAll('.rg-running')].map(n=>n.querySelector('text').textContent).sort().join(',')==='eval_005,train_008'"), 'only running records should be highlighted'
            assert js("return getComputedStyle(document.querySelector('.rg-running .rg-box')).stroke==='rgb(22, 163, 74)'")
            js("document.querySelector('.rg-running').dispatchEvent(new MouseEvent('click',{bubbles:true}));return true")
            assert js("const n=document.querySelector('.rg-running[aria-pressed=true]');return !!n && getComputedStyle(n.querySelector('.rg-box')).strokeWidth==='1.75px'"), 'selection must preserve a subtle running highlight'
            assert js("return [...document.querySelectorAll('.rg-node .rg-box')].every(n=>getComputedStyle(n).vectorEffect==='none')"), 'node borders must scale with the graph'
            stroke_snapshot = """
                return [...document.querySelectorAll('.rg-world path,.rg-world rect,.rg-world circle')]
                    .filter(n=>!n.closest('defs') && getComputedStyle(n).stroke!=='none')
                    .map(n=>{const s=getComputedStyle(n),m=n.getScreenCTM();return {
                        kind:n.getAttribute('class')||n.tagName,
                        width:parseFloat(s.strokeWidth)*(s.vectorEffect==='non-scaling-stroke'?1:Math.hypot(m.a,m.b))
                    };});
            """
            before_zoom = js(stroke_snapshot)
            assert {'rg-wire', 'circle', 'path'}.issubset({n['kind'] for n in before_zoom}), 'exercise connections, expand controls and column guides'
            for action, ratio in (('minus', 1 / 1.2), ('plus', 1.2), ('wheel', 1.161834243)):
                if action == 'wheel':
                    js("const svg=document.querySelector('.rg-canvas svg'),r=svg.getBoundingClientRect();svg.dispatchEvent(new WheelEvent('wheel',{deltaY:-100,clientX:r.x+r.width/2,clientY:r.y+r.height/2,bubbles:true,cancelable:true}));return true")
                else:
                    click(f'[data-cmd={action}]')
                after_zoom = js(stroke_snapshot)
                assert len(after_zoom) == len(before_zoom)
                for before, after in zip(before_zoom, after_zoom):
                    assert abs(after['width'] / before['width'] - ratio) < .001, f"{action}: {before['kind']} must scale with the graph"
                before_zoom = after_zoom
            b.command('WebDriver:Navigate', {'url': base + '?benchmark=b1k2026'})
            wait()
            b.wait("return document.querySelectorAll('[data-rg-kind=topic]').length===3")
            print('PASS: research graph persistence, topic creation, experiment association and directory selection')
            pick('train', 'train_008')
            b.wait("return !!document.querySelector('[data-move-run]')")
            assert js("const box=document.getElementById('inspector'),label=box.querySelector('[data-move-run]').closest('section');return label.previousElementSibling?.classList.contains('identity')"), 'research membership must be visible above record details'
            js("window.prompt=()=> '抓袋专项训练';const el=document.querySelector('[data-move-run]');el.value='new:rg-v00-stage';el.dispatchEvent(new Event('change'));return true")
            b.wait("return document.querySelector('.rg-save')?.textContent.includes('已保存')")
            scheme = next(x for x in graph['items'] if x['title'] == '抓袋专项训练')
            assert scheme['parent'] == 'rg-v00-stage' and scheme['kind'] == 'scheme'
            link = next(x for x in graph['links'] if 'train008' in x['record'])
            assert link['scheme'] == scheme['id']
            assert js("return document.querySelector('[data-move-run]').value!=='' && document.querySelector('[data-move-run]').selectedOptions[0].textContent.includes('抓袋专项训练')")
            js("const el=document.querySelector('[data-move-run]');el.value='';el.dispatchEvent(new Event('change'));return true")
            b.wait("return document.querySelector('[data-move-run]')?.value==='' && document.querySelector('.rg-save')?.textContent.includes('已保存')")
            assert not any('train008' in x['record'] for x in graph['links'])
            js(f"const el=document.querySelector('[data-move-run]');el.value={json.dumps(scheme['id'])};el.dispatchEvent(new Event('change'));return true")
            b.wait("return document.querySelector('[data-move-run]')?.value!=='' && document.querySelector('.rg-save')?.textContent.includes('已保存')")
            b.command('WebDriver:Navigate', {'url': base + '?benchmark=b1k2026'})
            wait()
            pick('train', 'train_008')
            b.wait("return document.querySelector('[data-move-run]')?.selectedOptions[0].textContent.includes('抓袋专项训练')")
            assert not any(path in ('/api/training/start', '/api/training/stop', '/api/training/resume') for path, _ in writes)
            print('PASS: unassigned running training can create a scheme under an existing topic, move, unlink and retain membership after reload')
            js("const frame=document.createElement('iframe');frame.id='graph-responsive-frame';frame.src=location.href;frame.style='position:fixed;top:0;left:0;height:100vh;border:0;z-index:9999;background:white';document.body.append(frame);return true")
            b.wait("return document.getElementById('graph-responsive-frame').contentDocument?.querySelector('.rg-save')?.textContent.includes('已同步')")
            for width in (1440, 1024, 768, 390, 320):
                b.command('WebDriver:SetWindowRect', {'width': max(width, 480), 'height': 1000})
                js(f"document.getElementById('graph-responsive-frame').style.width='{width}px';return true")
                b.wait(f"const w=document.getElementById('graph-responsive-frame').contentWindow;return w.innerWidth==={width} && w.document.documentElement.scrollWidth<=w.innerWidth+2")
                for depth in (0, 1, 2):
                    js(f"document.getElementById('graph-responsive-frame').contentDocument.querySelector('[data-depth=\"{depth}\"]').click();return true")
                    assert js("const d=document.getElementById('graph-responsive-frame').contentDocument,svg=d.querySelector('.rg-canvas svg'),canvas=svg.parentElement;return Math.abs(svg.clientHeight-canvas.clientHeight)<=1 && Math.abs(svg.clientWidth-canvas.clientWidth)<=1"), f'graph canvas mismatch at {width}px, mode {depth}'
                if width == 1440:
                    assert js("const d=document.getElementById('graph-responsive-frame').contentDocument,world=d.querySelector('.rg-world').getBoundingClientRect(),canvas=d.querySelector('.rg-canvas').getBoundingClientRect();return world.width>canvas.width/2 || world.height>canvas.height/2"), 'full lineage must use the available canvas instead of shrinking into a thumbnail'
            js("document.getElementById('graph-responsive-frame').remove();return true")
            print('PASS: all three research graph modes fill the SVG canvas at five exact viewport widths')
            click('[data-experiment-kind=engineering]')
            click('[data-depth="1"]')
            assert js("return parseInt(document.querySelector('.rg-zoom span').textContent)>=65"), 'expanded engineering schemes must preserve a readable minimum zoom'
            click('[data-cmd=focus]')
            assert js("return parseInt(document.querySelector('.rg-zoom span').textContent)>=65"), 'focusing a large engineering branch must preserve readable zoom'
            assert js("return [...document.querySelectorAll('.rg-train')].every(n=>{const r=n.querySelector('.rg-box').getBBox();return [...n.querySelectorAll('text')].every(t=>{const b=t.getBBox();return b.x+b.width<=r.x+r.width+1;});})"), 'engineering purpose text must stay inside its node'
            assert js("return !document.querySelector('[data-rg-kind=research]') && !!document.querySelector('[data-rg-kind=engineering]')"), 'engineering category must isolate the graph'
            click('[data-experiment-kind=research]')
            assert js("return !!document.querySelector('[data-rg-kind=research]') && !document.querySelector('[data-rg-kind=engineering]')"), 'research category must isolate the graph'
            reads.clear()
            writes.clear()
            # Keep the existing exhaustive storage/ordinal regression checks on the diagnostic fallback.
            b.command('WebDriver:Navigate', {'url': base + '?benchmark=b1k2026&view=legacy'})
            wait()
            assert js("return !!document.getElementById('lineage-graph')"), 'the node graph must remain the primary view'
            b.wait("return document.querySelectorAll('.graph-wires .graph-edge').length>0")
            pick('train', 'train_001')
            b.wait("return document.querySelectorAll('#content .folder-entry[data-kind=checkpoint]').length===5")
            assert not any(route in ('/api/results','/api/agent-experiments','/api/benchmarks/jobs') for route,_ in reads), '2026 must not fetch unrelated benchmarks or documents'
            assert all(q.get('benchmark')==['b1k2026'] for route,q in reads if route in ('/api/training/jobs','/api/launch/jobs'))
            assert content() == ['step_001000', 'step_002000', 'step_004000', 'step_005000', 'step_006000']
            graph_pick('version', 'V_0_0')
            assert content() == ['train_001', 'train_003', 'train_008'], 'training gaps must be preserved'
            assert '训练次数' in js("return document.getElementById('inspector').textContent")
            graph_pick('family', 'V_0')
            assert content() == ['V_0_0']
            graph_pick('train', 'train_001')
            b.wait("return !!document.querySelector('[data-action=report]')")
            assert '6000' in js("return document.getElementById('inspector').textContent")
            pick('checkpoint', 'step_006000')
            assert content() == ['task_040'], 'evaluations must be nested under their actual task'
            b.wait("return !!document.querySelector('#experiment-checkpoint-note textarea:not(:disabled)')")
            js("const t=document.querySelector('#experiment-checkpoint-note textarea');t.value='shared checkpoint note';t.dispatchEvent(new Event('input',{bubbles:true}));return true")
            pick('train', 'train_001')
            pick('checkpoint', 'step_006000')
            assert js("return document.querySelector('#experiment-checkpoint-note textarea').value") == 'shared checkpoint note'
            click('#experiment-checkpoint-note button')
            b.wait("return document.querySelector('#experiment-checkpoint-note [role=status]').textContent.includes('已保存')")
            assert writes[-1][1]['checkpoint'] == checkpoints[0]['path']
            assert js("return document.querySelector('[data-action=delete]').disabled") is True
            assert '仍在运行' in js("return document.getElementById('inspector').textContent")
            screenshot('checkpoint')
            graph_pick('task', 'task_040')
            assert content() == ['eval_001', 'eval_003', 'eval_005', 'eval_007'], 'all evaluations in canonical order'
            graph_pick('eval', 'eval_005')
            assert js("return document.querySelector('[data-action=delete]').disabled") is True
            pick('eval', 'eval_001')
            assert '平均累计任务进度未记录' in js("return document.getElementById('inspector').textContent")
            pick('eval', 'eval_007')
            assert '平均累计任务进度0.0%' in js("return document.getElementById('inspector').textContent")
            pick('eval', 'eval_003')
            b.wait("return !document.querySelector('[data-action=delete]').disabled")
            assert 'eval003' in js("return document.getElementById('inspector').textContent")
            assert js("return document.querySelectorAll('#inspector [data-action=training]').length") == 0
            assert js("return document.querySelectorAll('#inspector .technical-record:not([open])').length") == 1
            assert '权重校验值' not in js("return document.getElementById('inspector').innerText")
            assert '原始编号' not in js("return document.getElementById('inspector').innerText")
            assert js("return document.querySelector('#lineage-graph .active').dataset.kind") == 'eval'
            assert '平均累计任务进度50.0%' in js("return document.getElementById('inspector').textContent")
            screenshot('evaluation')
            click('[data-action=delete]')
            b.wait("return !document.getElementById('delete-confirm').disabled")
            assert writes[-1][1]['preview'] is True
            assert writes[-1][1]['run'].endswith('/eval003')
            read_count = len(reads)
            js('window.testRefreshTick();return true')
            assert js("return document.getElementById('delete-dialog').open && !document.getElementById('delete-confirm').disabled")
            assert len(reads) == read_count, 'automatic refresh must defer while deletion is being confirmed'
            click('#delete-confirm')
            b.wait("return !document.getElementById('delete-dialog').open")
            wait()
            assert content() == ['eval_001', 'eval_005', 'eval_007'], 'deletion must not renumber evaluations'
            assert writes[-1][1]['expected_cleanup_digest'] == 'eval-token'

            pick('train', 'train_001')
            pick('checkpoint', 'step_002000')
            b.wait("return !document.querySelector('[data-action=delete]').disabled")
            state['reject'] = True
            click('[data-action=delete]')
            b.wait("return document.getElementById('delete-error').textContent.includes('推理服务')")
            assert js("return document.getElementById('delete-confirm').disabled") is True
            click('#delete-close')
            state['reject'] = False
            click('[data-action=delete]')
            b.wait("return !document.getElementById('delete-confirm').disabled")
            click('#delete-confirm')
            b.wait("return !document.getElementById('delete-dialog').open")
            wait()
            assert writes[-1][1]['checkpoint'].endswith('/step002000/checkpoint')
            assert writes[-1][1]['permanent'] is False
            assert 'step_002000' not in content()
            click('#undo-checkpoint')
            b.wait("return document.getElementById('undo-checkpoint').hidden")
            wait()
            assert 'step_002000' in content()

            pick('checkpoint', 'step_005000')
            click('[data-action=delete]')
            b.wait("return !document.getElementById('delete-confirm').disabled")
            js("const el=document.getElementById('delete-permanent');el.checked=true;el.dispatchEvent(new Event('change'));return true")
            assert js("return document.getElementById('delete-confirm').textContent") == '永久删除此权重'
            click('#delete-confirm')
            b.wait("return !document.getElementById('delete-dialog').open")
            wait()
            assert writes[-1][1]['permanent'] is True
            assert 'step_005000' not in content() and 'step_004000' in content()

            # A late preview cannot reopen or enable a confirmation after a scope change.
            pick('checkpoint', 'step_004000')
            state['delay'] = True
            count = len(writes)
            click('[data-action=delete]')
            b.wait("return document.getElementById('delete-dialog').open")
            for _ in range(50):
                if len(writes) > count:
                    break
                time.sleep(.02)
            switch('libero')
            release.set()
            state['delay'] = False
            b.wait("return !document.getElementById('delete-dialog').open")
            assert js("return document.getElementById('delete-confirm').disabled") is True
            assert 'b1k2026__' not in js("return document.getElementById('tree').textContent")
            # Finished descendants can be removed together; the default preview
            # lists the entire set and binds the confirmation to that exact set.
            next(e for e in native if e['id']=='evaluation-5')['state']='paused'
            switch('b1k2026')
            click('#refresh');wait()
            pick('train','train_001')
            pick('checkpoint','step_006000')
            b.wait("return !document.querySelector('[data-action=delete]').disabled")
            click('[data-action=delete]')
            b.wait("return !document.getElementById('delete-confirm').disabled")
            assert js("return document.getElementById('delete-children').checked") is True
            assert js("return document.getElementById('delete-permanent').checked") is True
            assert '3 次评估' in js("return document.getElementById('delete-targets').textContent")
            assert 'eval_001' in js("return document.getElementById('delete-targets').textContent")
            screenshot('subtree-delete')
            assert writes[-1][1]['include_evaluations'] is True
            click('#delete-confirm')
            b.wait("return !document.getElementById('delete-dialog').open");wait()
            assert writes[-1][1]['expected_subtree']=='subtree-token'
            assert not native and 'step_006000' not in content()
            switch('b1k')
            b.wait("return document.querySelector('#tree [data-kind=train]')!==null")
            pick('train', 'train_004')
            pick('checkpoint', 'step_006000')
            pick('task', 'task_040')
            pick('eval', 'history-no-sequence')
            count = len(writes)
            click('[data-action=delete]')
            b.wait("return !document.getElementById('delete-confirm').disabled")
            assert len(writes) == count, 'opening legacy confirmation must be read-only'
            click('#delete-confirm')
            b.wait("return !document.getElementById('delete-dialog').open")
            wait()
            assert writes[-1][1] == {'run': legacy['_folder']}
            switch('b1k2026')
            pick('version', 'V_0_0')
            # Firefox's outer window has a minimum width. A real iframe viewport
            # exercises 390/320 CSS pixels without misreporting a 480px window.
            js("const frame=document.createElement('iframe');frame.id='responsive-frame';frame.src=location.href;frame.style='position:fixed;top:0;left:0;height:100vh;border:0;z-index:9999;background:white';document.body.append(frame);return true")
            b.wait("return !!document.getElementById('responsive-frame').contentDocument?.querySelector('.folder-entry')")
            for width in (1440, 1024, 768, 390, 320):
                b.command('WebDriver:SetWindowRect', {'width': max(width, 480), 'height': 1000})
                js(f"document.getElementById('responsive-frame').style.width='{width}px';return true")
                b.wait(f"const w=document.getElementById('responsive-frame').contentWindow;return w.innerWidth==={width} && w.document.documentElement.scrollWidth<=w.innerWidth+2")
                if width in (1440, 390):
                    element = b.command('WebDriver:FindElement', {'using': 'css selector', 'value': '#responsive-frame'})['value']
                    image = b.command('WebDriver:TakeScreenshot', {'id': next(iter(element.values()))})['value']
                    Path(f'/tmp/experiment-management-{width}.png').write_bytes(base64.b64decode(image))
            print('PASS: primary node graph/edges, graph selection/details/actions, hierarchy, complete lists, stable ordinals, shared notes, delete protection/undo, stale preview, three benchmarks, five exact viewport widths')
            js("document.getElementById('responsive-frame').remove();return true")
            b.command('WebDriver:Navigate', {'url': base + '?benchmark=b1k2026'})
            wait()
            b.wait("return document.querySelector('.rg-save')?.textContent.includes('已同步')")
            pick('train', 'train_001')
            count = len(writes)
            state['append'] = True
            native.append({**legacy, 'id': 'append-eval', 'version': 'V_0_0', 'state': 'complete',
                           'kind': 'b1k2026_websocket', 'task_id': 'make_microwave_popcorn',
                           'folder': append_path + '/step012000/eval/task040/eval009',
                           'policy_identity': {'checkpoint': append_checkpoint,
                                               'training_identity': {'run_id': run, 'optimizer_step': 12000, 'complete': True}}})
            js("window.testRefreshTick();return true")
            wait()
            click('[data-depth="2"]')
            root_id = json.dumps(['train','a100',run,'baseline'], separators=(',', ':'))
            phase_id = json.dumps(['train','a100',append_run,'baseline'], separators=(',', ':'))
            phase_node = f"[...document.querySelectorAll('[data-rg-node]')].find(n=>n.dataset.rgNode==={json.dumps(phase_id)})"
            b.wait('return !!' + phase_node)
            assert js('return ' + phase_node + '.dataset.rgParent') == root_id
            js(phase_node + '.dispatchEvent(new MouseEvent("click",{bubbles:true}));return true')
            b.wait("return document.getElementById('inspector').textContent.includes('6000 → 12000')")
            assert js("return document.getElementById('inspector').textContent.includes('继承原训练的研究归属')")
            assert js("return !document.querySelector('[data-move-run]')")
            weight_id = json.dumps(['checkpoint',phase_id,append_checkpoint], separators=(',', ':'))
            weight_node = f"[...document.querySelectorAll('[data-rg-node]')].find(n=>n.dataset.rgNode==={json.dumps(weight_id)})"
            b.wait('return !!' + weight_node)
            js(weight_node + '.dispatchEvent(new MouseEvent("click",{bubbles:true}));return true')
            b.wait("return !!document.querySelector('[data-action=evaluate]')")
            assert js("return document.getElementById('crumb').textContent.includes('train_001') && document.getElementById('crumb').textContent.includes('续训 001')")
            assert js("return [...document.querySelectorAll('[data-rg-kind=eval]')].some(n=>n.dataset.rgNode.includes('append-eval'))")
            assert len(writes) == count, 'automatic lineage must not mutate graph or training records'
            print('PASS: additive phase auto-attaches to original training and retains its own checkpoint/evaluation identity')
        finally:
            release.set()
            firefox.terminate()
            firefox.wait(timeout=20)
            http.shutdown()


if __name__ == '__main__':
    main()
