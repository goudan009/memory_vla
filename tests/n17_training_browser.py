"""Real shared training page, isolated HTTP fixtures; no GPU or live writes."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'evaluation/scripts'), str(ROOT/'train')]
from workbench.api import server
from inference_evaluation_browser import Browser as SharedBrowser


class Browser(SharedBrowser):
    def read(self):
        size = b''
        while not size.endswith(b':'):
            chunk = self.socket.recv(1)
            if not chunk: raise EOFError('Firefox disconnected')
            size += chunk
        body = b''
        while len(body) < int(size[:-1]):
            chunk = self.socket.recv(int(size[:-1])-len(body))
            if not chunk: raise EOFError('Firefox disconnected during reply')
            body += chunk
        return json.loads(body)


def main():
    template = json.loads((ROOT/'configs/b1k2026_task40_two_gpu.example.json').read_text())
    for key in ('device', 'agent_plan'): template.pop(key)
    run = 'b1k2026__v0__v00__train003'
    template.update(run_id=run+'__preflight001', gpus=[2,3], microbatch=8)
    train = dict(run='b1k2026__v0__v00__train002', benchmark='b1k2026', arm='baseline',
        version='V_0_0', state='paused', step=2000, max_steps=6000, gpus=[0,1,2,3],
        category='formal_training', checkpoint_interval=2000,
        resume=dict(available=True, step=2000, checkpoint='/fixture/checkpoint',
            gpus=[0,1,2,3],seed=42,
            default_steps=6000, min_steps=6000, step_interval=1, budget_editable=False,
            enqueue_editable=True, default_enqueue=True, share_editable=False))
    options = dict(request_template=template, datasets=[dict(task=40, task_name='Task40', ready=True)],
        gpus=[dict(index=i, name='A100', total_mb=81920, used_mb=50000) for i in range(4)],
        checkpoints=[dict(path=template['base_checkpoint'], label='Generic N1.7', role='generic')],
        model_versions={'V_0_0':dict(backend='b1k2026', description='N1.7')},
        registered_model_versions={'V_0_0':dict(backend='b1k2026')},
        queue_capabilities=dict(enqueue=True, resume=True, cancel=True), training_reservations=[],
        sync=dict(enabled=False, state='synced', digest='fixture', file_count=1))
    writes = []
    graph=dict(revision=0,items=[dict(id='acceptance-scheme',kind='scheme',scope='b1k2026')],links=[],styles=[])
    conflict=[True]
    class Handler(server.Handler):
        root = ROOT/'evaluation'
        def log_message(self, *args): pass
        def do_GET(self):
            route = urlparse(self.path).path
            if not route.startswith('/api/'): return super().do_GET()
            data = {}
            if route == '/api/services': data = {k:dict(ok=True,gpus=[],processes=[]) for k in ('local','remote','a6000')}
            elif route == '/api/research-graph': data = graph
            elif route == '/api/training/options': data = options
            elif route == '/api/training/jobs': data = {'jobs':[train]}
            elif route == '/api/training/detail': data = dict(job=train, configuration={'request':template}, metrics=[], checkpoints=[])
            elif route.endswith('/jobs'): data = {'jobs':[]}
            elif route == '/api/results': data = {'runs':[]}
            elif route == '/api/checkpoint-notes': data = {'notes':{},'devices':{}}
            elif route == '/api/benchmarks/options': data = {'suites':[],'gpus':[]}
            elif route == '/api/launch/options': data = {'ready':False,'tasks':[],'gpus':[],'model_versions':{}}
            elif route == '/api/preview': data = {'supported':False,'environments':[]}
            elif route == '/api/b1k2026/stages/options': data = {'available':False}
            self._json(data)
        def do_POST(self):
            route = urlparse(self.path).path
            value = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            writes.append((route, value))
            if route == '/api/research-graph':
                if conflict.pop() if conflict else False:
                    graph['revision']+=1
                    graph['styles'].append(dict(scope='b1k2026',record='unrelated',note='another session'))
                    return self._json({'error':'revision conflict'},409)
                assert value['revision']==graph['revision']
                graph.update(value);graph['revision']+=1
                return self._json(graph)
            if route == '/api/training/cancel':
                train.update(state='cancelled', can_cancel=False)
                train['resume']['queue_restart'] = True
            self._json(dict(run_id=value.get('run_id'), batch={'effective':64}, state='queued',
                configuration={'optimizer_steps':15000}, job_id=train['run']+'__append001',
                resume_step=2000, steps=6000, affected_runs=[train['run']]))
    http = server.ThreadingHTTPServer(('127.0.0.1',0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True); thread.start()
    with tempfile.TemporaryDirectory(prefix='n17-training-browser-') as profile:
        firefox = subprocess.Popen(['/usr/bin/firefox','--headless','--no-remote','--marionette','--profile',profile],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try: browser=Browser(); break
                except OSError: time.sleep(.1)
            else: raise RuntimeError('Firefox did not start')
            browser.command('WebDriver:NewSession',{'capabilities':{}})
            browser.command('WebDriver:Navigate',{'url':f'http://127.0.0.1:{http.server_port}/?benchmark=b1k2026&page=training'})
            browser.wait("return !!document.querySelector('#train-new')&&!$('train-new').disabled")
            browser.js("window.opened=false;window.workbenchNavigation.select({type:'new',page:'training',benchmark:'b1k2026',research_scheme:'acceptance-scheme'}).finally(()=>opened=true)")
            browser.wait('return window.opened')
            browser.js("""
                if($('train-enqueue').disabled||$('train-enqueue').closest('label').hidden)throw Error('Queue hidden');
                if(!$('train-share').disabled)throw Error('Unsupported GPU sharing leaked');
                $('train-enqueue').checked=true;$('train-enqueue').dispatchEvent(new Event('change',{bubbles:true}));
                $('train-notes').value='N1.7 queue fixture';
                if($('train-observation-stride').value!=='1')throw Error('Stride default changed');
                $('train-observation-stride').value='8';
                $('train-microbatch').value='16';$('train-native-accum').value='2';
                for(const id of ['train-observation-stride','train-microbatch','train-native-accum'])$(id).dispatchEvent(new Event('input',{bubbles:true}));
                for(let i=0;i<3;i++)$('train-next').click();
                $('train-check').click();
            """)
            browser.wait("return !$('train-preview-result').hidden")
            first=writes[-1][1]
            assert writes[-1][0]=='/api/training/preview'
            assert first['run_id']==run+'__preflight001' and first['enqueue'] and first['auto_resume_preflight']
            assert first['pause_after_steps']==50 and first['stop_after_steps']==100
            assert first['finetune']['max_steps']==6000 and first['gpus']==[2,3]
            assert first['observation_stride']==8 and first['sampling_phase']==0
            assert first['microbatch']==16 and first['finetune']['gradient_accumulation_steps']==2
            assert first['finetune']['global_batch_size']==32
            assert not {'test_id','experiment_id','share_existing'} & first.keys()
            options['training_reservations']=[dict(run_id=run,preflight_run_id=run+'__preflight001',state='queued',request=first)]
            browser.js("$('train-refresh').click();")
            browser.wait("return $('train-n17-reservation').options.length===2")
            browser.js("$('train-n17-reservation').selectedIndex=1;$('train-n17-reservation').dispatchEvent(new Event('input',{bubbles:true}));")
            browser.wait("return !$('train-native-phase').querySelector('option[value=formal]').disabled")
            browser.js("""
                if($('train-observation-stride').value!=='8'||$('train-microbatch').value!=='16'||$('train-native-accum').value!=='2')throw Error('Editable recipe reset on refresh');
                $('train-native-phase').value='formal';$('train-native-phase').dispatchEvent(new Event('input',{bubbles:true}));$('train-native-phase').dispatchEvent(new Event('change',{bubbles:true}));
                if(!$('train-plan').hidden)throw Error('Stale preflight survived edit');
                $('train-check').click();
            """)
            browser.wait("return !$('train-preview-result').hidden")
            formal=writes[-1][1]
            assert formal['run_id']==run and formal['formal_training_number']==3
            assert formal['accept_preflight']==run+'__preflight001' and formal['cleanup_preflight']
            assert not {'pause_after_steps','stop_after_steps','auto_resume_preflight'} & formal.keys()
            print('PASS: engineering/formal queue previews', flush=True)
            browser.js("$('train-submit').click()")
            browser.wait("return $('train-action-dialog').open")
            browser.js("$('train-action-confirm').click()")
            try:
                browser.wait("return $('train-message').textContent.includes('归属已保存并核对')")
            except AssertionError:
                print(browser.js("return {message:$('train-message').textContent,disabled:$('train-submit').disabled,invalid:[...$('train-form').querySelectorAll(':invalid')].map(n=>({id:n.id,message:n.validationMessage}))}"), [p for p,_ in writes], graph,flush=True)
                raise
            assert graph['links']==[dict(scope='b1k2026',record=json.dumps(['train','a100',run,'baseline'],separators=(',',':')),scheme='acceptance-scheme')]
            assert graph['styles'][0]['note']=='another session'
            assert sum(p=='/api/training/start' for p,_ in writes)==1
            print('PASS: scheme handoff binds exact submitted identity; graph conflict preserves concurrent edits',flush=True)
            browser.js("window.confirm=()=>true;window.trainingDashboard.selectRun({device:'a100',run:'"+train['run']+"',arm:'baseline'}).then(()=>window.fixtureDetailReady=true).catch(e=>window.fixtureDetailError=String(e));")
            browser.wait("if(window.fixtureDetailError)throw Error(window.fixtureDetailError);return window.fixtureDetailReady===true")
            print('PASS: training detail selected', flush=True)
            browser.js("""
                $('train-resume-open').click();
                if($('train-resume-enqueue-field').hidden||!$('train-resume-enqueue').checked)throw Error('Resume queue unavailable '+JSON.stringify({hidden:$('train-resume-enqueue-field').hidden,checked:$('train-resume-enqueue').checked,key:$('train-resume-panel').dataset.key,message:$('train-message').textContent}));
                $('train-resume-panel').requestSubmit();
            """)
            browser.wait("return $('train-resume-panel').hidden")
            resumes=[v for p,v in writes if p=='/api/training/resume']
            assert len(resumes)==2 and resumes[0]['preview'] and resumes[1]['enqueue']
            assert resumes[1]['run']==train['run'] and 'share_existing' not in resumes[1]
            train.update(state='queued',can_cancel=True,queue={'affected_runs':[train['run']]})
            browser.js("$('train-refresh').click();")
            browser.wait("return !$('train-cancel-top').hidden")
            browser.js("$('train-cancel-top').click();")
            browser.wait("return $('train-action-dialog').open")
            browser.js("$('train-action-confirm').click();")
            browser.wait("return $('train-message').textContent.includes('已取消排队')")
            assert writes[-1][0]=='/api/training/cancel'
            train.update(state='complete',step=6000,additional_training=dict(available=True,
                checkpoint='/fixture/step006000/checkpoint',parent_step=6000,default_additional_steps=9000,
                gpus=[0,1],gpu_selection='phase-topology',world_sizes=[1,2,4],batch_editable=True,
                batch=dict(world_size=2,microbatch=8,accumulation=4,effective=64),checkpoint_interval=2000,
                checkpoint_policies=['interval','steps']))
            browser.js("$('train-refresh').click();")
            browser.wait("return !$('train-additional-open').hidden")
            browser.js("""
                $('train-additional-open').click();
                if($('train-config').hidden||!$('train-form').hidden||$('train-additional-panel').parentElement!==$('train-config'))throw Error('Additive did not use training configuration area');
                if($('train-additional-steps').value!=='9000'||$('train-additional-lr').value||$('train-additional-scheduler').value||$('train-additional-warmup').value)throw Error('Continuation research choices guessed');
            """)
            for width in (1440,1024,768,390,320):
                browser.command('WebDriver:SetWindowRect',{'width':width,'height':1050})
                browser.js("""
                    if(document.documentElement.scrollWidth>innerWidth+1)throw Error('Additive panel horizontal overflow at '+innerWidth);
                    for(const node of $('train-additional-panel').querySelectorAll('input,select')){
                        if(!node.getClientRects().length)continue;
                        const rect=node.getBoundingClientRect();
                        if(rect.width<=0||rect.right>innerWidth+1)throw Error('Additive control outside viewport: '+node.id);
                    }
                """)
            browser.command('WebDriver:SetWindowRect',{'width':1440,'height':1050})
            browser.js("""
                $('train-additional-lr').value='0.00001';$('train-additional-scheduler').value='constant';$('train-additional-warmup').value='0';
                const ranks=$('train-additional-gpus').querySelectorAll('select');
                if(ranks.length!==2||ranks[0].value!=='0'||ranks[1].value!=='1')throw Error('Rank GPU mapping not inherited');
                $('train-additional-card-count').value='1';$('train-additional-card-count').dispatchEvent(new Event('change'));
                if($('train-additional-gpus').querySelectorAll('select').length!==1)throw Error('Single GPU unavailable');
                $('train-additional-card-count').value='4';$('train-additional-card-count').dispatchEvent(new Event('change'));
                if($('train-additional-gpus').querySelectorAll('select').length!==4)throw Error('Four GPUs unavailable');
                $('train-additional-microbatch').value='4';$('train-additional-accumulation').value='4';
                $('train-additional-microbatch').dispatchEvent(new Event('input'));
                if(!$('train-additional-batch-equation').textContent.includes('= 64'))throw Error('Wrong effective batch');
                $('train-additional-save-mode').value='steps';$('train-additional-save-mode').dispatchEvent(new Event('change'));
                $('train-additional-save-steps').value='8000, 10000, 14000';
                $('train-additional-panel').requestSubmit();
            """)
            browser.wait("return !$('train-additional-start').disabled")
            additional=[v for p,v in writes if p=='/api/training/resume' and v.get('mode')=='additional']
            assert len(additional)==1 and additional[0]['preview']
            browser.js("$('train-additional-start').click();")
            browser.wait("return $('train-additional-panel').hidden&&!$('train-additional-open').disabled")
            additional=[v for p,v in writes if p=='/api/training/resume' and v.get('mode')=='additional']
            assert len(additional)==2 and additional[0]['preview']
            assert additional[0]['additional_steps']==9000 and additional[0]['learning_rate']==1e-5
            assert additional[0]['expected_checkpoint']=='/fixture/step006000/checkpoint'
            assert additional[0]['gpus']==[0,1,2,3]
            assert additional[0]['microbatch']==4 and additional[0]['gradient_accumulation_steps']==4
            assert additional[0]['effective_batch']==64
            assert additional[0]['checkpoint_steps']==[8000,10000,14000]
            assert 'checkpoint_interval' not in additional[0]
            browser.js("if($('train-action-dialog').open)throw Error('Unexpected extra confirmation');")
            assert len(additional)==2 and 'preview' not in additional[1]
            assert {k:v for k,v in additional[0].items() if k!='preview'}==additional[1]
            print('PASS: stride/hardware survive refresh; separate additive check and start (mocked)',flush=True)
            before=len(writes)
            browser.js("""
                $('train-additional-open').click();
                $('train-additional-lr').value='0.00001';$('train-additional-scheduler').value='constant';$('train-additional-warmup').value='0';
                const ranks=$('train-additional-gpus').querySelectorAll('select');ranks[1].value=ranks[0].value;
                $('train-additional-panel').requestSubmit();
                if(!$('train-additional-message').textContent.includes('不同'))throw Error('Duplicate GPU accepted');
                ranks[1].value='1';
                $('train-additional-save-mode').value='steps';$('train-additional-save-mode').dispatchEvent(new Event('change'));
                $('train-additional-save-steps').value='6000';$('train-additional-panel').requestSubmit();
                if(!$('train-additional-message').textContent.includes('累计整数步'))throw Error('Parent step accepted as new save');
            """)
            assert len(writes)==before
            browser.js("""
                $('train-additional-save-mode').value='interval';$('train-additional-save-mode').dispatchEvent(new Event('change'));
                $('train-additional-save-interval').value='500';$('train-additional-panel').requestSubmit();
            """)
            browser.wait("return !$('train-additional-start').disabled")
            assert len(writes)==before+1
            browser.js("$('train-additional-start').click();")
            browser.wait("return $('train-additional-panel').hidden&&!$('train-additional-open').disabled")
            assert writes[-1][1]['checkpoint_interval']==500 and 'checkpoint_steps' not in writes[-1][1]
            assert len(writes)==before+2
            browser.js("""
                const originalFetch=window.fetch;
                window.fetch=async(url,options)=>{
                    const response=await originalFetch(url,options);
                    if(options?.body){const request=JSON.parse(options.body);if(request.mode==='additional'&&request.preview)await new Promise(resolve=>window.releaseAdditionalPreview=resolve);}
                    return response;
                };
                $('train-additional-open').click();$('train-additional-lr').value='0.00001';$('train-additional-scheduler').value='constant';$('train-additional-warmup').value='0';
                $('train-additional-panel').requestSubmit();
            """)
            browser.wait("return typeof window.releaseAdditionalPreview==='function'")
            browser.js("$('benchmark-choice').value='b1k';$('benchmark-choice').dispatchEvent(new Event('change'));releaseAdditionalPreview();")
            browser.wait("return $('train-additional-panel').getAttribute('aria-busy')!=='true'&&$('benchmark-choice').value==='b1k'")
            assert len(writes)==before+3, 'scope switch must not submit an additive phase'
            browser.js("$('benchmark-choice').value='b1k2026';$('benchmark-choice').dispatchEvent(new Event('change'));")
            browser.wait("return !$('train-additional-open').hidden")
            browser.js("if(!$('train-additional-panel').hidden)throw Error('Old additive draft survived scope switch');")
            browser.js("window.fixtureDetailReady=false;window.trainingDashboard.selectRun({device:'a100',run:'"+train['run']+"',arm:'baseline'}).then(()=>window.fixtureDetailReady=true).catch(e=>window.fixtureDetailError=String(e));")
            browser.wait("if(window.fixtureDetailError)throw Error(window.fixtureDetailError);return window.fixtureDetailReady===true")
            browser.js("if($('train-resume-open').disabled)throw Error('Cancelled queue cannot be recovered');")
            assert all(p in ('/api/training/preview','/api/training/start','/api/research-graph','/api/training/resume','/api/training/cancel') for p,_ in writes)
            print('PASS: shared N1.7 queue preview, canonical identity, strict 50/100 preflight, pending formal dependency, resume preview/queue, cancellation; all writes intercepted.')
        finally:
            firefox.terminate();firefox.wait(timeout=15)
            http.shutdown();http.server_close();thread.join(3)


if __name__=='__main__': main()
