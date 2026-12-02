"""Read-only Firefox check of the launch UI, with service fixtures and mocked writes.

Run: python3 tests/inference_evaluation_browser.py [http://127.0.0.1:8765]
Uses the system Firefox and Python standard library; never starts a GPU job.
"""
import base64
import json
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path


class Browser:
    def __init__(self):
        self.socket = socket.create_connection(('127.0.0.1', 2828), timeout=20)
        self.sequence = 0
        self.read()

    def read(self):
        size = b''
        while not size.endswith(b':'):
            size += self.socket.recv(1)
        body = b''
        while len(body) < int(size[:-1]):
            body += self.socket.recv(int(size[:-1]) - len(body))
        return json.loads(body)

    def command(self, name, params=None):
        self.sequence += 1
        body = json.dumps([0, self.sequence, name, params or {}]).encode()
        self.socket.sendall(str(len(body)).encode() + b':' + body)
        reply = self.read()
        if reply[2]:
            raise RuntimeError(reply[2])
        return reply[3]

    def js(self, script):
        result = self.command('WebDriver:ExecuteScript', {
            'script': """const node=document.createElement('script');
              node.textContent="try { document.documentElement.dataset.checkResult=JSON.stringify({value:(()=>{"+arguments[0]+"})()}); } catch(e) { document.documentElement.dataset.checkResult=JSON.stringify({error:String(e)+' '+e.stack}); }";
              document.documentElement.appendChild(node);node.remove();
              return JSON.parse(document.documentElement.dataset.checkResult);""",
            'args': [script], 'newSandbox': False, 'sandbox': None})['value']
        if 'error' in result:
            raise AssertionError(result['error'])
        return result.get('value')

    def wait(self, script):
        for _ in range(100):
            if self.js(script):
                return
            time.sleep(.1)
        raise AssertionError('Timed out: ' + script)


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8765'
    with tempfile.TemporaryDirectory(prefix='inference-evaluation-browser-') as profile:
        process = subprocess.Popen(['/usr/bin/firefox', '--headless', '--no-remote',
            '--marionette', '--profile', profile, '--width', '1440', '--height', '1100'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    browser = Browser()
                    break
                except OSError:
                    time.sleep(.1)
            else:
                raise RuntimeError('Firefox did not start')
            browser.command('WebDriver:NewSession', {'capabilities': {}})
            browser.command('WebDriver:Navigate', {'url': base + '/?page=launch&benchmark=b1k2026'})
            browser.wait("return typeof allInferenceJobs!=='undefined' && launchOptions && window.workbenchBenchmarks && !inferenceOverviewBusy && !inferenceLoading && !launchOverviewBusy")
            browser.js("""
              const root=document.documentElement;
              const tokens={'--wb-accent':'rgb(18, 52, 86)','--wb-muted':'rgb(91, 82, 73)','--wb-border':'rgb(201, 193, 185)'};
              try{
                for(const [name,value] of Object.entries(tokens))root.style.setProperty(name,value);
                if(getComputedStyle($('launch-new-tab')).color!==tokens['--wb-accent'])throw Error('Launch action overrides the shared accent');
                if(getComputedStyle($('launch-eval-device-fixed')).color!==tokens['--wb-muted'])throw Error('Launch labels override the shared muted color');
                if(getComputedStyle(document.querySelector('.launch-sidebar')).borderRightColor!==tokens['--wb-border'])throw Error('Launch sidebar overrides the shared border');
              }finally{for(const name of Object.keys(tokens))root.style.removeProperty(name);}
            """)
            browser.js("""
              window.fixturePolicy={_device:'a100',pid:101,start_ticks:1,state:'ready',host:'policy.test',port:8033,
                benchmark:'b1k2026',version:'V_0_0',method:'self_trained',task_name:'make_microwave_popcorn',
                checkpoint:'/fixture/train001/step006000/checkpoint',checkpoint_sha256:'fixture-hash',gpu_index:0,
                label:'训练01 · Step 6000',language:{mode:'task_description'},
                serve_spec:{training_identity:{tasks:[40],language_mode:'task_description',run_id:'fixture'}}};
              window.fixtureServices=[fixturePolicy];window.fixtureWrites=[];
              const originalFetch=window.fetch;
              const json=data=>new Response(JSON.stringify(data),{headers:{'Content-Type':'application/json'}});
              window.fetch=async(url,options={})=>{
                const u=new URL(url,location.href);
                if(options.method && options.method!=='GET'){
                  fixtureWrites.push({path:u.pathname,body:JSON.parse(options.body)});
                  return json({ready:true,command:'fixture preview',plan:{kind:'b1k2026_websocket',output:'/fixture',rollouts:1}});
                }
                if(u.pathname==='/api/inference/jobs')return json({jobs:u.searchParams.get('device')==='a100'&&u.searchParams.get('benchmark')==='b1k2026'?fixtureServices:[]});
                if(u.pathname==='/api/inference/options')return json({host:'policy.test',gpus:[{index:0,used_mb:0,total_mb:81920}],
                  checkpoints:[{path:fixturePolicy.checkpoint,label:fixturePolicy.label,version:'V_0_0',method:'self_trained',tasks:[40],model_role:'self_trained'}],
                  sources:['/fixture/source'],source_dir:'/fixture/source',python_path:'/fixture/python'});
                if(u.pathname==='/api/launch/jobs')return json({jobs:
                  window.benchmarkWorkbench?.current()==='b1k2026'&&window.fixtureResumeRecord?[fixtureResumeRecord._raw]:[]});
                if(u.pathname==='/api/launch/options')return json({ready:true,
                  tasks:[{id:21,name:'collecting_childrens_toys'},{id:40,name:'make_microwave_popcorn'}],
                  gpus:[{index:0,name:'Fixture GPU',total_mb:48000,used_mb:8000}],
                  versions:{V_0_0:['self_trained'],V_1:['baseline']},model_versions:{}});
                // This fixture exercises full-task service selection. Stage
                // selection has its own browser suite; do not fetch live data.
                if(u.pathname==='/api/b1k2026/stages/options')return json({available:false});
                if(u.pathname==='/api/benchmarks/jobs')return json({jobs:[]});
                if(u.pathname==='/api/benchmarks/options')return json({gpus:[{index:0,free_mb:40000,total_mb:48000,used_mb:8000}],
                  catalog:[{id:'libero_eval',available:true}],suites:[{id:'libero_spatial',title:'Spatial',tasks:[{id:0,name:'pick bowl'}]}],
                  libero:{datasets:[],checkpoints:[{path:'/fixture/libero/checkpoint',label:'LIBERO fixture',suite:'libero_spatial',tasks:[0]}],horizons:{libero_spatial:220}}});
                return originalFetch(url,options);
              };
              inferenceJobs=[fixturePolicy];allInferenceJobs=[fixturePolicy];$('inference-device').value='a100';
              renderLaunchServices(serviceSnapshot);renderLaunchOverview();
              useInferenceService(fixturePolicy.host,fixturePolicy.port);
              if(selectedNativePolicy()?.pid!==101)throw Error('Existing service was not selected');
              inferenceJobs=[];$('inference-device').value='local';renderLaunchServices(serviceSnapshot);
              if(selectedNativePolicy()?.pid!==101)throw Error('Changing the inference device lost the evaluation service');
              if($('launch-service').value!=='policy.test:8033')throw Error('Service dropdown lost its selection');
              $('launch-mode').value='single2';updateLaunchForm();
              if($('launch-second-service-field')||$('launch-second-service'))throw Error('Retired second service controls are still present');
              if(!$('launch-check').disabled)throw Error('One temporal buffer must not serve two environments');
            """)
            browser.js("""
              $('launch-task').value='40';$('launch-task').dispatchEvent(new Event('change'));
              $('launch-tag').value='V0.0 Task40 browser check';
              $('launch-instance').value='0';$('launch-instance2').value='1';
            """)
            browser.wait("try { evaluationStages?.request(); return true; } catch(e) { return false; }")
            browser.js("""
              if(fixtureWrites.length)throw Error('Editing configuration must not submit it');
              fixtureServices.push({...fixturePolicy,pid:102,port:8034});allInferenceJobs=[...fixtureServices];
              fixtureServices.push({...fixturePolicy,pid:103,port:8035});allInferenceJobs=[...fixtureServices];
              renderLaunchServices(serviceSnapshot);launchOptions.tasks=[{id:21,name:'collecting_childrens_toys'},{id:40,name:'make_microwave_popcorn'}];
              $('launch-task').innerHTML='<option value="40">Task40</option>';updateLaunchAvailability();
            """)
            browser.wait("try { evaluationStages?.request(); return true; } catch(e) { return false; }")
            browser.js("""
              const dual=collectLaunchRequest();
              if(dual.policy_endpoints[0].port!==8033||dual.policy_endpoints[1].port!==8034||dual.instances.join(',')!=='0,1')throw Error('Legacy evaluation did not resolve matching services');
              window.checking=true;submitLaunch(false).finally(()=>window.checking=false);
            """)
            browser.wait('return !window.checking')
            browser.js("""
              if($('launch-submit').disabled||fixtureWrites.at(-1)?.path!=='/api/launch/preview'||fixtureWrites.at(-1)?.body.policy_endpoints[1].port!==8034)throw Error('Dual evaluation did not preview matching endpoints: '+$('launch-message').textContent);
              $('launch-tag').value+=' edited';$('launch-tag').dispatchEvent(new Event('input',{bubbles:true}));
              if(!$('launch-submit').disabled||!$('launch-plan').hidden)throw Error('Edited configuration retained stale approval');
              $('launch-service').value='';$('launch-service').dispatchEvent(new Event('change',{bubbles:true}));
              if(selectedNativePolicy()||!$('launch-check').disabled)throw Error('Cleared selection retained an invisible service');
              useInferenceService(fixturePolicy.host,fixturePolicy.port);
              const record=window.workbenchBenchmarks.get('b1k2026').results.normalize({id:'fixture-eval',folder:'fixture-eval',kind:'b1k2026_websocket',state:'complete',
                environment_count:2,task_id:fixturePolicy.task_name,checkpoint_sha256:fixturePolicy.checkpoint_sha256,language:fixturePolicy.language,management:{append:true}});
              window.fixtureResumeRecord=record;
              runs=[record];renderLaunchTemplates();$('launch-kind').value='resume';$('launch-resume-run').value=record._folder;updateLaunchForm();
              const resume=collectLaunchRequest();
              if(resume.policy_endpoints[1].port!==8034)throw Error('Continued evaluation cannot resolve matching services');
              $('launch-kind').value='new';updateLaunchForm();$('inference-panel').open=true;
              // A new server shares one model and needs no second-service UI.
              fixturePolicy.serve_spec.session_isolation='connection-v1';
              fixturePolicy.serve_spec.max_envs_per_service=4;
              fixtureServices=[fixturePolicy];
            """)
            browser.wait('return !inferenceOverviewBusy')
            browser.js("""
              // Update the fixture API as well as the displayed snapshot;
              // periodic refresh must see the same shared-service capability.
              window.refreshingSharedFixture=true;
              Promise.all([refreshAllInference(),refreshInferenceJobs()]).finally(()=>window.refreshingSharedFixture=false);
            """)
            browser.wait('return !window.refreshingSharedFixture')
            browser.js("""
              useInferenceService(fixturePolicy.host,fixturePolicy.port);
              $('launch-mode').value='dual2';$('launch-total-episodes').value='40';updateLaunchForm();
            """)
            browser.wait("try { evaluationStages?.request(); return true; } catch(e) { return false; }")
            browser.js("""
              const record=window.fixtureResumeRecord;
              allInferenceJobs=[...fixtureServices];launchServiceChoice='policy.test:8033';$('launch-host').value='policy.test';$('launch-port').value='8033';
              if($('launch-second-service-field'))throw Error('Shared service still exposes retired controls');
              if($('launch-instance3-field').hidden||$('launch-instance4-field').hidden)throw Error('Four environment controls are missing');
              const four=collectLaunchRequest();
              if(four.policy_endpoints.length!==4||new Set(four.policy_endpoints.map(e=>e.host+':'+e.port)).size!==1||four.environment_gpus.join(',')!=='0,0,1,1'||four.rollouts!==10)throw Error('Four environments do not share one service or total episode budget changed');
              record._raw.environment_count=4;
              runs=[record];renderLaunchTemplates();
              $('launch-kind').value='resume';$('launch-resume-run').value=record._folder;updateLaunchForm();
              if(collectLaunchRequest().policy_endpoints.length!==4)throw Error('Four environment resume requires another inference process');
              $('launch-kind').value='new';$('launch-mode').value='single2';updateLaunchForm();
            """)
            browser.wait("try { evaluationStages?.request(); return true; } catch(e) { return false; }")
            browser.js("""
              if(collectLaunchRequest().policy_endpoints.some(e=>e.port!==fixturePolicy.port))throw Error('Two environments failed to share the selected service');
              $('inference-panel').open=true;
            """)
            for width in (1440, 1024, 768, 390, 320):
                browser.command('WebDriver:SetWindowRect', {'width': width, 'height': 1100})
                browser.js("""
                  if(document.documentElement.scrollWidth>innerWidth+1)throw Error('Page overflows at '+innerWidth);
                  const form=$('eval-config').getBoundingClientRect();
                  if(form.right>innerWidth+1||form.width<200)throw Error('Evaluation form is clipped at '+innerWidth+' '+JSON.stringify({left:form.left,right:form.right,width:form.width,view:launchView,hidden:$('eval-config').hidden,workspace:getComputedStyle(document.querySelector('.launch-workspace')).gridTemplateColumns}));
                  selectLaunchView('overview');
                  const columns=[...document.querySelector('.launch-workspace').children],a=columns[0].getBoundingClientRect(),b=columns[1].getBoundingClientRect();
                  if(innerWidth>760){if(a.right>b.x+1||getComputedStyle(columns[0]).borderRightWidth==='0px')throw Error('Overview lost its left/right separation');}
                  else if(a.bottom>b.top+1)throw Error('Overview does not stack on narrow screens');
                  selectLaunchView('new');
                """)
            browser.command('WebDriver:SetWindowRect', {'width': 1440, 'height': 1100})
            browser.js("""
              document.body.classList.add('workbench-embedded');
              const a=$('model-config').getBoundingClientRect(),b=$('eval-config').getBoundingClientRect();
              if($('model-config').hidden||a.right>b.left+1||b.width<250||Math.abs(a.width-b.width)>1||b.right>innerWidth+1)throw Error('Embedded inference/evaluation panels overlap or are clipped '+JSON.stringify({hidden:$('model-config').hidden,width:b.width,right:b.right,viewport:innerWidth,grid:getComputedStyle($('launch-create')).gridTemplateColumns}));
              if(fixtureWrites.some(w=>w.path!=='/api/launch/preview'))throw Error('Unexpected write attempted');
              document.body.classList.remove('workbench-embedded');
              $('benchmark-choice').value='b1k';$('benchmark-choice').dispatchEvent(new Event('change'));
            """)
            browser.wait("return window.benchmarkWorkbench.current()==='b1k'&&launchOptions")
            browser.js("""
              selectLaunchView('new');
              if($('launch-version').readOnly||$('launch-version').closest('.save-fields').hidden||$('launch-host').readOnly)throw Error('Historical view did not restore its own capabilities');
              if(!$('inference-native-parameters').hidden||embeddedPreviewKey!==null)throw Error('Native state leaked into historical view');
              $('launch-mode').value='dual2';$('launch-repetitions').value='3';$('launch-tag').value='legacy-fixture';updateLaunchForm();
              const legacy=collectLaunchRequest();
              if(legacy.benchmark==='b1k2026'||legacy.policy_endpoints||legacy.mode!=='dual2')throw Error('Historical request contains native fields');
              $('benchmark-choice').value='libero';$('benchmark-choice').dispatchEvent(new Event('change'));
            """)
            browser.wait("return window.benchmarkWorkbench.current()==='libero'&&window.liberoWorkflow?.available()")
            browser.js("""
              selectLaunchView('new');
              if(!$('model-config').hidden||!$('launch-policy-connection').hidden||!$('launch-ready-state').hidden)throw Error('Native configuration leaked into LIBERO');
              const request=collectLaunchRequest();
              if(request.kind!=='libero_eval'||request.checkpoint!=='/fixture/libero/checkpoint'||request.policy_host||request.policy_endpoints)throw Error('LIBERO request identity is mixed');
              const form=$('eval-config').getBoundingClientRect(),workspace=$('launch-create').getBoundingClientRect();
              if(form.width<workspace.width*.95||form.right>workspace.right+1)throw Error('LIBERO form is stuck in the inference column');
              window.checking=true;submitLaunch(false).finally(()=>window.checking=false);
            """)
            browser.wait('return !window.checking')
            browser.js("""
              if($('launch-submit').disabled)throw Error('LIBERO preview did not enable start');
              $('benchmark-choice').value='b1k2026';$('benchmark-choice').dispatchEvent(new Event('change'));
            """)
            browser.wait("return window.benchmarkWorkbench.current()==='b1k2026'&&launchOptions&&allInferenceJobs.length")
            browser.js("""
              selectLaunchView('new');
              if($('launch-tag').value!=='V0.0 Task40 browser check edited'||$('launch-mode').value!=='single2')throw Error('Native draft was not restored');
              if(embeddedPreviewKey!==null||!$('launch-submit').disabled)throw Error('Service choice or preview leaked across benchmarks');
              $('benchmark-choice').value='b1k';$('benchmark-choice').dispatchEvent(new Event('change'));
            """)
            browser.wait("return window.benchmarkWorkbench.current()==='b1k'&&launchOptions")
            browser.js("""
              if($('launch-tag').value!=='legacy-fixture'||$('launch-mode').value!=='dual2'||$('launch-repetitions').value!=='3')throw Error('Historical draft was not restored');
              if(fixtureWrites.some(w=>!['/api/launch/preview','/api/benchmarks/preview'].includes(w.path)))throw Error('Unexpected write attempted');
            """)
            print('PASS: no second-service controls, legacy endpoint compatibility, shared-service 2/4 environments and resume, preview invalidation, benchmark switching and responsive layouts (all writes mocked).')
        finally:
            process.terminate()
            process.wait(timeout=15)


if __name__ == '__main__':
    main()
