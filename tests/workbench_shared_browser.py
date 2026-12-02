"""Firefox checks against isolated fixture HTTP; every write is intercepted.

No live Workbench API, GPU process, or experiment artifact is touched.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlparse,parse_qs

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'evaluation/scripts')]
from workbench.api import server
from inference_evaluation_browser import Browser


def main():
    native=dict(id='native-fixture',kind='b1k2026_websocket',benchmark='b1k2026',version='V_0_0',
        folder='Output/B1k2026/v0/v00/train001/step006000/eval/task040/eval003',
        state='complete',task_id='make_microwave_popcorn',gpus=[0],environment_count=2,seed=0,rollouts=2,
        notes='native fixture',started_at='2026-11-29 10:00:00',protocol='b1k2026_websocket',
        evaluation_protocol={'timeout_multiplier':1.5},
        native_metrics=[dict(instance_id=301,steps=20,success=False,q_score=.2,task_progress=50,current_task_progress=0,
            task_progress_definition='ever_satisfied_task_conditions_v1',
            legacy_task_progress=62.5,legacy_task_progress_definition='groot_2025_ever_checks_v1',legacy_task_progress_status='available',
            duration_s=12,time={'simulator_time':6,'normalized_time':.8},agent_distance={'base':2,'left':3,'right':4},
            termination_reason='timeout',task_conditions=[dict(id=0,label='Put the bag inside',satisfied=False,ever_satisfied=True),
                                                       dict(id=1,label='Heat the popcorn',satisfied=False,ever_satisfied=False)])],
        native_episode_keys=['env00/json/fixture.json'],artifacts=[],management={'append':True,'delete':True},
        policy_identity={'version':'V_0_0','checkpoint':{'path':'/fixture/step006000/checkpoint'}})
    legacy=dict(_folder='historical-fixture',version='V_1',group='baseline',task_id=40,status='complete',
        started_at='2026-11-29 10:00:00',completed_episodes=1,requested_episodes=1,successful_episodes=0,
        configuration={},_episodes=[dict(episode_index=1,instance_id=301,success=False,sim_steps=20)],_videos=[])
    train=dict(benchmark='b1k2026',run='b1k2026__v0__v00__train001',arm='baseline',state='complete',
        category='formal_training',formal_training_number=1,version='V_0_0',step=6000,max_steps=6000,
        gpus=[0,1],can_delete=True,can_delete_checkpoint=True,can_delete_files=True,delete_requires_preview=True)
    checkpoints=[dict(step=step,path=f'/fixture/step{step:06d}/checkpoint') for step in (6000,4000,2000)]
    writes=[];reads=[]
    annotation_gate=threading.Event()
    class Handler(server.Handler):
        root=ROOT/'evaluation'
        def log_message(self,*args):
            pass
        def do_GET(self):
            parsed=urlparse(self.path);route=parsed.path;q=parse_qs(parsed.query)
            if not route.startswith('/api/'):
                return super().do_GET()
            reads.append((route,q))
            data={}
            if route=='/api/launch/jobs':data={'jobs':[native]}
            elif route=='/api/results':data={'runs':[legacy],'updated_at':'fixture'}
            elif route=='/api/services':data={k:{'ok':True,'gpus':[],'processes':[]} for k in ('local','remote','a6000')}
            elif route=='/api/checkpoint-notes':data={'notes':{},'devices':{}}
            elif route=='/api/workbench/annotations':data={'annotations':{}}
            elif route=='/api/human-review/stages':data={'stages':server.human_review.stage_options(40)}
            elif route=='/api/human-review':
                annotation_gate.wait(30)
                data={'review':None,'episodes':{}}
            elif route=='/api/benchmarks/jobs':data={'jobs':[]}
            elif route=='/api/benchmarks/options':data={'suites':[{'id':'libero_spatial','title':'Spatial','tasks':[]}],
                'libero':{'datasets':[],'base_checkpoint':'/fixture/libero','checkpoints':[]},'gpus':[]}
            elif route=='/api/inference/jobs':data={'jobs':[]}
            elif route=='/api/launch/options':data={'ready':True,'tasks':[],'gpus':[],'versions':{},'model_versions':{}}
            elif route=='/api/training/jobs':data={'jobs':[train] if q.get('benchmark')==['b1k2026'] else []}
            elif route=='/api/training/detail':data={'job':train,'configuration':{'tasks':[40],'optimizer_steps':6000,'request':{}},
                'metrics':[{'step':6000,'loss':.2}],'checkpoints':checkpoints,
                'epoch_progress':{'current':1,'completed':0,'shards':567,'valid_samples':580495,'definition':'全部训练卡实际消费完训练集每个分片一次才完成一个 Epoch。'},
                'epochs':[{'epoch':1,'first':1,'last':6000,'loss':.2,'steps':6000,'complete':False}],
                'validation_capabilities':{'available':True},
                'validation':[{'step':4000,'validation_loss':.12,'action_mae':.18,'episodes':20,'samples':100,
                    'physical_action_error':{'left_arm':{'mae':.3}},'normalized_action_error':{'left_arm':{'mae':.2}},'flow_loss':{'left_arm':.1}}],
                'validation_jobs':[],
                'analysis_report':{'text':'# fixture report','step':6000,'status':'complete'}}
            elif route=='/api/training/options':data={'datasets':[],'gpus':[],'checkpoints':[],
                'sync':{'enabled':False,'state':'synced','digest':'fixture','file_count':1},
                'registered_model_versions':{'V_0_0':{'backend':'b1k2026'}},'model_versions':{'V_1':{'backend':'v1'}}}
            elif route=='/api/preview':data={'supported':False,'environments':[]}
            self._json(data)
        def do_POST(self):
            value=json.loads(self.rfile.read(int(self.headers.get('Content-Length','0'))))
            route=urlparse(self.path).path
            writes.append((route,value))
            if route=='/api/training/validation-preview':
                return self._json({'ready':True,'config':{'checkpoint_sha256':'fixture-hash','step':6000}})
            if route=='/api/training/validation-start':
                return self._json({'job':{'id':'validation-fixture'}})
            self._json(dict(value,notes=value.get('notes',''),deleted=True))
    http=server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{http.server_port}'
    with tempfile.TemporaryDirectory(prefix='workbench-shared-browser-') as profile:
        firefox=subprocess.Popen(['/usr/bin/firefox','--headless','--no-remote','--marionette','--profile',profile],
                                 stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    browser=Browser();break
                except OSError:time.sleep(.1)
            else:raise RuntimeError('Firefox did not start')
            browser.command('WebDriver:NewSession',{'capabilities':{}})
            browser.command('WebDriver:Navigate',{'url':base+'/?benchmark=b1k2026'})
            browser.wait("return window.workbenchResults?.current()?._raw?.id==='native-fixture'")
            assert not annotation_gate.is_set(), 'list must render before slow review hydration'
            browser.js("""
              const names=[...document.querySelectorAll('#runs details > summary')].map(n=>n.textContent);
              if(JSON.stringify(names)!==JSON.stringify(['未分类记录','V_0_0','train_001','step_006000','task_040']))throw Error('Compact directory hierarchy: '+names);
              if(!$('detail-path').textContent.endsWith('task_040 / eval_003'))throw Error('Canonical breadcrumb missing');
            """)
            assert not any(route=='/api/results' for route,_ in reads), 'native initialization must not fetch legacy results'
            annotation_gate.set()
            browser.js("""
              chooseEpisode(1);
              if(!$('summary').textContent.includes('平均任务进度')||!$('summary').textContent.includes('62.5%'))throw Error('2025 task progress missing');
              document.querySelector('[data-result-extra=metrics]').click();
              if(!$('result-metrics-panel').textContent.includes('累计目标 50.0%')||!$('result-metrics-panel').textContent.includes('最终目标 0.0%')||!$('result-metrics-panel').textContent.includes('平均底座移动'))throw Error('Goal progress or efficiency missing');
              if(!$('result-metrics-panel').textContent.includes('曾满足，当前失效')||!$('configuration-details').textContent.includes('× 1.5'))throw Error('Conditions or timeout missing');
              const metricPanel=$('result-metrics-panel').querySelector('[data-metric-panel="efficiency"]');metricPanel.open=true;
              renderDetails(window.workbenchResults.current());
              if(!$('result-metrics-panel').querySelector('[data-metric-panel="efficiency"]').open)throw Error('Metric panel collapsed on refresh');
              if(document.querySelector('#workbench-annotation,#workbench-comparison'))throw Error('Duplicate native panels remain');
              if($('result-compare-open').hidden||$('review-box').hidden||$('episode-note-panel').hidden)throw Error('Shared controls missing');
              if(window.workbenchResults.current().configuration.n_envs_per_gpu!==2)throw Error('Dual environment metadata lost');
              const player=$('video-player'),calls={};
              for(const [key,value] of Object.entries({videoWidth:672,videoHeight:448,readyState:2}))Object.defineProperty(player,key,{value,configurable:true});
              $('preview-toggle').checked=true;togglePreview();
              const contexts=['head','left_wrist','right_wrist'].map(name=>{const ctx=$('replay-'+name).getContext('2d'),original=ctx.drawImage;ctx.drawImage=(...args)=>{calls[name]=args.slice(1,5);};return [ctx,original];});
              replayEnabled=true;replayReady=true;drawReplayFrames();replayEnabled=false;
              if(JSON.stringify(calls.head)!=='[224,0,448,448]'||JSON.stringify(calls.left_wrist)!=='[0,0,224,224]'||JSON.stringify(calls.right_wrist)!=='[0,224,224,224]')throw Error('Native camera crops incorrect: '+JSON.stringify(calls));
              for(const [ctx,original] of contexts)ctx.drawImage=original;
              for(const key of ['videoWidth','videoHeight','readyState'])delete player[key];
              $('episode-note-text').value='fixture note';$('episode-note-save').click();
            """)
            browser.wait("return $('episode-note-message').textContent.includes('已保存')")
            browser.wait("return $('review-stage').options.length>1")
            browser.js("""
              $('review-stage').selectedIndex=1;$('review-stage').dispatchEvent(new Event('change'));
              $('review-cause').selectedIndex=1;$('review-cause').dispatchEvent(new Event('change'));
              $('review-specific').selectedIndex=1;$('review-specific').dispatchEvent(new Event('change'));
              $('review-save').click();
            """)
            browser.wait("return $('review-message').textContent.includes('标注已保存')")
            browser.js("$('result-compare-open').click();")
            browser.wait("return document.querySelectorAll('#result-compare-content [data-stat-run]').length===1")
            browser.js("""
              if(!$('result-compare-content').textContent.includes('Task40'))throw Error('Native data missing from shared comparison');
              $('result-compare-panel').open=false;
              $('benchmark-choice').value='b1k';$('benchmark-choice').dispatchEvent(new Event('change'));
            """)
            browser.wait("return window.workbenchResults.current()?._folder==='historical-fixture'")
            browser.js("""
              chooseEpisode(1);
              if($('review-box').hidden||$('episode-note-panel').hidden||$('result-compare-open').hidden)throw Error('Historical shared controls changed');
              $('benchmark-choice').value='b1k2026';$('benchmark-choice').dispatchEvent(new Event('change'));
            """)
            browser.wait("return window.workbenchResults.current()?._raw?.id==='native-fixture'")
            for width in (1440,1024,768,390,320):
                browser.command('WebDriver:SetWindowRect',{'width':width,'height':1050})
                browser.js("""
                  if(document.documentElement.scrollWidth>innerWidth+1)throw Error('Horizontal overflow at '+innerWidth);
                """)
            reads.clear()
            browser.command('WebDriver:Navigate',{'url':base+'/?benchmark=b1k2026&page=training'})
            try:
                browser.wait("return !!document.querySelector('[data-job]')")
            except AssertionError:
                print(browser.js("return document.body.innerText.slice(-3500)"))
                raise
            browser.js("document.querySelector('[data-job]').click();")
            browser.wait("return $('train-saved-checkpoint').options.length===3")
            browser.js("$('train-refresh').onclick().then(()=>window.syncRefreshDone=true);")
            browser.wait("return !!window.syncRefreshDone")
            assert not any(route in ('/api/results','/api/launch/jobs','/api/human-review','/api/workbench/annotations') for route,_ in reads), 'training must not load hidden evaluation data'
            assert sum(route=='/api/training/detail' for route,_ in reads)==2, 'one initial detail read plus one explicit refresh; summary must not duplicate either'
            browser.js("""
              $('train-epoch-details').open=true;
              if(!$('train-epoch-count').textContent.includes('已完成 0 轮')||!$('train-sampling-progress').textContent.includes('每个分片一次'))throw Error('True epoch semantics missing');
              if($('train-metrics').textContent.includes('等效')||!$('train-metrics').textContent.includes('训练 Loss')||!$('train-metrics').textContent.includes('验证 Loss'))throw Error('Primary metrics unclear');
              if($('train-technical-diagnostics').open)throw Error('Diagnostics must be folded');
              if(!$('train-validation-table').textContent.includes('0.12000')||$('train-val-series').closest('details'))throw Error('Validation loss must be primary');
              if(!$('train-epoch-table').textContent.includes('100 样本')||!$('train-epoch-table').textContent.includes('left_arm'))throw Error('Validation metrics missing');
              if($('train-fixed-validation').hidden||$('train-fixed-validation-check').disabled)throw Error('Fixed validation unavailable');
              $('train-fixed-validation-check').click();
            """)
            browser.wait("return !$('train-fixed-validation-start').disabled")
            browser.js("$('train-fixed-validation-gpu').value='1';$('train-fixed-validation-gpu').dispatchEvent(new Event('input'));if(!$('train-fixed-validation-start').disabled)throw Error('Stale validation preview survived GPU edit');$('train-fixed-validation-check').click();")
            browser.wait("return !$('train-fixed-validation-start').disabled")
            browser.js("$('train-fixed-validation-start').click();")
            browser.wait("return $('train-fixed-validation-status').textContent.includes('验证已提交')")
            validation_writes=[v for p,v in writes if p=='/api/training/validation-start']
            assert len(validation_writes)==1 and validation_writes[0]['benchmark']=='b1k2026'
            assert validation_writes[0]['gpu']==1 and validation_writes[0]['expected_checkpoint_sha256']=='fixture-hash'
            for width in (1440,1024,768,390,320):
                browser.command('WebDriver:SetWindowRect',{'width':width,'height':1000})
                browser.js("if(document.documentElement.scrollWidth>window.innerWidth)throw Error('Training validation horizontal overflow');")
            browser.js("""
              if($('train-download-report').disabled||$('train-delete').disabled||$('train-checkpoint-delete').disabled)throw Error('Native training controls disabled');
              if($('train-sync-once').disabled||$('train-autosync').disabled)throw Error('Supported native sync disappeared after jobs refresh');
              $('train-notes').value='2026 draft';
              $('train-delete').click();
              $('benchmark-choice').value='b1k';$('benchmark-choice').dispatchEvent(new Event('change'));
            """)
            browser.wait("return $('train-version').value==='V_1'")
            browser.js("""
              if($('train-delete-dialog').open||!$('train-plan').hidden)throw Error('Stale confirmation or preflight survived switch');
              if(!$('train-fixed-validation-start').disabled)throw Error('Native validation preview leaked into historical scope');
              if($('train-notes').value==='2026 draft')throw Error('Native draft leaked');
              $('train-notes').value='2025 draft';
              $('benchmark-choice').value='libero';$('benchmark-choice').dispatchEvent(new Event('change'));
            """)
            browser.wait("return !!$('train-benchmark-suite')&&!$('train-benchmark-suite').disabled")
            browser.js("""
              if($('train-notes').value==='2025 draft')throw Error('Historical draft leaked');
              $('train-notes').value='LIBERO draft';
              $('benchmark-choice').value='b1k2026';$('benchmark-choice').dispatchEvent(new Event('change'));
            """)
            browser.wait("return $('train-notes').value==='2026 draft'")
            browser.js("$('benchmark-choice').value='b1k';$('benchmark-choice').dispatchEvent(new Event('change'));")
            browser.wait("return $('train-notes').value==='2025 draft'")
            browser.js("$('benchmark-choice').value='libero';$('benchmark-choice').dispatchEvent(new Event('change'));")
            browser.wait("return $('train-notes').value==='LIBERO draft'")
            assert {p for p,_ in writes} <= {'/api/episode-notes','/api/human-review','/api/training/validation-preview','/api/training/validation-start'}
            assert writes[0][1]['episode_key']=='native:env00/json/fixture.json'
            print('PASS: nonblocking review hydration, canonical directory/breadcrumb, no hidden evaluation reads on training, reused detail, shared comparison/review/notes, training controls, 3-benchmark isolation, 5 viewport widths; all writes mocked.')
        finally:
            annotation_gate.set()
            firefox.terminate();firefox.wait(timeout=15)
            http.shutdown();http.server_close();thread.join(3)


if __name__=='__main__':main()
