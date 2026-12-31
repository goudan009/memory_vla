const {execFileSync}=require('node:child_process');
// Real Chromium on production templates; every network request is a local fixture.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const root=path.join(__dirname,'..'), evaluation=name=>fs.readFileSync(path.join(root,'workbench/ui',name),'utf8'), training=name=>fs.readFileSync(path.join(root,'workbench/ui/training',name),'utf8');
const trainingTemplate=execFileSync('python3',['-m','workbench.ui.training_page'],{cwd:root,encoding:'utf8'});
const base='http://workbench.test', output=process.env.SCREENSHOT_DIR||'workbench/screenshots';
fs.mkdirSync(output,{recursive:true});
const gpu=index=>({index,name:'NVIDIA A100',total_mb:81920,used_mb:12000,utilization:20});
const checkpoint='/nvme3/models/GR00T-N1.6-3B';
const task={task:40,task_name:'microwave_popcorn',dataset:'/nvme3/datasets/task40',ready:true,training_profile:{total_windows:2000,train_windows:1800,total_episodes:200,validation_percent:10,split_seed:42}};
const resources=[{id:'model',kind:'weights',host:'4090',name:'GR00T-N1.6-3B',path:checkpoint,size_gb:6.5},{id:'data',kind:'dataset',host:'4090',name:'BEHAVIOR1K Task40 demonstrations',path:'/nvme3/datasets/task40',size_gb:24}];
const hosts=[{host:'4090',label:'4090'},{host:'A100',label:'A100'},{host:'A6000',label:'RTX 6000 Ada'}];
const node=(id,title,after)=>({id,title,after,acceptance:'核对结果和保存实验记录'});
const plan={version:'v001',author:'Agent',created_at:'2026-11-28',goal:'验证任务状态记忆对阶段决策的影响',reason:'初始方案',nodes:[node('prepare','准备数据',[]),node('train','模型训练',['prepare']),node('eval','闭环评估',['train']),node('report','分析结果',['eval'])],mainline:['prepare','train','eval','report']};
const agent={experiments:['experiment_01','experiment_02'],detail:{id:'experiment_01',name:'experiment_01',path:'Output/test_01/experiment_01',workflow:{versions:[plan],errors:[]},gates:{},task:{file:'task.md',markdown:'# 实验方案\n\n> 摘要：任务状态监督。'},progress:{file:'progress.md',markdown:'# 执行进度\n\n> 当前动作：训练模型。\n> 下一步：完成评估。\n\n| 阶段 | 状态 | 记录 |\n| --- | --- | --- |\n| 准备数据 | 已完成 | 数据已核验 |\n| 模型训练 | 进行中 | 训练 3000/6000 步 |'}},live:{jobs:[]}};
const run={_folder:'V_2_1/baseline/task40/run001',version:'V_2_1',group:'baseline',method:'baseline',task_id:40,task_name:'microwave_popcorn',status:'complete',evaluation_mode:'official-eval',requested_episodes:10,completed_episodes:10,recorded_episodes:10,successful_episodes:6,success_rate:0.6,mean_task_progress:70,q_score_episodes:10,mean_q_score:0.65,elapsed_wall_s:3600,configuration:{},episodes:[],_videos:[]};
const trainJob=(device,status,run,step)=>({run,arm:'baseline',version:'V_2_1',name:run,task:40,method:'baseline',status,gpus:device==='a100'?'0,1':'0',step,max_steps:6000,last:{loss:0.025},initiator:device==='a100'?'agent':'user',category:'research'});
const liveEval={...run,_folder:'V_2_1/baseline/task40/run002',status:'running',completed_episodes:3,recorded_episodes:3,requested_episodes:10,policy_identity:{host:'172.28.62.17',port:5557}};
const evalJobs=[{id:'e1',device:'local',folder:liveEval._folder,state:'running',version:'V_2_1',group:'baseline',task_id:40,gpus:[0],policy_host:'172.28.62.17',policy_port:5557,result_ready:true},{id:'e2',device:'a6000',folder:'pending',state:'queued',version:'V_2_1',group:'baseline',task_id:40,gpus:[0],policy_host:'172.28.62.17',policy_port:5557},{id:'e3',device:'local',folder:run._folder,state:'complete',version:'V_2_1',group:'baseline',task_id:40,gpus:[1],result_ready:true}];
const inferenceJob=(d)=>({pid:44,state:'ready',host:d==='a100'?'172.28.62.17':'100.100.2.30',port:5557,gpu_index:0,checkpoint,label:d==='a100'?'A100 baseline':'Ada baseline',version:'V_2_1',start_ticks:123});
const liberoCheckpoint='/fixture/libero/checkpoint-300';
const liberoJob={id:'20261129-000001-12345678',title:'LIBERO baseline training',kind:'libero_train',status:'complete',created_at:'2026-11-29',config:{suite:'libero_spatial',tasks:[0],gpu:0,steps:300,arm:'baseline',checkpoint,notes:'libero training'}};
const liberoEval={id:'20261129-000002-12345678',title:'LIBERO evaluation',kind:'libero_eval',status:'complete',created_at:'2026-11-29',config:{suite:'libero_spatial',tasks:[0],gpu:0,trials:2,checkpoint:liberoCheckpoint}};
const liberoOptions={gpus:[{...gpu(0),free_mb:65000}],catalog:['libero','libero_eval','libero_train','libero_dataset'].map(id=>({id,available:true})),suites:[{id:'libero_spatial',title:'Spatial',tasks:[{id:0,name:'pick bowl'},{id:1,name:'pick plate'}]}],libero:{datasets:[0,1].map(task=>({suite:'libero_spatial',task,ready:true,episodes:50})),checkpoints:[{path:liberoCheckpoint,label:'LIBERO baseline · step300',resumable:true,suite:'libero_spatial',tasks:[0],arm:'baseline',step:300}],base_checkpoint:checkpoint,horizons:{libero_spatial:220}}};
const nativeTrain={run:'v0_0__test04__exp01__run001',formal_training_number:1,arm:'baseline',benchmark:'b1k2026',version:'V_0_0',state:'complete',step:4,gpus:[0,1,2,3]};
const nativeDetail={job:nativeTrain,configuration:{tasks:[40],optimizer_steps:4,request:{finetune:{learning_rate:0.0001}}},metrics:[{step:1,loss:.5},{step:4,loss:.25}],checkpoint_index:{complete:true,run_id:nativeTrain.run,checkpoint:'/native/checkpoint-4',checkpoint_sha256:'fixture-sha256',tasks:[40],language_mode:'task_description',optimizer_step:4},log_tail:'native training log'};
const nativeEvaluation={id:'native-radio',version:'V_0_0',kind:'b1k2026_websocket',state:'complete',task_id:'turning_on_radio',
 folder:'Output/B1k2026/v0/v00/official/step000000/eval/task000/eval001',started_at:'2026-11-28 14:27:32',notes:'native fixture',
 checkpoint_sha256:'radio-sha',language:{mode:'task_description'},policy_identity:{checkpoint:{path:'/official/radio'},host:'127.0.0.1',port:8033},
 management:{append:true,delete:true,pause:true},rollouts:1,
 native_episode_keys:['json/turning_on_radio_319_0.json'],native_metrics:[{instance_id:319,steps:3225,success:false,q_score:0}],
 artifacts:[{path:'videos/turning_on_radio_319_0.mp4',url:'/api/launch/artifact?run=native-radio&path=videos%2Fturning_on_radio_319_0.mp4'}]};
async function routeAll(page){
 const annotations={'json/turning_on_radio_319_0.json':{notes:'已有备注',cause:'控制执行'}};
 await page.route('**/*',async r=>{
  const u=new URL(r.request().url()), p=u.pathname, q=u.searchParams;
  assert.equal(u.origin,base);
  const json=data=>r.fulfill({json:data});
  const script=body=>r.fulfill({contentType:'application/javascript',body});
  if(r.request().method()==='POST'&&p==='/api/workbench/annotations'){const body=r.request().postDataJSON();annotations[body.episode]={...body.value,updated_at:'fixture'};return json(annotations[body.episode]);}
  if(r.request().method()==='POST'&&p==='/api/launch/preview'){const request=r.request().postDataJSON();return json({command:'fixture preview only',plan:{kind:'b1k2026_websocket',instance:request.instance,attempt:request.attempt,language:{text_prompt:'fixture'},checkpoint_sha256:'fixture',output:'/fixture'}});}
  if(r.request().method()==='POST'&&['/api/benchmarks/preview','/api/training/preview'].includes(p))return json({ready:true,title:'fixture preview only',config:r.request().postDataJSON()});
  if(r.request().method()!=='GET')return r.fulfill({status:400,json:{error:'Fixture: writes disabled'}});
  if(p==='/'||p==='/ai')return r.fulfill({contentType:'text/html',body:evaluation('result_viewer.html')});
  if(p==='/workbench')return r.fulfill({contentType:'text/html',body:evaluation('unified_workbench.html')});
  if(p==='/unified_workbench.js'||p==='/workbench_shell.js')return script(evaluation(p.slice(1)));
  if(p==='/unified_workbench.css'||p==='/workbench_shell.css')return r.fulfill({contentType:'text/css',body:evaluation(p.slice(1))});
  if(p==='/registry')return r.fulfill({contentType:'text/html',body:evaluation('registry_view.html')});
  if(p==='/workbench_embed.css')return r.fulfill({contentType:'text/css',body:evaluation('workbench_embed.css')});
  if(p==='/workbench_theme.css')return r.fulfill({contentType:'text/css',body:evaluation('workbench_theme.css')});
  if(p==='/benchmarks.js')return script('window.__benchmarkHTML='+JSON.stringify(evaluation('benchmark_workbench.html'))+';\n'+evaluation('benchmark_results_shared.js')+evaluation('benchmark_workbench.js')+'\n'+evaluation('libero_workflow.js'));
  if(p==='/workbench_adapters.js')return script(evaluation('workbench_adapters.js'));
  if(p==='/workbench_install.js')return script(evaluation('workbench_install.js'));
  if(p==='/workbench.webmanifest')return json(JSON.parse(evaluation('workbench.webmanifest')));
  if(p==='/n17_training.js')return script(evaluation('n17_training.js'));
  if(p==='/training.js')return script('window.__grootTrainingPageHTML='+JSON.stringify(trainingTemplate)+';\n'+training('dashboard_shared.js')+training('dashboard.js'));
  if(['/checkpoint_notes.js','/agent_experiments.js','/registry_storage.js','/resource_downloads.js','/task40_diagnostics.js'].includes(p))return script(evaluation(p.slice(1)));
  if(p==='/api/checkpoint-notes')return json({notes:{},devices:{a100:{label:'A100',host:'172.28.62.17'},a6000:{label:'RTX 6000 Ada',host:'100.100.2.30'}}});
  if(p==='/api/workbench/annotations')return json({annotations});
  if(p==='/api/launch/pipeline'&&r.request().method()==='GET')return json({jobs:[]});
  if(p==='/api/results')return json({runs:[run,liveEval],updated_at:'12:00'});
  if(p==='/api/services')return json({local:{ok:true,gpus:[gpu(0),gpu(1)],processes:[]},remote:{ok:true,gpus:[gpu(0),gpu(1),gpu(2),gpu(3)],processes:[]},a6000:{ok:true,gpus:[gpu(0)],processes:[]}});
  if(p==='/api/training/options'&&q.get('benchmark')==='b1k2026')return json({datasets:[{tasks:[40],ready:true,path:'/native/data',train_episodes:180,validation_episodes:20}],gpus:[0,1,2,3].map(gpu),registered_model_versions:{V_0_0:{backend:'b1k2026',prefix:'v0_0',description:'N1.7'}},request_template:{base_checkpoint:'/native/base',gpus:[0,1,2,3],microbatch:2,seed:42,notes:'native fixture',finetune:{tune_llm:false,tune_visual:false,tune_projector:true,tune_diffusion_model:true,max_steps:4,learning_rate:.0001,save_steps:4,gradient_accumulation_steps:4,warmup_ratio:0,weight_decay:.01},training:{lr_scheduler_type:'constant',max_grad_norm:1,eval_strategy:'no'}}});
  if(p==='/api/training/options')return json({datasets:[task,...[0,21,34].map(i=>({...task,task:i,task_name:'training_task_'+i}))],gpus:[0,1,2,3].map(gpu),checkpoints:[{path:checkpoint,label:'GR00T-N1.6-3B',training_profile:{kind:'base'}}],model_versions:{V_1:{backend:'v1',description:'Baseline',prefix:'v1'}},sync:{}});
  if(p==='/api/training/jobs'&&q.get('benchmark')==='b1k2026')return json({jobs:[nativeTrain]});
  if(p==='/api/training/detail'&&q.get('benchmark')==='b1k2026')return json(nativeDetail);
  if(p==='/api/training/jobs'&&q.get('device')==='local')return json({jobs:[{run:'native-run',arm:'baseline',benchmark:'b1k2026',version:'V_0_0',state:'complete',step:4,gpu_index:0}]});
  if(p==='/api/training/detail'&&q.get('device')==='local')return json({job:{run:'native-run',arm:'baseline',benchmark:'b1k2026',version:'V_0_0',state:'complete',step:4,gpu_index:0},configuration:{tasks:[40],optimizer_steps:4,request:{finetune:{learning_rate:0.0001}}},metrics:[{step:4,loss:0.25}],checkpoint_index:{complete:true,run_id:'native-run',checkpoint:'/native/checkpoint-4',optimizer_step:4},log_tail:'native training log'});
  if(p==='/api/training/jobs')return json({jobs:q.get('device')==='a6000'?[trainJob('a6000','training','v2_1__test02__exp01__run004',2000)]:[trainJob('a100','training','v2_1__test02__exp01__run003',3000),trainJob('a100','waiting_for_gpus','v2_1__test02__exp01__run005',0),trainJob('a100','complete','v2_1__test02__exp01__run002',6000)],sync:{}});
  if(p==='/api/training/detail'){const run=q.get('run'),device=q.get('device'),step=run.endsWith('004')?2000:run.endsWith('005')?0:run.endsWith('002')?6000:3000;const job=trainJob(device,step===0?'waiting_for_gpus':step===6000?'complete':'training',run,step);return json({job,config:{},epochs:[],validation:[],loss_series:[[1,.1],[step||1,.025]],curve:[[step||1,.025]],checkpoints:[],diagnostic_series:{learning_rate:[[step||1,1e-5]],gradient_norm:[[step||1,.4]]},log_tail:'fixture training log'});}
  if(p==='/api/launch/options')return json({ready:true,tasks:[{id:0,name:'turning_on_radio'},{id:40,name:'make_microwave_popcorn'}],gpus:[gpu(0),gpu(1)],versions:{V_1:['baseline'],V_2_1:['baseline']},model_versions:{V_0_0:{launch_ready:true}}});
  if(p==='/api/inference/options')return json({host:q.get('benchmark')==='b1k2026'?'127.0.0.1':'172.28.62.17',gpus:[gpu(0),gpu(1)],sources:['/deployments/groot'],source_dir:'/deployments/groot',python_path:'/env/bin/python',checkpoints:q.get('benchmark')==='b1k2026'?[{path:'/official/radio',version:'V_0_0',method:'official',tasks:[0],model_role:'official',label:'官方 Radio 权重'}]:[{path:checkpoint,label:'GR00T-N1.6-3B'}]});
  if(p==='/api/inference/jobs')return json({jobs:q.get('benchmark')==='b1k2026'?[{pid:55,start_ticks:456,port:8033,host:'127.0.0.1',gpu_index:0,state:'ready',checkpoint:'/official/radio',checkpoint_sha256:'radio-sha',benchmark:'b1k2026',version:'V_0_0',method:'official',task_name:'turning_on_radio',language:{mode:'task_description'},label:'官方 Radio 权重'}]:[inferenceJob(q.get('device'))]});
  if(p==='/api/launch/jobs')return json({jobs:q.get('benchmark')==='b1k2026'?[nativeEvaluation,{id:'native-failed',kind:'b1k2026_websocket',state:'failed',task_id:'turning_on_radio',notes:'failed fixture',native_metrics:[]}]:evalJobs,device_errors:{}});
  if(p==='/api/benchmarks/options')return json(liberoOptions);
  if(p==='/api/benchmarks/jobs')return json({jobs:[liberoJob,liberoEval,{...liberoEval,id:'pending-eval',status:'failed'}]});
  if(p==='/api/benchmarks/detail'){
   if(q.get('run')===liberoJob.id)return json({job:liberoJob,log:'libero training log',reports:[{data:{type:'libero_train',training:[{step:1,loss:.5},{step:300,loss:.1}],steps:300,checkpoint:liberoCheckpoint}}]});
   if(q.get('run')==='pending-eval')return json({job:{...liberoEval,id:'pending-eval',status:'failed'},reports:[],log:'evaluating'});
   return json({job:liberoEval,log:'libero evaluation log',reports:[{data:{type:'libero_eval',suite:'libero_spatial',tasks:[0],mode:'debug',requested_episodes:2,episodes:[{task:0,trial:1,initial_state_index:3,steps:32,valid:true,success:false,video:'episode.mp4'}]}}]});
  }
  if(p==='/api/agent-experiments')return json(agent);
  if(p==='/api/registry')return json({items:resources,hosts,experiments:[],generated_at:'2026-11-28 12:00'});
  if(p==='/api/registry/annotations')return json({});
  if(p==='/api/registry/storage'){
   if(q.get('action')==='hosts')return json({hosts});
   if(q.get('action')==='disks')return json({disks:[{mount:'/nvme3',total:1000*1024**3,used:400*1024**3,free:600*1024**3,percent:40}]});
   const dir=q.get('path')||checkpoint;
   return json({type:'directory',path:dir,entries:[{type:'file',path:dir+'/config.json',name:'config.json',size:4096,modified:1760000000,can_delete:false},{type:'directory',path:dir+'/model',name:'model',size:null,modified:1760000000,can_delete:true}],total:2,offset:0,has_more:false,can_delete:true});
  }
  if(p==='/api/resources/downloads'){
   if(q.get('action')==='options')return json({recipes:[{id:'groot-base',host:'A100',repo:'nvidia/GR00T-N1.6-3B',target:checkpoint,kind:'weights'}]});
   return json({status:'running',target:checkpoint,total_bytes:6*1024**3,verified_bytes:3*1024**3,job_id:'fixture'});
  }
  if(p.startsWith('/api/'))return json({});
  return r.fulfill({status:404,body:'Not found'});
 });
}
async function bounds(page,name,selector){
 const result=await page.evaluate(sel=>{
   const root=document.querySelector(sel);
   if(!root)return {missing:sel};
   const r=root.getBoundingClientRect();
   return {viewport:innerWidth,document:document.documentElement.scrollWidth,root:Math.round(r.width),left:Math.round(r.left),right:Math.round(r.right)};
 },selector);
 assert.ok(!result.missing&&result.root>0,name+' missing '+JSON.stringify(result));
 assert.ok(result.document<=result.viewport+2,name+' document overflow '+JSON.stringify(result));
 assert.ok(result.left>=-2&&result.right<=result.viewport+2,name+' workspace overflow '+JSON.stringify(result));
}
module.exports={routeAll,bounds,base};
if(require.main===module)(async()=>{
 const browser=await chromium.launch({args:['--no-sandbox']});
 try{
  for(const width of [1440,1024,768,390,320]){
   const page=await browser.newPage({viewport:{width,height:900},serviceWorkers:'block'});
   const errors=[];page.on('pageerror',e=>{errors.push(e.stack||e.message);console.error(e.stack||e.message);});
   await routeAll(page);
   // Follow real links between both HTML entry pages; changing viewport alone misses this regression.
   await page.goto(base+'/workbench?benchmark=b1k2026');
   await page.locator('#tree .pick').first().waitFor();
   await page.locator('#tree .pick').filter({hasText:'Step 4'}).click();
   const headerSnapshot=()=>page.locator('body>header').evaluate(header=>({
     height:header.getBoundingClientRect().height,
     items:[...header.querySelectorAll('.wb-nav-item')].map(item=>{const r=item.getBoundingClientRect(),s=getComputedStyle(item);return {label:item.innerText.trim(),x:r.x,y:r.y,width:r.width,height:r.height,font:s.fontSize};}),
     controls:[...header.querySelectorAll('.wb-brand,#benchmark-choice,.header-actions button')].map(item=>{const r=item.getBoundingClientRect(),s=getComputedStyle(item);return {id:item.id,x:r.x,y:r.y,width:r.width,height:r.height,font:s.fontSize};}),
     benchmark:header.querySelector('select').selectedOptions[0].textContent
   }));
   const expectedHeader=await headerSnapshot();
   assert.deepEqual(expectedHeader.items.map(i=>i.label),width<=540?['实验','训练','推理','结果','资源']:['实验管理','模型训练','推理评估','结果分析','资源管理']);
   const selectedNode=await page.locator('#tree .pick.active').getAttribute('data-node');
   for(const destination of ['training','launch','results','registry']){
     await page.locator('#page-tab-'+destination).click();
     await page.waitForURL(u=>u.pathname==='/');
     await page.locator('#page-'+destination).waitFor({state:'visible'});
     assert.deepEqual(await headerSnapshot(),expectedHeader,'same header entering '+destination+' at '+width);
     assert.equal(await page.locator('#benchmark-choice').inputValue(),'b1k2026');
     await page.locator(destination==='training'?'.wb-brand':'#page-tab-ai').click();
     await page.waitForURL(u=>u.pathname==='/workbench');
     await page.locator('#tree .pick').first().waitFor();
     assert.deepEqual(await headerSnapshot(),expectedHeader,'same header returning from '+destination+' at '+width);
     assert.equal(new URL(page.url()).searchParams.get('node'),selectedNode,'directory selection survives navigation');
   }
   await page.goto(base+'/?page=training&benchmark=b1k2026');
   await page.locator('#page-tab-launch').click();
   await page.locator('#benchmark-choice').selectOption('b1k');
   await page.goBack();
   assert.equal(new URL(page.url()).searchParams.get('benchmark'),'b1k2026');
   assert.equal(await page.locator('#benchmark-choice').inputValue(),'b1k2026','back restores benchmark selector');
   assert.equal(await page.evaluate(()=>window.benchmarkWorkbench.current()),'b1k2026','back restores data context');
   assert.ok(await page.locator('#page-training').isVisible());
   await page.goForward();
   assert.equal(await page.locator('#benchmark-choice').inputValue(),'b1k','forward restores benchmark selector');
   assert.equal(await page.evaluate(()=>window.benchmarkWorkbench.current()),'b1k','forward restores data context');
   assert.ok(await page.locator('#page-launch').isVisible());
   await page.goto(base+'/?page=training&benchmark=b1k');
   assert.equal(await page.title(),'4090 工作台');
   assert.equal(await page.locator('header .brand h1').innerText(),'4090 工作台');
   assert.ok(await page.locator('#install-workbench').isVisible());
   await page.locator('#train-jobs [data-job]').first().waitFor({state:'visible'});
   assert.equal(await page.locator('#workspace-title,.workspace-heading').count(),0,'no duplicate page title/status strip');
   assert.ok(await page.locator('#device-dialog').isHidden(),'device dialog hidden by default');
   const before=await page.locator('#page-training').boundingBox();
   await page.locator('#open-device-dialog').click();
   assert.ok(await page.locator('#device-dialog').isVisible());
   await page.keyboard.press('Escape');
   assert.ok(await page.locator('#device-dialog').isHidden());
   const after=await page.locator('#page-training').boundingBox();assert.equal(before.y,after.y,'device dialog does not move workspace');
   assert.ok(await page.locator('#train-config').isHidden(),'detail is default');
   assert.ok(await page.locator('#train-monitor').isVisible(),'default view is selected training');
   assert.equal(await page.locator('#train-overview-tab,#train-records-toggle,#train-job-search,#train-job-filter,#train-job-owner,#train-job-category').count(),0,'obsolete controls removed');
   assert.deepEqual(await page.locator('#train-source-scope button').allTextContents(),['全部','用户','Agent']);
   assert.equal(await page.locator('#train-new').evaluate(e=>getComputedStyle(e).borderTopColor),'rgb(185, 203, 227)','prototype new training border');
   assert.equal(await page.locator('#train-new').evaluate(e=>getComputedStyle(e).borderTopWidth),'1px');
   await page.locator('#train-source-scope [data-train-source="agent"]').click();
   assert.equal(await page.locator('#train-jobs [data-job]').count(),3);
   await page.locator('#train-source-scope [data-train-source="user"]').click();
   assert.equal(await page.locator('#train-jobs [data-job]').count(),1);
   await page.locator('#train-source-scope [data-train-source="all"]').click();
   assert.equal(await page.locator('#train-jobs [data-job]').count(),4,'both devices plus queue and history');
   assert.match(await page.locator('#train-jobs').innerText(),/RTX 6000 Ada/);
   assert.equal(await page.locator('#train-jobs [aria-pressed="true"]').count(),1,'one selected run');
   await page.locator('#train-jobs [data-job]').filter({hasText:'RTX 6000 Ada'}).first().click();
   await page.locator('#train-monitor-body').waitFor({state:'visible'});
   assert.match(await page.locator('#train-detail-gpu').innerText(),/RTX 6000 Ada/);
   await page.locator('#train-tab-logs').click();
   assert.ok(await page.locator('#train-pane-logs').isVisible());
   await page.locator('#train-more-actions summary').click();
   await page.locator('#train-more-checkpoints').click();
   assert.ok(await page.locator('#train-pane-controls').isVisible());
   if([1440,390].includes(width))await page.screenshot({path:output+'/training-overview-'+width+'.png',fullPage:true});
   await page.locator('#train-new').click();
   assert.ok(await page.locator('#train-config-device-slot #train-device').isHidden(),'device belongs to resource step');
   assert.equal(await page.locator('#page-training .run-browser #bench-code-checks').count(),0,'development checks not in sidebar');
   assert.equal(await page.locator('#train-development-slot #bench-code-checks').count(),1);
   await page.locator('#train-task-list input').first().waitFor({state:'attached'});
   assert.equal(await page.locator('#page-tab-training').evaluate(e=>getComputedStyle(e).backgroundColor),'rgb(239, 244, 255)');
   assert.equal(await page.locator('#page-tab-training').evaluate(e=>getComputedStyle(e).borderRadius),'8px');
   assert.equal(await page.locator('#page-tab-training').evaluate(e=>getComputedStyle(e).boxShadow),'none');
   assert.ok(await page.locator('#train-review-details').isVisible(),'A2 summary visible');
   if(width===1440){const form=await page.locator('#train-setup-0').boundingBox(),summary=await page.locator('#train-review-details').boundingBox();assert.ok(summary.x>=form.x+form.width,'desktop live summary beside form');}
   await page.locator('#train-test-id').fill('1');
   await page.locator('#train-experiment-id').fill('1');
   await page.locator('#train-run-number').fill('1');
   for(let i=0;i<4;i++){
    await page.locator('[data-train-setup-step="'+i+'"]').click();
    if(i===2){assert.ok(await page.locator('#train-device').isVisible());const gpu=page.locator('#train-gpus input:not(:disabled)').first();if(!await gpu.isChecked())await gpu.check();}
    await bounds(page,'training step '+i,'#train-config');
    if([1440,390].includes(width)&&[0,3].includes(i))await page.screenshot({path:output+'/training-'+i+'-'+width+'.png',fullPage:true});
   }
   await page.locator('#page-tab-launch').click();
   await page.locator('#launch-tree [data-launch-key="eval:e1"]').waitFor({state:'visible'});
   assert.ok(await page.locator('#launch-create').isHidden(),'launch overview is default');
   await page.waitForFunction(()=>document.querySelectorAll('#launch-tree [data-launch-key^="service:"]').length===2);
   assert.equal(await page.locator('#launch-tree [data-launch-key^="service:"]').count(),2,'services from both devices');
   assert.equal(await page.locator('#launch-tree .launch-list-section-wrap').nth(0).locator('[data-launch-key^="eval:"]').count(),1,'running evaluation');
   assert.equal(await page.locator('#launch-tree .launch-list-section-wrap').nth(1).locator('[data-launch-key^="eval:"]').count(),1,'queued evaluation');
   assert.equal(await page.locator('#launch-tree .launch-list-section-wrap').nth(2).locator('[data-launch-key^="eval:"]').count(),1,'completed in history only');
   assert.match(await page.locator('#launch-tree').innerText(),/V_2/);
   assert.match(await page.locator('#launch-tree').innerText(),/V_2_1/);
   assert.equal(await page.locator('#launch-tree [data-launch-section="history"] [data-launch-key^="service:"]').count(),0);
   assert.ok(await page.locator('#launch-tree .launch-list-section-wrap').nth(2).locator('details').first().evaluate(e=>!e.open),'history collapsed');
   assert.ok(await page.locator('#launch-unified-detail .launch-chain').isVisible(),'linked running details');
   assert.ok(!/成功率|Q-score/.test(await page.locator('#launch-unified-detail').innerText()),'scientific metrics remain in results analysis');
   await page.locator('#launch-tree .launch-list-section-wrap').nth(0).locator('details').first().evaluate(e=>e.open=false);
   await page.evaluate(()=>window.benchmarkWorkbench.refresh());
   assert.ok(await page.locator('#launch-tree .launch-list-section-wrap').nth(0).locator('details').first().evaluate(e=>!e.open),'user fold persists');
   await bounds(page,'launch overview','#page-launch');
   if([1440,390].includes(width))await page.screenshot({path:output+'/launch-overview-'+width+'.png',fullPage:true});
   await page.locator('#launch-new-tab').click();
   await page.locator('#launch-task option[value="40"]').waitFor({state:'attached'});
   await page.selectOption('#launch-kind','restore');
   assert.ok(await page.locator('#launch-restore').isVisible(),'2025 simulation-stage restore remains available');
   assert.ok(await page.locator('#restore-anchor').isEnabled());
   await page.selectOption('#launch-kind','new');
   await page.locator('#launch-service-mode input[value="new"]').check();
   await page.locator('#inference-weight option').first().waitFor({state:'attached'});
   await page.locator('#inference-gpu option[value="0"]').waitFor({state:'attached'});
   await bounds(page,'inference','#page-launch');
   assert.ok(await page.locator('#inference-checkpoint-note textarea').isHidden(),'note defaults to collapsed');
   if([1440,390].includes(width))await page.screenshot({path:output+'/inference-'+width+'.png',fullPage:true});
   await page.locator('#page-tab-results').click();
   await bounds(page,'results','#page-results');
   if([1440,390].includes(width))await page.screenshot({path:output+'/results-'+width+'.png',fullPage:true});
   await page.locator('#result-compare-open').click();
   await page.frameLocator('#result-compare-frame').locator('#view-exp').waitFor({state:'visible'});
   await bounds(page,'comparison','#page-results');
   await page.locator('#result-compare-panel > summary').click();
   await page.selectOption('#benchmark-choice','b1k2026');
   await page.locator('#runs .run-card[title="b1k2026/native-radio"]').waitFor({state:'visible'});
   assert.match(await page.locator('#detail-title').innerText(),/^评估\d+$/);
   assert.equal(await page.locator('#detail-mode').innerText(),'原生评估');
   assert.ok(await page.locator('#page-results').isVisible(),'2026 shares B1K result shell');
   assert.ok(await page.locator('#evaluation-actions [data-evaluation-action="resume"]').isVisible(),'same append control as 2025');
   assert.ok(await page.locator('#evaluation-actions [data-evaluation-action="delete"]').isVisible(),'same delete control as 2025');
   assert.equal(await page.locator('#n17-results').count(),0,'no duplicate 2026 results page');
   assert.match(await page.locator('#details').innerText(),/319/);
   assert.match(await page.locator('#details').innerText(),/失败/);
   assert.match(await page.locator('#details').innerText(),/已有备注/);
   assert.ok(await page.locator('#result-compare-open').isHidden(),'legacy compare unavailable');
   const boundaryRecord={unit_id:'boundary-unit',valid:true,source_episode_id:8180,
     continuous_boundary_protocol:'task40-nav-door-boundary-v2',
     continuous_boundary_observation:{native_open_relative_to_gate:'after_observed_gate',
       strict_open_relative_to_gate:'after_observed_gate',ordered_sequence:{assessable:true,
         success:true,outcome:'ordered_open_hold'}},
     legacy_shadow:{valid:false,invalid_reason:'legacy_gate_failed'},stages:[]};
   await page.evaluate(record=>{
     const job={id:'boundary-v2',kind:'b1k2026_websocket',version:'V_0_2',state:'complete',
       task_id:'make_microwave_popcorn',stage_protocol:'diagnostic-stage-v1',
       continuous_boundary_protocol:'task40-nav-door-boundary-v2',evaluation_category:'engineering',
       research_denominator_eligible:false,completed_episodes:1,recorded_episodes:1,rollouts:1,
       stage_records:[record],continuous_boundary_observation_records:[record],
       stage_summary:{protocol:'diagnostic-stage-v1',planned_units:1,recorded_units:1,remaining_units:0,
         units:[{execution:'continuous',planned:1,valid:1,invalid:0,success:0,success_rate:null}],
         stages:[],continuous_boundary:{planned:1,valid:1,invalid:0,sequence_success:0,
           ordered_sequence_denominator:1,ordered_sequence_successes:1,
           ordered_sequence_success_rate:1,ordered_sequence_outcomes:{ordered_open_hold:1},
           native_open_any:1,strict_open_hold_any:1},legacy_shadow:{units:[{valid:0,invalid:1}]}},
       legacy_shadow:{units:[{valid:0,invalid:1}]},
       execution_summary:{schema:'b1k2026-execution-summary-v1',status:'incomplete',
         coverage:{listed_episodes:1,complete_episodes:0},episodes:[]}};
     const normalized=window.workbenchBenchmarks.get('b1k2026').results.normalize(job);
     window.workbenchResults.set([normalized],normalized._folder);
   },boundaryRecord);
   await page.waitForFunction(()=>window.workbenchResults.current()?._raw?.id==='boundary-v2');
   const boundaryText=await page.locator('#details').innerText();
   assert.match(boundaryText,/连续导航 → 开门边界观察/);
   assert.match(boundaryText,/1 \/ 1/);
   assert.match(boundaryText,/旧门禁 shadow/);
   assert.match(boundaryText,/执行证据覆盖/);
   assert.doesNotMatch(boundaryText,/序列成功率.*0\.0%/);
   await page.locator('#details .episode-button').first().click();
   assert.ok(await page.locator('#pane-media').isVisible());
   assert.match(await page.locator('#video-player').getAttribute('src'),/launch\/artifact/);
   assert.ok(await page.locator('#episode-note-panel').isHidden(),'legacy note endpoint unavailable');
   assert.ok(await page.locator('#workbench-annotation').isVisible(),'native review and notes available');
   await page.locator('#wb-annotation-save').waitFor({state:'visible'});
   await page.locator('#wb-annotation-notes').fill('修改后的备注');
   await page.locator('#wb-annotation-save').click();
   await page.waitForFunction(()=>document.getElementById('wb-annotation-message').textContent==='已保存');
   assert.match(await page.locator('#details').innerText(),/修改后的备注/);
   await page.evaluate(()=>window.benchmarkWorkbench.refresh());
   assert.match(await page.locator('#details').innerText(),/修改后的备注/);
   await page.locator('#tab-info').click();
   assert.ok(await page.locator('#pane-info').isVisible());
   await page.fill('#run-search','failed fixture');
   assert.equal(await page.locator('#runs .run-card').count(),1);
   await page.locator('#runs .run-card').click();
   assert.match(await page.locator('#details').innerText(),/回合/);
   await page.fill('#run-search','');
   await bounds(page,'2026 results','#page-results');
   await page.locator('#page-tab-launch').click();
   await page.locator('#launch-new-tab').click();
   await page.locator('#launch-service-mode input[value="new"]').check();
   assert.ok(await page.locator('#model-config').isVisible(),'2026 reuses shared inference creation');
   if(!await page.locator('#inference-panel').evaluate(e=>e.open))await page.locator('#inference-panel > summary').click();
   await page.locator('#inference-native-task option').waitFor({state:'attached'});
   assert.equal(await page.locator('#inference-device').inputValue(),'a100');
   assert.equal(await page.locator('#inference-checkpoint').inputValue(),'/official/radio','benchmark weights isolated');
   assert.ok(await page.locator('#inference-submit').isHidden(),'no separate inference submit in unified form');
   assert.ok(await page.locator('#launch-unified-submit').isVisible());
   assert.ok(await page.locator('#launch-task-label').isHidden(),'native task selected only in inference section');
   assert.equal(await page.inputValue('#launch-kind'),'new');
   assert.ok(await page.locator('#launch-new').isVisible(),'same evaluation form as 2025');
   assert.equal(await page.locator('#launch-n17').count(),0,'no separate native evaluation form');
   await bounds(page,'2026 launch','#page-launch');
   await page.locator('#page-tab-results').click();
   await page.selectOption('#benchmark-choice','b1k');
   await page.locator('#runs .run-card').first().waitFor({state:'visible'});
   await page.waitForFunction(()=>!document.querySelector('#runs [data-native-job]'));
   assert.ok(await page.locator('#result-compare-open').isVisible(),'legacy compare restored');
   await page.selectOption('#benchmark-choice','libero');
   await page.locator('#runs .run-card[title="libero/'+liberoEval.id+'"]').waitFor({state:'visible'});
   assert.equal(await page.locator('#libero-training-card').count(),0,'no separate LIBERO training implementation');
   await page.locator('#runs .run-card[title="libero/'+liberoEval.id+'"]').click();
   await page.locator('#details .episode-button').first().click();
   assert.match(await page.locator('#video-player').getAttribute('src'),/api\/benchmarks\/video/);
   await bounds(page,'LIBERO results','#page-results');
   await page.locator('#page-tab-launch').click();
   await page.locator('#launch-tree [data-launch-key^="eval:"]').first().waitFor({state:'attached'});
   await page.locator('#launch-new-tab').click();
   await page.locator('#launch-libero #bench-gpu option[value="0"]').waitFor({state:'attached'});
   assert.ok(await page.locator('#launch-policy-connection').isHidden(),'LIBERO must not retain another benchmark policy connection');
   await page.waitForFunction(()=>!document.getElementById('launch-check').disabled);
   await page.locator('#launch-check').click();
   await page.waitForFunction(()=>!document.getElementById('launch-submit').disabled);
   await page.locator('#libero-eval-trials').fill('3');
   assert.ok(await page.locator('#launch-submit').isDisabled(),'LIBERO uses shared preview invalidation');
   await bounds(page,'LIBERO launch','#page-launch');
   await page.locator('#page-tab-training').click();
   await page.locator('#train-new').click();
   await page.locator('#train-task-list input').first().waitFor({state:'attached'});
   await page.locator('[data-train-setup-step="3"]').click();
   await page.locator('#train-check').click();
   await page.waitForFunction(()=>document.getElementById('train-message').textContent.includes('配置检查通过'));
   await bounds(page,'LIBERO shared training','#train-config');
   await page.locator('#train-steps').fill('400');
   assert.ok(await page.locator('#train-plan-details').isHidden(),'training edits invalidate preview');
   assert.ok(await page.locator('#train-submit').isDisabled(),'training edits disable submit');
   if([1440,390].includes(width))await page.screenshot({path:output+'/libero-training-'+width+'.png',fullPage:true});
   await page.selectOption('#benchmark-choice','b1k2026');
   await page.evaluate(target=>window.workbenchNavigation.select(target),{type:'train',benchmark:'b1k2026',device:'a100',run:nativeTrain.run,arm:'baseline'});
   assert.ok(await page.locator('#train-pane-curve').isVisible(),'native detail uses the shared Loss pane');
   await page.locator('#train-tab-logs').click();
   assert.match(await page.locator('#train-log').innerText(),/native training log/);
   assert.equal(await page.locator('#train-detail-title').innerText(),'V0.0 · 训练01','shared training uses compact names');
   await page.locator('#train-tab-controls').click();
   assert.equal(await page.locator('#train-saved-checkpoint').inputValue(),'/native/checkpoint-4');
   await page.locator('#train-checkpoint-table [data-ck-eval]').first().click();
   assert.ok(await page.locator('#train-action-dialog').isVisible());
   await page.locator('#train-action-confirm').click();
   await page.waitForFunction(()=>document.getElementById('launch-checkpoint-summary').textContent.includes('fixture-sha256'));
   assert.equal(await page.locator('#inference-checkpoint').inputValue(),'/native/checkpoint-4');
   assert.ok(await page.locator('#launch-wizard-review').isVisible());
   await page.locator('#page-tab-training').click();
   await page.locator('#train-new').click();
   await page.waitForFunction(()=>document.querySelectorAll('#train-gpus input:checked').length===4);
   assert.equal(await page.locator('#train-gpus input:disabled').count(),4,'native recipe preserves four ranks');
   assert.ok(await page.locator('#train-fine-tuning').isDisabled(),'fixed native recipe cannot display an editable unused mode');
   assert.ok(await page.locator('#train-seed').isDisabled(),'fixed native recipe cannot display an editable unused seed');
   assert.ok(await page.locator('#train-enqueue').isDisabled(),'native queue unsupported');
   assert.ok(await page.locator('#train-clear-tasks').isDisabled(),'fixed native task cannot be silently ignored');
   assert.ok(await page.locator('#train-task-list input').first().isDisabled());
   assert.equal(await page.locator('#train-seed').inputValue(),'42');
   assert.ok(await page.locator('#train-native-vision').isChecked()===false,'native modules reflect the submitted template');
   assert.doesNotMatch(await page.locator('#train-native-components-summary').innerText(),/VLLN/,'N1.7 does not claim unused modules');
   assert.match(await page.locator('#train-review').innerText(),/不启用训练内验证/);
   assert.match(await page.locator('#train-submit-summary').innerText(),/2 步暂停 \/ 4 步停止/);
   assert.match(await page.locator('#train-recommendation-status').innerText(),/待验收/);
   assert.doesNotMatch(await page.locator('#train-native-context').innerText(),/缺少/,'native template supplies its own training context');
   assert.match(await page.locator('#train-split').innerText(),/180.*20/);
   await page.selectOption('#benchmark-choice','b1k');
   await page.locator('#train-new').click();
   await page.waitForFunction(()=>document.querySelector('#train-version option[value="V_1"]'));
   assert.ok(await page.locator('#train-test-id').isEnabled(),'legacy identity restored');
   assert.ok(await page.locator('#train-fine-tuning').isEnabled(),'legacy tuning restored');
   assert.ok(await page.locator('#train-seed').isEnabled(),'legacy seed restored');
   assert.ok(await page.locator('#train-enqueue').isEnabled(),'legacy queue restored');
   assert.equal(await page.locator('#train-gpus input:disabled').count(),0,'native device lock cleared on benchmark switch');
   await page.selectOption('#benchmark-choice','mikasa');
   await page.selectOption('#benchmark-choice','simpler');
   await page.selectOption('#benchmark-choice','b1k');
   await page.locator('#page-tab-registry').click();
   const frame=page.frameLocator('#registry-frame');
   await frame.locator('#resource-browser .storage-entry').first().waitFor({state:'visible'});
   assert.equal(await frame.locator('#res-rows details[data-directory]').count(),0,'flat resource list');
   assert.ok(await frame.locator('#res-rows .resource-text-row').count()>0,'text-only resource rows');
   await bounds(page,'resources','#page-registry');
   assert.ok(await frame.locator('header.registry-header').evaluate(e=>e.getBoundingClientRect().height===0),'no repeated resource header');
   assert.equal(await frame.locator('[data-v="res"]').evaluate(e=>getComputedStyle(e).backgroundColor),'rgb(239, 244, 255)');
   assert.ok(await frame.locator('body').evaluate(()=>document.documentElement.scrollWidth<=innerWidth+2),'iframe overflow');
   if([1440,390].includes(width))await page.screenshot({path:output+'/resources-'+width+'.png',fullPage:true});
   await frame.locator('[data-v="downloads"]').click();
   await frame.locator('#resource-download-summary strong').first().waitFor({state:'visible'});
   assert.ok(await frame.locator('body').evaluate(()=>document.documentElement.scrollWidth<=innerWidth+2),'downloads iframe overflow');
   if([1440,390].includes(width))await page.screenshot({path:output+'/downloads-'+width+'.png',fullPage:true});
   await frame.locator('[data-v="disks"]').click();
   await frame.locator('.storage-disk progress').first().waitFor({state:'visible'});
   await page.goto(base+'/ai?experiment=experiment_01');
   await page.locator('.workflow-node').first().waitFor({state:'visible'});
   await bounds(page,'experiments','#agent-board');
   if([1440,390].includes(width))await page.screenshot({path:output+'/experiments-'+width+'.png',fullPage:true});
   if(width===1440){
     const nativePolicies=[{pid:55,start_ticks:456,port:8033,host:'127.0.0.1',gpu_index:0,state:'ready',checkpoint:'/official/radio',checkpoint_sha256:'radio-sha',benchmark:'b1k2026',version:'V_0_0',method:'official',task_name:'turning_on_radio',language:{mode:'task_description'}},...[8034,8035].map((port,index)=>({pid:56+index,start_ticks:457+index,port,host:'172.28.62.17',gpu_index:index,state:'ready',checkpoint:'/native/checkpoint-4',checkpoint_sha256:'fixture-sha256',benchmark:'b1k2026',version:'V_0_0',method:'self_trained',task_name:'make_microwave_popcorn',language:{mode:'task_description'},serve_spec:{training_identity:{tasks:[40],language_mode:'task_description',run_id:nativeTrain.run}}}))];
     await page.route('**/api/inference/jobs?**',r=>new URL(r.request().url()).searchParams.get('benchmark')==='b1k2026'?r.fulfill({json:{jobs:nativePolicies}}):r.fallback());
     await page.goto(base+'/?page=launch&benchmark=b1k2026&embedded=1');
     await page.waitForFunction(()=>typeof window.unifiedWorkbenchPanel?.select==='function');
     await page.evaluate(()=>window.unifiedWorkbenchPanel.select({type:'new',page:'launch'}));
     await page.locator('#launch-gpu option[value="0"]').waitFor({state:'attached'});
     await page.locator('#launch-service option[value="127.0.0.1:8033"]').waitFor({state:'attached'});
     await page.selectOption('#launch-service','127.0.0.1:8033');
     assert.ok(await page.locator('#launch-unified-submit').isVisible());
     assert.ok(await page.locator('#launch-check').isHidden(),'normal launch checks run server-side');
     assert.ok(await page.locator('#inference-submit').isHidden());
     await page.fill('#launch-seed','37');
     await page.locator('#launch-new > details > summary').click();
     await page.fill('#launch-tag','V0.0 / N1.7：共用表单验证');
     await page.uncheck('#launch-video');
     const radioRequest=await page.evaluate(()=>collectUnifiedRequest());
     assert.equal(radioRequest.inference,null,'reuse does not create another service');
     assert.equal(radioRequest.evaluation.seed,37);
     assert.equal(radioRequest.evaluation.notes,'V0.0 / N1.7：共用表单验证');
     assert.equal(radioRequest.evaluation.record_video,false);
     assert.equal(radioRequest.device,'local');
     assert.equal(radioRequest.evaluation.policy_port,8033);
     assert.equal(await page.evaluate(()=>collectUnifiedRequest().id),radioRequest.id,'same draft has same submission ID');
     await page.fill('#launch-instance','1');
     await page.locator('#launch-service option[value="172.28.62.17:8034"]').waitFor({state:'attached'});
     await page.selectOption('#launch-service','172.28.62.17:8034');
     await page.selectOption('#launch-mode','single2');
     await page.fill('#launch-total-episodes','10');
     await page.check('#launch-video');
     await page.selectOption('#launch-video-steps','48');
     await page.fill('#launch-instance','0');
     await page.fill('#launch-instance2','1');
     assert.equal(await page.inputValue('#launch-task'),'40','task follows exact selected checkpoint');
     const dualRequest=(await page.evaluate(()=>collectUnifiedRequest())).evaluation;
     assert.deepEqual(dualRequest.instances,[0,1]);
     assert.deepEqual(dualRequest.policy_endpoints,[{host:'172.28.62.17',port:8034},{host:'172.28.62.17',port:8035}]);
     assert.equal(dualRequest.checkpoint_sha256,'fixture-sha256');
     assert.equal(dualRequest.seed,37);
     assert.equal(dualRequest.rollouts,5);
     assert.equal(dualRequest.video_steps_per_render,48);
     await page.fill('#launch-seed','38');
     assert.equal((await page.evaluate(()=>collectUnifiedRequest())).evaluation.seed,38);
     assert.ok(await page.locator('#launch-wizard-review').isVisible());
     assert.ok(await page.locator('.launch-sidebar').isVisible());
     const unifiedPosts=[];
     await page.route('**/api/launch/pipeline',r=>{
       const payload=r.request().postDataJSON();unifiedPosts.push(payload);
       return r.fulfill({json:{job:{id:payload.id,benchmark:payload.benchmark,state:'queued',request:payload,message:'fixture queued'}}});
     });
     await page.locator('#launch-unified-submit').click();
     await page.waitForFunction(()=>document.getElementById('launch-overview').hidden===false);
     assert.equal(unifiedPosts.length,1,'one click sends one combined request');
     assert.equal(unifiedPosts[0].evaluation.seed,38);
     await page.unroute('**/api/launch/pipeline');
     const switchEmbedded=async benchmark=>{
       await page.evaluate(async benchmark=>{const selector=document.getElementById('benchmark-choice');selector.value=benchmark;selector.dispatchEvent(new Event('change'));await window.unifiedWorkbenchPanel.select({type:'new',page:'launch'});},benchmark);
       await page.waitForFunction(()=>document.getElementById('launch-wizard-header').hidden===false);
         };
     await switchEmbedded('b1k');
     assert.ok(await page.locator('#launch-repetitions').isEnabled(),'2025 multi-round control restored');
     assert.ok(await page.locator('#launch-task').isEnabled());
     assert.ok(await page.locator('#launch-version').evaluate(e=>!e.readOnly));
     await page.selectOption('#launch-mode','dual2');
     await page.fill('#launch-repetitions','3');
     await page.fill('#launch-seed','19');
     await page.selectOption('#launch-kind','restore');
     assert.ok(await page.locator('#launch-restore').isVisible(),'2025 stage restoration remains usable');
     await page.selectOption('#launch-kind','new');
     await switchEmbedded('b1k2026');
     assert.equal(await page.inputValue('#launch-mode'),'single2','native draft restored');
     assert.equal(await page.inputValue('#launch-seed'),'38');
     assert.ok(await page.locator('#launch-total-episodes').isEnabled());
     await switchEmbedded('b1k');
     assert.equal(await page.inputValue('#launch-mode'),'dual2','legacy draft restored');
     assert.equal(await page.inputValue('#launch-repetitions'),'3');
     assert.equal(await page.inputValue('#launch-seed'),'19');
     await page.goto(base+'/?page=results&benchmark=b1k2026&embedded=1');
     await page.evaluate(()=>window.unifiedWorkbenchPanel.select({type:'eval',benchmark:'b1k2026',run:'native-radio'}));
     await page.locator('#evaluation-actions [data-evaluation-action="resume"]').click();
     await page.locator('#launch-resume').waitFor({state:'visible'});
     assert.equal(await page.inputValue('#launch-resume-run'),'b1k2026/native-radio');
     assert.ok(await page.locator('#launch-policy-connection').isVisible(),'resume reuses shared ready-service selection');
     await page.locator('#launch-service option[value="127.0.0.1:8033"]').waitFor({state:'attached'});
     await page.selectOption('#launch-service','127.0.0.1:8033');
     await page.fill('#launch-resume-count','7');
     const appendPreview=page.waitForRequest(r=>r.url().includes('/api/launch/preview')&&r.method()==='POST');
     await page.locator('#launch-check').click();
     const appendRequest=(await appendPreview).postDataJSON();
     assert.equal(appendRequest.resume_from,nativeEvaluation.folder);
     assert.equal(appendRequest.additional_episodes,7);
     assert.equal(appendRequest.benchmark,'b1k2026');
     assert.equal(appendRequest.policy_port,8033);
     await page.waitForFunction(()=>!document.getElementById('launch-submit').disabled);
     await page.fill('#launch-resume-count','8');
     assert.ok(await page.locator('#launch-submit').isDisabled(),'editing append budget invalidates preview');
     await page.evaluate(()=>window.benchmarkWorkbench.refresh());
     assert.equal(await page.inputValue('#launch-resume-run'),'b1k2026/native-radio','refresh retains append target');
     await page.goto(base+'/?page=results&benchmark=b1k2026&embedded=1');
     await page.evaluate(()=>window.unifiedWorkbenchPanel.select({type:'eval',benchmark:'b1k2026',run:'native-radio'}));
     const deletions=[];
     await page.route('**/api/launch/delete',r=>{
       const body=r.request().postDataJSON();deletions.push(body);
       return r.fulfill({json:body.preview?{state:'preview',expected_output:'/fixture/eval001',expected_cleanup_digest:'fixture-digest'}:{state:'deleted',message:'fixture deletion'}});
     });
     page.once('dialog',dialog=>dialog.accept());
     await page.locator('#evaluation-actions [data-evaluation-action="delete"]').click();
     await page.waitForFunction(()=>!document.querySelector('#evaluation-actions button:disabled'));
     assert.equal(deletions.length,2,'delete preview precedes confirmation request');
     assert.equal(deletions[0].preview,true);assert.equal(deletions[0].run,nativeEvaluation.folder);
     assert.equal(deletions[1].confirm,true);assert.equal(deletions[1].expected_cleanup_digest,'fixture-digest');
   }
   assert.deepEqual(errors,[],'JavaScript errors at '+width);
   console.log('Responsive workspace checks passed at '+width+'px');
   await page.close();
  }
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
