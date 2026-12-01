// Canonical evaluation history in the shared UI; all network requests are fixtures.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {routeAll,bounds,base}=require('./workbench_layout_browser.cjs');
const folder=(train,step,task,number)=>`Output/B1k2026/v0/v00/${train}/step${step}/eval/task${task}/eval${number}`;
const evaluation=(id,train,step,task,number,state='complete')=>({id,kind:'b1k2026_websocket',benchmark:'b1k2026',version:'V_0_0',
 state,folder:folder(train,step,task,number),task_id:Number(task),rollouts:10,native_metrics:[],device:'local',
 policy_identity:{checkpoint:`/fixture/${train}/step${step}/checkpoint`}});
const evaluations=[evaluation('later','train002','004000','040','003'),evaluation('high-step','train001','006000','040','001'),
 evaluation('low-step','train001','002000','000','003'),evaluation('other-task','train001','006000','000','001'),
 evaluation('official','official','000000','040','004'),
 {...evaluation('unlinked','train001','002000','000','009'),folder:'historical-original-id',policy_identity:{}},
 evaluation('active','train001','006000','040','005','running'),evaluation('queued','train002','004000','040','007','queued')];
const policy={benchmark:'b1k2026',version:'V_0_0',host:'127.0.0.1',port:8033,gpu_index:0,
 checkpoint:'/fixture/train001/step006000/checkpoint',state:'ready',pid:11,start_ticks:1,log_tail:'current-process-log'};
// Ownership survives a different endpoint and service process. Reusing an endpoint does not change ownership.
Object.assign(evaluations.find(e=>e.id==='high-step'),{policy_host:policy.host,policy_port:8034});
Object.assign(evaluations.find(e=>e.id==='high-step').policy_identity,{pid:12,start_ticks:1});
Object.assign(evaluations.find(e=>e.id==='low-step'),{policy_host:policy.host,policy_port:8033});
(async()=>{
 const browser=await chromium.launch({args:['--no-sandbox']});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1050}});
  await routeAll(page);
  await page.route('**/api/inference/jobs?**',route=>{
   const query=new URL(route.request().url()).searchParams;
   return query.get('benchmark')==='b1k2026'?route.fulfill({json:{jobs:query.get('device')==='a100'?
    [policy,{...policy,pid:12,port:8034,state:'stopped',log_tail:'historical-process-log'},{...policy,pid:13,port:8035,state:'failed'}]:[]}}):route.fallback();
  });
  await page.route('**/api/launch/jobs?**',route=>new URL(route.request().url()).searchParams.get('benchmark')==='b1k2026'?
   route.fulfill({json:{jobs:evaluations}}):route.fallback());
  await page.route('**/api/launch/pipeline?**',route=>route.fulfill({json:{jobs:[
   {id:'failed-before-eval',benchmark:'b1k2026',state:'failed',message:'fixture failed before evaluation',request:{evaluation:{}}}]}}));
  await page.goto(base+'/?page=launch&benchmark=b1k2026');
  await page.locator('#launch-tree [data-launch-key="eval:later"]').waitFor({state:'attached'});
  assert.deepEqual(await page.evaluate(policy=>{
   const check=overrides=>launchCheckpointMatches(policy,{...policy,...overrides});
   return [check({pid:99,port:8040}),check({checkpoint_sha256:'new-hash'}),
    launchCheckpointMatches({...policy,checkpoint_sha256:'old-hash'},{...policy,checkpoint_sha256:'new-hash'}),
    check({checkpoint:'/fixture/train002/step006000/checkpoint'}),
    launchCheckpointMatches({host:policy.host,port:policy.port},{host:policy.host,port:policy.port})];
  },policy),[true,true,false,false,false],'checkpoint ownership uses recorded identity, never a bare endpoint');
  const history=page.locator('#launch-tree .launch-list-section-wrap').last();
  assert.equal(await history.locator('[data-launch-key^="service:"]').count(),0,'inference processes are not evaluation history');
  assert.equal(await history.locator('[data-launch-key^="pipeline:"]').count(),0,'failed startup requests are not completed evaluations');
  assert.equal(await history.locator('[data-launch-key^="eval:"]').count(),6);
  await page.evaluate(()=>{launchSelectedKey='pipeline:failed-before-eval';renderUnifiedLaunch();});
  assert.match(await page.locator('#launch-unified-detail').innerText(),/fixture failed before evaluation/,'current startup errors remain inspectable without polluting history');
  const pathFor=id=>page.locator(`[data-launch-key="eval:${id}"]`).evaluate(button=>{
   const path=[];for(let p=button.parentElement;p;p=p.parentElement)if(p.matches('details[data-launch-group]'))path.unshift(p.querySelector(':scope > summary > span').textContent);
   return [...path,button.querySelector('strong').textContent];
  });
  assert.deepEqual(await pathFor('high-step'),['V_0','V_0_0','train_001','step_006000','task_040','eval_001']);
  assert.deepEqual(await pathFor('other-task'),['V_0','V_0_0','train_001','step_006000','task_000','eval_001']);
  assert.deepEqual(await pathFor('official'),['V_0','V_0_0','official','step_000000','task_040','eval_004']);
  assert.equal((await pathFor('unlinked')).at(-1),'unlinked','unregistered history retains its original ID');
  assert.ok((await pathFor('unlinked')).includes('未关联记录'));
  const order=await history.locator('[data-launch-key]').evaluateAll(nodes=>nodes.map(n=>n.dataset.launchKey));
  assert.ok(order.indexOf('eval:low-step')<order.indexOf('eval:high-step'),'optimizer steps sort numerically');
  assert.ok(order.indexOf('eval:other-task')<order.indexOf('eval:high-step'),'task folders remain separate and ordered');
  assert.ok(order.indexOf('eval:high-step')<order.indexOf('eval:later'),'training runs remain separate and ordered');
  await page.evaluate(()=>{document.querySelectorAll('#launch-tree details').forEach(d=>d.open=true);});
  const step=page.locator('[data-launch-section="active"] details[data-directory-kind="step"]').filter({has:page.locator(':scope > summary > span',{hasText:'step_006000'})});
  await step.locator(':scope > summary').click();
  const detail=page.locator('#launch-unified-detail');
  assert.match(await detail.locator('h2').innerText(),/step_006000/,'step opens a checkpoint overview');
  assert.equal(await detail.locator('[data-linked-key="eval:high-step"]').count(),1,'previous process and endpoint belong to the same checkpoint');
  assert.equal(await detail.locator('[data-linked-key="eval:other-task"]').count(),1,'checkpoint contains evaluations from every task');
  assert.equal(await detail.locator('[data-linked-key="eval:low-step"]').count(),0,'endpoint reuse cannot move another checkpoint into this one');
  assert.deepEqual(await detail.locator('[data-checkpoint-task]').evaluateAll(nodes=>nodes.map(n=>n.dataset.checkpointTask)),['task_000','task_040']);
  assert.ok((await detail.innerText()).indexOf('权重评估')<(await detail.innerText()).indexOf('推理运行信息'),'evaluation ownership is primary');
  assert.equal(await page.locator('#launch-tree [data-launch-key^="service:"]').count(),0,'runtime services are not directory leaves');
  for(const width of [1440,1024,768,390,320]){
   await page.setViewportSize({width,height:1050});
   await bounds(page,'checkpoint overview at '+width,'#page-launch');
   await detail.locator('[data-linked-key="eval:high-step"]').click({trial:true});
  }
  await page.setViewportSize({width:1440,height:1050});
  await detail.locator('[data-detail-fold="runtime"] > summary').click();
  await detail.locator('[data-linked-key^="service:"]').click();
  assert.match(await detail.locator('h2').innerText(),/step_006000.*推理运行详情/);
  await detail.locator('[data-launch-action="use"]').click({trial:true});
  await detail.locator('[data-launch-action="stop"]').click({trial:true});
  await detail.locator('[data-open-checkpoint]').click();
  await page.evaluate(()=>renderUnifiedLaunch());
  assert.match(await detail.locator('h2').innerText(),/step_006000/,'refresh keeps checkpoint selection');
  await page.locator('[data-launch-key="eval:high-step"]').click();
  assert.match(await page.locator('#launch-unified-detail').innerText(),/eval_001/);
  assert.match(await detail.innerText(),/所属权重.*step_006000/s);
  assert.equal(await detail.locator('[data-detail-fold="runtime"]').getAttribute('open'),null,'runtime information is secondary and folded by default');
  await detail.locator('[data-detail-fold="runtime"] > summary').click();
  assert.match(await detail.innerText(),/评估时连接.*8034/s,'historical endpoint remains recorded independently of current services');
  await page.evaluate(()=>renderUnifiedLaunch());
  assert.ok(await detail.locator('[data-detail-fold="runtime"]').evaluate(d=>d.open),'refresh preserves runtime disclosure');
  await detail.locator('[data-launch-detail-tab="logs"]').click();
  assert.match(await detail.innerText(),/historical-process-log/);
  assert.doesNotMatch(await detail.innerText(),/current-process-log/,'historical evaluation logs retain the exact process association');
  await detail.locator('[data-launch-detail-tab="overview"]').click();
  await detail.locator('[data-open-checkpoint]').click();
  await detail.locator('[data-linked-key="eval:high-step"]').click();
  const train=history.locator('details[data-directory-kind="train"]').filter({has:page.locator(':scope > summary > span',{hasText:'train_001'})});
  await train.locator(':scope > summary').click();
  assert.equal(await train.evaluate(d=>d.open),false);
  await page.evaluate(()=>renderUnifiedLaunch());
  assert.equal(await train.evaluate(d=>d.open),false,'polling preserves manual collapse');
  assert.equal(await page.locator('[data-launch-section="active"] [data-open-checkpoint]').count(),1,'ready service remains accessible through its checkpoint');
  for(const width of [1440,768,390,320]){
   await page.setViewportSize({width,height:1050});await bounds(page,'evaluation history at '+width,'#page-launch');
  }
  await page.selectOption('#benchmark-choice','libero');
  await page.locator('#launch-tree [data-launch-key^="eval:"]').first().waitFor({state:'attached'});
  assert.equal(await page.locator('#launch-tree [data-launch-key^="service:"]').count(),0);
  await page.selectOption('#benchmark-choice','b1k');
  await page.waitForFunction(()=>window.benchmarkWorkbench.current()==='b1k'&&launchTreeRows.some(r=>r.key==='eval:e3'));
  assert.equal(await page.locator('#launch-tree [data-launch-key="eval:high-step"]').count(),0);
  await page.selectOption('#benchmark-choice','b1k2026');
  await page.locator('[data-launch-key="eval:high-step"]').waitFor({state:'attached'});
  assert.deepEqual(await pathFor('high-step'),['V_0','V_0_0','train_001','step_006000','task_040','eval_001']);
  console.log('PASS: checkpoint-owned evaluations across service lifetimes, task grouping, exact process logs, evaluation-only history, canonical hierarchy, numeric ordering, refresh/click/collapse, responsive layout and benchmark switching.');
 }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
