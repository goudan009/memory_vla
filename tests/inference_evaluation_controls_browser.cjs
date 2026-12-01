// Shared launch controls in a real browser; all API requests use local fixtures.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {routeAll,bounds,base}=require('./workbench_layout_browser.cjs');

(async()=>{
 const browser=await chromium.launch({args:['--no-sandbox']});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1050}});
  await routeAll(page);
  let release,entered;
  const requested=new Promise(resolve=>entered=resolve);
  const gate=new Promise(resolve=>release=resolve);
  await page.route('**/api/inference/options?**',async route=>{
   entered();await gate;await route.fallback();
  });
  await page.goto(base+'/?page=launch&benchmark=b1k2026');
  await page.locator('#launch-new-tab').click();
  await page.locator('#launch-service-mode input[value="new"]').check();
  await requested;
  assert.ok(await page.locator('#launch-unified-submit').isDisabled(),'loading prevents submission');
  release();
  await page.waitForFunction(()=>!inferenceLoading&&!!inferenceOptions);
  assert.ok(await page.locator('#launch-unified-submit').isEnabled(),'loading completion must restore submission without another edit');
  await page.unroute('**/api/inference/options?**');
  assert.ok(await page.locator('#inference-version').isHidden(),'one version needs no filter');
  assert.ok(await page.locator('#inference-weight-path').isHidden(),'native launch requires a registered checkpoint');
  assert.ok(await page.locator('#inference-native-task').isHidden(),'single supported task is shown as text');
  assert.match(await page.locator('#inference-fixed-task').innerText(),/Task0/);
  await page.locator('#inference-advanced > summary').click();
  assert.ok(await page.locator('#inference-source').isHidden(),'managed paths must not look editable');
  assert.match(await page.locator('#inference-managed-details').innerText(),/\/env\/bin\/python/);
  await page.selectOption('#launch-mode','dual1');
  assert.ok(await page.locator('#launch-gpu').isHidden(),'dual GPU choice is a fixed description');
  assert.match(await page.locator('#launch-gpu-fixed').innerText(),/0.*1/);
  await page.selectOption('#launch-mode','single1');
  assert.ok(await page.locator('#launch-gpu').isEnabled(),'single GPU choice restores editing');
  await page.route('**/api/inference/options?**',r=>r.fulfill({status:503,json:{error:'fixture device offline'}}));
  await page.locator('#inference-reload').click();
  await page.waitForFunction(()=>!inferenceLoading);
  assert.ok(await page.locator('#inference-message').isVisible(),'load failures must not be hidden by wizard styling');
  assert.match(await page.locator('#inference-message').innerText(),/fixture device offline/);
  assert.ok(await page.locator('#launch-unified-submit').isEnabled(),'failed read must not leave a stale loading lock');
  await page.unroute('**/api/inference/options?**');
  await page.locator('#inference-reload').click();
  await page.waitForFunction(()=>!inferenceLoading);
  assert.ok(await page.locator('#inference-message').isHidden(),'successful retry clears obsolete error');
  await page.locator('#inference-advanced > summary').click();
  for(const width of [1440,1024,768,390,320]){
   await page.setViewportSize({width,height:1050});
   await bounds(page,'new evaluation at '+width,'#launch-create');
   for(const selector of ['#launch-service-mode input[value="new"]','#inference-device','#inference-gpu','#inference-weight','#launch-mode','#launch-total-episodes','#launch-video','#launch-video-steps','#launch-unified-submit']){
    await page.locator(selector).click({trial:true});
   }
  }
  await page.setViewportSize({width:1440,height:1050});
  await page.selectOption('#benchmark-choice','b1k');
  await page.locator('#launch-new-tab').click();
  await page.locator('#launch-service-mode input[value="new"]').check();
  await page.waitForFunction(()=>!inferenceLoading&&inferenceOptions);
  assert.ok(await page.locator('#inference-version').isVisible(),'legacy version filtering remains available');
  assert.ok(await page.locator('#inference-weight-path').isVisible(),'legacy custom paths remain available');
  await page.selectOption('#benchmark-choice','libero');
  await page.locator('#launch-new-tab').click();
  await page.locator('#launch-libero').waitFor({state:'visible'});
  assert.ok(await page.locator('#model-config').isHidden(),'LIBERO loads its own policy');
  await page.selectOption('#benchmark-choice','b1k2026');
  await page.locator('#launch-new-tab').click();
  await page.locator('#launch-service-mode input[value="new"]').check();
  await page.waitForFunction(()=>!inferenceLoading&&inferenceOptions);
  assert.ok(await page.locator('#inference-version').isHidden(),'native capability restored after round trip');
  assert.ok(await page.locator('#launch-unified-submit').isEnabled());
  assert.ok(await page.locator('#launch-check').isHidden(),'one primary submission action');
  const submissions=[];
  await page.route('**/api/launch/pipeline?**',route=>route.fulfill({json:{jobs:[]}}));
  await page.route('**/api/launch/pipeline',route=>{
   const request=route.request().postDataJSON();submissions.push(request);
   return route.fulfill({json:{job:{id:request.id,state:'queued',benchmark:request.benchmark,request}}});
  });
  await page.locator('#launch-service-mode input[value="reuse"]').check();
  await page.selectOption('#launch-service','127.0.0.1:8033');
  await page.fill('#launch-tag','V0.0 UI control verification');
  await page.locator('#launch-unified-submit').click();
  await page.locator('#launch-overview').waitFor({state:'visible'});
  assert.equal(submissions.length,1,'one click submits one evaluation request');
  assert.equal(submissions[0].inference,null,'reuse does not reload the model');
  assert.equal(submissions[0].evaluation.policy_host,'127.0.0.1');
  assert.equal(submissions[0].evaluation.policy_port,8033);
  assert.equal(submissions[0].evaluation.use_existing_policy,true);
  assert.equal(submissions[0].evaluation.notes,'V0.0 UI control verification');
  await page.goto(base+'/?page=launch&benchmark=b1k2026&embedded=1');
  await page.locator('#launch-new-tab').click();
  await page.locator('#launch-service-mode input[value="new"]').check();
  await page.waitForFunction(()=>!inferenceLoading&&inferenceOptions&&!launchDeviceLoading);
  for(const width of [1440,390,320]){
   await page.setViewportSize({width,height:1050});
   await bounds(page,'embedded evaluation at '+width,'#launch-create');
   await page.locator('#inference-device').click({trial:true});
   await page.locator('#launch-video').click({trial:true});
   await page.locator('#launch-unified-submit').click({trial:true});
  }
  console.log('PASS: loading recovery, visible errors, fixed fields, clickable controls, responsive layout and benchmark round trip; no live writes.');
 }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
