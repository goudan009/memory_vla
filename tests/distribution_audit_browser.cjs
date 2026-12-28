// CPU-only Chromium regression. Real Workbench HTML and SVG; all HTTP is intercepted by fixtures.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const {base,routeAll}=require('./workbench_layout_browser.cjs');
const ui=path.join(__dirname,'../workbench/ui');
const htmlLabel='左臂 <b>不是 HTML</b>';
const physical={edges:[-.2,0,.4,.5],counts:[2,10,8]};
const normalized={edges:[-1,-.5,0,.5,1],counts:[1,7,7,5]};
const sample={count:20,q01:-.1,q99:.2,effective_min:-.1,effective_max:.2,midpoint:.05,
  zero_normalized:-1/3,zero_normalized_raw:-1/3,range_ratio:2,one_sided:false,
  still_fraction:.1,clip_fraction:0,clip_low_fraction:0,clip_high_fraction:0,flags:[],physical_hist:physical,normalized_hist:normalized};
const report={schema_version:1,horizon:16,frame_count:20,episode_count:2,profile:'synthetic',warnings:['验证 fixture'],channels:[
  {id:'base',name:'平移',group:'base',mode:'absolute',unit:'m/s',bounds_source:'meta/stats.json',steps:[{...sample,k:null,still_fraction:null}]},
  {id:'joint',name:htmlLabel,group:'left_arm',mode:'relative',unit:'rad',bounds_source:'empirical_view',steps:Array.from({length:16},(_,k)=>k===7?
    {...sample,k,q01:0,q99:.2,effective_min:0,zero_normalized:-1,zero_normalized_raw:-1,range_ratio:null,one_sided:true,clip_fraction:.1,clip_high_fraction:.1,flags:['zero_wall','range_imbalance','clipping']}:{...sample,k})}
]};
(async()=>{
  const opts={args:['--disable-gpu','--no-sandbox']};
  if(process.env.CHROMIUM_PATH) opts.executablePath=process.env.CHROMIUM_PATH;
  const browser=await chromium.launch(opts);
  try {
    const page=await browser.newPage({viewport:{width:1140,height:900},serviceWorkers:'block'});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await routeAll(page);
    for(const file of ['distribution_audit.js','distribution_audit.css']) {
      await page.route('**/'+file+'*',r=>r.fulfill({contentType:file.endsWith('.js')?'application/javascript':'text/css',body:fs.readFileSync(path.join(ui,file),'utf8')}));
    }
    const calls=[],bad='B / other';
    const views=[{id:'A/train',label:'训练集 A'},{id:bad,label:'另一个数据视图'}];
    let mode='missing',listViews=views,scanDone;
    await page.route('**/api/data/distribution**',async r=>{
      const req=r.request(),{pathname,searchParams}=new URL(req.url());
      calls.push([req.method(),pathname,searchParams.get('dataset_id')]);
      if(pathname.endsWith('/datasets')) return r.fulfill({json:{datasets:listViews}});
      if(pathname.endsWith('/refresh')){
        assert.deepEqual(req.postDataJSON(),{dataset_id:'A/train'});
        await new Promise(resolve=>{scanDone=resolve;});
        mode='ready';return r.fulfill({json:{dataset_id:'A/train',status:'ready',report}});
      }
      const id=searchParams.get('dataset_id');
      if(id===bad)return r.fulfill({json:{dataset_id:bad,status:'stale'}});
      if(mode==='error')return r.fulfill({status:422,json:{error:'统计文件格式错误'}});
      if(mode==='empty')return r.fulfill({json:{dataset_id:id,status:'ready',report:{...report,channels:[]}}});
      return r.fulfill({json:{dataset_id:id,status:mode,report:mode==='ready'?report:undefined}});
    });
    await page.goto(base+'/?page=registry');
    const frame=page.frameLocator('#registry-frame'),panel=frame.locator('#resource-distribution'),status=frame.locator('#dist-status');
    await panel.waitFor();
    assert.equal(calls.length,0,'collapsed panel must never scan or enumerate data');
    await panel.locator('summary').click();
    await status.filter({hasText:'还没有缓存'}).waitFor();
    assert.deepEqual(calls.map(x=>x[0]),['GET','GET']);
    await frame.locator('#dist-refresh').click();
    await status.filter({hasText:'正在用 CPU'}).waitFor();
    assert.equal(await frame.locator('#dist-refresh').isDisabled(),true);
    await frame.locator('#dist-dataset').selectOption(bad);
    await status.filter({hasText:'旧缓存已过期'}).waitFor();
    scanDone();
    await frame.locator('#dist-dataset').selectOption('A/train');
    await frame.locator('#dist-totals').filter({hasText:'1 / 2 通道告警'}).waitFor();
    const selected=frame.locator('#dist-rows tr').first();
    assert.equal(await selected.getAttribute('data-id'),'joint','all-step alarm sorts first');
    assert.equal(await selected.locator('b').count(),0,'labels must never be interpreted as HTML');
    assert.equal(await frame.locator('#dist-step').inputValue(),'7');
    assert.equal(await frame.locator('#dist-step option').count(),16);
    assert.equal(await frame.locator('#dist-charts figure').count(),2);
    assert.equal(await frame.locator('#dist-trend svg circle').count(),16);
    assert.match(await frame.locator('#dist-charts').innerText(),/实际越界截断占比 10%/);
    assert.match(await frame.locator('#dist-metrics').innerText(),/本视图实测（非训练统计）/);
    await frame.locator('#dist-step').selectOption('0');
    assert.match(await frame.locator('#dist-charts').innerText(),/实际越界截断占比 0%/);
    const plot=frame.locator('#dist-charts');
    assert.deepEqual(await plot.locator('svg').first().locator('.dist-bin title').allTextContents(),['-0.2 至 0：2 个样本','0 至 0.4：10 个样本','0.4 至 0.5：8 个样本']);
    const widths=await plot.locator('svg').first().locator('.dist-bin').evaluateAll(bars=>bars.map(b=>b.width.baseVal.value));
    assert.ok(Math.abs(widths[1]/widths[0]-2)<1e-5,'non-uniform physical bin edges must control widths');
    for(const width of [1140,390,320]){
      await page.setViewportSize({width,height:820});
      assert.ok(await panel.evaluate(p=>p.scrollWidth<=p.clientWidth+1),'panel overflow at '+width);
    }
    await frame.locator('#dist-rows [data-id=base] button').click();
    assert.equal(await frame.locator('#dist-step-label').isVisible(),false);
    assert.equal(await frame.locator('#dist-trend svg').count(),0);
    assert.match(await frame.locator('#dist-metrics').innerText(),/静止（\|偏移\| < 0.1°）：—/);
    mode='error';await frame.locator('#dist-list').click();await status.filter({hasText:'统计文件格式错误'}).waitFor();
    assert.equal(await frame.locator('#dist-report').isVisible(),false);
    mode='empty';await frame.locator('#dist-list').click();await status.filter({hasText:'没有可显示的动作通道'}).waitFor();
    listViews=[];await frame.locator('#dist-list').click();await status.filter({hasText:'没有可供排查'}).waitFor();
    assert.equal(await frame.locator('#dist-refresh').isDisabled(),true);
    assert.equal(calls.filter(c=>c[0]==='POST').length,1,'browsing must never trigger additional scans');
    assert.deepEqual(errors,[]);
    console.log('Distribution UI: Workbench entry, cache/race/error/empty states, chart bins, channel/k selection, escaping and mobile layout passed.');
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
