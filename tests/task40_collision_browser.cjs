/* Offline browser test: real component, serialized backend fixture, no workbench jobs. */
const assert=require('node:assert/strict');
const {execFileSync}=require('node:child_process');
const fs=require('node:fs'),path=require('node:path');
const root=path.join(__dirname,'..');
let playwright;
try{playwright=require('playwright');}catch{playwright=require('../outputs/browser-tools/node_modules/playwright');}
const data=JSON.parse(execFileSync(process.env.PYTHON||'python3',['-c',`
import json
from workbench.artifacts.task40_collision import summarize
totals={'global':[['gripper','counter_1/<mark>safe text</mark>',3,1]]}
source=dict(summarize([],totals),status='complete',scope='engineering',revision='test')
batches=[dict(source,run='b1k2026/'+k) for k in ('a','b')]
print(json.dumps([source,dict(source,batches=batches)],allow_nan=False))
`],{cwd:root}));
(async()=>{
  const browser=await playwright.chromium.launch({headless:true,...(process.env.CHROMIUM_PATH?{executablePath:process.env.CHROMIUM_PATH}:{})});
  const page=await browser.newPage();const calls=[],errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.route('http://collision.test/**',route=>{
    const u=new URL(route.request().url());
    if(u.pathname==='/')return route.fulfill({contentType:'text/html',body:'<main></main>'});
    if(u.pathname==='/api/task40-collisions'){
      const ids=u.searchParams.getAll('run');calls.push(ids);
      const result=calls.length===1?{schema:'task40-collision-report-v2',status:'pending'}:data[ids.length===1?0:1];
      return route.fulfill({json:result});
    }
    return route.abort();
  });
  try{
    const actual=fs.readFileSync(path.join(root,'workbench/ui/result_viewer.html'),'utf8');
    assert.match(actual,/<script src="\/task40_collision\.js"><\/script>/);
    assert.match(actual,/task40Collisions\.mount\(metricHost/);
    await page.goto('http://collision.test/');
    await page.addScriptTag({path:path.join(root,'workbench/ui/task40_collision.js')});
    await page.evaluate(()=>window.task40Collisions.mount(document.querySelector('main'),'b1k2026/a',()=>
      ['a','b'].map(x=>({run:'b1k2026/'+x,label:x}))));
    assert.deepEqual(calls,[],'mounting a collapsed panel must not fetch');
    await page.locator('summary').click();
    await page.getByText('历史报告正在后台生成',{exact:false}).waitFor();
    await page.getByRole('button').click();
    await page.getByRole('heading',{name:'分阶段非预期碰撞'}).waitFor();
    await page.getByRole('heading',{name:'分阶段自碰撞'}).waitFor();
    await page.getByRole('heading',{name:'高频自碰撞对'}).waitFor();
    assert.ok((await page.locator('main').innerText()).includes('上阶段仅轻擦'));
    assert.equal(await page.locator('mark').count(),0,'native names must render as text');
    assert.ok((await page.locator('main').innerText()).includes('— (0/0)'));
    assert.ok(!(await page.locator('main').innerText()).includes('NaN'));
    await page.locator('select[multiple]').selectOption(['b1k2026/a','b1k2026/b']);
    await page.getByRole('button').click();
    await page.getByRole('heading',{name:'批次对比'}).waitFor();
    await page.getByLabel('选择合计或单批明细').selectOption('2');
    await page.getByRole('heading',{name:'上一阶段暴露与下一阶段完成率'}).waitFor();
    assert.deepEqual(calls,[['b1k2026/a'],['b1k2026/a'],['b1k2026/a','b1k2026/b']]);
    assert.deepEqual(errors,[]);
    console.log('PASS: collapsed/no fetch, historical pending, single/multi, safe names and unknown denominators');
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
