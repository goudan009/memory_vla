/* node --test tests/test_native_evaluation_navigation.cjs */
const assert=require('node:assert/strict');
const {readFileSync}=require('node:fs');
const {resolve}=require('node:path');
const {test}=require('node:test');
const vm=require('node:vm');

const script=readFileSync(resolve(__dirname,'../workbench/ui/benchmark_workbench.js'),'utf8');
const shared=readFileSync(resolve(__dirname,'../workbench/ui/benchmark_results_shared.js'),'utf8');
const start=script.lastIndexOf("  el('benchmark-choice').value=benchmark;");
assert.ok(start>0);
const cases=[['c7dc8870f38c',10000],['e616a249f250',15000],['550de0f385d7',20000]];
const job=(id,step=10000)=>({id,kind:'b1k2026_websocket',version:'V0_0',step,
  evaluation_purpose:'完整任务评估',valid_episodes:10,planned_episodes:10});

function viewer(read){
  const elements=new Map(),Element=()=>({before(){},appendChild(){},querySelector:()=>Element(),querySelectorAll:()=>[],addEventListener(){}});
  const document={createElement:Element,head:Element(),querySelectorAll:()=>[],getElementById(id){
    if(!elements.has(id))elements.set(id,Element());return elements.get(id);
  }};
  let records=[],selected,sets=0;
  const adapter={normalize:j=>({_raw:j,_folder:j.id,completed_episodes:j.valid_episodes}),
    group:r=>r,batches:async()=>[],enrich:async j=>j};
  const window={workbenchBenchmarks:{get:()=>({results:adapter}),mapBounded:(rows,_,f)=>Promise.all(rows.map(f))},
    workbenchResults:{set(rows,key){sets++;records=rows;if(key)selected=key;},current:()=>records.find(r=>r._folder===selected)}};
  const location={href:'http://workbench/?benchmark=b1k2026&page=results&lineage_target=%7B%7D'};
  const suffix=`  renderLaunchTemplates=()=>{};
  hydrateAnnotations=async()=>{};
  window.refreshTest=refreshNative;
  window.pollTest=async()=>{nativeRefreshedAt=0;await pollNative();};
  window.seedListTest=j=>{nativeJobs=[j];nativeRecords=[normalizeNativeJob(window.workbenchBenchmarks.get().results,j)];};
  })();
  }
  startBenchmarkWorkbench(globalThis.__memoryvlaBenchmarkResults);
  })();`;
  vm.runInNewContext(shared+script.slice(0,start)+suffix,{window,document,location,URL,URLSearchParams,AbortSignal,fetch:read});
  return {select:run=>window.benchmarkWorkbench.selectRun({run}),refresh:window.refreshTest,seed:window.seedListTest,
    current:window.workbenchResults.current,poll:window.pollTest,sets:()=>sets,caption:()=>elements.get('caption')?.textContent};
}
const response=body=>({ok:true,json:async()=>body});
test('each v0.4 deep link uses exact lookup, with a missing bulk row',async()=>{
  for(const [id,step] of cases){
    const calls=[];
    const ui=viewer(async url=>{
      const parsed=new URL(url,'http://workbench');const query=parsed.searchParams.get('job_id');calls.push(query);
      return response({jobs:query?[job(id,step)]:[]});
    });
    await ui.select(id);
    assert.equal(calls[0],id);
    assert.equal(ui.current()._raw.id,id);
    assert.equal(ui.current().completed_episodes,10);
    await ui.refresh();
    assert.equal(ui.current()._raw.step,step);
  }
});
test('an already loaded evaluation is verified before opening',async()=>{
  const [id,step]=cases[0];let exactReads=0;
  const ui=viewer(async url=>{const q=new URL(url,'http://workbench').searchParams.get('job_id');if(q)exactReads++;return response({jobs:q===id?[job(id,step)]:[]});});
  ui.seed(job(id,step));await ui.select(id);
  assert.equal(exactReads,1);
  assert.equal(ui.current()._raw.id,id);
});
test('wrong ID, duplicates and device failures do not open another evaluation',async()=>{
  const [id]=cases[0];
  for(const [body,expected] of [
    [{jobs:[job(cases[1][0])]},/找不到原生评估记录/],
    [{jobs:[job(id),job(id)]},/编号不唯一/],
    [{jobs:[],device_errors:{local:'timeout'}},/设备未能返回/]
  ]){
    const ui=viewer(async()=>response(body));await assert.rejects(ui.select(id),expected);
    assert.equal(ui.current(),undefined);
  }
});
test('late result does not replace a newer navigation',async()=>{
  const [first,second]=cases.map(([id])=>id);
  let release;
  const ui=viewer(async url=>{
    const id=new URL(url,'http://workbench').searchParams.get('job_id');
    if(id===first)return new Promise(resolve=>{release=()=>resolve(response({jobs:[job(first)]}));});
    return response({jobs:id?[job(id)]:[]});
  });
  const old=ui.select(first);
  await ui.select(second);
  release();await old;
  assert.equal(ui.current()._raw.id,second);
});

test('deployed old link reports history rather than opening a false result',async()=>{
  const id='3c7ab21e8da0';
  const ui=viewer(async()=>response({jobs:[],historical_reference:{
    job_id:id,run:'b1k2026__v0__v02__train005',step:20000,state:'failed'
  }}));
  await assert.rejects(ui.select(id),error=>error.code==='history_missing'&&
    /V0.2 \/ Train005 · 20k/.test(error.message));
  assert.equal(ui.current(),undefined);
});

test('a cached stale row cannot open after exact lookup fails',async()=>{
  const id='3c7ab21e8da0';
  const ui=viewer(async()=>response({jobs:[],historical_reference:{job_id:id}}));
  ui.seed(job(id));
  await assert.rejects(ui.select(id),e=>e.code==='history_missing');
  assert.equal(ui.current(),undefined);
});
test('replace old bookmark once, not a newer selection or a device error',()=>{
  const {benchmarkPruneStaleEvaluationURL:prune}=require('../workbench/ui/benchmark_workbench.js');
  const u=new URL('http://workbench/?page=results&benchmark=b1k2026&lineage_node=old');
  const old='{"type":"eval","run":"3c7ab21e8da0"}';u.searchParams.set('lineage_target',old);
  const writes=[],browserHistory={replaceState(_data,_title,value){writes.push(String(value));}};
  assert.equal(prune(u.href,'new selection','history_missing',browserHistory),false);
  assert.equal(prune(u.href,old,'device_error',browserHistory),false);
  assert.equal(prune(u.href,old,'history_missing',browserHistory),true);
  assert.equal(prune(writes[0],old,'history_missing',browserHistory),false);
  assert.deepEqual(writes,['http://workbench/?page=results&benchmark=b1k2026']);
});
test('the results page opens the usable matrix without showing an alert for an old bookmark',async()=>{
  const html=readFileSync(resolve(__dirname,'../workbench/ui/result_viewer.html'),'utf8');
  const fn=html.slice(html.indexOf('  async function restoreWorkbenchTarget(){'),html.lastIndexOf('  void restoreWorkbenchTarget();'));
  const {benchmarkPruneStaleEvaluationURL}=require('../workbench/ui/benchmark_workbench.js');
  const u=new URL('http://workbench/?page=results&benchmark=b1k2026&lineage_node=old');
  u.searchParams.set('lineage_target',JSON.stringify({type:'eval',run:'3c7ab21e8da0'}));
  let opened=0,writes=[];
  const document={getElementById:()=>null,createElement:()=>assert.fail('stale link must not show an alert')};
  const window={unifiedWorkbenchPanel:{select:async()=>{throw Object.assign(Error('archived'),{code:'history_missing'});}},
    benchmarkWorkbench:{showAvailableResults(){opened++;}}};
  const context={URL,URLSearchParams,location:u,document,window,agentBoardPage:false,benchmarkPruneStaleEvaluationURL,
    history:{replaceState(_data,_title,url){writes.push(String(url));}}};
  await vm.runInNewContext(fn+'\nrestoreWorkbenchTarget()',context);
  assert.equal(opened,1);
  assert.deepEqual(writes,['http://workbench/?page=results&benchmark=b1k2026']);
});

test('watching a terminal episode never polls the catalog, even with another active job', async()=>{
  const calls=[],done={...job('done'),state:'complete'},active={...job('active'),state:'running'};
  const ui=viewer(async url=>{const q=new URL(url,'http://workbench').searchParams;
    calls.push(q.toString());return response({jobs:q.has('job_id')?[done]:[done,active]});});
  await ui.select('done');await ui.refresh();await new Promise(r=>setImmediate(r));
  const n=calls.length,paints=ui.sets();
  await ui.poll();await ui.poll();
  assert.equal(calls.length,n);assert.equal(ui.sets(),paints);
  assert.equal(ui.current()._raw.id,'done');
});
test('live progress only patches caption; terminal transition stops all further reads',async()=>{
  let state='running',n=0;const requests=[];
  const ui=viewer(async url=>{const q=new URL(url,'http://workbench').searchParams;
    requests.push(q);return response({jobs:[{...job('live'),state,completed_episodes:n,rollouts:10}]});});
  await ui.select('live');await new Promise(r=>setImmediate(r));
  const paints=ui.sets();n=4;await ui.poll();assert.match(ui.caption(),/4\/10/);
  assert.equal(requests.at(-1).get('job_id'),'live');assert.equal(requests.at(-1).get('view'),'catalog');
  state='complete';await ui.poll();const count=requests.length;await ui.poll();
  assert.equal(requests.length,count);assert.equal(ui.sets(),paints);assert.match(ui.caption(),/complete/);
});
