/* node --test tests/test_native_evaluation_navigation.cjs */
const assert=require('node:assert/strict');
const {readFileSync}=require('node:fs');
const {resolve}=require('node:path');
const {test}=require('node:test');
const vm=require('node:vm');

const script=readFileSync(resolve(__dirname,'../workbench/ui/benchmark_workbench.js'),'utf8');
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
  let records=[],selected;
  const adapter={normalize:j=>({_raw:j,_folder:j.id,completed_episodes:j.valid_episodes}),
    group:r=>r,batches:async()=>[],enrich:async j=>j};
  const window={workbenchBenchmarks:{get:()=>({results:adapter}),mapBounded:(rows,_,f)=>Promise.all(rows.map(f))},
    workbenchResults:{set(rows,key){records=rows;if(key)selected=key;},current:()=>records.find(r=>r._folder===selected)}};
  const location={href:'http://workbench/?benchmark=b1k2026&page=results&lineage_target=%7B%7D'};
  const suffix=`  renderLaunchTemplates=()=>{};
  hydrateAnnotations=async()=>{};
  window.refreshTest=refreshNative;
  window.seedListTest=j=>{nativeJobs=[j];nativeRecords=[normalizeNativeJob(window.workbenchBenchmarks.get().results,j)];};
  })();`;
  vm.runInNewContext(script.slice(0,start)+suffix,{window,document,location,URL,URLSearchParams,AbortSignal,fetch:read});
  return {select:run=>window.benchmarkWorkbench.selectRun({run}),refresh:window.refreshTest,seed:window.seedListTest,
    current:window.workbenchResults.current};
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
test('an already loaded evaluation selects without an exact read',async()=>{
  const ui=viewer(url=>{assert.ok(!url.includes('job_id='));return Promise.resolve(response({jobs:[]}));});
  const [id,step]=cases[0];ui.seed(job(id,step));await ui.select(id);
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
