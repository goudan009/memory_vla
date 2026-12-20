const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');

test('slow detail reads remain shared until completion, then expire from completion time',async()=>{
  const source=fs.readFileSync('workbench/ui/training/dashboard.js','utf8');
  const start=source.indexOf('  const trainingDetailReads=new Map();');
  const end=source.indexOf('  async function api(',start);
  let now=0,calls=0,release;
  const context=vm.createContext({AbortSignal,Date:{now:()=>now},fetch:()=>{
    calls++;return new Promise(resolve=>{release=()=>resolve({ok:true,json:async()=>({step:6000})});});
  }});
  vm.runInContext(source.slice(start,end)+'\nglobalThis.read=readTrainingDetail;',context);
  const first=context.read('/detail');
  now=10000;
  const second=context.read('/detail');
  assert.equal(calls,1,'a slow request must not be duplicated after the cache TTL');
  release();
  assert.equal((await first).step,6000);await second;
  now=18000;await context.read('/detail');
  assert.equal(calls,1,'freshness starts when the response arrives');
  now=20000;const next=context.read('/detail');
  assert.equal(calls,2);release();await next;
});

test('failed detail reads are evicted so a later read can recover',async()=>{
  const source=fs.readFileSync('workbench/ui/training/dashboard.js','utf8');
  const start=source.indexOf('  const trainingDetailReads=new Map();');
  const end=source.indexOf('  async function api(',start);
  let calls=0;
  const context=vm.createContext({AbortSignal,Date,fetch:async()=>{
    calls++;return {ok:calls>1,json:async()=>calls===1?{error:'offline'}:{step:42}};
  }});
  vm.runInContext(source.slice(start,end)+'\nglobalThis.read=readTrainingDetail;',context);
  await assert.rejects(context.read('/detail'),/offline/);
  assert.equal((await context.read('/detail')).step,42);
  assert.equal(calls,2);
});
