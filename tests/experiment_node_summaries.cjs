const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const adapters=require('../workbench/ui/workbench_adapters.js');

function harness(fetch=async()=>({ok:true,json:async()=>({checkpoints:[],metrics:[]})})){
 const elements=new Map(),timers=new Map();let timer=0;
 const element=id=>{if(!elements.has(id))elements.set(id,{textContent:'',className:'',innerHTML:'',append(){},insertAdjacentHTML(){}});return elements.get(id);};
 const context={URL,URLSearchParams,AbortController,console,fetch,
   location:{search:'?benchmark=b1k2026',href:'http://fixture/workbench?benchmark=b1k2026'},
   document:{createElement:()=>({}),getElementById:element},
   window:{workbenchShell:{pages:[]},workbenchBenchmarks:adapters,addEventListener(){}},
   setTimeout:(fn,ms)=>{timers.set(++timer,{fn,ms});return timer;},clearTimeout:id=>timers.delete(id)};
 const source=fs.readFileSync(require.resolve('../workbench/ui/unified_workbench.js'),'utf8');
 const end=source.indexOf("$('open-device-dialog').onclick=");
 assert.ok(end>0);
 vm.runInNewContext(source.slice(0,end)+`
 render=()=>{};details=()=>{};rebuild=()=>{};
 globalThis.fixture={api,loadCheckpoints,nodeStatus,deleteReason,lineage,
   nodeSummary:typeof nodeSummary==='function'?nodeSummary:undefined,refresh,
   checkpointErrors,checkpointByTraining,detailCache,
   setup(train,detail){nodes.clear();roots=[];const n=add(train);selected=n.id;benchmark=n.benchmark;graphFocus=null;if(detail)detailCache.set(n.id,detail);return n;},
   addWeight(train,raw){return weightNode(train,raw.path,raw);},
   select(id,scope){selected=id;benchmark=scope;},
   add,summary};
 })();`,context);
 return {...context.fixture,elements,timers,context};
}
const train=()=>({id:'train-1',kind:'train',title:'训练01',benchmark:'b1k2026',device:'a100',run:'run001',raw:{benchmark:'b1k2026',run:'run001',state:'complete',step:6000,max_steps:6000,parameter_summary:{learning_rate:.0001}}});

test('training and checkpoint nodes show step-matched Loss, never LR or future Loss',()=>{
 const h=harness(),n=h.setup(train(),{metrics:[{step:2000,loss:.3},{step:3990,loss:.2},{step:5990,loss:.1},{step:6000,loss:null}]});
 assert.equal(typeof h.nodeSummary,'function');
 const text=h.nodeSummary(n).join(' ');
 assert.match(text,/6000 \/ 6000 步/);assert.match(text,/Loss 0\.1/);assert.match(text,/5990/);assert.doesNotMatch(text,/LR/);
 const c=h.addWeight(n,{path:'/step002000/checkpoint',step:2000});
 assert.match(h.nodeSummary(c).join(' '),/Loss 0\.3/);
 const missing=h.addWeight(n,{path:'/step001000/checkpoint',step:1000});
 assert.match(h.nodeSummary(missing).join(' '),/Loss 未记录/);
 const approximate=h.addWeight(n,{path:'/step004000/checkpoint',step:4000});
 assert.match(h.nodeSummary(approximate).join(' '),/Loss 0\.2.*3990/);
});

test('zero loss and legacy shared curves remain valid',()=>{
 const h=harness(),n=h.setup({...train(),benchmark:'b1k',raw:{status:'complete',step:30,last:{loss:0}}},{curve:[[10,.3],[20,0],[30,null]]});
 assert.match(h.nodeSummary(n).join(' '),/Loss 0(?:$|\s|（)/);
 const c=h.addWeight(n,{path:'/step20',step:20});
 assert.match(h.nodeSummary(c).join(' '),/Loss 0(?:$|\s)/);
});

test('evaluation nodes show completed budgets and measured progress with coverage, not SR',()=>{
 const h=harness();
 const n={kind:'eval',benchmark:'b1k2026',raw:{state:'running',rollouts:5,native_metrics:[{success:false,legacy_task_progress:0},{success:false,steps:10},{valid:false,success:false,legacy_task_progress:100}]}};
 const text=h.nodeSummary(n).join(' ');
 assert.match(text,/2 \/ 5 回合/);assert.match(text,/任务进度 0\.0%/);assert.match(text,/1 \/ 2/);assert.doesNotMatch(text,/SR/);
 const failed=h.nodeSummary({...n,raw:{state:'failed',rollouts:5,native_metrics:[]}}).join(' ');
 assert.match(failed,/未产生成绩/);assert.doesNotMatch(failed,/0\.0%/);
 const old=h.nodeSummary({...n,raw:{state:'complete',rollouts:2,native_metrics:[{success:false,steps:4000},{success:false,steps:5000}]}}).join(' ');
 assert.match(old,/平均 4500 步/);assert.doesNotMatch(old,/进度 0/);
 assert.match(old,/任务进度未记录/);
 const goalsOnly=h.nodeSummary({...n,raw:{state:'complete',rollouts:1,native_metrics:[{success:false,task_progress:80}]}}).join(' ');
 assert.match(goalsOnly,/任务进度未记录/);assert.doesNotMatch(goalsOnly,/任务进度 80/);
});
test('running stage evaluation nodes use stage records and show the real remaining budget',()=>{
 const h=harness(),n={kind:'eval',benchmark:'b1k2026',raw:{state:'running',rollouts:10,environment_count:2,
   stage_protocol:'diagnostic-stage-v1',stage_summary:{protocol:'diagnostic-stage-v1',planned_units:10,recorded_units:2,remaining_units:8,invalid_attempts:0},
   stage_records:[{valid:true,sequence_success:false},{valid:true,sequence_success:false}],native_metrics:[]}};
 const text=h.nodeSummary(n).join(' ');
 assert.match(text,/2 \/ 10/);assert.match(text,/剩余 8/);assert.match(text,/2 个环境/);
 assert.doesNotMatch(text,/未产生成绩|任务进度未记录/);
});

test('automatic refresh leaves delete confirmation open; explicit refresh invalidates it',async()=>{
 let reads=0;
 const h=harness(async()=>{reads++;return {ok:true,json:async()=>({jobs:[]})};});
 const dialog=h.context.document.getElementById('delete-dialog');
 dialog.open=true;dialog.close=()=>{dialog.open=false;};
 await h.refresh({automatic:true});
 assert.equal(reads,0);assert.equal(dialog.open,true);
 await h.refresh();
 assert.ok(reads>0);assert.equal(dialog.open,false);
});

test('quick node navigation reuses detail and explicit reload still requests fresh data',async()=>{
 let reads=0;const h=harness(async()=>{reads++;return {ok:true,json:async()=>({checkpoints:[],metrics:[]})};}),n=h.setup(train());
 await h.loadCheckpoints(n);await h.loadCheckpoints(n);assert.equal(reads,1);
 await h.loadCheckpoints(n,{force:true});assert.equal(reads,2);
});

test('routine checkpoint reads stay out of the page notice and retain loaded data during refresh',async()=>{
 let resolve;const h=harness(()=>new Promise(r=>resolve=r)),n=h.setup(train());
 const first=h.loadCheckpoints(n);
 assert.equal(h.elements.get('message').textContent,'');
 resolve({ok:true,json:async()=>({checkpoints:[{path:'/saved',step:2000}],metrics:[{step:2000,loss:.3}]})});
 await first;
 const refresh=h.loadCheckpoints(n,{force:true});
 assert.equal(h.elements.get('message').textContent,'');
 assert.equal(h.checkpointByTraining.get(n.id)[0].path,'/saved');
 assert.equal(h.detailCache.get(n.id).metrics[0].loss,.3);
 resolve({ok:true,json:async()=>({checkpoints:[{path:'/saved',step:2000}],metrics:[{step:2000,loss:.2}]})});
 await refresh;
 assert.equal(h.elements.get('message').textContent,'');
 assert.equal(h.detailCache.get(n.id).metrics[0].loss,.2);
});

test('late errors stay with their training and cannot overwrite another benchmark notice',async()=>{
 let reject;const h=harness(()=>new Promise((_,r)=>reject=r)),n=h.setup(train());
 const pending=h.loadCheckpoints(n);
 h.select(null,'libero');h.elements.get('message').textContent='LIBERO';
 reject(Error('A100 unavailable'));await pending;
 assert.equal(h.elements.get('message').textContent,'LIBERO');
 assert.ok(h.checkpointErrors.has(n.id));
});

test('temporary refresh failure preserves weights and shows unverified state, not missing files',async()=>{
 let failing=false;const h=harness(async()=>{if(failing)throw Error('A100 unavailable');return {ok:true,json:async()=>({checkpoints:[{path:'/saved',step:2000}],metrics:[]})};}),n=h.setup(train());
 await h.loadCheckpoints(n);failing=true;await h.loadCheckpoints(n,{force:true});
 const c=h.addWeight(n,{path:'/saved',step:2000});
 assert.equal(h.checkpointByTraining.get(n.id).length,1);
 assert.match(h.nodeStatus(c),/未能刷新/);
 assert.match(h.deleteReason(c),/重新读取/);
 failing=false;await h.loadCheckpoints(n,{force:true});
 assert.equal(h.checkpointErrors.has(n.id),false);assert.equal(h.elements.get('message').textContent,'');
});

test('detail timeout is long enough for large archived records and explains transport failure',async()=>{
 let h;h=harness((_,options)=>new Promise((_,reject)=>options.signal.addEventListener('abort',()=>reject(Object.assign(Error('aborted'),{name:'AbortError'})))));
 const n=h.setup(train()),pending=h.loadCheckpoints(n);
 const timer=[...h.timers.values()].find(t=>t.ms===60000);assert.ok(timer,'detail query needs its own transfer budget');
 timer.fn();await pending;
 assert.match(h.elements.get('message').textContent,/超时/);
 assert.match(h.elements.get('message').textContent,/不代表权重损坏/);
});

test('a malformed detail response never erases a previously verified checkpoint list',async()=>{
 let invalid=false;const h=harness(async()=>({ok:true,json:async()=>invalid?{}:{checkpoints:[{path:'/saved',step:2000}],metrics:[]}})),n=h.setup(train());
 await h.loadCheckpoints(n);invalid=true;await h.loadCheckpoints(n,{force:true});
 assert.equal(h.checkpointByTraining.get(n.id).length,1);assert.ok(h.checkpointErrors.has(n.id));
});

test('connection and JSON transport errors do not claim model corruption',async()=>{
 for(const [name,text] of [['TypeError',/连接中断/],['SyntaxError',/记录不完整/]]){
   const h=harness(async()=>{throw Object.assign(Error('browser transport error'),{name});}),n=h.setup(train());
   await h.loadCheckpoints(n);assert.match(h.checkpointErrors.get(n.id),text);
 }
});
