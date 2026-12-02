const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const src=fs.readFileSync(path.join(__dirname,'../workbench/ui/unified_workbench.js'),'utf8');
const code=src.slice(src.indexOf('function add(n,parent)'),src.indexOf('function visibleSelf(n)'));
const access=src.slice(src.indexOf('function ancestors(n)'),src.indexOf('function currentBenchmark(n)'));
test('verified additive phases stay under the parent Train and preserve execution IDs',()=>{
 const run=new Function(`
 const window={workbenchBenchmarks:{get:()=>null}},version=v=>String(v).replace(/^V_/,'V').replaceAll('_','.');
 const jsonKey=(...p)=>JSON.stringify(p),pathValue=v=>typeof v==='string'?v:v?.path;
 const display={directoryLabel:(k,v)=>k==='train'?'train_'+String(v).padStart(3,'0'):k==='step'?'step_'+String(v).padStart(6,'0'):String(v),directory:()=>[]};
 let selected=null,first=false,nodes=new Map(),roots=[],expanded=new Set(),benchmark='b1k2026';
 const checkpointByTraining=new Map(),scope=()=>true,matchesBranch=()=>true,visibleSelf=()=>true;
 function descendants(n,k){return n?(n.kind===k?[n]:[]).concat(n.children.flatMap(id=>descendants(nodes.get(id),k))):[];}
 const run='b1k2026__v0__v00__train007',phase=run+'__append001',out='/fixture/train007',phaseOut=out+'/continuations/append001',cp=phaseOut+'/step012000/checkpoint',rootcp=out+'/step006000/checkpoint';
 const parent={run,benchmark:'b1k2026',version:'V_0_0',arm:'baseline',category:'formal_training',max_steps:6000,step:6000,state:'complete',output:out};
 const child={...parent,run:phase,training_run_id:run,category:'additive_training',max_steps:12000,step:8300,state:'running',output:phaseOut,experiment_continuation:{parent_run:run,same_parameters:true,parent_checkpoint:rootcp}};
 const cache={train:[{device:'a100',job:child},{device:'a100',job:parent}],engineering:[],results:[],launch:[],libero:[],experiments:[],native:[cp,rootcp].map((checkpoint,i)=>({id:'e'+i,version:'V_0_0',state:'complete',rollouts:30,completed_episodes:i?30:8,policy_identity:{checkpoint,training_identity:{run_id:run,complete:true,optimizer_step:i?6000:12000}}}))};
 ${code}
 ${access}
 const check=(p,m)=>{if(!p)throw Error(m)};
 const p=jsonKey('train','a100',run,'baseline'),q=jsonKey('train','a100',phase,'baseline');
 rebuild();check(!nodes.has(q),'no phase node');check(nodes.get(p).raw.step===8300&&nodes.get(p).raw.max_steps===12000,'current cumulative progress');
 check(executionRun(nodes.get(jsonKey('checkpoint',p,cp)))===phase,'phase checkpoint owner');
 check(executionRun(nodes.get(jsonKey('checkpoint',p,rootcp)))===run,'original checkpoint owner');
 check(nodes.get(jsonKey('eval','b1k2026','e0')).evaluationPresentation.incomplete,'partial full task');
 check(!nodes.get(jsonKey('eval','b1k2026','e1')).evaluationPresentation.incomplete,'complete full task');
 rebuild();check(nodes.get(p).executions.length===2,'refresh idempotent');
 child.experiment_continuation={parent_run:run,same_parameters:false,changed_parameters:['learning_rate'],experiment_training_number:9,parent_checkpoint:rootcp};
 rebuild();check(!nodes.has(q)&&nodes.get(p).executions.length===2,'changed additive phase remains under parent train');
 check(nodes.get(p).continuations.length===1&&nodes.get(p).continuations[0].changed_parameters[0]==='learning_rate'&&nodes.get(p).continuations[0].output===phaseOut,'phase metadata and output path remain attached');
 check(executionRun(nodes.get(jsonKey('checkpoint',p,cp)))===phase,'changed checkpoint');
 child.experiment_continuation=undefined;
 rebuild();check(!nodes.has(q)&&nodes.get(p).executions.length===2,'canonical layout fallback merges incomplete remote metadata');
 child.output='/fixture/train007/unverified-append001';
 child.experiment_continuation={parent_run:run,same_parameters:null};
 rebuild();check(nodes.has(q),'unknown never merges');
 const stage=evaluationPresentation({benchmark:'b1k2026',raw:{stage_protocol:'diagnostic-stage-v1',state:'complete',stage_summary:{recorded_units:4,planned_units:10,stages:[{stage_id:'open_door'}]}}});
 check(stage.stage&&stage.incomplete&&stage.title.includes('开门'),'stage type and incomplete independent');
 return true;
 `);assert.equal(run(),true);
});
