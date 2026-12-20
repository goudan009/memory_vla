"""Full-task comparison is a read-only, batch-specific view of native evidence."""
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_task40_flow_comparison():
    node = shutil.which("node")
    if not node or int(subprocess.check_output([node, "-p", "process.versions.node"], text=True).split(".")[0]) < 18:
        pytest.skip("Task40 comparison requires Node 18+")
    js = r"""
const assert=require('node:assert/strict');
const fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync(process.argv[1],'utf8');
const {benchmarkTask40FlowSummary:summary,benchmarkTask40FlowTable:table,benchmarkFlowCandidates,
  benchmarkFlowDefault,benchmarkFlowReadable}=require(process.argv[1]);
const row=(key,progress,valid,status='observed')=>({key,valid,steps:4857,instance_id:key,seed:null,
  flow:{schema:'task40-full-flow-v1',legacy_progress:progress,events:{open:{status},held:{status},inside:{status:'unknown'}}}});
const page=rows=>({schema:'task40-full-flow-v1',total:rows.length,rows,offset:0,next_offset:null});
const mixed=page([row('a',50,true),row('b',0,true,'not_observed'),row('c',100,false),row('d',100,null),{key:'e',valid:true}]);
const m=summary([mixed]);
assert.equal(m.mean,25);assert.equal(m.max,50);assert.equal(m.valid,3);
assert.equal(m.invalid,1);assert.equal(m.unknownValidity,1);assert.equal(m.progressCount,2);
assert.deepEqual(m.events.open,{observed:1,notObserved:1,unknown:1});
assert.deepEqual(m.events.inside,{observed:0,notObserved:0,unknown:3});
assert.equal(summary([page([row('z',0,true)])]).mean,0);
assert.equal(summary([page([row('z',100,null)])]).mean,null);
assert.throws(()=>summary([page([row('dup',0,true),row('dup',10,true)])]),/重复/);
assert.throws(()=>summary([{...page([row('a',0,true)]),total:2}]),/不完整/);
assert.equal(summary([{...page([row('a',0,true)]),total:2},{...page([row('b',50,true)]),total:2}]).mean,25);
const full={stage:'full',state:'complete',valid:10,requested:10,id:'good',name:'Eval009'};
assert.deepEqual(benchmarkFlowCandidates([full,{...full,stage:'grasp'},{...full,condition:'open'}]),[full]);
const failed={...full,id:'failed',state:'failed',valid:0};
assert.equal(benchmarkFlowReadable(failed),false);
assert.equal(benchmarkFlowDefault([failed,full]),full);
const orderedRow=row('order',40,true);
orderedRow.flow.events={near_microwave:{status:'observed'},open:{status:'observed'},near_countertop:{status:'unknown'}};
orderedRow.flow.ordered=[{id:'near_microwave',tick:4,after_tick:1},{id:'open',tick:6,after_tick:4}];
orderedRow.flow.door={bin:'partial'};
orderedRow.flow.diagnosis={schema:'task40-failure-diagnosis-v1',kinds:{
  tracking_stall:{eligible:true,observed:true,candidate:false},
  door_motion_stalled:{eligible:true,observed:false,candidate:true},
  no_retry_observed:{eligible:false,observed:false,candidate:false}},
  recovery:{recovered:1,not_recovered:1,unknown:2}};
const orderedSummary=summary([page([orderedRow,row('unknown',100,true)])]);
assert.equal(orderedSummary.orderedMean,2);assert.equal(orderedSummary.orderedCount,1);
assert.deepEqual(orderedSummary.ordered.open,{eligible:1,reached:1,unknown:0});
assert.deepEqual(orderedSummary.ordered.near_countertop,{eligible:1,reached:0,unknown:1});
assert.equal(orderedSummary.firstUnverified.near_countertop,1);
assert.deepEqual(orderedSummary.door,{not_moved:0,partial:1,near_full:0,unknown:1});
assert.equal(orderedSummary.groupCounts[1].observed,1);assert.equal(orderedSummary.groupCounts[1].candidate,0);
assert.equal(orderedSummary.kindCounts.door_motion_stalled.candidate,1);
assert.equal(orderedSummary.kindCounts.no_retry_observed.covered,0);
const diag=table([{key:'a',label:'V0.2',candidates:[full],record:full,summary:orderedSummary}],true);
assert.match(diag,/失效诊断/);assert.match(diag,/运动执行受阻/);assert.match(diag,/1 确认 · 0 候选/);
assert.match(diag,/2 机会未知/);assert.match(diag,/1 回合止于此/);
const rendered=table([{key:'a',label:'V0.2 <script>',candidates:[full],record:full,summary:m},
  {key:'b',label:'V0.4',candidates:[failed],record:failed,status:'评估失败'}]);
assert.match(rendered,/25%/);assert.match(rendered,/50%/);assert.match(rendered,/1\/2/);
assert.match(rendered,/3 回合未知/);assert.match(rendered,/评估失败/);
assert.match(rendered,/V0\.2 &lt;script&gt;/);assert.doesNotMatch(rendered,/<script>/);

// Exercise the production view state, its exact registered-job requests,
// batch switching, and independent-stage exclusion without a live simulator.
const matrixAPI=require(process.argv[2]);
const job=(id,version,train,day,state='complete',valid=10)=>({id,task_id:40,state,
 checkpoint:'/x/Output/B1k2026/v0/v'+version+'/train'+train+'/step020000/checkpoint',
 started_at:day,valid_episodes:valid,planned_episodes:10,successful_episodes:0,display_evaluation_name:id});
const jobs=[job('baseline','02','001','2026-12-18'),job('older','02','001','2026-12-17'),
 job('margin','04','002','2026-12-16'),job('failed','04','003','2026-12-19','failed',0),
 {...job('grasp-special','02','001','2026-12-19'),stage_protocol:'diagnostic-stage-v1',
  evaluation_stage_ids:['task040_1967bff4ce71'],metrics:{episodes_successful:10}}];
const reports={baseline:page(Array.from({length:10},(_,i)=>row('a'+i,40,true))),
 older:page(Array.from({length:10},(_,i)=>row('b'+i,36.25,true))),
 margin:page(Array.from({length:10},(_,i)=>row('c'+i,i===0?75:37.5,true)))};
const calls=[],opened=[],elements=new Map(),panel={open:true};
const makeElement=()=>({dataset:{},focus(){},querySelector(){return null},querySelectorAll(){return []}});
const document={activeElement:null,head:{appendChild(){}},createElement:makeElement,
 getElementById(id){if(id==='result-compare-panel')return panel;if(!elements.has(id))elements.set(id,makeElement());return elements.get(id);}};
const controls=new Map();
const host={ownerDocument:document,innerHTML:'',contains(){return false},querySelector(sel){
 if(!sel.startsWith('#')||!this.innerHTML.includes('id="'+sel.slice(1)+'"'))return null;
 if(!controls.has(sel))controls.set(sel,makeElement());return controls.get(sel);
 },querySelectorAll(sel){
 if(sel==='[data-rm-flow-batch]'){
  return [...this.innerHTML.matchAll(/<select data-rm-flow-batch="([^"]+)"/g)].map(match=>{
   const key='batch:'+match[1];if(!controls.has(key))controls.set(key,{...makeElement(),dataset:{rmFlowBatch:match[1]}});return controls.get(key);
  });
 }
 if(sel==='[data-rm-eval]'){
  return [...this.innerHTML.matchAll(/data-rm-eval="([^"]+)"/g)].map(match=>{
   const key='eval:'+match[1];if(!controls.has(key))controls.set(key,{...makeElement(),dataset:{rmEval:match[1]}});return controls.get(key);
  });
 }
 return [];
 }};
const start=source.indexOf('  let matrixCoverage=[]'),end=source.indexOf('  function showResultMatrix(',start);
assert.ok(start>0&&end>start);
const helpers=require(require('node:path').join(require('node:path').dirname(process.argv[1]),'benchmark_results_shared.js'));
const preambleStart=source.indexOf('const benchmarkIsStaleEvaluation=');
const prefix=source.slice(preambleStart,source.indexOf('(() => {',preambleStart));
const context={...helpers,document,host,nativeJobs:jobs,window:{trainingEvaluationMatrix:matrixAPI,
 benchmarkWorkbench:{selectRun:async({run})=>opened.push(run)}},URLSearchParams,AbortSignal,console,
 fetch:async url=>{const id=new URL(url,'http://workbench.invalid').searchParams.get('run').split('/').pop();
  calls.push(id);assert.ok(reports[id],'must read only a registered completed full-task batch');
  const q=new URL(url,'http://workbench.invalid').searchParams;const diag=q.get('diagnosis')==='1';if(diag){const i=Number(q.get('offset'));const report=reports[id];return {ok:true,json:async()=>({...report,rows:[report.rows[i]],offset:i,next_offset:i+1<report.total?i+1:null})};}return {ok:true,json:async()=>reports[id]};}};
vm.runInNewContext(prefix+"\nconst el=id=>document.getElementById(id),escape=benchmarkEscape;let benchmark='b1k2026',page='results';\n"+
 source.slice(start,end)+"\nglobalThis.start=()=>paintResultMatrix(host,'b1k2026__v0__v04__train003');globalThis.settle=()=>matrixFlowQueue;",context);
(async()=>{
 context.start();assert.equal(calls.length,0);
 host.querySelector('#rm-flow').onclick();await context.settle();
 assert.deepEqual([...new Set(calls)].sort(),['baseline','margin']);
 assert.equal(calls.length,20);
 assert.match(host.innerHTML,/40%/);assert.match(host.innerHTML,/41\.25%/);
 assert.match(host.innerHTML,/75%/);assert.match(host.innerHTML,/完整任务失效诊断/);
 const batch=host.querySelectorAll('[data-rm-flow-batch]').find(n=>n.dataset.rmFlowBatch.includes('v02'));
 batch.value='older';batch.onchange();await context.settle();
 assert.match(host.innerHTML,/36\.25%/);assert.equal(calls.filter(x=>x==='older').length,10);
 const video=host.querySelectorAll('[data-rm-eval]').find(n=>n.dataset.rmEval==='older');
 await video.onclick();assert.deepEqual(opened,['older']);
 host.querySelector('#rm-flow').onclick();
 assert.match(host.innerHTML,/评估能力矩阵/);
 assert.equal(calls.length,30);
 const metric=host.querySelector('#rm-metric');metric.value='diagnosis';metric.onchange();await context.settle();
 assert.match(host.innerHTML,/完整任务失效诊断/);
 assert.match(host.innerHTML,/失败后的物理目标恢复/);
 assert.equal(calls.length,30);
})().catch(e=>{console.error(e);process.exitCode=1});
"""
    subprocess.run([node, "-e", js,
                    str(ROOT / "workbench/ui/benchmark_workbench.js"),
                    str(ROOT / "workbench/ui/training/dashboard.js")], check=True, cwd=ROOT)
