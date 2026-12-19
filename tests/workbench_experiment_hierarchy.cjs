'use strict';
const assert = require('node:assert/strict');
const test = require('node:test');
const fs = require('node:fs');
const path = require('node:path');
const {taskIdentity,evaluationLane,orderChildren,displayArchiveReason,checkpointLineage} = require('../workbench/ui/workbench_experiment_hierarchy.js');
const make = 'make_microwave_popcorn';
const OPEN = 'task040_8f4e844fcf43';
const GRASP = 'task040_1967bff4ce71';
const CLOSE = 'task040_ffd654eaff30';
const staged = (stageIds, extra={}) => ({
  task_id:make,evaluation_category:'complete',state:'complete',valid_episodes:10,planned_episodes:10,
  stage_protocol:'diagnostic-stage-v1',evaluation_stage_ids:stageIds,...extra
});
const complete = extra => ({
  task_id:make,evaluation_category:'complete',state:'complete',valid_episodes:10,planned_episodes:10,
  evaluation_stage_ids:[],evaluation_purpose:'完整任务评估',...extra
});

test('task identities use structured native fields, not version labels or disk folders', () => {
  assert.deepEqual(taskIdentity({task_id:make,output:'experiment/task021/eval010'}),
    {key:'task:40',label:'task_040',order:40,number:40});
  assert.equal(taskIdentity({task_id:'turning_on_radio'}).number,0);
  assert.equal(taskIdentity({task_id:'task_003'}).number,3);
  assert.equal(taskIdentity({task_id:'open_drawer',language:{task_index:21}}).number,21);
  assert.equal(taskIdentity({task_id:make,language:{task_index:21}}).key,'task-conflict');
  assert.equal(taskIdentity({output:'task040/eval010',policy_identity:{training_identity:{tasks:[40]}}}).key,
    'task-unverified');
});
test('legacy aggregate rows are not invented single tasks', () => {
  assert.deepEqual(taskIdentity({task_id:'40, 21'}),taskIdentity({config:{tasks:[21,40]}}));
  assert.equal(taskIdentity({task_id:'40, 21'}).number,null);
  assert.equal(taskIdentity({task_id:[40,'!unknown!']}).key,'task-unverified');
  assert.equal(taskIdentity({task_id:make,config:{tasks:[0,40]}}).number,40);
});
test('complete 0/10 remains full evaluation, distinct from zero valid launch', () => {
  const good=evaluationLane(complete({metrics:{episodes_valid:10,episodes_successful:0},
    evaluation_budget_steps:4857}));
  assert.equal(good.kind,'full');
  assert.deepEqual([good.resultState,good.successful,good.valid,good.planned],['complete',0,10,10]);
  const empty=evaluationLane(complete({valid_episodes:0,state:'failed',evaluation_category:'no_valid_result'}));
  assert.equal(empty.kind,'engineering');
  assert.equal(empty.resultState,'no_valid_result');
  assert.equal(empty.successful,null);
});
test('valid failed partial, historical short run, active and unverified are distinct', () => {
  assert.equal(evaluationLane(staged([CLOSE],{valid_episodes:6,state:'failed'})).resultState,'partial');
  assert.equal(evaluationLane(staged([OPEN],{valid_episodes:1,engineering_smoke:true})).kind,'engineering');
  assert.equal(evaluationLane(staged([OPEN],{evaluation_category:'archived',valid_episodes:4})).key,'archive');
  assert.equal(evaluationLane(staged([OPEN],{evaluation_category:'running',valid_episodes:0})).resultState,'active');
  assert.equal(evaluationLane({task_id:make,state:'failed',progress:{recorded_episodes:0}}).key,'unverified');
});
test('primary grouping uses source stage IDs: conditions do not alter the stage bucket', () => {
  assert.equal(evaluationLane(staged([GRASP],{evaluation_condition:'open',evaluation_purpose:'假标题'})).key,
    evaluationLane(staged([GRASP])).key);
  assert.equal(evaluationLane(staged([GRASP])).label,'抓袋');
  const multi=evaluationLane(staged([OPEN,GRASP]));
  assert.equal(multi.kind,'stage');
  assert.notEqual(multi.key,evaluationLane(staged([GRASP,OPEN])).key);
  assert.deepEqual(multi.stageIds,[OPEN,GRASP]);
  assert.equal(evaluationLane(staged([OPEN],{task_id:21})).kind,'unknown');
  assert.equal(evaluationLane(staged([OPEN],{stage_plan:{selection:{stage_ids:[CLOSE]}}})).kind,'unknown');
  assert.equal(evaluationLane(staged([])).kind,'unknown');
});
test('workbench display taxonomy follows exact audited Task40 stage order', () => {
  const predicates = fs.readFileSync(path.join(__dirname,'../benchmarks/b1k2026/evaluation/task40_predicates.py'),'utf8');
  const source = predicates.split('STAGE_IDS = (')[1].split(')')[0];
  const ids = Array.from(source.matchAll(/'([^']+)'/g), m => m[1]);
  assert.equal(ids.length,8);
  const wanted = [evaluationLane(complete({})),...ids.map(id=>evaluationLane(staged([id])))];
  const nodes = wanted.map(l=>({id:l.key,title:l.label,kind:'group',evaluationLane:l})).reverse();
  assert.deepEqual(orderChildren({kind:'task'},nodes).map(n=>n.id),wanted.map(l=>l.key));
});
test('checkpoint, task and eval order are independent of folders and preserve stable IDs', () => {
  const tasks=[{id:'40',kind:'task',title:'错别名',taskIdentity:taskIdentity({task_id:40})},
    {id:'0',kind:'task',title:'无线电',taskIdentity:taskIdentity({task_id:0})}];
  assert.deepEqual(orderChildren({},tasks).map(n=>n.id),['0','40']);
  assert.equal(tasks[0].id,'40');
  const checkpoints=[{id:'cp20k',kind:'checkpoint',title:'A',raw:{step:20000}},
    {id:'cp7k',kind:'checkpoint',title:'B',raw:{step:7000}}];
  assert.deepEqual(orderChildren({},checkpoints).map(n=>n.id),['cp7k','cp20k']);
  const rows=[{id:'a',kind:'eval',title:'Eval005',raw:{evaluation_number:5,output:'eval001'}},
    {id:'b',kind:'eval',title:'Eval003',raw:{evaluation_number:3,output:'eval010'}},
    {id:'c',kind:'eval',title:'未登记',raw:{evaluation_number:null,output:'eval000'}}];
  assert.deepEqual(orderChildren({},rows).map(n=>n.id),['b','a','c']);
});

test('legacy adapter stage=false does not invent an executed full task', () => {
  const old={task_id:make,state:'complete',valid_episodes:10,planned_episodes:10};
  const projection={presentation:{stage:false,count:10,success:0}};
  assert.equal(evaluationLane(old,projection).kind,'unknown');
  assert.equal(evaluationLane({...old,stage_protocol:'diagnostic-stage-v2'},projection).kind,'unknown');
  assert.equal(evaluationLane({...old,evaluation_request:{scope:'full'}},projection).kind,'full');
  assert.equal(evaluationLane({...old,evaluation_request:{scope:'full'},scope:'stage'},projection).kind,'unknown');
  assert.equal(evaluationLane({...old,stage_plan:{selection:{stage_ids:[OPEN]}}},projection).kind,'stage');
});
test('outcome fallback requires independent identical denominator; conflicts block scoring', () => {
  const projection=(count,success)=>({presentation:{stage:false,count,success}});
  const good=complete({});
  assert.equal(evaluationLane(good,projection(10,0)).successful,0);
  assert.equal(evaluationLane(good,projection(9,7)).successful,null);
  const old=complete({valid_episodes:undefined});
  assert.equal(evaluationLane(old,projection(10,7)).successful,null);
  assert.equal(evaluationLane(old,projection(10,7)).valid,null);
  const mismatch=evaluationLane(complete({metrics:{episodes_valid:9,episodes_successful:7}}),projection(10,7));
  assert.deepEqual([mismatch.valid,mismatch.successful,mismatch.countConflict,mismatch.resultState],
    [null,null,true,'unverified']);
  const oversized=evaluationLane(complete({valid_episodes:11}),projection(11,7));
  assert.deepEqual([oversized.valid,oversized.successful,oversized.resultState],[null,null,'unverified']);
  const breakdown=Array.from({length:10}, (_,i)=>({valid:true,success:i===0}));
  const conflictingOutcomes=evaluationLane(complete({native_metrics:breakdown,
    metrics:{episodes_valid:10,episodes_successful:3}}),projection(10,7));
  assert.deepEqual([conflictingOutcomes.valid,conflictingOutcomes.successful,conflictingOutcomes.outcomeConflict,
    conflictingOutcomes.resultState],[10,null,true,'unverified']);
});

test('unknown native outcomes do not shrink an otherwise proven denominator', () => {
  const base=complete({valid_episodes:undefined,
    native_metrics:[{valid:true,success:false},{valid:true}]});
  const both=evaluationLane(base);
  assert.deepEqual([both.valid,both.successful],[2,null]);
  const over=evaluationLane({...base,planned_episodes:1},{presentation:{stage:false,count:1,success:0}});
  assert.deepEqual([over.valid,over.successful,over.resultState],[null,null,'unverified']);
});

test('display archive does not change evaluation originals or hide valid, uncertain, or live results', () => {
  const sha='a'.repeat(64);
  const row={id:'abcdef123456',device:'local',state:'failed',returncode:1,valid_episodes:0,
    checkpoint_sha256:sha,planned_episodes:10,evaluation_category:'no_valid_result',
    native_metrics:[],metrics:{episodes_valid:0,success_rate:null}};
  const f=(extra={},benchmark='b1k2026')=>displayArchiveReason({kind:'eval',benchmark,raw:{...row,...extra}});
  assert.ok(f());
  assert.equal(row.evaluation_category,'no_valid_result');
  assert.equal(evaluationLane(row).valid,0);
  for (const extra of [{valid_episodes:10},{state:'paused'},{state:'running'},
    {device:'a6000'},{returncode:0},{active:true},{worker_alive:true},
    {progress:{worker_alive:true}},{queue:{supervisor_alive:true}},
    {detail_error:'inaccessible'},{metrics:{success_rate:0}},{metrics:{episodes_validity_unknown:2}},
    {metrics:{episodes_valid:1}},{metrics:{episodes_successful:1}},
    {policy_identity:{checkpoint_sha256:'b'.repeat(64)}},
    {native_metrics:[{valid:true,success:false}]},{native_metrics:[{}]},
    {result_ready:true},{stage_summary:{units:[{valid:1,success:0}]}}]) assert.equal(f(extra),null);
  assert.equal(f({},'b1k'),null);
  assert.equal(f({id:'other'}),null);
});

test('display archive recognizes completed engineering smoke, never formal or paused training', () => {
  const base={run:'example__train015__preflight003',benchmark:'b1k2026',state:'completed',
    worker_alive:false,category:'engineering_preflight'};
  const f=(extra={},device='a100')=>{
    const raw={...base,...extra};return displayArchiveReason({kind:'train',benchmark:'b1k2026',device,run:raw.run,raw});
  };
  assert.ok(f());
  assert.ok(f({run:'act_example',category:'act_engineering',method_family:'ACT',max_steps:100,engineering_smoke:true}));
  for (const extra of [{state:'paused'},{active:true},{worker_alive:true},{worker_alive:null},
    {formal_training_number:15},{formal_training:true},{category:'formal_training'},{run:'train015'},
    {category:'act_engineering',method_family:'ACT',max_steps:100},
    {category:'act_engineering',method_family:'ACT',max_steps:20000,engineering_smoke:true},
    {queue:{supervisor_alive:true}}]) assert.equal(f(extra),null);
  assert.equal(f({},'a6000'),null);
});

test('recorded lineage recovers by unique published path and digest, never by labels', () => {
  const path='/fixture/run/step020000/checkpoint',sha='a'.repeat(64);
  const good={path,sha,step:20000,owner:'fixture-train',execution:'fixture-run',runs:['fixture-run','fixture-formal']};
  const index=new Map([[path,[good]]]);
  const old={checkpoint:path,checkpoint_sha256:sha,state:'complete',valid_episodes:10,
    metrics:{episodes_valid:10,episodes_successful:0}};
  assert.deepEqual(checkpointLineage(old,index),{
    state:'verified',path,sha,run:undefined,step:20000,owner:good.owner,execution:'fixture-run'});
  assert.equal(old.metrics.episodes_successful,0);
  assert.equal(checkpointLineage(old,new Map([[path,[{...good,recordedOnly:true}]]])).recordedOnly,true);
  assert.equal(checkpointLineage({checkpoint:{path},checkpoint_sha256:sha},index).owner,good.owner);
  assert.equal(checkpointLineage({checkpoint:path},index).state,'missing');
  assert.equal(checkpointLineage({checkpoint:'/other/'+path,checkpoint_sha256:sha},index).state,'unverified');
  assert.equal(checkpointLineage(old,new Map([[path,[good,{...good,owner:'another-train'}]]])).state,'conflict');
  for(const delta of [
    {checkpoint_sha256:'b'.repeat(64)},
    {policy_identity:{checkpoint:'/different/checkpoint'}},
    {policy_identity:{training_identity:{run_id:'another-run',optimizer_step:20000}}},
    {policy_identity:{training_identity:{run_id:'fixture-run',optimizer_step:18000}}},
    {policy_identities:[{checkpoint_sha256:'b'.repeat(64)}]},
    {policy_identities:[{training_identity:{run_id:'incorrect'}}]},
  ]) assert.equal(checkpointLineage({...old,...delta},index).state,'conflict');
  assert.equal(checkpointLineage({...old,policy_identity:{training_identity:{
    run_id:'fixture-formal',optimizer_step:20000,checkpoint_sha256:sha}}},index).owner,good.owner);
});
