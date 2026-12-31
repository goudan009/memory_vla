const {test}=require('node:test');
const assert=require('node:assert/strict');
const adapters=require('../workbench/ui/workbench_adapters.js');
const nativePolicy={benchmark:'b1k2026',state:'ready',host:'172.28.62.17',port:8033,method:'self_trained',task_name:'make_microwave_popcorn',checkpoint:'/canonical/step006000/checkpoint',checkpoint_sha256:'exact-hash',language:{mode:'task_description'}};
const nativeIdentity={checkpoint:nativePolicy.checkpoint,checkpoint_sha256:'exact-hash',tasks:[40],language_mode:'task_description'};
const sharedLaunch={task:40,mode:'single1',gpu_index:0,seed:'42',notes:'V0.0 Task40',record_video:true,instance:0,second_instance:1,attempt:1};
test('native runtime reads separate environment logs and preserves initialization evidence',async()=>{
 const job={state:'running',artifacts:[
  {path:'evaluator-parent.log',url:'/api/launch/artifact?path=parent'},
  {path:'env01/evaluator.log',url:'/api/launch/artifact?path=env01'},
  {path:'env02/evaluator.log',url:'/api/launch/artifact?path=env02'},
  {path:'env03/evaluator.log',url:'https://elsewhere.invalid/api/launch/artifact'},
  {path:'env01/progress/unit.jsonl',url:'/api/launch/artifact?path=progress'}]};
 const reads=[];
 const logs=await adapters.get('b1k2026').results.runtime(job,async url=>{
  reads.push(url);if(url.endsWith('env02'))throw Error('读取超时');
  return url.endsWith('env01')?'\u001b[0mImported scene 0.\u001b[0m\nWARNING: fixture warning':'';
 });
 assert.equal(reads.length,3,'only registered evaluator logs, never unrelated artifacts');
 const first=logs.find(x=>x.env==='env01'),second=logs.find(x=>x.env==='env02');
 assert.equal(first.label,'环境 01');assert.equal(first.phase,'场景已载入，正在准备机器人');
 assert.doesNotMatch(first.text,/\u001b/);assert.equal(second.error,'读取超时');
 assert.equal(job.state,'running','warnings and log-read failures must not turn into job failure');
 assert.equal((await adapters.get('b1k2026').results.runtime({artifacts:[]},()=>assert.fail())).length,0);
});
test('research membership always inherits the exact scoped training and ignores legacy evaluation links',()=>{
 const scope='b1k2026',train='b1k2026__v0__v00__train007';
 const graph={items:[{id:'topic',kind:'topic',scope,parent:'["version","V0.0"]',title:'阶段拆解'},
   {id:'scheme',kind:'scheme',scope,parent:'topic',title:'启动微波炉'},
   {id:'eng',kind:'scheme',scope,parent:'["engineering","b1k2026"]',title:'链路验收'}],
   links:[{scope,record:JSON.stringify(['train','a100',train,'baseline']),scheme:'scheme'}]};
 const r={_benchmark:scope,_raw:{id:'job'},policy_identity:{training_id:train}};
 const resolve=adapters.display.researchMembership;
 assert.equal(resolve(r,graph).source,'train');assert.equal(resolve(r,graph).nature,'research');
 assert.equal(resolve(r,graph).label,'阶段拆解 / 启动微波炉');
 assert.equal(resolve({...r,_benchmark:'b1k'},graph),null);
 assert.equal(resolve({...r,policy_identity:{training_id:train+'__preflight001'}},graph),null);
 graph.links.push({scope,record:JSON.stringify(['eval',scope,'job']),scheme:'eng'});
 assert.equal(resolve(r,graph).nature,'research');assert.equal(resolve(r,graph).source,'train');
 graph.links.pop();graph.links.push({scope,record:JSON.stringify(['train','local',train,'baseline']),scheme:'eng'});
 assert.equal(resolve(r,graph),null,'ambiguous device identity is not guessed');
 assert.equal(resolve({...r,policy_identity:{training_identity:{run_id:train,device:'a100'}}},graph).scheme,'scheme');
});
test('stage observation reads only current units and retains complete telemetry, never scoring it',async()=>{
 const adapter=adapters.get('b1k2026').results;
 const job={id:'live-stage',state:'running',stage_protocol:'diagnostic-stage-v1',gpus:[0],
   stage_plan:{units:[{unit_id:'env01-first',seed:42,stages:[{stage_id:'switch',occurrence_id:'skill_7'}],budgets:{skill_7:534}},
                     {unit_id:'env01-next',seed:44}]},stage_records:[],
   artifacts:[{path:'env01/progress/env01-first.jsonl',url:'/api/launch/artifact?run=fixture&path=env01/progress/env01-first.jsonl'},
              {path:'env01/progress/env01-next.jsonl',url:'https://not-workbench.invalid/api/launch/artifact'}]};
 let reads=0;
 const data=await adapter.observe(job,async()=>{reads++;return '{"event":"step","control_tick":116}\n{"event":"model_action","control_tick":116}\n{"event":"step","control_tick":117';});
 assert.equal(reads,1);assert.equal(data[0].action_steps,116);assert.equal(data[0].max_steps,534);
 assert.equal(data[0].stage_id,'switch');assert.equal(data[0].seed,42);
 assert.equal(job.stage_records.length,0);assert.equal(adapter.normalize(job).success_rate,null);
});
test('stage dual environments share the certified scene and preserve a ten-unit budget',()=>{
 const policy={...nativePolicy,serve_spec:{session_isolation:'connection-v1',max_envs_per_service:4}};
 const selection={stage_ids:['door'],execution:'independent'};
 const request=adapters.get('b1k2026').launch.request({...sharedLaunch,mode:'single2',episodes:10,stage_selection:selection},{policy,identity:nativeIdentity});
 assert.equal(request.rollouts,5);
 assert.deepEqual(request.instances,[0,0]);
 assert.deepEqual(request.environment_gpus,[0,0]);
 assert.deepEqual(request.policy_endpoints,[{host:policy.host,port:policy.port},{host:policy.host,port:policy.port}]);
 assert.deepEqual(request.stage_selection,selection);
 assert.throws(()=>adapters.get('b1k2026').launch.request({...sharedLaunch,mode:'dual2',episodes:10,stage_selection:selection},{policy,identity:nativeIdentity}),/阶段/);
});
test('native UI total episodes convert exactly to existing per-environment quotas, never silently round',()=>{
 const policy={...nativePolicy,serve_spec:{session_isolation:'connection-v1',max_envs_per_service:4}};
 const request=(mode,episodes)=>adapters.get('b1k2026').launch.request({...sharedLaunch,mode,episodes,third_instance:2,fourth_instance:3},{policy,identity:nativeIdentity});
 assert.equal(request('single1',5).rollouts,5);
 assert.equal(request('single2',10).rollouts,5);
 assert.equal(request('dual2',40).rollouts,10);
 for(const value of [0,-1,'',1.5])assert.throws(()=>request('single1',value),/回合/);
 assert.throws(()=>request('single2',5),/2.*倍数/);
});
test('native progress and efficiency retain zeros, coverage and missing historical data',()=>{
 const r=adapters.get('b1k2026').results.normalize({id:'metrics',evaluation_protocol:{timeout_multiplier:1.5},native_metrics:[
   {valid:true,success:false,task_progress:50,current_task_progress:0,q_score:0,duration_s:10,time:{simulator_time:5,normalized_time:.8},agent_distance:{base:0,left:2,right:3}},
   {valid:true,success:false,q_score:0,time:{simulator_time:6},agent_distance:{base:4}},
   {valid:false,task_progress:100,duration_s:999}]});
 assert.equal(r.mean_task_progress,null);assert.equal(r.task_progress_episodes,0);
 assert.equal(r.mean_cumulative_goal_progress,50);assert.equal(r.mean_final_goal_progress,0);
 assert.equal(r._episodes[0].current_task_progress,0);assert.equal(r.mean_q_score,0);
 assert.equal(r._efficiency.find(m=>m.key==='distance_base').value,2);
 assert.equal(r._efficiency.find(m=>m.key==='duration_s').value,10);
 assert.equal(r._efficiency.find(m=>m.key==='duration_s').count,1);
 assert.equal(r._evaluation_protocol.timeout_multiplier,1.5);
 const empty=adapters.get('b1k2026').results.normalize({id:'old',native_metrics:[{success:false,q_score:0}]});
 assert.equal(empty.mean_task_progress,null);
 assert.equal(empty.completed_episodes,0);assert.equal(empty.validity_unknown_episodes,1);
 assert.ok(empty._efficiency.every(m=>m.value===null));
});
test('native evaluation counts only explicitly valid rounds and keeps unknown outcomes out of the rate',()=>{
 const normalize=adapters.get('b1k2026').results.normalize;
 const record=normalize({id:'validity',rollouts:4,native_metrics:[
  {valid:true,success:true,q_score:.8},{valid:true,q_score:.4},{valid:false,success:true,q_score:1},{success:false,q_score:1}
 ]});
 assert.equal(record.recorded_episodes,4);assert.equal(record.completed_episodes,2);
 assert.equal(record.invalid_episodes,1);assert.equal(record.validity_unknown_episodes,1);
 assert.equal(record.successful_episodes,1);assert.equal(record.success_rate,null);
 assert.ok(Math.abs(record.mean_q_score-.6)<1e-12);assert.equal(record.q_score_episodes,2);
});
test('native validity projection preserves unknown, ineligible, empty and exact-zero semantics',()=>{
 const normalize=adapters.get('b1k2026').results.normalize;
 const unknown=normalize({id:'unknown',native_metrics:[{success:false,q_score:0}]});
 assert.equal(unknown.completed_episodes,0);
 assert.equal(unknown.invalid_episodes,0);
 assert.equal(unknown.validity_unknown_episodes,1);
 assert.equal(unknown.success_rate,null);

 const zero=normalize({id:'zero',native_metrics:[{valid:true,success:false,q_score:0}]});
 assert.equal(zero.completed_episodes,1);
 assert.equal(zero.invalid_episodes,0);
 assert.equal(zero.validity_unknown_episodes,0);
 assert.equal(zero.success_rate,0);

 const mixed=normalize({id:'mixed',research_denominator_eligible:false,native_metrics:[
  {valid:true,success:true},{valid:true},{valid:false,success:true},{success:false}
 ]});
 assert.equal(mixed.completed_episodes,2);
 assert.equal(mixed.invalid_episodes,1);
 assert.equal(mixed.validity_unknown_episodes,1);
 assert.equal(mixed.successful_episodes,1);
 assert.equal(mixed.success_rate,null);
 assert.equal(mixed._raw.research_denominator_eligible,false);

 const empty=normalize({id:'empty',native_metrics:[]});
 assert.equal(empty.completed_episodes,0);
 assert.equal(empty.invalid_episodes,0);
 assert.equal(empty.validity_unknown_episodes,null);
 assert.equal(empty.success_rate,null);
});
test('native validity summary distinguishes null, zero, missing, invalid and conflicting evidence',()=>{
 const normalize=adapters.get('b1k2026').results.normalize;
 const explicitNull=normalize({id:'summary-null',native_metrics:[],valid_episodes:null,
   invalid_episodes:null,validity_unknown_episodes:null,successful_episodes:null,success_rate:null});
 assert.equal(explicitNull.valid_episodes,null);
 assert.equal(explicitNull.completed_episodes,null);
 assert.equal(explicitNull.invalid_episodes,null);
 assert.equal(explicitNull.validity_unknown_episodes,null);
 assert.equal(explicitNull.successful_episodes,null);
 assert.equal(explicitNull.success_rate,null);

 const explicitZero=normalize({id:'summary-zero',native_metrics:[],valid_episodes:4,
   invalid_episodes:0,validity_unknown_episodes:0,successful_episodes:0,success_rate:0});
 assert.equal(explicitZero.valid_episodes,4);
 assert.equal(explicitZero.completed_episodes,4);
 assert.equal(explicitZero.invalid_episodes,0);
 assert.equal(explicitZero.validity_unknown_episodes,0);
 assert.equal(explicitZero.successful_episodes,0);
 assert.equal(explicitZero.success_rate,0);

 const zeroDenominator=normalize({id:'zero-denominator',native_metrics:[],valid_episodes:0,
   successful_episodes:0,success_rate:0});
 assert.equal(zeroDenominator.success_rate,null);
 assert.equal(zeroDenominator.completed_episodes,0);

 const conflict=normalize({id:'summary-conflict',native_metrics:[{valid:true,success:true}],
   valid_episodes:2,successful_episodes:0,success_rate:0});
 assert.equal(conflict.success_rate,null);

 const missing=normalize({id:'summary-missing',native_metrics:[]});
 assert.equal(Object.hasOwn(missing,'valid_episodes'),false);
 assert.equal(missing.validity_unknown_episodes,null);

 const invalid=normalize({id:'summary-invalid',native_metrics:[],valid_episodes:'4',
   invalid_episodes:-1,validity_unknown_episodes:1.5,successful_episodes:'0',success_rate:'0'});
 assert.equal(Object.hasOwn(invalid,'valid_episodes'),false);
 assert.equal(invalid.invalid_episodes,0);
 assert.equal(invalid.successful_episodes,0);
 assert.equal(invalid.validity_unknown_episodes,null);
 assert.equal(invalid.success_rate,null);

 const invalidButDetailed=normalize({id:'invalid-summary-with-details',native_metrics:[{valid:true,success:false}],
   valid_episodes:'1',successful_episodes:'0',success_rate:0});
 assert.equal(invalidButDetailed.completed_episodes,1);
 assert.equal(invalidButDetailed.successful_episodes,0);
 assert.equal(invalidButDetailed.success_rate,0);
});
test('native sealed JSON fills efficiency through an existing dashboard and caches each episode',async()=>{
 const job={id:'older-dashboard',native_episode_keys:['env01/json/cached.json'],native_metrics:[{valid:true,success:false,q_score:0}],
   artifacts:[{path:'env01/json/cached.json',url:'/api/launch/artifact?run=older-dashboard&path=env01/json/cached.json'}]};
 let reads=0;
 const read=async()=>{reads++;return {time:{simulator_time:10},agent_distance:{base:2},workbench:{task_progress:50,current_task_progress:0}};};
 const adapter=adapters.get('b1k2026').results;
 const enriched=await adapter.enrich(job,read);
 assert.equal(adapter.normalize(enriched).mean_task_progress,null);
 assert.equal(adapter.normalize(enriched).mean_cumulative_goal_progress,50);
 assert.equal(enriched.native_metrics[0].agent_distance.base,2);
 await adapter.enrich(job,read);assert.equal(reads,1);
 assert.equal(job.native_metrics[0].time,undefined);
});
test('migrated Task Progress retains its own definition and never relabels historical goal progress',()=>{
 const raw={id:'scored',native_metrics:[{valid:true,success:false,q_score:0,task_progress:50,current_task_progress:0,
   task_progress_definition:'ever_satisfied_task_conditions_v1',legacy_task_progress:62.5,
   legacy_task_progress_definition:'groot_2025_ever_checks_v1'}]};
 const r=adapters.get('b1k2026').results.normalize(raw),e=r._episodes[0];
 assert.equal(r.mean_task_progress,62.5);
 assert.equal(e.task_progress_definition,'groot_2025_ever_checks_v1');
 assert.equal(e.cumulative_goal_progress_definition,'ever_satisfied_task_conditions_v1');
 assert.equal(e.cumulative_goal_progress,50);
 assert.equal(raw.native_metrics[0].task_progress,50);
 assert.equal(raw.native_metrics[0].task_progress_definition,'ever_satisfied_task_conditions_v1');
});
test('2026 adapts the shared evaluation form while preserving service, checkpoint and seed',()=>{
 assert.deepEqual(adapters.get('b1k2026').launch.form.devices,['local','a6000']);
 const request=adapters.get('b1k2026').launch.request(sharedLaunch,{policy:nativePolicy,identity:nativeIdentity,services:[nativePolicy]});
 assert.equal(request.task,'make_microwave_popcorn');assert.equal(request.seed,42);
 assert.equal(request.checkpoint,nativePolicy.checkpoint);assert.equal(request.checkpoint_sha256,'exact-hash');
 assert.equal(request.policy_port,8033);assert.equal(request.protocol,'b1k2026_websocket');
 assert.equal(request.use_existing_policy,true);assert.equal(request.rollouts,1);
 assert.equal(request.notes,sharedLaunch.notes);assert.equal(request.record_video,true);
 assert.equal('mode' in request,false);assert.equal('policy_endpoints' in request,false);
});
test('native rounds and recording speed reach the evaluator and result management stays capability driven',()=>{
 const request=adapters.get('b1k2026').launch.request({...sharedLaunch,repetitions:5,video_steps_per_render:96},{policy:nativePolicy,identity:nativeIdentity});
 assert.equal(request.rollouts,5);assert.equal(request.video_steps_per_render,96);
 const job={id:'one',folder:'Output/B1k2026/v0/v00/train001/step006000/eval/task040/eval003',
   task_id:nativePolicy.task_name,checkpoint_sha256:nativePolicy.checkpoint_sha256,language:nativePolicy.language,
   state:'complete',management:{append:true,delete:true,pause:true},policy_identity:{...nativePolicy,checkpoint:{path:nativePolicy.checkpoint}},
   native_episode_keys:['env01/json/popcorn_301_0.json','env01/json/popcorn_301_1.json'],native_metrics:[{instance_id:301,success:false},{instance_id:301,success:true}],
   artifacts:[0,1].map(i=>({path:`env01/videos/popcorn_301_${i}.mp4`,url:`/api/launch/artifact?path=${i}`}))};
 const record=adapters.get('b1k2026').results.normalize(job);
 assert.equal(record._capabilities.manage,true);assert.equal(record._capabilities.resume,true);
 assert.equal(record._episodes[1].video_file,'env01/videos/popcorn_301_1.mp4');
 const resume=adapters.get('b1k2026').launch.resumeRequest(record,{policy:nativePolicy,additional:7});
 assert.equal(resume.resume_from,job.folder);assert.equal(resume.additional_episodes,7);
 assert.equal(resume.policy_port,8033);
 assert.throws(()=>adapters.get('b1k2026').launch.resumeRequest(record,{policy:{...nativePolicy,checkpoint_sha256:'wrong'},additional:7}),/同权重/);
 assert.deepEqual(adapters.get('b1k2026').results.controlRequest(record),{benchmark:'b1k2026',run:job.folder});
 const dual=adapters.get('b1k2026').results.normalize({...job,environment_count:2,parallel_environments:[{}]});
 assert.throws(()=>adapters.get('b1k2026').launch.resumeRequest(dual,{policy:nativePolicy,additional:1}),/第二个/);
 const dualResume=adapters.get('b1k2026').launch.resumeRequest(dual,{policy:nativePolicy,services:[nativePolicy,{...nativePolicy,port:8034}],additional:1});
 assert.equal(dualResume.policy_endpoints.length,2);
});
test('paired Task40 evaluations retain resume but reject custom episode budgets',()=>{
 const launch=adapters.get('b1k2026').launch;
 const policy={...nativePolicy,serve_spec:{session_isolation:'connection-v1',max_envs_per_service:4}};
 const record={_capabilities:{resume:true},paired_instance_evaluation:true,_raw:{folder:'eval032',
   environment_count:2,paired_instance_evaluation:true,checkpoint_sha256:policy.checkpoint_sha256,
   task_id:policy.task_name,language:policy.language}};
 const remaining=launch.resumeRequest(record,{policy,services:[policy],additional:null});
 assert.equal(remaining.resume_from,'eval032');
 assert.equal('additional_episodes' in remaining,false);
 assert.throws(()=>launch.resumeRequest(record,{policy,services:[policy],additional:6}),
   /配对 Task40.*不接受追加回合数/);
});
test('native polling publishes only finished episode videos, including append checkpoints',()=>{
 const folder='Output/B1k2026/v0/v00/train009/continuations/append001/step030000/eval/task040/eval001';
 const files=[0,1].map(i=>`env01/videos/popcorn_301_${i}.mp4`);
 const job={id:'append-eval',folder,state:'running',record_video:true,native_metrics:[],native_episode_keys:[],
   artifacts:files.map(path=>({path,url:'/api/launch/artifact?'+new URLSearchParams({run:folder,path})}))};
 const normalize=adapters.get('b1k2026').results.normalize;
 assert.deepEqual(normalize(job)._videos,[],'an open MP4 is not a playable episode');
 job.native_metrics=[{instance_id:301,success:false}];
 job.native_episode_keys=['env01/json/popcorn_301_0.json'];
 const completed=normalize(job);
 assert.deepEqual(completed._videos,[files[0]],'the next recording remains hidden');
 assert.equal(new URL(completed._video_urls[files[0]],'http://workbench.test').searchParams.get('run'),folder);
 assert.deepEqual(normalize({...job,state:'complete',native_metrics:[...job.native_metrics,{success:true}],
   native_episode_keys:[...job.native_episode_keys,'env01/json/popcorn_301_1.json']})._videos,files);
});
test('shared single2 mode requires distinct matching native policy sessions and instances',()=>{
 const request=(services,overrides={})=>adapters.get('b1k2026').launch.request({...sharedLaunch,mode:'single2',...overrides},{policy:nativePolicy,identity:nativeIdentity,services});
 assert.throws(()=>request([nativePolicy]),/第二个/);
 assert.throws(()=>request([nativePolicy,{...nativePolicy,port:8034,checkpoint_sha256:'wrong'}]),/第二个/);
 assert.throws(()=>request([nativePolicy,{...nativePolicy,port:8034,language:{mode:'official_default'}}]),/第二个/);
 const services=[nativePolicy,{...nativePolicy,port:8034}];
 assert.deepEqual(request(services).policy_endpoints,[{host:nativePolicy.host,port:8033},{host:nativePolicy.host,port:8034}]);
 assert.deepEqual(request(services).instances,[0,1]);
 assert.throws(()=>request(services,{second_instance:0}),/不同/);
 assert.throws(()=>request(services,{seed:'4294967295'}),/种子/);
 assert.throws(()=>request(services,{mode:'dual2',third_instance:2,fourth_instance:3}),/旧版单环境/);
});
test('one session-aware inference service supports two or four environments and resume',()=>{
 const launch=adapters.get('b1k2026').launch;
 const policy={...nativePolicy,serve_spec:{session_isolation:'connection-v1',max_envs_per_service:4}};
 for(const [mode,gpus] of [['single2',[1,1]],['dual1',[0,1]],['dual2',[0,0,1,1]]]){
   const request=launch.request({...sharedLaunch,mode,gpu_index:1,third_instance:2,fourth_instance:3},
     {policy,identity:nativeIdentity,services:[policy]});
   assert.deepEqual(request.environment_gpus,gpus);
   assert.deepEqual(request.instances,Array.from({length:gpus.length},(_,i)=>i));
   assert.equal(new Set(request.policy_endpoints.map(e=>e.host+':'+e.port)).size,1);
   assert.equal(request.policy_endpoints.length,gpus.length);
 }
 const record={_capabilities:{resume:true},_raw:{folder:'eval001',environment_count:4,
   checkpoint_sha256:policy.checkpoint_sha256,task_id:policy.task_name,language:policy.language}};
 const resumed=launch.resumeRequest(record,{policy,additional:1});
 assert.equal(resumed.policy_endpoints.length,4);
 assert.equal(resumed.additional_episodes,1);
 assert.throws(()=>launch.resumeRequest(record,{policy:nativePolicy,additional:1}),/新版共享/);
});
test('dual environment binds the explicitly selected second service for new and continued evaluation',()=>{
 const launch=adapters.get('b1k2026').launch;
 const services=[nativePolicy,{...nativePolicy,port:8034},{...nativePolicy,port:8035}];
 const values={...sharedLaunch,mode:'single2',second_instance:1,second_service:nativePolicy.host+':8035'};
 const request=launch.request(values,{policy:nativePolicy,identity:nativeIdentity,services});
 assert.equal(request.policy_endpoints[1].port,8035);
 assert.throws(()=>launch.request({...values,second_service:''},{policy:nativePolicy,identity:nativeIdentity,services}),/第二个/);
 assert.throws(()=>launch.request({...values,second_service:nativePolicy.host+':8033'},{policy:nativePolicy,identity:nativeIdentity,services}),/第二个/);
 const record={_capabilities:{resume:true},_raw:{folder:'eval001',environment_count:2,checkpoint_sha256:nativePolicy.checkpoint_sha256,task_id:nativePolicy.task_name,language:nativePolicy.language}};
 assert.equal(launch.resumeRequest(record,{policy:nativePolicy,services,secondService:values.second_service,additional:1}).policy_endpoints[1].port,8035);
 assert.throws(()=>launch.resumeRequest(record,{policy:nativePolicy,services,secondService:'',additional:1}),/第二个/);
});

test('native shared form rejects mismatched task, checkpoint and unsupported seeds',()=>{
 const request=(values={},context={})=>adapters.get('b1k2026').launch.request({...sharedLaunch,...values},{policy:nativePolicy,identity:nativeIdentity,services:[nativePolicy],...context});
 assert.throws(()=>request({task:0}),/任务/);
 assert.throws(()=>request({}, {identity:{...nativeIdentity,checkpoint_sha256:'wrong'}}),/权重/);
 assert.throws(()=>request({seed:'random'}),/种子/);
 assert.throws(()=>request({seed:''}),/种子/);
 assert.throws(()=>request({}, {policy:{...nativePolicy,state:'loading'}}),/就绪/);
 const policy={...nativePolicy,method:'official',task_name:'turning_on_radio'};
 const official=request({task:0},{policy,identity:null});
 assert.equal(official.model_role,'official');assert.equal('checkpoint' in official,false);
});
test('compact labels retain canonical identity and evaluation ordering across task filters',()=>{
 assert.equal(adapters.display.version('V_0_0'),'V0.0');
 assert.equal(adapters.display.version('V_2_1'),'V2.1');
 assert.equal(adapters.display.training({formal_training_number:1,run:'run002'}),'训练01');
 assert.equal(adapters.display.training({formal_training_number:8,version:'V_0_0',run:'train008'}),'训练01');
 assert.equal(adapters.display.training({formal_training_number:6,version:'V_0_0',run:'train006',numbering_view:'historical'}),'历史 train006');
 assert.equal(adapters.display.training({run:'unknown'}),'训练记录');
 const rows=[{_folder:'second',version:'V_0_0',task_id:40,started_at:'2026-11-29',policy_identity:{checkpoint:'/one'}},
 {_folder:'first',version:'V_0_0',task_id:0,started_at:'2026-11-28',policy_identity:{checkpoint:'/one'}},
 {_folder:'other',version:'V_0_0',policy_identity:{checkpoint:'/two'}}];
 const labels=adapters.display.evaluations(rows);
 assert.equal(labels.get('second'),'second');assert.equal(labels.get('first'),'first');assert.equal(labels.get('other'),'other');
 assert.equal(rows[0]._folder,'second');assert.equal(rows[0].policy_identity.checkpoint,'/one');
});
test('training scopes cannot mix 2025 and 2026 on the same device',()=>{
 const rows=[{run:'old'},{run:'new',benchmark:'b1k2026'}];
 assert.deepEqual(adapters.get('b1k').training.jobs(rows).map(j=>j.run),['old']);
 assert.deepEqual(adapters.get('b1k2026').training.jobs(rows).map(j=>j.run),['new']);
 assert.match(adapters.get('b1k2026').training.api('jobs','a100'),/benchmark=b1k2026/);
});
test('native engineering checks and retired versions stay out of formal history',()=>{
 const rows=[{run:'formal-four-steps',benchmark:'b1k2026',step:4,category:'formal_training'},
 {run:'test',benchmark:'b1k2026',category:'engineering_test'},
 {run:'retired',benchmark:'b1k2026',version:'V_1_2'}];
 assert.deepEqual(adapters.get('b1k2026').training.jobs(rows).map(j=>j.run),['formal-four-steps']);
});
test('native detail uses recorded loss and only a complete checkpoint belonging to this run',()=>{
 const detail={job:{run:'new'},metrics:[{step:1,loss:.5},{step:2,loss:.2},{step:3}],configuration:{},checkpoint_index:{complete:true,run_id:'other',checkpoint:'/wrong'}};
 const normalize=adapters.get('b1k2026').training.detail;
 assert.deepEqual(normalize(detail).curve,[[1,.5],[2,.2]]);
 assert.deepEqual(normalize(detail).checkpoints,[]);
 detail.checkpoint_index.run_id='new';assert.equal(normalize(detail).checkpoints[0].path,'/wrong');
 assert.deepEqual(normalize(detail).epochs,[]);
});
test('native latest Loss uses the most recent recorded loss even between logging steps',()=>{
 const job={benchmark:'b1k2026',run:'live',state:'running',step:11,max_steps:20};
 const d={job,configuration:{optimizer_steps:20},metrics:[{step:10,loss:.25,step_seconds:3,elapsed_seconds:30},{step:11,loss:null,step_seconds:5,elapsed_seconds:35}]};
 const r=adapters.get('b1k2026').training.job(job,d);
 assert.equal(r.last.loss,.25);assert.equal(r.last.loss_step,10);assert.equal(r.last.seconds,5);
 const timing=adapters.get('b1k2026').training.detail(d).timing;
 assert.equal(timing.elapsed_seconds,35);assert.equal(timing.eta_seconds,36);
});
test('N1.7 exposes actual traversal epochs and held-out loss without sample-volume relabelling',()=>{
 const normalize=adapters.get('b1k2026').training.detail;
 const epochs=[{epoch:1,first:1,last:10,loss:.2,complete:false}];
 const validation=[{step:2000,validation_loss:.3,action_mae:.1,protocol:'n17-heldout-five-anchors-v1'}];
 const raw={configuration:{},metrics:[],epochs,validation,epoch_progress:{current:1,completed:0},validation_capabilities:{available:true}};
 const d=normalize(raw);
 assert.deepEqual(d.epochs,epochs);assert.deepEqual(d.validation,validation);
 assert.equal(d.curve_metadata.has_epochs,true);assert.equal(d.curve_metadata.include_partial_epochs,false);
 assert.equal(d.curve_metadata.epochs_label,'Epoch 训练统计');assert.equal(d.validation_scope,'fixed_heldout');
 assert.equal(d.epoch_progress.completed,0);
 assert.deepEqual(normalize({}).epochs,[]);assert.deepEqual(normalize({}).validation,[]);
 assert.deepEqual(adapters.get('libero').training.detail({job:{config:{}},reports:[]}).validation,[]);
});
test('native training preserves backend controls and every published checkpoint',()=>{
 const job={benchmark:'b1k2026',run:'native',state:'paused',can_delete:true,can_stop:false,resume:{available:true,step:2000}};
 const mapped=adapters.get('b1k2026').training.job(job);
 assert.equal(mapped.can_delete,true);assert.equal(mapped.resume.available,true);
 const checkpoints=[{path:'/step004000/checkpoint',step:4000},{path:'/step002000/checkpoint',step:2000}];
 assert.deepEqual(adapters.get('b1k2026').training.detail({job,checkpoints}).checkpoints,checkpoints);
});
test('N1.7 sampling facts and additive parent are preserved without filling missing counts',()=>{
 const normalize=adapters.get('b1k2026').training.detail;
 const sampling={raw_frames:583195,stride1_anchors:580495,effective_anchors:72645,
   consumed_decisions:384000,sampling_equivalent_epoch:384000/72645};
 const detail=normalize({sampling,configuration:{request:{observation_stride:8,sampling_phase:0},
   continuation:{parent_checkpoint:'/parent/step006000/checkpoint'}}});
 assert.deepEqual(detail.sampling,sampling);
 assert.equal(detail.config.request.observation_stride,8);
 assert.equal(detail.initial_weights.checkpoint,'/parent/step006000/checkpoint');
 const missing=normalize({configuration:{request:{}}});
 assert.equal(missing.training_parameters.values.observation_stride,1);
 assert.equal(missing.training_parameters.values.sampling_phase,0);
 assert.equal(missing.training_parameters.values.effective_anchors,undefined);
});
test('native results map dual environments and seed facts without inventing values',()=>{
 const record=adapters.get('b1k2026').results.normalize({id:'dual',environment_count:2,gpus:[0],seed:0,rollouts:6,
   protocol:'b1k2026_websocket',per_gpu:{0:{environments:{env0:{action_steps:23}}}}});
 assert.equal(record.configuration.n_envs_per_gpu,2);assert.equal(record.configuration.base_seed,0);
 assert.equal(record.configuration.repetitions,3);assert.equal(record.requested_episodes,6);
 assert.equal(record.per_gpu[0].environments.env0.action_steps,23);
 assert.equal(record._capabilities.review,true);
});
test('native options preserve real tasks, registered version and source configuration',()=>{
 const source={datasets:[{tasks:[0,40],path:'/data',ready:true}],registered_model_versions:{V_0_0:{backend:'b1k2026'}},request_template:{base_checkpoint:'/base',gpus:[0,1,2,3]}};
 const result=adapters.get('b1k2026').training.options(source);
 assert.deepEqual(result.datasets.map(d=>d.task),[0,40]);
 assert.equal(result.model_versions.V_0_0.backend,'b1k2026');
 assert.equal(result.request_template,source.request_template);
});
test('native results retain unknown metrics and reject unsafe artifact URLs',()=>{
 const r=adapters.get('b1k2026').results.normalize({id:'one',state:'running',native_metrics:[{success:false}],artifacts:[{path:'x.mp4',url:'https://other.test/api/launch/artifact'},{path:'y.mp4',url:'javascript:alert(1)'}]});
 assert.equal(r._folder,'b1k2026/one');assert.equal(r.mean_q_score,null);assert.equal(r.success_rate,null);
 assert.deepEqual(r._videos,[]);assert.equal(r._capabilities.manage,false);
});
test('native structured checkpoint identity becomes the shared display contract',()=>{
 const identity={checkpoint:{path:'/native/checkpoint-4'},source:{revision:'abc'},training_identity:{run_id:'native-run',optimizer_step:4},language:{task_index:40}};
 const r=adapters.get('b1k2026').results.normalize({id:'one',task_id:'make_microwave_popcorn',policy_identity:identity});
 assert.equal(r.policy_identity.checkpoint,'/native/checkpoint-4');
 assert.equal(r.policy_identity.training_id,'native-run');
 assert.equal(r.policy_identity.checkpoint_step,4);
 assert.equal(r.task_id,40);assert.equal(r.version,'未登记版本');
 assert.equal(r._raw.policy_identity,identity);
});
test('native result configuration preserves observed service and simulation metadata',()=>{
 const identity={host:'127.0.0.1',port:8033,gpu_index:1,method:'self_trained',checkpoint:{path:'/exact/checkpoint'},training_identity:{run_id:'run',optimizer_step:2000}};
 const r=adapters.get('b1k2026').results.normalize({id:'run1',version:'V_0_0',task_id:'make_microwave_popcorn',gpus:[0],rollouts:1,
   protocol:'b1k2026_websocket',policy_identity:identity,notes:'checked',native_metrics:[]});
 assert.equal(r.configuration.policy_server,'127.0.0.1:8033');
 assert.equal(r.configuration.n_envs_per_gpu,1);
 assert.equal(r.configuration.mode,'single');
 assert.deepEqual(r.configuration.gpus,[0]);
 assert.equal(r.configuration.inference_gpu,1);
 assert.equal(r.policy_identity.checkpoint,'/exact/checkpoint');
});
test('old annotations remain readable without masquerading as a complete shared review',()=>{
 const r=adapters.get('b1k2026').results.normalize({id:'one',native_episode_keys:['episode.json'],native_metrics:[{success:false}]});
 adapters.annotate(r,{'episode.json':{notes:'已接近目标',cause:'控制执行'}});
 assert.equal(r._episodes[0].notes,'已接近目标');assert.equal(r._episodes[0].human_reviewed,false);
 assert.equal(r._video_episodes.constructor,Object);
 adapters.annotate(r,{'episode.json':{notes:'',cause:'',updated_at:'now'}});
 assert.equal(r._episodes[0].human_reviewed,false);
});
test('LIBERO training reads progress from live JSON logs before terminal report exists',()=>{
 const d={job:{id:'run',kind:'libero_train',status:'running',config:{tasks:[0],steps:300}},reports:[],log:'loading\n{"step":4,"loss":0.125}\n'};
 assert.deepEqual(adapters.get('libero').training.detail(d).curve,[[4,.125]]);
 assert.equal(adapters.get('libero').training.job(d.job,d).step,4);
 assert.equal(adapters.get('libero').training.api('detail?run=run&arm=baseline'),'/api/benchmarks/detail?run=run');
});
test('LIBERO pending evaluations remain visible, debug success never becomes a formal score',()=>{
 const d={job:{id:'eval',kind:'libero_eval',status:'running',config:{tasks:[0,1],trials:5}},reports:[]};
 const normalize=adapters.get('libero').results.normalize;
 assert.equal(normalize(d).requested_episodes,10);assert.equal(normalize(d).success_rate,null);
 d.reports=[{data:{type:'libero_eval',mode:'debug',success_rate:1,episodes:[{task:0,trial:1,initial_state_index:3,valid:true,success:true,steps:32,video:'one.mp4'}]}}];
 const r=normalize(d);assert.equal(r.success_rate,null);assert.equal(r.evaluation_mode,'fast-debug');
 assert.equal(r._episodes[0]._annotation_key,'task:0:trial:1:initial:3');
 assert.match(r._video_urls['one.mp4'],/^\/api\/benchmarks\/video\?/);
});

test('N1.7 training diagnostics expose measured optimizer LR, global gradient and masked component loss without fabricated points',()=>{
 const detail=adapters.get('b1k2026').training.detail({job:{state:'running',step:3},configuration:{optimizer_steps:5},metrics:[{step:1,loss:.2,lr_used:0,lr:.01,global_gradient_norm:2,flow_loss:{base:.3,left_arm:0}},{step:2,loss:.1,lr:.02,gradient_norms:{weight:3}},{step:3,loss:.08,lr_used:.02,lr:.015,global_gradient_norm:0,flow_loss:{base:.1}}]});
 assert.deepEqual(detail.diagnostic_series.learning_rate,[[1,0],[3,.02]]);
 assert.deepEqual(detail.diagnostic_series.gradient_norm,[[1,2],[3,0]]);
 assert.deepEqual(detail.diagnostic_series.base,[[1,.3],[3,.1]]);
 assert.deepEqual(detail.diagnostic_series.left_arm,[[1,0]]);
 assert.deepEqual(detail.diagnostic_series.right_arm,[]);
 assert.deepEqual(detail.validation,[]);
});

test('native evaluations are grouped and searchable by registered checkpoint version, not the evaluator backend',()=>{
 const n=adapters.get('b1k2026').results.normalize;
 const path='Output/B1k2026/v0/v04/train003/step020000/checkpoint';
 const input={id:'fixture',version:'V0_0',checkpoint:path,task_id:'make_microwave_popcorn'};
 const r=n(input);
 assert.equal(input.version,'V0_0');
 assert.equal(r.version,'V_0_4');
 assert.equal(adapters.display.directory(r).find(x=>x.kind==='version').label,'V_0_4');
 assert.equal(adapters.display.directory(r).find(x=>x.kind==='train').label,'train_003');
 assert.ok(adapters.display.matchesSearch(r,'V0.4'));
 assert.equal(n({...input,checkpoint:'/unregistered/v04/model'}).version,'V0_0');
 assert.equal(n({...input,policy_identity:{checkpoint:path.replace('v04','v02')}}).version,'权重版本待核对');
 assert.equal(n({...input,version:'ACT'}).version,'ACT');
});
