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

function viewer(read, enrichment={}){
  const elements=new Map(),Element=()=>({before(){},remove(){},appendChild(){},querySelector:()=>Element(),querySelectorAll:()=>[],addEventListener(){}});
  const document={createElement:Element,head:Element(),querySelectorAll:()=>[],getElementById(id){
    if(!elements.has(id))elements.set(id,Element());return elements.get(id);
  }};
  let records=[],selected,inspectedMember,sets=0;
  const adapter={normalize:j=>({_benchmark:'b1k2026',_raw:j,_folder:j.id,status:j.state,completed_episodes:j.valid_episodes}),
    group:r=>r,batches:async()=>[],enrich:async j=>j,...enrichment};
  const window={WBExperimentHierarchy:require('../workbench/ui/workbench_experiment_hierarchy.js'),
    trainingEvaluationMatrix:require('../workbench/ui/training/dashboard.js'),
    workbenchBenchmarks:{get:()=>({results:adapter}),mapBounded:(rows,_,f)=>Promise.all(rows.map(f))},
    workbenchResults:{set(rows,key,_,member){sets++;records=rows;inspectedMember=member;if(key)selected=key;window.benchmarkWorkbench.renderDisplayArchive?.();},
      current:()=>inspectedMember||records.find(r=>r._folder===selected)}};
  const location={href:'http://workbench/?benchmark=b1k2026&page=results&lineage_target=%7B%7D'};
  const suffix=`  renderLaunchTemplates=()=>{};
  hydrateAnnotations=async()=>{};
  window.refreshTest=refreshNative;
  window.matrixTest=()=>matrixModel().rows;
  window.pollTest=async()=>{nativeRefreshedAt=0;await pollNative();};
  window.seedListTest=j=>{nativeJobs=[j];nativeRecords=[normalizeNativeJob(window.workbenchBenchmarks.get().results,j)];};
  })();
  }
  startBenchmarkWorkbench(globalThis.__memoryvlaBenchmarkResults);
  })();`;
  vm.runInNewContext(shared+script.slice(0,start)+suffix,{window,document,location,URL,URLSearchParams,AbortSignal,fetch:read});
  return {select:run=>window.benchmarkWorkbench.selectRun({run}),refresh:window.refreshTest,seed:window.seedListTest,
    byId:id=>records.find(r=>r._raw.id===id),records:()=>records,element:document.getElementById,matrix:window.matrixTest,
    current:window.workbenchResults.current,poll:window.pollTest,sets:()=>sets,caption:()=>elements.get('caption')?.textContent};
}
const response=body=>({ok:true,json:async()=>body});
const terminal=id=>({...job(id),state:'complete',display_archived:false,research_denominator_eligible:true});
const receipt=(id,operation='archive')=>response({operation,changed:[id],unchanged:[],skipped:{},
  entries:operation==='archive'?{[id]:{job_id:id,reason:'历史评估'}}:{}});

test('directory hides only boolean display archives, after access rules and alongside search and status',()=>{
  const html=readFileSync(resolve(__dirname,'../workbench/ui/result_viewer.html'),'utf8');
  const filters=html.slice(html.indexOf('  function researchResultVisible('),html.indexOf('  function resultLabels()'));
  const controls={'run-search':{value:''},'status-filter':{value:''},'result-show-archived':{checked:false}};
  const context={$:id=>controls[id],window:{workbenchBenchmarks:{display:{matchesSearch:(r,q)=>r._raw.id.includes(q)}}},
    resultType:()=>({id:'full'}),resultNatureOf:r=>r.nature,resultKind:'all',resultNature:'all',
    taskLabel:()=>'',resultPurpose:()=>'',resultTitle:()=>'',resultTrainNote:()=>'',
    runs:[['old',true],['fresh'],['extra',false,'engineering'],['string','true'],['other',true,'unknown'],
      ['live',false,'research','running'],['legacy',true,'research','complete','libero']]
      .map(([id,display_archived,nature='research',status='complete',_benchmark='b1k2026'])=>
        ({_raw:{id,display_archived},nature,status,_benchmark}))};
  vm.runInNewContext(filters,context);
  const visible=()=>context.visibleRuns().map(r=>r._raw.id);
  assert.deepEqual(visible(),['fresh','extra','string','live','legacy']);
  controls['result-show-archived'].checked=true;
  assert.deepEqual(visible(),['old','fresh','extra','string','live','legacy']);
  controls['run-search'].value='old';
  assert.deepEqual(visible(),['old']);
  controls['status-filter'].value='running';
  assert.deepEqual(visible(),[]);
});

test('a single write survives older catalog and enrichment, then a newer catalog can undo it',async()=>{
  const a=terminal('a'),writes=[];
  let releaseCatalog,finishDetail,releaseWrite,late=true;
  const ui=viewer(async (path,options)=>{
    if(options.method==='POST'){
      writes.push([path,JSON.parse(options.body)]);
      return new Promise(resolve=>{releaseWrite=()=>resolve(receipt('a'));});
    }
    if(!path.includes('job_id=')&&late)return new Promise(resolve=>{releaseCatalog=()=>resolve(response({jobs:[a,terminal('new')]}));});
    return response({jobs:[a]});
  },{enrich:j=>new Promise(resolve=>{finishDetail=()=>resolve({...j,enriched:true});})});
  await ui.select('a');
  const old=ui.refresh(),button=ui.element('result-display-archive');
  const pending=button.onclick();
  assert.equal(button.disabled,true);
  await button.onclick();
  assert.equal(writes.length,1);
  assert.equal(writes[0][0],'/api/workbench/evaluation-display-archive');
  assert.deepEqual(writes[0][1].job_ids,['a']);
  assert.equal(writes[0][1].operation,'archive');
  assert.ok(writes[0][1].reason.trim());
  releaseWrite();await pending;
  // A fast response can flip the button before the second click arrives.
  button.onclick({detail:2});
  assert.equal(writes.length,1);
  releaseCatalog();await old;finishDetail();await new Promise(r=>setImmediate(r));
  assert.ok(ui.byId('new'));
  assert.equal(ui.current()._raw.enriched,true);
  assert.equal(ui.current()._raw.display_archive_reason,'历史评估');
  assert.equal(ui.current()._raw.research_denominator_eligible,true);
  assert.equal(a.display_archived,false);
  late=false;await ui.refresh();
  assert.equal(ui.current()._raw.display_archived,false);
});

test('late archive receipt belongs to its original job, not the newly inspected one',async()=>{
  let finish;
  const ui=viewer(async (url,options)=>{
    if(options.method==='POST')return new Promise(resolve=>{finish=()=>resolve(receipt('a'));});
    return response({jobs:[terminal(new URL(url,'http://fixture').searchParams.get('job_id'))]});
  });
  await ui.select('a');
  const pending=ui.element('result-display-archive').onclick();
  await ui.select('b');
  finish();await pending;
  assert.equal(ui.byId('a')._raw.display_archived,true);
  assert.equal(ui.current()._raw.id,'b');
  assert.equal(ui.current()._raw.display_archived,false);
  assert.equal(ui.element('result-display-archive').disabled,false);
  assert.equal(ui.element('result-archive-message').textContent,'');
});

test('a later running catalog supersedes the delayed archive receipt for the same ID',async()=>{
  let finish,jobA=terminal('a');
  const ui=viewer(async (_,options)=>{
    if(options.method==='POST')return new Promise(resolve=>{finish=()=>resolve(receipt('a'));});
    return response({jobs:[jobA]});
  });
  await ui.select('a');
  const pending=ui.element('result-display-archive').onclick();
  jobA={...jobA,state:'running',display_archived:false};
  await ui.refresh();
  finish();await pending;
  assert.equal(ui.current()._raw.display_archived,false);
  assert.equal(ui.current().status,'running');
  assert.equal(ui.element('result-display-archive').disabled,true);
  assert.equal(ui.element('result-archive-reason').hidden,true);
});

test('a failed detail projection cannot undo the catalog archive and a valid retry clears the warning',async()=>{
  const a={...terminal('a'),display_archived:true,display_archive_reason:'旧评估'};
  let failed=true;
  const ui=viewer(async url=>{
    if(!url.includes('job_id='))return response({jobs:[a]});
    return response({jobs:[terminal('a')],display_archive_error:failed?'unreadable':undefined});
  });
  await ui.refresh();await ui.select('a');
  assert.equal(ui.current()._raw.display_archived,true);
  assert.equal(ui.current()._raw.display_archive_reason,'旧评估');
  assert.match(ui.element('result-archive-warning').textContent,/归档/);
  failed=false;await ui.select('a');
  assert.equal(ui.current()._raw.display_archived,false);
  assert.equal(ui.element('result-archive-warning').textContent,'');
});

test('result matrix follows the archive toggle without leaking hidden coverage or changing counts',async()=>{
  const item={...terminal('one'),task_id:40,successful_episodes:4,
    checkpoint:'/fixture/Output/B1k2026/v0/v02/train001/step020000/checkpoint'};
  const ui=viewer(async (url,options)=>options.method==='POST'?receipt('one'):response({jobs:[item],
    evaluation_coverage:[{job_id:'one',run:'b1k2026__v0__v02__train001',step:20000,queue_state:'queued'}]}));
  await ui.refresh();await ui.select('one');
  const original=ui.matrix()[0];
  assert.equal(original.success,4);
  await ui.element('result-display-archive').onclick();
  assert.equal(ui.matrix().length,0);
  ui.element('result-show-archived').checked=true;
  const [row]=ui.matrix();
  assert.equal(row.id,'one');
  assert.match(row.name,/已归档/);
  assert.equal(row.success,4);assert.equal(row.valid,10);
  assert.equal(item.display_archived,false);
});

test('archived physical jobs never hide batch siblings, idempotent undo restores only that job',async()=>{
  const jobs=[{...terminal('a'),display_archived:true,display_archive_reason:'旧实验'},terminal('b')];
  const ui=viewer(async(url,options)=>{
    if(options.method==='POST'){
      assert.deepEqual(JSON.parse(options.body),{operation:'unarchive',job_ids:['a']});
      return response({operation:'unarchive',skipped:{},changed:[],unchanged:['a'],entries:{}});
    }
    const id=new URL(url,'http://fixture').searchParams.get('job_id');
    return response({jobs:jobs.filter(j=>!id||j.id===id)});
  },{batches:async()=>[{job_ids:['a','b']}],
    group:(rows,batches)=>batches.length?[{...rows[0],_folder:'batch',_logical_batch:batches[0]}]:rows});
  await ui.refresh();await ui.select('a');
  assert.equal(ui.current()._folder,'a');
  assert.equal(ui.byId('b')._raw.display_archived,false);
  await ui.element('result-display-archive').onclick();
  assert.equal(ui.current()._folder,'a');
  assert.equal(ui.current()._raw.display_archived,false);
  assert.equal(ui.current()._raw.display_archive_reason,null);
  assert.deepEqual(Array.from(ui.records(),r=>r._folder),['batch']);
  assert.deepEqual(Array.from(ui.records()[0]._logical_batch.job_ids),['a','b']);
});

test('active and ambiguous jobs cannot be archived, skipped and failed responses leave the row intact',async()=>{
  for(const patch of [{state:'running'},{state:'queued'},{worker_alive:true},{identity_ambiguous:true}]){
    const ui=viewer(async()=>response({jobs:[{...terminal('busy'),...patch}]}));
    await ui.select('busy');
    assert.equal(ui.element('result-display-archive').disabled,true);
  }
  for(const [reply,reason] of [[response({skipped:{a:'active'},entries:{}}),/活跃/],
    [response({skipped:{a:'ambiguous'},entries:{}}),/不唯一/],[{ok:false,json:async()=>({error:'拒绝写入'})},/拒绝写入/],
    [response({entries:{}}),/回执/]]){
    const ui=viewer(async(_,options)=>options.method==='POST'?reply:response({jobs:[terminal('a')]}));
    await ui.select('a');await ui.element('result-display-archive').onclick();
    assert.match(ui.element('result-archive-message').textContent,reason);
    assert.equal(ui.current()._raw.display_archived,false);
    assert.equal(ui.element('result-display-archive').disabled,false);
  }
});

test('an unreadable archive shows the original catalog and a recoverable warning',async()=>{
  let broken=true;
  const ui=viewer(async()=>response({jobs:[terminal('a')],display_archive_error:broken?'bad file':null}));
  await ui.refresh();
  assert.ok(ui.byId('a'));
  assert.match(ui.element('result-archive-warning').textContent,/归档/);
  broken=false;await ui.refresh();
  assert.equal(ui.element('result-archive-warning').textContent,'');
});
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
