(() => {
'use strict';
const $=id=>document.getElementById(id);
const labels=Object.fromEntries(window.workbenchShell.pages.map(p=>[p.id,p.label]));
const benchmarks={all:'全部',b1k:'B1K-2025',b1k2026:'B1K-2026',libero:'LIBERO',mikasa:'MIKASA',simpler:'SimplerEnv'};
const esc=v=>String(v??'—').replace(/[&<>"']/g,x=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[x]));
const finite=v=>typeof v==='number'&&Number.isFinite(v);
const version=v=>{if(!v)return '未标版本';const s=String(v),m=s.match(/^V[_ ]?(\d+(?:[._]\d+)*)$/i);return m?'V'+m[1].replaceAll('_','.'):s;};
const stateLabel=s=>({complete:'已完成',completed:'已完成',training:'训练中',running:'运行中',failed:'异常',queued:'排队',stopped:'已停止',paused:'已暂停',submitted:'已提交',interrupted:'中断',partial:'部分完成',recorded:'已有记录',in_progress:'进行中'})[s]||s||'未记录';
const jsonKey=(...parts)=>JSON.stringify(parts);
const hierarchy=window.WBExperimentHierarchy;
let archiveRevision=0;
const archiveReason=n=>hierarchy?.displayArchiveReason?.(n)||null;
const zones=new Set(['research','engineering','archive','history','all']);
const modeFrom=q=>{
 const view=q.get('view');
 if(view==='comparison'||view==='graph')return view;
 // Unqualified node URLs are old exact record bookmarks, not graph overview URLs.
 return view==='legacy'||view==='physical'||q.has('node')?'physical':'graph';
};
const zoneFrom=q=>zones.has(q.get('zone'))?q.get('zone'):'research';
const incomingParams=new URLSearchParams(location.search);
const fromPaper=incomingParams.get('section')==='paper';
const priorPage=incomingParams.get('page'), initialBenchmark=incomingParams.get('benchmark');
if(!fromPaper&&priorPage&&priorPage!=='experiment'&&Object.hasOwn(labels,priorPage)){
 location.replace('/?'+new URLSearchParams({page:priorPage,benchmark:Object.hasOwn(benchmarks,initialBenchmark)&&initialBenchmark!=='all'?initialBenchmark:'b1k'}));return;
}
const activeSection=()=>new URLSearchParams(location.search).get('section')==='paper'?'paper':'experiment';
function workspaceUrl(value,section){
 const route=new URL('/workbench',location.origin);
 if(section==='paper')route.searchParams.set('section','paper');
 try {
   const source=new URL(value||'/workbench',location.origin);
   if(source.origin!==route.origin||!/^\/workbench\/?$/.test(source.pathname))return route;
   for(const key of section==='paper'?['paper','revision','mode','baseline']:['benchmark','node','view','zone']){
     if(source.searchParams.has(key))route.searchParams.set(key,source.searchParams.get(key));
   }
   if(section==='paper')route.hash=source.hash;
 }catch{}
 return route;
}
let experimentRoute=workspaceUrl(fromPaper?history.state?.workbenchExperiment:location.href,'experiment');
let paperRoute=workspaceUrl(fromPaper?location.href:history.state?.workbenchPaper,'paper');
let params=experimentRoute.searchParams, workspaceSection=null;
let benchmark=Object.hasOwn(benchmarks,params.get('benchmark'))?params.get('benchmark'):params.has('node')?'all':'b1k2026';
let selected=params.get('node'),requestedSelection=selected,expanded=new Set(),nodes=new Map(),roots=[],refreshing=false,first=true,includeEngineering=false,experimentKind=zoneFrom(params),directorySearch='';
let nodeAliases=new Map(),nativeCatalogRead=false,catalogSettled=false;
const graphActive=()=>directoryMode==='graph'&&Boolean(window.ResearchGraph);
const legacyBenchmarkKinds={
 v2_train:'V2 验证训练',v2_evaluate:'V2 验证评估',v3_train:'V3 验证训练',v3_evaluate:'V3 验证评估'
};
const legacyBenchmarkRun=/^\d{8}-\d{6}-[a-f0-9]{8}$/;
let legacyBenchmarkReadAt=0,legacyBenchmarkReading=false;
function requestedLegacyBenchmark(){
 try{const k=JSON.parse(requestedSelection);return k?.[0]==='benchmark_validation'&&k[1]==='b1k'&&typeof k[2]==='string'&&legacyBenchmarkRun.test(k[2]);}
 catch{return false;}
}
async function readLegacyBenchmarkJobs(){
 if(workspaceSection!=='experiment'||benchmark!=='b1k'||legacyBenchmarkReading||
    Date.now()-legacyBenchmarkReadAt<45000||(!requestedLegacyBenchmark()&&!['engineering','all'].includes(experimentKind)))return;
 legacyBenchmarkReading=true;
 try{
   const {jobs}=await api('/api/benchmarks/jobs',5000);
   if(Array.isArray(jobs))cache.libero=jobs;
 }catch(_){/* This optional legacy inventory must not block the scientific catalog. */}
 finally{
   legacyBenchmarkReading=false;legacyBenchmarkReadAt=Date.now();
   if(workspaceSection==='experiment'&&['b1k','all'].includes(benchmark)){
     rebuild();render();
   }
 }
}
let cache={train:[],results:[],native:[],libero:[],experiments:[],launch:[],engineering:[],evaluationCoverage:[]};
const detailCache=new Map(),detailRequests=new Map(),checkpointByTraining=new Map();
const detailLoadedAt=new Map(),detailVersions=new Map();
function invalidateTrainingDetails(id){detailVersions.set(id,(detailVersions.get(id)||0)+1);detailRequests.delete(id);detailLoadedAt.delete(id);detailCache.delete(id);checkpointByTraining.delete(id);checkpointErrors.delete(id);}
function trainingIdentity(n){return JSON.stringify((n?.executions||[n?.raw]).map(j=>[j?.run,j?.state||j?.status,j?.step,j?.validation_revision,j?.checkpoint_interval]));}
const checkpointNoteEditor=document.createElement('div');checkpointNoteEditor.id='experiment-checkpoint-note';
const checkpointErrors=new Map();
let deletion=null,mutationBusy=false,checkpointUndo=null;
let researchGraph=null, revealResearch=false;
let directoryMode=modeFrom(params),comparisonGroup=null,comparisonOverview=false,comparisonData=null,comparisonError='',comparisonReading=false,comparisonReadAt=0;
const comparisonExpanded=new Set();
let comparisonBatches=[],comparisonBatchError='',comparisonSaving=false;

const nodeTypes={family:'版本系列',version:'小版本',train:'训练',checkpoint:'权重',task:'任务',evaluation_lane:'评估范围',eval:'评估',group:'分组',document:'文档',research:'科研实验',engineering:'工程实验',engineering_run:'工程记录'};
const display=window.workbenchBenchmarks.display;
const pathValue=v=>typeof v==='string'?v:typeof v?.path==='string'?v.path:typeof v?.checkpoint==='string'?v.checkpoint:typeof v?.directory==='string'?v.directory:null;
function status(msg,error=false){$('message').className='notice'+(error?' error':'');$('message').textContent=msg||'';}
async function api(path,timeout=18000){const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),timeout);try{const r=await fetch(path,{cache:'no-store',signal:controller.signal});const d=await r.json();if(!r.ok||d.error)throw Error(d.error||('HTTP '+r.status));return d;}catch(e){if(e.name==='AbortError')throw Error('读取超时，请检查设备连接后重试；不代表权重损坏。');if(e.name==='TypeError')throw Error('工作台连接中断，请检查网络后重试；尚不能判断权重是否可读。');if(e.name==='SyntaxError')throw Error('返回的记录不完整，请重新读取；尚不能判断权重是否可读。');throw e;}finally{clearTimeout(timer);}}
function add(n,parent){
 if(nodes.has(n.id))return nodes.get(n.id);
 n.children=[];n.parent=parent?.id||null;nodes.set(n.id,n);
 if(n.legacyId&&n.legacyId!==n.id){if(!nodeAliases.has(n.legacyId))nodeAliases.set(n.legacyId,[]);nodeAliases.get(n.legacyId).push(n.id);}
 if(parent)parent.children.push(n.id);else roots.push(n.id);
 return n;
}
function versionNode(v,source='b1k2026'){
 const family=v.match(/^V\d+/)?.[0],ns=source==='b1k2026'?[]:[source];
 const parent=family?add({id:jsonKey('family',family,...ns),legacyId:jsonKey('family',family),kind:'family',title:family,benchmark:source}):null;
 return add({id:jsonKey('version',v,...ns),legacyId:jsonKey('version',v),kind:'version',title:v,version:v,benchmark:source},parent);
}
function weightNode(parent,path,meta){
 return add({id:jsonKey('checkpoint',parent.id,path),legacyId:jsonKey('checkpoint',parent.legacyId||parent.id,path),kind:'checkpoint',title:meta.step!=null?display.directoryLabel('step',meta.step):meta.title||String(path).split('/').filter(Boolean).pop()||'权重',path,version:parent.version,benchmark:meta.benchmark||parent.benchmark,device:parent.device,train:parent.kind==='train'?parent.id:null,raw:meta,official:meta.official===true},parent);
}
function linkUnder(n,parent){
 if(n.parent===parent.id)return;
 const before=nodes.get(n.parent);
 if(before)before.children=before.children.filter(id=>id!==n.id);
 n.parent=parent.id;
 if(!parent.children.includes(n.id))parent.children.push(n.id);
}
function resolvedNodeId(id){
 if(!id)return null;
 const node=nodes.get(id);
 if(node&&(benchmark==='all'||!node.benchmark||node.benchmark===benchmark))return id;
 const alternatives=(nodeAliases.get(id)||[]).map(x=>nodes.get(x)).filter(x=>benchmark==='all'||x.benchmark===benchmark);
 return alternatives.length===1?alternatives[0].id:null;
}
function catalogRoots(){
 const collect=id=>{
   const n=nodes.get(id);
   return ['research','family'].includes(n.kind)?n.children.flatMap(collect):[id];
 };
 return roots.flatMap(collect).filter(scope).sort((a,b)=>compareNodes(nodes.get(a),nodes.get(b)));
}
function ordinal(n){
 if(n.kind==='train'&&Number.isInteger(n.continuation?.experiment_training_number))return n.continuation.experiment_training_number;
 const r=n.raw||{};
 if(n.kind==='eval'&&Object.hasOwn(r,'evaluation_number'))return Number.isInteger(r.evaluation_number)&&r.evaluation_number>0?r.evaluation_number:null;
 const pattern=n.kind==='train'?/(?:^|__|\/)train(\d+)(?=__|\/|$)/i:/(?:^|\/)eval(\d+)(?=\/|$)/i;
 const match=[n.run,n.folder,r.folder,r.output,r.artifact_path].filter(x=>typeof x==='string').map(x=>x.match(pattern)).find(Boolean);
 const value=match?Number(match[1]):Number(n.kind==='train'?(r.formal_training_number??r.train_number):(r.evaluation_number??r.eval_number));
 return Number.isInteger(value)&&value>0?value:null;
}
function compareNodes(a,b){const order=['version','train','checkpoint','task','evaluation_lane','eval','research','family','engineering','engineering_run','group','document'];return order.indexOf(a.kind)-order.indexOf(b.kind)||(a.kind==='task'?(a.taskIdentity?.order??1e9)-(b.taskIdentity?.order??1e9):a.kind==='evaluation_lane'?(a.evaluationLane?.order??1e9)-(b.evaluationLane?.order??1e9):a.kind==='checkpoint'?(Number(a.raw.step??Infinity)-Number(b.raw.step??Infinity)):(ordinal(a)??Infinity)-(ordinal(b)??Infinity))||a.title.localeCompare(b.title,undefined,{numeric:true})||a.id.localeCompare(b.id);}
function identity(r){return r.policy_identity||r.configuration?.policy_identity||{};}
// Only a positively verified identical recipe merges into the formal training.
function continuationIdentity(j){
 if(j.benchmark!=='b1k2026'||j.category!=='additive_training'||typeof j.training_run_id!=='string')return null;
 const m=String(j.run||'').match(/^(b1k2026__v0__v00__train\d{3,})__(append|correction)(\d{3})$/);
 if(!m||m[1]!==j.training_run_id)return null;
 // Older remote job snapshots may omit experiment_continuation.  The
 // canonical output layout plus the exact parent training_run_id is already
 // sufficient to verify that this is an additive execution of that Train.
 const trainSegment=m[1].match(/(train\d+)$/)?.[1];
 const expectedSuffix=trainSegment?'/'+trainSegment+'/continuations/'+m[2]+m[3]:'';
 const layoutVerified=typeof j.output==='string'&&j.output.replace(/\/+$/,'').endsWith(expectedSuffix);
 if(!layoutVerified)return null;
 const e=j.experiment_continuation;
 if(e?.parent_run&&e.parent_run!==m[1])return null;
 return { ...(e?.parent_run===m[1]?e:{same_parameters:null}),run:m[1],kind:m[2],phase:m[3],lineage_verified:true};
}
function executionForPath(n,path){
 const matches=(n.executions||[n.raw]).filter(j=>typeof j?.output==='string'&&
  path.startsWith(j.output.replace(/\/+$/,'')+'/')&&/^step\d+\/checkpoint\/?$/.test(path.slice(j.output.replace(/\/+$/,'').length+1)));
 return matches.length===1?matches[0]:null;
}
function pureStageFamily(f){return Boolean(f&&f.display_only===true&&/^[0-9a-f]{64}$/.test(f.id)&&/^[0-9a-f]{64}$/.test(f.protocol_batch)&&typeof f.label==='string'&&Array.isArray(f.seeds)&&f.seeds.length&&f.seeds.every(Number.isInteger)&&new Set(f.seeds).size===f.seeds.length);}
function evaluationPresentation(n){
 const r=n.raw||{},adapter=window.workbenchBenchmarks?.get(n.benchmark)?.results,record=adapter?.normalize?adapter.normalize(n.benchmark==='libero'?{job:r}:r):r;
 const stage=r.stage_protocol==='diagnostic-stage-v1'||r.stage_summary?.protocol==='diagnostic-stage-v1'||Boolean(record._stage_summary)||(Array.isArray(r.evaluation_stage_ids)&&r.evaluation_stage_ids.length>0);
 const d=r.stage_summary||record._stage_summary||{},state=r.state||r.status||record.status;
 const count=r.metrics?.episodes_valid??r.valid_episodes??(stage?d.recorded_units:record.completed_episodes??r.completed_episodes??r.recorded_episodes);
 const total=r.planned_episodes??r.requested_episodes??(stage?d.planned_units:r.requested_episodes??r.rollouts??(n.benchmark==='b1k'?record.requested_episodes:undefined));
 const known=Number.isFinite(count)&&Number.isFinite(total)&&total>0;
 const incomplete=known?count<total:!['complete','completed'].includes(state);
 const entries=Array.isArray(d.stages)?d.stages:[];
 const names=entries.map(x=>typeof x==='string'?x:x.label||x.name||x.stage_id).filter(Boolean);
 const ids=r.evaluation_stage_ids||r.stage_plan?.selection?.stage_ids||r.stage_selection?.stage_ids||[];
 const stageLabels={open_microwave:'开微波炉门',open_door:'开门',grasp_bag:'抓袋',grasp_popcorn_bag:'抓袋',close_door:'关门',turn_on_microwave:'开机'};
 const title=r.evaluation_purpose||(stage?'阶段 · '+((names.length?names:Array.isArray(ids)?ids:[]).map(x=>stageLabels[x]||x).join(' / ')||'阶段诊断'):'完整任务');
 const units=Array.isArray(d.units)?d.units:[];
 const validMetrics=Array.isArray(r.native_metrics)?r.native_metrics.filter(m=>m.valid===true&&typeof m.success==='boolean'):[];
 const explicitSuccess=r.metrics?.episodes_successful;
 const success=Number.isInteger(explicitSuccess)&&Number.isInteger(count)&&count>0&&explicitSuccess>=0&&explicitSuccess<=count?explicitSuccess:stage?(units.length&&units.every(u=>Number.isInteger(u.success)&&u.success>=0&&Number.isInteger(u.valid)&&u.success<=u.valid)&&units.reduce((a,u)=>a+u.valid,0)===count?units.reduce((a,u)=>a+u.success,0):null):(validMetrics.length&&validMetrics.length===count?validMetrics.filter(m=>m.success).length:null);
 const physical=r.physical_evaluation_name||String(n.folder||r.output||'').replace(/\/+$/,'').split('/').pop();
 const physicalId=/^eval\d+$/i.test(physical)?physical:null;
 const provisional=r.evaluation_category==='running'&&!(Number.isInteger(count)&&count>0);
 const actualState=stateLabel(state);
 const categoryStatus=({partial:'部分完成',no_valid_result:'无有效结果',engineering:'工程验证',unverified:'待核验'})[r.evaluation_category];
 const status=categoryStatus?(actualState&&actualState!==categoryStatus&&actualState!=='未记录'?categoryStatus+' / '+actualState:categoryStatus):actualState;
 return {stage,incomplete,title,count,total,success,physicalId,provisional,progress:known?count+' / '+total+' 回合':Number.isFinite(count)?count+' 回合（计划待核验）':incomplete?'未完成':'回合数待核验',budget:r.evaluation_budget_steps,status};
}
function rebuild(){
  const previous=selected;nodes=new Map();nodeAliases=new Map();roots=[];
  const trainIds=new Map(), registered=new Map(cache.engineering.filter(e=>e.legacy_run_id).map(e=>[e.legacy_run_id,e])), represented=new Set();
  const engineeringRoot=()=>add({id:jsonKey('engineering','b1k2026'),kind:'engineering',title:'工程实验',benchmark:'b1k2026'});
  for(const row of cache.train){
    if((row.job.model_version||row.job.version)==='V_1_2')continue;
    const j=row.job,v=version(j.model_version||j.version),native=j.benchmark==='b1k2026',eng=native&&j.category==='engineering_test',entry=eng?registered.get(j.run):null,parent=eng?engineeringRoot():versionNode(v,native?'b1k2026':'b1k'),id=entry?jsonKey('engineering_run','b1k2026',entry.eng_id):jsonKey('train',row.device,j.run,j.arm);
    if(entry)represented.add(entry.eng_id);
    const n=add({id,kind:'train',title:(native?'N1.7':j.method||j.arm||'训练')+' · '+(j.train_number?'Train '+String(j.train_number).padStart(2,'0'):j.run)+(j.task!=null?' · Task '+j.task:''),version:v,benchmark:native?'b1k2026':'b1k',device:row.device,run:j.run,arm:j.arm,raw:j,engineering:eng||j.category==='engineering_preflight',engEntry:entry},parent);
    n.continuation=continuationIdentity(j);n.executions=[j];
  }
  for(const n of [...nodes.values()]){
    if(!n.continuation)continue;
    const parent=nodes.get(jsonKey('train',n.device,n.continuation.run,n.arm));
    if(!parent||parent.benchmark!==n.benchmark||parent.version!==n.version||parent.engineering||parent.continuation||parent.raw.category!=='formal_training'||typeof parent.raw.output!=='string'||n.raw.output.replace(/\/+$/,'')!==parent.raw.output.replace(/\/+$/,'')+'/continuations/'+n.continuation.kind+n.continuation.phase)continue;
    n.sourceTrainId=parent.id;
    // An unverified lineage must remain visible as its own record; merging it
    // would invent a parent relationship from incomplete metadata.
    if(n.continuation.same_parameters===null&&!n.continuation.lineage_verified)continue;
    // An additive phase is another execution of the same Train, even when
    // its phase-level recipe changes (for example a new learning rate).  It
    // lives below the parent's continuation-attempt directory and must
    // not become a second Train in the experiment tree.  Keep the complete
    // execution record so checkpoint ownership, paths and phase parameters
    // remain addressable after the visual merge.
    parent.executions.push(n.raw);
    parent.continuations=parent.continuations||[];
    parent.continuations.push({...n.continuation,run:n.run,output:n.raw.output,
      step:n.raw.step,max_steps:n.raw.max_steps,status:n.raw.status,
      parameter_summary:n.raw.parameter_summary});
    parent.activeRun=n.run;
    parent.raw={...parent.raw,...n.raw,run:parent.run,training_run_id:parent.raw.training_run_id||parent.run,
      category:parent.raw.category,notes:parent.raw.notes,output:parent.raw.output,formal_training_number:parent.raw.formal_training_number,train_number:parent.raw.train_number,initiator:parent.raw.initiator};
    nodes.get(n.parent).children=nodes.get(n.parent).children.filter(id=>id!==n.id);
    nodes.delete(n.id);
    if(selected===n.id)selected=parent.id;
  }
  for(const n of nodes.values()){
    if(n.kind!=='train')continue;
    for(const j of n.executions||[n.raw]){
      for(const key of new Set([j.training_id,j.run,continuationIdentity(j)?.run].filter(Boolean))){
        if(!trainIds.has(key))trainIds.set(key,[]);
        if(!trainIds.get(key).includes(n))trainIds.get(key).push(n);
      }
    }
    for(const cp of checkpointByTraining.get(n.id)||[]){if(typeof cp.path==='string'&&cp.path)weightNode(n,cp.path,cp);}
  }
  for(const e of cache.engineering){if(represented.has(e.eng_id))continue;add({id:jsonKey('engineering_run','b1k2026',e.eng_id),kind:'engineering_run',title:e.eng_id.replace('eng','eng_'),description:e.purpose,version:e.tested_version,benchmark:'b1k2026',raw:e,engineering:true,engEntry:e},engineeringRoot());}
  for(const r of cache.results){
    if(r.version==='V_1_2')continue;
    const raw=identity(r),p={...raw,checkpoint:pathValue(raw.checkpoint)},v=version(r.version||p.version),parent=versionNode(v,'b1k');
    let candidates=(trainIds.get(p.training_id)||[]).filter(n=>n.version===v&&n.benchmark==='b1k');
    if(candidates.length>1&&p.checkpoint){const byPath=candidates.filter(n=>(checkpointByTraining.get(n.id)||[]).some(c=>c.path===p.checkpoint));if(byPath.length===1)candidates=byPath;}
    let owner;
    if(candidates.length===1&&p.checkpoint)owner=weightNode(candidates[0],p.checkpoint,{step:p.checkpoint_step,benchmark:'b1k',recordedReference:true});
    else if(p.checkpoint&&p.method==='official')owner=weightNode(parent,p.checkpoint,{title:'官方权重',official:true,benchmark:'b1k'});
    else owner=add({id:jsonKey('unlinked',v,'b1k'),kind:'group',title:'未关联评估',version:v,benchmark:'b1k',historical:true},parent);
    add({id:jsonKey('eval','b1k',r._folder),kind:'eval',title:'Task '+(r.task_id??r.configuration?.task_id??'—')+' · '+(r.method||p.method||String(r._folder||'').split('/').pop()),version:v,benchmark:'b1k',folder:r._folder,raw:r,engineering:r.evaluation_mode==='fast-debug'},owner);
  }
  for(const r of cache.launch.filter(j=>j.kind!=='b1k2026_websocket'&&!cache.results.some(x=>x._folder===j.folder))){
    if(r.version==='V_1_2')continue;
    const raw=identity(r),p={...raw,checkpoint:pathValue(raw.checkpoint)},v=version(r.version||p.version),parent=versionNode(v,'b1k'),candidates=(trainIds.get(p.training_id)||[]).filter(n=>n.version===v&&n.benchmark==='b1k');
    const owner=candidates.length===1&&p.checkpoint?weightNode(candidates[0],p.checkpoint,{step:p.checkpoint_step,benchmark:'b1k',recordedReference:true}):add({id:jsonKey('unlinked',v,'b1k'),kind:'group',title:'未关联评估',version:v,benchmark:'b1k',historical:true},parent);
    add({id:jsonKey('job','b1k',r.id,r.device),kind:'eval',title:'Task '+(r.task_id??'—')+' · '+(r.group||'评估作业'),version:v,benchmark:'b1k',run:r.id,raw:r,pending:true},owner);
  }
  const publishedLineage=new Map();
  for(const t of nodes.values()){
    if(t.kind!=='train'||t.benchmark!=='b1k2026'||checkpointErrors.has(t.id))continue;
    const executions=t.executions||[t.raw];
    const live=checkpointByTraining.get(t.id)||[];
    const historical=(detailCache.get(t.id)?.lineageArchives||[]).filter(c=>!live.some(v=>v.path===c.path));
    for(const c of [...live,...historical]){
      if(typeof c.path!=='string')continue;
      const execution=executions.find(j=>j.run===c.execution_run)||executionForPath(t,c.path);
      const runs=[t.run,t.raw.training_run_id,execution?.run,execution?.training_run_id].filter(x=>typeof x==='string'&&x);
      if(!publishedLineage.has(c.path))publishedLineage.set(c.path,[]);
      publishedLineage.get(c.path).push({owner:t.id,runs,sha:c.sha||c.checkpoint_sha256,step:c.step,execution:execution?.run,recordedOnly:c.recordedOnly===true});
    }
  }
  for(const r of cache.native){
    if(r.version==='V_1_2')continue;
    const raw=identity(r);
    let owner;
    const proof=hierarchy?.checkpointLineage(r,publishedLineage)||{state:'missing'};
    const {path,sha,run}=proof;
    const training=proof.state==='verified'?nodes.get(proof.owner):null;
    const named=run?(trainIds.get(run)||[]).filter(n=>n.benchmark==='b1k2026'):[];
    const compatible=!run&&path&&sha&&proof.state==='unverified'?[...nodes.values()].filter(n=>n.kind==='train'&&n.benchmark==='b1k2026'&&executionForPath(n,path)):[];
    const candidates=named.length?named:compatible;
    const provisionalOwner=proof.state==='unverified'&&candidates.length===1?candidates[0].id:null;
    const v=training?.version||version(r.version||raw.version), parent=versionNode(v,'b1k2026');
    const engineeringEntry=proof.state!=='conflict'&&raw.training_identity?.complete===true?registered.get(run):null;
    if(training)owner=weightNode(training,path,{step:proof.step,benchmark:'b1k2026',sha,execution_run:proof.execution,recordedReference:true,archivedReference:proof.recordedOnly===true});
    else if(engineeringEntry)owner=nodes.get(jsonKey('engineering_run','b1k2026',engineeringEntry.eng_id));
    else if(proof.state!=='conflict'&&(r.official===true||raw.method==='official')&&path&&!run)owner=weightNode(parent,path,{title:'官方权重',official:true,benchmark:'b1k2026',sha});
    if(!owner){
      const historical=add({id:jsonKey('unlinked',v,'b1k2026'),kind:'group',title:'评估权重待核验',version:v,benchmark:'b1k2026',historical:true},parent);
      const runLabel=String(run||path||'').match(/train(\d+)/i);
      const label=(runLabel?'Train'+runLabel[1]:'未知训练')+' · '+(sha?String(sha).slice(0,8):'无权重哈希');
      owner=add({id:jsonKey('historical-eval',historical.id,run||path,sha||r.id),kind:'group',title:label,version:v,benchmark:'b1k2026',historical:true},historical);
    }
    const lineageStatus=training?(proof.recordedOnly?'已由历史权重索引核对；权重不在现行发布列表':'已核对训练与权重'):proof.state==='conflict'?'权重身份冲突':provisionalOwner?'等待核对训练权重':owner.historical?'记录不足，权重待核验':null;
    add({id:jsonKey('eval','b1k2026',r.id),kind:'eval',title:(r.task_id==='turning_on_radio'?'Radio':r.task_id||'原生评估')+' · '+({official_default:'默认指令',task_description:'任务原文'}[r.language?.mode]||'指令未记录')+(r.attempt?' · '+r.attempt:''),version:v,benchmark:'b1k2026',run:r.id,folder:r.folder,raw:r,provisionalOwner,lineageStatus},owner);
  }
  for(const r of cache.libero.filter(j=>j.kind?.startsWith('libero'))){
    const v=version(r.config?.version||r.version),parent=versionNode(v,'libero');
    const group=add({id:jsonKey('unlinked',v,'libero'),kind:'group',title:'LIBERO · 未关联记录',version:v,benchmark:'libero',historical:true},parent);
    add({id:jsonKey('eval','libero',r.id),kind:'eval',title:r.title||r.kind,version:v,benchmark:'libero',run:r.id,raw:r,engineering:r.kind==='libero'||r.config?.max_steps>0},group);
  }
  if(benchmark!=='b1k2026'){
    const jobs=cache.libero.filter(j=>Object.hasOwn(legacyBenchmarkKinds,j?.kind)&&
      typeof j.id==='string'&&legacyBenchmarkRun.test(j.id)&&j.legacy!==true).slice(0,50);
    if(jobs.length){
      const parent=add({id:jsonKey('engineering','b1k'),kind:'engineering',title:'工程实验 · B1K‑2025',benchmark:'b1k'});
      for(const job of jobs){
        add({id:jsonKey('benchmark_validation','b1k',job.id),kind:'engineering_run',
          title:legacyBenchmarkKinds[job.kind]+' · '+job.id,description:job.title,
          version:job.kind.startsWith('v3_')?'V3':'V2',benchmark:'b1k',
          run:job.id,raw:job,engineering:true,legacyBenchmark:true},parent);
      }
    }
  }
  if(benchmark!=='b1k2026'&&cache.experiments.length){const group=add({id:'documents',kind:'group',title:'科研实验文档',version:'文档'});for(const entry of cache.experiments){const id=typeof entry==='string'?entry:entry?.id;if(typeof id==='string')add({id:jsonKey('document',id),kind:'document',title:id.includes('/')?id.replace('/',' / '):id,experiment:id},group);}}
  // Recorded ordinals survive filtering and deletion. Missing history is never renumbered.
  for(const n of [...nodes.values()]){
    if(['family','version'].includes(n.kind))n.title=display.directoryLabel(n.kind,n.title);
    if(n.kind==='train'&&n.engineering&&n.benchmark==='b1k2026'){n.description=n.engEntry?.purpose||n.raw.notes||n.title;n.title=n.engEntry?n.engEntry.eng_id.replace('eng','eng_'):(n.raw.engineering_id||n.run.split('__').slice(-2).join('/'));}
    else if(n.kind==='train'&&n.continuation){
      n.description=n.continuation.same_parameters===false?'训练参数变化：'+(n.continuation.changed_parameters||[]).join('、'):'训练参数待核验';
      const number=n.continuation.experiment_training_number;
      n.title=Number.isInteger(number)?display.directoryLabel('train',number):display.directoryLabel('train',ordinal(n))+'-A'+n.continuation.phase;
    }
    else if(['train','eval'].includes(n.kind)){const number=ordinal(n);n.description=n.title;n.title=n.kind==='eval'&&n.raw.display_evaluation_name?n.raw.display_evaluation_name:number==null?(n.run||n.folder||n.description).split('/').pop():display.directoryLabel(n.kind,number);}
    if(n.kind==='eval'){
      n.evaluationPresentation=evaluationPresentation(n);
      n.description=n.evaluationPresentation.title;
      const fallbackLane=n.benchmark==='b1k2026'?{key:'unknown',label:'评估范围待核验',kind:'unknown',order:1000}:
        {key:'legacy',label:'评估记录',kind:'unknown',order:0};
      const lane=n.benchmark==='b1k2026'&&hierarchy?hierarchy.evaluationLane(n.raw,{presentation:n.evaluationPresentation}):fallbackLane;
      n.evaluationLane=lane;
      if(n.benchmark==='b1k2026'&&hierarchy){
        const p=n.evaluationPresentation;
        const count=lane.countConflict?null:lane.valid,total=lane.planned;
        n.evaluationPresentation={...p,count,total,success:lane.countConflict||lane.outcomeConflict?null:lane.successful,
          progress:lane.countConflict?'回合数冲突 · 待核验':Number.isInteger(count)?count+(Number.isInteger(total)?' / '+total:'')+' 回合':'回合数待核验'};
      }
      n.engineeringEvaluation=lane.kind==='engineering'||n.engineering||['engineering','no_valid_result'].includes(n.raw.evaluation_category);
      const owner=nodes.get(n.parent), legacyTask=display.directory(n.raw).find(x=>x.kind==='task');
      const task=hierarchy?.taskIdentity(n.raw)||{key:legacyTask?.label||'unknown',label:legacyTask?.label||'任务待核验',order:1e9,number:null};
      if(!owner)continue;
      const group=add({id:jsonKey('task',owner.id,task.label),legacyId:jsonKey('task',owner.legacyId||owner.id,legacyTask?.label||task.label),kind:'task',title:task.label,taskIdentity:task,version:n.version,benchmark:n.benchmark},owner);
      n.taskIdentity=task;
      n.identityConflict=n.benchmark==='b1k2026'&&(task.key==='task-conflict'||task.key==='task-unverified');
      // Experiment families are display-only; every physical job remains a
      // separate child and retains its original identifier and outcome.
      const fam=n.raw?.evaluation_family;
      const grouped=!n.identityConflict&&n.benchmark==='b1k2026'&&pureStageFamily(fam)&&Number.isInteger(n.evaluationPresentation?.count)&&n.evaluationPresentation.count>0;
      const groupId=grouped?jsonKey('scope',group.id,'experiment-family',fam.id):n.engineeringEvaluation?jsonKey('group',group.id,'evaluation-attempts'):jsonKey('scope',group.id,lane.key);
      const laneNode=add({id:groupId,legacyId:!grouped&&n.engineeringEvaluation?jsonKey('group',group.legacyId||group.id,'evaluation-attempts'):null,
        kind:'evaluation_lane',title:grouped?fam.label+'（独立批次）':n.engineeringEvaluation?'工程运行 / 无有效回合':lane.label,
        evaluationLane:n.engineeringEvaluation?{key:'engineering',kind:'engineering',order:999}:lane,
        engineeringAttempts:n.engineeringEvaluation,version:n.version,benchmark:n.benchmark},group);
      linkUnder(n,laneNode);
    }
  }
  // A configured Task is real even before its first run. No synthetic eval
  // or scope nodes are created; empty scopes only exist as matrix text.
  for(const weight of [...nodes.values()].filter(x=>x.kind==='checkpoint'&&x.benchmark==='b1k2026'&&!x.raw?.recordedReference)){
    const tasks=weight.raw?.tasks??getTrain(weight)?.raw?.tasks??getTrain(weight)?.raw?.task;
    for(const value of Array.isArray(tasks)?tasks:tasks==null?[]:[tasks]){
      const task=hierarchy?.taskIdentity(typeof value==='object'&&value?value:{task_id:value});
      if(!task||task.number==null)continue;
      const node=add({id:jsonKey('task',weight.id,task.label),legacyId:jsonKey('task',weight.legacyId||weight.id,task.label),kind:'task',title:task.label,taskIdentity:task,version:weight.version,benchmark:weight.benchmark},weight);
      node.configured=true;
    }
  }
  if(benchmark==='b1k2026'){const researchRoots=roots.filter(id=>nodes.get(id).kind!=='engineering'&&nodes.get(id).children.some(child=>{const x=nodes.get(child);return x.benchmark==='b1k2026'||descendants(x,'train').some(t=>t.benchmark==='b1k2026')||descendants(x,'eval').some(t=>t.benchmark==='b1k2026')}));if(researchRoots.length){const research=add({id:jsonKey('research','b1k2026'),kind:'research',title:'科研实验',benchmark:'b1k2026'});for(const id of researchRoots){nodes.get(id).parent=research.id;research.children.push(id);}roots=roots.filter(id=>!researchRoots.includes(id));}engineeringRoot();}
  for(const n of nodes.values())n.children=(hierarchy?.orderChildren(n,n.children.map(id=>nodes.get(id)))||n.children.map(id=>nodes.get(id)).sort(compareNodes)).map(x=>x.id);
  roots.sort((a,b)=>nodes.get(b).title.localeCompare(nodes.get(a).title,undefined,{numeric:true}));
  const requested=resolvedNodeId(requestedSelection);
  if(requested){
    if(!scope(requested))experimentKind=nodeZone(nodes.get(requested));
    selected=requested;
    requestedSelection=null;
  }else if(resolvedNodeId(selected)&&scope(resolvedNodeId(selected)))selected=resolvedNodeId(selected);
  else if(resolvedNodeId(previous)&&scope(resolvedNodeId(previous)))selected=resolvedNodeId(previous);
  else {
    const available=catalogRoots();
    selected=available.filter(id=>nodes.get(id)?.kind==='version').sort((a,b)=>nodes.get(b).title.localeCompare(nodes.get(a).title,undefined,{numeric:true}))[0]||available[0]||null;
  }
  if((previous!==selected||requested)&&selected)ancestors(nodes.get(selected)).forEach(n=>expanded.add(n.id));
  if(first&&selected){
    const root=nodes.get(selected);
    if(params.get('view')==='legacy'&&!params.has('node')&&root.kind==='version'){
      const child=root.children.map(id=>nodes.get(id)).find(n=>scope(n.id)&&['train','checkpoint'].includes(n.kind));
      if(child)selected=child.id;
    }
    ancestors(nodes.get(selected)).forEach(n=>expanded.add(n.id));first=false;
  }
}
function nodeZone(n){
 const chain=ancestors(n);
 if(archiveReason(n)||(n?.kind!=='eval'&&chain.some(x=>x.kind==='train'&&archiveReason(x))))return 'archive';
 if(chain.some(x=>x.kind==='engineering'||x.engineering||x.engineeringEvaluation||x.engineeringAttempts))return 'engineering';
 if(chain.some(x=>x.historical||x.identityConflict||x.kind==='eval'&&x.benchmark==='b1k2026'&&(x.evaluationLane?.kind==='unknown'||x.evaluationLane?.resultState==='unverified')))return 'history';
 return 'research';
}
function visibleSelf(n){
 if(!n||n.benchmark&&benchmark!=='all'&&n.benchmark!==benchmark)return false;
 return experimentKind==='all'||experimentKind===nodeZone(n);
}
function scope(id){
 const n=nodes.get(id);
 if(!n||n.benchmark&&benchmark!=='all'&&n.benchmark!==benchmark)return false;
 // Parents of filtered matches remain traversable; they do not change record class.
 if(n.children.some(scope))return true;
 if(!visibleSelf(n))return false;
 if(n.kind==='task')return n.configured===true;
 if(['version','family','research','engineering','group','evaluation_lane'].includes(n.kind))return false;
 return true;
}
function matchesBranch(id){return scope(id);}
function routePath(url){return url.pathname+url.search+url.hash;}
function workspaceLinks(){
 const href=routePath(experimentRoute);
 $('page-tab-ai').href=href;
 document.querySelector('.wb-brand').href=href;
 $('page-tab-paper').href=routePath(paperRoute);
}
function historyState(){
 return {...history.state,workbenchExperiment:routePath(experimentRoute),workbenchPaper:routePath(paperRoute)};
}
function rememberExperiment(replace=false){
 experimentRoute.searchParams.set('benchmark',benchmark);
 if(requestedSelection||selected)experimentRoute.searchParams.set('node',requestedSelection||selected);else experimentRoute.searchParams.delete('node');
 if(experimentKind==='research')experimentRoute.searchParams.delete('zone');else experimentRoute.searchParams.set('zone',experimentKind);
 if(directoryMode!=='physical')experimentRoute.searchParams.set('view',directoryMode);
 else if(experimentRoute.searchParams.get('view')!=='legacy')experimentRoute.searchParams.delete('view');
 workspaceLinks();
 if(replace&&workspaceSection==='experiment')history.replaceState(historyState(),'',experimentRoute);
}
function rememberPaper(){
 if(activeSection()!=='paper')return;
 paperRoute=workspaceUrl(location.href,'paper');workspaceLinks();
}
const scrollPositions={experiment:0,paper:0};
let paperBootstrap, paperMount, paperMounted=false;
function openPaperWorkspace(){
 if(paperMounted){window.paperWorkspaceReadLocation?.();return;}
 if(paperMount)return;
 const status=$('paper-workspace-status'),retry=$('paper-workspace-retry'),message=$('paper-workspace-message');
 status.hidden=false; retry.hidden=true; message.textContent='正在打开论文稿件…';
 paperBootstrap ||= new Promise((resolve,reject)=>{
   if(typeof window.mountPaperWorkspace==='function'){resolve();return;}
   const script=document.createElement('script');script.src='/paper_workspace.js?ui=7';
   const fail=()=>{script.remove();reject(Error('论文工作区暂不可用'));};
   script.addEventListener('load',()=>typeof window.mountPaperWorkspace==='function'?resolve():fail(),{once:true});
   script.addEventListener('error',fail,{once:true});
   document.head.append(script);
 }).catch(error=>{paperBootstrap=null;throw error;});
 paperMount=paperBootstrap.then(async()=>{
   if(workspaceSection!=='paper')return;
   await window.mountPaperWorkspace($('paper-workspace-content'));
   paperMounted=true;status.hidden=true;
   if(workspaceSection==='paper')window.paperWorkspaceReadLocation?.();
 }).catch(()=>{
   message.textContent='暂时打不开论文稿件，请重试。';retry.hidden=false;
 }).finally(()=>{paperMount=null;});
}
function showWorkspace(next){
 const previous=workspaceSection;
 if(previous&&previous!==next)scrollPositions[previous]=window.scrollY;
 if(previous==='paper'&&next!=='paper')window.paperWorkspaceDeactivate?.();
 workspaceSection=next;
 document.body.dataset.workbenchSection=next;
 $('experiment-workspace').hidden=next!=='experiment';
 $('paper-workspace').hidden=next!=='paper';
 window.workbenchShell.setPage(next);
 workspaceLinks();
 if(next==='paper')openPaperWorkspace();
 else {document.title='4090 工作台';render();}
 if(previous&&previous!==next&&!(next==='paper'&&location.hash)){
   requestAnimationFrame(()=>{if(workspaceSection===next)window.scrollTo(0,scrollPositions[next]);});
 }
 if(paperMounted&&previous!==next)window.dispatchEvent(new CustomEvent('workbench:workspacechange',{detail:{section:next}}));
}
function openWorkspace(next){
 if(next===workspaceSection||mutationBusy||comparisonSaving||$('delete-dialog').open)return;
 if(workspaceSection==='experiment')rememberExperiment(true);else rememberPaper();
 history.pushState(historyState(),'',next==='paper'?paperRoute:experimentRoute);
 showWorkspace(next);
 if(next==='experiment')void refresh({automatic:true});
}
function restoreExperiment(){
 const q=experimentRoute.searchParams, requested=q.get('node');
 const target=Object.hasOwn(benchmarks,q.get('benchmark'))?q.get('benchmark'):q.has('node')?'all':'b1k2026';
 const mode=modeFrom(q),zone=zoneFrom(q);
 if(benchmark===target&&selected===requested&&mode===directoryMode&&zone===experimentKind)return;
 if(benchmark!==target||directoryMode!==mode){comparisonGroup=null;comparisonOverview=false;}
 benchmark=target;params=q;directoryMode=mode;experimentKind=zone;selected=requested;requestedSelection=requested;
 rebuild();if(selected)ancestors(nodes.get(selected)).forEach(n=>expanded.add(n.id));render();
 if(directoryMode==='comparison')void readComparisons();
 loadRelated(nodes.get(selected));
}
function setupWorkspaces(){
 const shell=document.querySelector('.workbench-header');
 for(const [link,next] of [[$('page-tab-ai'),'experiment'],[$('page-tab-paper'),'paper'],[shell.querySelector('.wb-brand'),'experiment']]){
   link.addEventListener('click',event=>{
     if(event.defaultPrevented||event.button!==0||event.metaKey||event.ctrlKey||event.shiftKey||event.altKey)return;
     event.preventDefault();openWorkspace(next);
   });
 }
 $('paper-workspace-retry').onclick=openPaperWorkspace;
 const measure=()=>document.documentElement.style.setProperty('--wb-shell-height',Math.ceil(shell.getBoundingClientRect().height)+'px');
 if('ResizeObserver' in window)new ResizeObserver(measure).observe(shell);
 else window.addEventListener('resize',measure);
 measure();
 window.addEventListener('workbench:paper-routechange',rememberPaper);
 window.addEventListener('hashchange',rememberPaper);
 window.addEventListener('popstate',()=>{
   const next=activeSection();
   if(next==='paper')rememberPaper();
   else {experimentRoute=workspaceUrl(location.href,'experiment');restoreExperiment();}
   showWorkspace(next);
   if(next==='experiment')void refresh({automatic:true});
 });
 showWorkspace(activeSection());
}
function nav(){
 window.workbenchShell.setPage(workspaceSection||activeSection());
 $('benchmark-choice').value=benchmark;
 $('experiment-kind').hidden=false;$('experiment-kind').querySelectorAll('[data-experiment-kind]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.experimentKind===experimentKind)));$('legacy-engineering').hidden=true;
 rememberExperiment();
}
const shortTrainPurposes={
 'b1k2026__v0__v00__train008':'抓袋阶段专项',
 'b1k2026__v0__v00__train009':'原始相对动作基线',
 'b1k2026__v0__v00__train010':'绝对关节角对照',
 'b1k2026__v0__v00__train011':'相对角 Q01/Q99 · 无 FK',
 'b1k2026__v0__v00__train012':'实测关节标签修复 · 无 FK',
 'b1k2026__v0__v01__train001':'抓袋专项 · 几何残差',
 'b1k2026__v0__v02__train001':'qnext · 全身位置 FK（15%）',
 'b1k2026__v0__v02__train002':'qnext · 位置 FK（15%）＋姿态 FK（7.5%）',
 'b1k2026__v0__v03__train001':'动态运动学视觉编码'
};
function trainingPurpose(n){
 const r=n.raw||{}, note=String(r.experiment_note||r.notes||'').trim();
 if(n.run==='b1k2026__v0__v02__train001'&&!/qnext|实测/.test(note))return note||'用途待核验';
 if(n.run==='b1k2026__v0__v02__train002'&&!/姿态|SO\(3\)/.test(note))return note||'用途待核验';
 return shortTrainPurposes[n.run]||note||'用途未记录';
}
function stableTrainLabel(n){const m=String(n.run||'').match(/(?:^|__)train(\d+)(?=__|$)/i);return !n.engineering&&m?'Train'+m[1].padStart(3,'0')+(n.continuation?' · '+(n.continuation.kind==='append'?'追加':'修正')+n.continuation.phase:''):n.title;}
function evalIdentityLabel(n){
 const p=n.evaluationPresentation||{},r=n.raw||{};
 if(n.engineeringEvaluation)return '工程记录 '+String(n.run||r.id||'').slice(0,8);
 const label=r.display_evaluation_name||n.title;
 return p.provisional?label+'（暂定）':label;
}
function evalReference(n){
 const p=n.evaluationPresentation||{},r=n.raw||{},uid=String(n.run||r.id||'');
 return [p.physicalId?'目录 '+p.physicalId:null,uid?'ID '+uid.slice(0,8):null].filter(Boolean).join(' · ');
}
function evaluationScore(p){return Number.isInteger(p.success)&&Number.isInteger(p.count)&&p.count>0?'成功 '+p.success+'/'+p.count:null;}
function checkpointLabel(n){
 const r=n.raw||{},step=r.step;
 const label=Number.isInteger(step)?(step>=1000&&step%1000===0?step/1000+'K':step.toLocaleString('en-US'))+' 步':n.title;
 const phase=String(r.execution_run||'').match(/__(append|correction)(\d+)$/);
 return label+(phase?' · '+(phase[1]==='append'?'追加':'修正')+phase[2]:'');
}
function treeRowLabel(n){
 const r=n.raw||{},p=n.evaluationPresentation;
 if(n.kind==='eval'&&n.benchmark==='b1k2026'&&p){
   const shortName=evalIdentityLabel(n);
   const when=r.started_at?String(r.started_at).replace(/^\d{4}-/,'').slice(0,16):'';
   const score=n.engineeringEvaluation?null:evaluationScore(p);
   const family=r.evaluation_family;
   const batch=family?.display_only===true&&Array.isArray(family.seeds)&&family.seeds.length?
     [p.physicalId,'协议 '+String(family.protocol_batch).slice(0,8),'seed '+family.seeds.join(','),family.environment_count+'环境'].filter(Boolean).join(' · '):null;
   return '<span class="tree-evaluation"><span class="tree-name tree-evaluation-name">'+esc(shortName)+'</span><small>'+esc([score||p.status,when].filter(Boolean).join(' · '))+'</small>'+(batch?'<small>'+esc(batch)+'</small>':'')+'</span>';
 }
 if(n.kind==='train'&&n.benchmark==='b1k2026'){
   const purpose=trainingPurpose(n);
   const label=stableTrainLabel(n);
   const progress=Number.isInteger(r.step)?r.step.toLocaleString('en-US')+'步':null;
   return '<span class="tree-evaluation"><span class="tree-name tree-evaluation-name">'+esc(label)+'</span><small>'+esc(purpose)+'</small><small>'+esc([stateLabel(r.status||r.state),progress].filter(Boolean).join(' · '))+'</small></span>';
 }
 if(n.kind==='checkpoint'&&n.benchmark==='b1k2026'){
   const jobs=descendants(n,'eval').filter(x=>!x.engineeringEvaluation);
   const completed=jobs.filter(x=>x.raw?.evaluation_category==='complete'||(!x.raw?.evaluation_category&&['complete','completed'].includes(x.raw?.state)&&!x.evaluationPresentation?.incomplete)).length;
   const active=jobs.filter(x=>x.raw?.evaluation_category==='running'||(!x.raw?.evaluation_category&&['running','starting','queued','stopping','loading','initializing'].includes(x.raw?.state))).length;
   return '<span class="tree-evaluation"><span class="tree-name tree-evaluation-name">'+esc(checkpointLabel(n))+'</span><small>'+esc([completed?completed+' 次有完整结果':null,active?active+' 次在跑':null].filter(Boolean).join(' · ')||'暂无可核实成绩')+'</small>'+'</span>';
 }
 if(n.kind==='task')return '<span class="tree-name">'+esc(taskTitle(n))+'</span>';
 return '<span class="tree-name">'+esc(visibleLabel(n))+'</span>';
}
function laneAttrs(n){return n.kind==='evaluation_lane'?' data-lane-kind="'+esc(n.evaluationLane?.kind)+'" data-lane-key="'+esc(n.evaluationLane?.key)+'"':'';}
function visibleLabel(n){
 if(n.kind==='version')return n.version||n.title;
 if(n.kind==='train'&&!n.engineering)return n.benchmark==='b1k2026'?stableTrainLabel(n):ordinal(n)!=null?'Train'+String(ordinal(n)).padStart(3,'0'):n.title;
 if(n.kind==='checkpoint')return checkpointLabel(n);
 if(n.kind==='task')return taskTitle(n);
 if(n.kind==='eval'&&n.benchmark==='b1k2026')return evalIdentityLabel(n);
 return n.title;
}
function treeHTML(ids){
 return '<ul>'+ids.filter(matchesBranch).map(id=>{
   const n=nodes.get(id),children=n.children.filter(matchesBranch),open=expanded.has(id),expandable=children.length>0||n.kind==='train';
   return '<li><div class="tree-row kind-'+n.kind+'"><button class="toggle" data-expand="'+esc(id)+'" aria-expanded="'+open+'" aria-label="'+(open?'收起':'展开')+esc(visibleLabel(n))+'" '+(!expandable?'disabled':'')+'>'+(expandable?(open?'▾':'▸'):'·')+'</button><button class="pick '+(selected===id?'active':'')+'" data-kind="'+n.kind+'" data-node="'+esc(id)+'"'+laneAttrs(n)+' '+(selected===id?'aria-current="true"':'')+' title="'+esc((n.description||visibleLabel(n))+' · '+nodeStatus(n))+'">'+treeRowLabel(n)+(children.length?'<span class="count">'+children.length+'</span>':'')+'</button></div>'+(open&&children.length?treeHTML(children):'')+'</li>';
 }).join('')+'</ul>';
}
function directoryTrail(n){
 return ancestors(n).filter(x=>x.kind!=='family'&&x.kind!=='research');
}
function searchTree(){
 const terms=directorySearch.toLowerCase().split(/\s+/).filter(Boolean);
 const items=[...nodes.values()].filter(n=>{
   if(['family','research','engineering'].includes(n.kind)||!scope(n.id))return false;
   const text=[...directoryTrail(n).map(visibleLabel),n.description,n.run,n.raw?.evaluation_purpose,n.raw?.task_id].filter(Boolean).join(' ').toLowerCase();
   return terms.every(t=>text.includes(t));
 }).sort(compareNodes);
 return '<p class="search-summary">'+esc(items.length>30?'找到 '+items.length+' 项，显示前 30 项':items.length?'找到 '+items.length+' 项':'当前范围没有匹配项')+'</p>'+
   (items.length?'<ul>'+items.slice(0,30).map(n=>'<li><button class="directory-hit" data-node="'+esc(n.id)+'" data-kind="'+n.kind+'"><b>'+esc(visibleLabel(n))+'</b><small>'+esc(directoryTrail(n).slice(0,-1).map(visibleLabel).join(' / ')||nodeTypes[n.kind])+'</small></button></li>').join('')+'</ul>':'');
}
function comparisonGroups(){return (comparisonData?.comparisons||[]).filter(g=>(benchmark==='all'||g.scope===benchmark)&&(experimentKind==='all'||experimentKind==='history'||g.kind===experimentKind));}
function comparisonBranchKey(group,id){return JSON.stringify([group,id]);}
function comparisonVisible(id){const n=nodes.get(id);return !!n&&(benchmark==='all'||!n.benchmark||n.benchmark===benchmark);}
function comparisonRecordName(id){const k=JSON.parse(id);return k[0]==='train'?k[2]:k.slice(-1)[0];}
function comparisonTitle(n){const tr=getTrain(n),w=getWeight(n);if(n.benchmark!=='b1k2026')return n.kind==='train'?[n.version,n.title].join(' / '):[tr?.version||n.version,tr?.title,n.kind==='eval'?w?.title:null,n.title].filter(Boolean).join(' / ');return n.kind==='train'?n.version+' / '+stableTrainLabel(n)+' · '+trainingPurpose(n):n.kind==='checkpoint'?[(tr?.version||n.version),tr?stableTrainLabel(tr):null,checkpointLabel(n)].filter(Boolean).join(' / '):n.kind==='eval'?[(tr?.version||n.version),tr?stableTrainLabel(tr):null,w?checkpointLabel(w):null,evalIdentityLabel(n),n.evaluationPresentation?.title,evalReference(n)].filter(Boolean).join(' / '):n.title;}
function comparisonRow(group,id,member=null,depth=0){
 const n=nodes.get(id);if(!n||!comparisonVisible(id))return member?'<li class="comparison-unavailable"><small>'+esc(member.role)+' · '+esc(comparisonRecordName(id))+'（未定位原记录）</small></li>':'';
 const key=comparisonBranchKey(group,id),open=comparisonExpanded.has(key),children=n.children.filter(comparisonVisible);
 const expandable=children.length||n.kind==='train',purpose=member?.note||n.raw?.notes||n.description||n.title;
 return '<li><div class="tree-row kind-'+esc(n.kind)+'"><button class="toggle" data-compare-expand="'+esc(key)+'" aria-expanded="'+open+'" aria-label="'+(open?'收起':'展开')+esc(n.title)+'" '+(!expandable?'disabled':'')+'>'+(expandable?(open?'▾':'▸'):'·')+'</button><button class="pick '+(!comparisonOverview&&selected===id&&comparisonGroup===group?'active':'')+'" data-compare-node="'+esc(id)+'" data-compare-owner="'+esc(group)+'" title="'+esc(purpose)+'">'+(member?'<span class="tree-evaluation"><span class="tree-evaluation-name">'+esc(member.role+' · '+comparisonTitle(n))+'</span></span>':treeRowLabel(n))+(children.length?'<span class="count">'+children.length+'</span>':'')+'</button></div>'+(open&&children.length?'<ul>'+children.map(k=>comparisonRow(group,k,null,depth+1)).join('')+'</ul>':'')+'</li>';
}
function comparisonTreeHTML(){
 if(comparisonReading&&!comparisonData)return '<div class="empty">读取科研分组…</div>';
 if(!comparisonData)return '<div class="empty">'+esc(comparisonError||'暂无科研分组')+' <button data-compare-refresh>重试</button></div>';
 const groups=comparisonGroups();
 return (comparisonError?'<small>'+esc(comparisonError)+'</small>':'')+'<div class="comparison-tree-actions"><button data-compare-new>＋ 新建对照</button><button data-compare-refresh aria-label="刷新科研对照">↻</button></div><ul>'+groups.map(g=>{
 const open=comparisonExpanded.has(g.id);
 return '<li><div class="tree-row"><button class="toggle" data-compare-group-toggle="'+esc(g.id)+'" aria-expanded="'+open+'">'+(open?'▾':'▸')+'</button><button class="pick '+(comparisonOverview&&comparisonGroup===g.id?'active':'')+'" data-compare-group="'+esc(g.id)+'"><span class="tree-name">'+esc(g.title)+'</span><span class="count">'+g.members.length+'</span></button></div>'+(open?'<ul>'+g.members.map(m=>comparisonRow(g.id,m.record,m)).join('')+'</ul>':'')+'</li>';
 }).join('')+'</ul>'+(groups.length?'':'<div class="empty">当前筛选下暂无科研分组</div>')+'<p class="folder-hint">同一记录可被多组引用；原目录保留全部记录。</p>';
}
function drawTree(){
 const el=$('tree'),visible=catalogRoots();
 const html=directoryMode==='comparison'?comparisonTreeHTML():directorySearch?searchTree():visible.length?treeHTML(visible):'<div class="empty">当前范围暂无记录</div>';
 if(el._treeHTML===html)return;
 const scroll=el.scrollTop,focus=el.contains(document.activeElement)?document.activeElement?.dataset:null;
 el.innerHTML=html;el._treeHTML=html;el.scrollTop=scroll;
 if(focus){
   const key=['node','expand','compareNode','compareExpand','compareGroup'].find(k=>focus[k]);
   if(key)[...el.querySelectorAll('button')].find(x=>x.dataset[key]===focus[key])?.focus({preventScroll:true});
 }
}
async function readComparisons(force=false){
 if(comparisonReading||comparisonSaving||(!force&&Date.now()-comparisonReadAt<40000))return;
 comparisonReading=true;drawTree();
 try{const [next,batches]=await Promise.all([api('/api/research-graph'),api('/api/training/auto-evaluation').catch(e=>({error:e.message}))]);comparisonBatches=Array.isArray(batches.plans)?batches.plans:[];comparisonBatchError=batches.error||'';if(!Array.isArray(next.comparisons))throw Error('服务未加载科研对照索引');comparisonData=next;comparisonError='';comparisonReadAt=Date.now();
 if(directoryMode==='comparison'&&(!comparisonGroup||!comparisonGroups().some(g=>g.id===comparisonGroup))){const firstGroup=comparisonGroups()[0];comparisonGroup=firstGroup?.id||null;comparisonOverview=!!firstGroup;if(firstGroup)comparisonExpanded.add(firstGroup.id);}
 }catch(e){comparisonError=e.message;}finally{comparisonReading=false;if(directoryMode==='comparison')render();}
}

async function saveComparisons(draft){
 if(comparisonSaving||!comparisonData)return false;comparisonSaving=true;
 try{comparisonData=await post('/api/research-graph',draft);comparisonReadAt=Date.now();comparisonError='';$('comparison-content').dataset.group='';render();status('科研对照已保存');return true;}
 catch(e){status('未保存：'+e.message+'；请刷新后核对',true);return false;}
 finally{comparisonSaving=false;}
}
function groupBatches(group){
 const runs=new Set(group.members.map(m=>nodes.get(m.record)).filter(Boolean).flatMap(n=>{const t=getTrain(n);return t?[t.run,...(t.executions||[]).map(j=>j.run)].filter(Boolean):[];}));
 const selectedEvals=new Set(group.members.map(m=>nodes.get(m.record)).filter(n=>n?.kind==='eval').map(n=>n.run));
 return comparisonBatches.filter(p=>runs.has(p.run)||Object.values(p.items||{}).some(i=>selectedEvals.has(i.evaluation_id)));
}
function batchHTML(group){
 const batches=groupBatches(group);
 if(!batches.length)return comparisonBatchError?'<p class="folder-hint">自动评估批次暂不可查：'+esc(comparisonBatchError)+'</p>':'';
 return '<h3 class="comparison-section-title">已有自动评估批次</h3><div class="comparison-members">'+batches.map(p=>{
 const cfg=p.config||{},steps=Object.values(p.items||{}).sort((a,b)=>a.step-b.step),name=p.run?.split('__').slice(-2).join(' / ')||p.id;
 return '<div class="comparison-batch"><b>'+esc(name)+' · '+esc(p.id.slice(0,8))+'</b><small>'+esc((cfg.scope==='stage'?'阶段':'完整任务')+' · Seed '+(cfg.seed??'未记录')+' · '+(cfg.episodes??'未记录')+' 回合')+'</small><div class="comparison-batch-steps">'+steps.map(i=>{const id=jsonKey('eval','b1k2026',i.evaluation_id);return nodes.has(id)?'<button data-compare-node="'+esc(id)+'" data-compare-owner="'+esc(group.id)+'">'+esc(i.step+' · '+stateLabel(i.state))+'</button>':'<span>'+esc(i.step+' · '+stateLabel(i.state))+'</span>';}).join('')+'</div></div>';
 }).join('')+'</div><p class="folder-hint">批次来自实际自动评估计划 ID，不表示跨批次已经满足严格配对条件。</p>';
}
function comparisonSummary(group){
 const editedRevision=comparisonData.revision;
 const rows=group.members.map(m=>{
 const n=nodes.get(m.record),available=n&&comparisonVisible(m.record);
 return '<div class="comparison-member"><div><b>'+esc(m.role)+'</b>'+(available?'<small>'+esc(String(m.note||'').split('；归档状态')[0])+'</small>':'')+'</div><div>'+ (available?'<button data-compare-node="'+esc(m.record)+'" data-compare-owner="'+esc(group.id)+'">'+esc(comparisonTitle(n))+'</button><small>'+esc(nodeStatus(n))+'</small>':'<small data-graph-historical-record="'+esc(m.record)+'">未定位原记录 · '+esc(comparisonRecordName(m.record))+'</small>')+'</div></div>';
 }).join('');
 const fields=[['科研目的','purpose'],['变化变量','variable'],['评估协议','protocol'],['评价指标','metrics'],['阶段结论','conclusion']];
 const hasMissing=group.members.some(m=>!nodes.get(m.record)||!comparisonVisible(m.record));
 const displayField=(label,key)=>'<dt>'+label+'</dt>'+(key==='conclusion'&&hasMissing?
  '<dd data-graph-archive-conclusion><span hidden data-graph-original-conclusion>'+esc(group[key]||'待补充')+'</span><span data-graph-conclusion-message>归档概述待核对</span></dd>':
  '<dd>'+esc(group[key]||'待补充')+'</dd>');
 const options=[...nodes.values()].filter(n=>['train','checkpoint','eval','engineering_run'].includes(n.kind)&&(!n.benchmark||n.benchmark===group.scope)&&!group.members.some(m=>m.record===n.id)).sort(compareNodes);
 $('comparison-content').innerHTML='<div class="comparison-heading"><h2>'+esc(group.title)+'</h2><small>'+ (group.kind==='engineering'?'工程验收 · 不计正式成绩':'科研对照 · 配对条件需核验')+'</small></div><dl class="kv comparison-kv">'+fields.map(([label,key])=>displayField(label,key)).join('')+'</dl><h3>实验成员与证据</h3><div class="comparison-members">'+rows+'</div><p class="folder-hint">展开左侧训练可查看原有 checkpoint 与评估。成员引用不意味着全部历史评估均为严格配对。</p>'+batchHTML(group)+'<details class="comparison-edit"><summary>编辑对照说明与成员</summary><form id="comparison-form"><label>标题<input name="title" maxlength="120" value="'+esc(group.title)+'" required></label>'+fields.map(([label,key])=>'<label>'+label+'<textarea name="'+key+'" rows="2">'+esc(group[key])+'</textarea></label>').join('')+'<button type="submit">保存说明</button></form><form id="comparison-member-form"><label>关联已有记录<select name="record" required><option value="">选择训练、权重或评估</option>'+options.map(n=>'<option value="'+esc(n.id)+'">'+esc(comparisonTitle(n))+'</option>').join('')+'</select></label><label>实验角色<input name="role" placeholder="对照组 / 实验组 / 诊断证据" maxlength="80" required></label><label>备注<input name="note" maxlength="4000"></label><button type="submit">添加引用</button></form><div class="comparison-removals">'+group.members.map(m=>'<button data-compare-remove="'+esc(m.record)+'" data-compare-owner="'+esc(group.id)+'">移除 '+esc(m.role+' · '+(nodes.has(m.record)?comparisonTitle(nodes.get(m.record)):comparisonRecordName(m.record)))+'</button>').join('')+'</div></details>';
 $('inspector').innerHTML='<div class="identity"><h3>'+esc(group.title)+'</h3><small>'+esc(group.id)+' · '+group.members.length+' 条直接引用</small></div><p class="folder-hint">此视图仅引用真实记录。点击左侧训练、权重或评估，仍进入原有详情。</p>';
 if($('comparison-content').querySelector('[data-graph-historical-record]'))window.WorkbenchExperimentHistory?.show($('comparison-content'),group.id);
 $('comparison-form').onsubmit=async e=>{e.preventDefault();if(mutationBusy||!comparisonData)return;if(comparisonData.revision!==editedRevision){status('分组已更新，请刷新后再编辑',true);return;}const form=e.currentTarget;const input=Object.fromEntries(new FormData(form));const draft=JSON.parse(JSON.stringify(comparisonData));const target=draft.comparisons.find(g=>g.id===group.id);if(!target)return;for(const [,key] of fields)target[key]=String(input[key]||'').trim();target.title=String(input.title||'').trim();if(!target.title)return;const b=form.querySelector('button');b.disabled=true;if(!await saveComparisons(draft))b.disabled=false;};
 $('comparison-member-form').onsubmit=async e=>{e.preventDefault();if(mutationBusy||!comparisonData)return;if(comparisonData.revision!==editedRevision){status('分组已更新，请刷新后再编辑',true);return;}const input=Object.fromEntries(new FormData(e.currentTarget));const record=String(input.record||''),role=String(input.role||'').trim();if(!nodes.has(record)||!role)return;const draft=JSON.parse(JSON.stringify(comparisonData));const target=draft.comparisons.find(g=>g.id===group.id);if(!target||target.members.some(m=>m.record===record))return;target.members.push({record,role,note:String(input.note||'').trim()});await saveComparisons(draft);};
}
function pickComparisonRecord(id,group){if(!nodes.has(id)||mutationBusy)return;comparisonGroup=group;comparisonOverview=false;comparisonExpanded.add(group);if(!scope(id)&&benchmark==='b1k2026'&&comparisonVisible(id)){experimentKind='all';}choose(id);}
function comparisonClick(e){
 if(mutationBusy||comparisonSaving||$('delete-dialog').open)return;
 const remove=e.target.closest('[data-compare-remove]');
 if(remove){if(comparisonSaving||!comparisonData||!confirm('仅移除此科研引用，不删除任何训练、权重或评估。'))return;const draft=JSON.parse(JSON.stringify(comparisonData)),group=draft.comparisons.find(g=>g.id===remove.dataset.compareOwner);if(group){group.members=group.members.filter(m=>m.record!==remove.dataset.compareRemove);void saveComparisons(draft);}return;}
 if(e.target.closest('[data-compare-new]')){if(comparisonSaving||!comparisonData)return;const title=prompt('新科研对照名称（例如 运动学损失对照）')?.trim();if(!title||title.length>120)return;const id='cmp-'+(globalThis.crypto?.randomUUID?.()||Date.now().toString(36)+'-'+Math.random().toString(36).slice(2));const draft=JSON.parse(JSON.stringify(comparisonData));draft.comparisons.push({id,scope:benchmark==='all'?'b1k2026':benchmark,title,kind:experimentKind==='engineering'?'engineering':'research',purpose:'',variable:'',protocol:'',metrics:'',conclusion:'',members:[]});void saveComparisons(draft).then(ok=>{if(ok){comparisonGroup=id;comparisonOverview=true;comparisonExpanded.add(id);render();}});return;}
 const toggle=e.target.closest('[data-compare-group-toggle]'),branch=e.target.closest('[data-compare-expand]'),g=e.target.closest('[data-compare-group]'),n=e.target.closest('[data-compare-node]');
 if(toggle){const id=toggle.dataset.compareGroupToggle;comparisonExpanded.has(id)?comparisonExpanded.delete(id):comparisonExpanded.add(id);drawTree();return;}
 if(branch){const key=branch.dataset.compareExpand,[group,id]=JSON.parse(key);if(comparisonExpanded.has(key))comparisonExpanded.delete(key);else{comparisonExpanded.add(key);if(nodes.get(id)?.kind==='train')void loadCheckpoints(nodes.get(id));}drawTree();return;}
 if(g){comparisonGroup=g.dataset.compareGroup;comparisonOverview=true;comparisonExpanded.add(comparisonGroup);invalidateDeletion();setMobileDirectory(false);render();return;}
 if(n){pickComparisonRecord(n.dataset.compareNode,n.dataset.compareOwner);return;}
 if(e.target.closest('[data-compare-refresh]'))void readComparisons(true);
}

function physicalDescendants(n,kind){return n?(n.kind===kind?[n]:[]).concat(n.children.flatMap(id=>physicalDescendants(nodes.get(id),kind))):[];}
function descendants(n,kind){return physicalDescendants(n,kind).filter(visibleSelf);}
function ancestors(n){const rows=[];for(let x=n;x;x=nodes.get(x.parent))rows.unshift(x);return rows;}
function getTrain(n){return n?.kind==='train'?n:ancestors(n).find(x=>x.kind==='train');}
function getWeight(n){return n?.kind==='checkpoint'?n:ancestors(n).find(x=>x.kind==='checkpoint');}
function executionRun(n){const tr=getTrain(n),w=getWeight(n);return w?.raw?.execution_run||(w?executionForPath(tr||{},w.path)?.run:tr?.activeRun)||tr?.run;}
function currentBenchmark(n){return n?.benchmark||(benchmark==='all'?'b1k':benchmark);}
function section(title,rows){rows=rows.filter(([,v])=>v!==undefined&&v!==null&&v!=='');if(!rows.length)return '';return '<div class="group-title">'+esc(title)+'</div><dl class="kv">'+rows.map(([k,v])=>'<dt>'+esc(k)+'</dt><dd>'+esc(Array.isArray(v)?v.join(', '):v)+'</dd>').join('')+'</dl>';}
function pct(n){return finite(n)?(100*n).toFixed(1)+'%':'—';}
function summary(n){const r=n.raw||{},p=identity(r);if(n.benchmark==='b1k2026'){const m=(r.native_metrics||[]).filter(x=>x.valid===true&&typeof x.success==='boolean');return {rate:m.length?m.filter(x=>x.success).length/m.length:null,episodes:m.length,state:r.state};}return {rate:r.success_rate,episodes:r.completed_episodes??r.recorded_episodes,state:r.status||r.state,checkpoint:p.checkpoint};}
function trainingStats(n){
 const tr=getTrain(n),r=tr?.raw||{},d=detailCache.get(tr?.id)||{};
 return {step:r.step??r.last?.step??d.job?.step,total:r.max_steps??d.configuration?.optimizer_steps??d.config?.steps,
   points:[...(d.metrics||[]),...(d.loss_series||d.curve||[])].map(p=>Array.isArray(p)?{step:p[0],loss:p[1]}:p).filter(p=>finite(p.step)&&finite(p.loss)),
   last:r.last,loaded:detailCache.has(tr?.id)};
}
function lossText(n){
 const stats=trainingStats(n),step=n.kind==='checkpoint'?n.raw?.step:stats.step;
 const point=stats.points.filter(p=>finite(step)&&p.step<=step).reduce((last,p)=>!last||p.step>=last.step?p:last,null);
 const latest=n.kind==='train'&&finite(stats.last?.loss)&&(!point||(stats.last.loss_step??stats.step)>=point.step);
 const loss=latest?stats.last.loss:point?.loss,at=latest?stats.last.loss_step:point?.step,tr=getTrain(n);
 if(!finite(loss))return 'Loss '+(stats.loaded||!tr?'未记录':checkpointErrors.has(tr.id)?'暂不可查':detailRequests.has(tr.id)?'读取中':'点击读取');
 return 'Loss '+Number(loss.toPrecision(5))+(finite(at)&&finite(step)&&at!==step?'（'+at+' 步记录）':'');
}
function nodeStatus(n){
 const r=n.raw||{};
 if(n.kind==='checkpoint'){const tr=getTrain(n);return n.official?'官方权重':!tr?'历史引用':checkpointErrors.has(tr.id)?'未能刷新 · 待核验':!checkpointByTraining.has(tr.id)?'待核验':r.recordedReference?'权重已不在发布列表':'已发布';}
 if(['train','eval','engineering_run'].includes(n.kind))return stateLabel(r.status||r.state);
 return n.children.filter(scope).length+' 项';
}
function matrixRecordsForLane(lanes,key,read){
 const ids=new Set(lanes.filter(x=>x.evaluationLane.key===key).flatMap(x=>x.children));
 return [...ids].map(read).filter(Boolean);
}
function matrixForTask(n){
 const w=getWeight(n);
 if(!w||n.benchmark!=='b1k2026')return '';
 const lanes=n.children.map(id=>nodes.get(id)).filter(x=>x?.kind==='evaluation_lane'&&['full','stage'].includes(x.evaluationLane?.kind));
 // The built-in stage list is specific to native Task40. Other Tasks receive
 // only explicitly observed categories, never borrowed Task40 stages.
 const recipe=n.benchmark==='b1k2026'&&n.taskIdentity?.number===40?overviewStages.map(([id,label])=>[id==='full'?'full':'stage:'+id,label]):[['full','完整任务']];
 for(const lane of lanes)if(!recipe.some(([id])=>id===lane.evaluationLane.key))recipe.push([lane.evaluationLane.key,lane.title]);
 const independentlyChecked=n.benchmark==='b1k2026'&&nativeCatalogRead&&checkpointAvailable(w);
 const checked=n.benchmark==='b1k2026'&&nativeCatalogRead&&(independentlyChecked||w.official);
 const rows=recipe.map(([key,label])=>{
   const records=matrixRecordsForLane(lanes,key,id=>nodes.get(id));
   const eligible=records.filter(e=>nodeZone(e)==='research'&&['complete','partial'].includes(e.evaluationLane?.resultState)&&Number.isInteger(e.evaluationPresentation?.count)&&e.evaluationPresentation.count>0);
   const active=records.filter(e=>!eligible.includes(e)&&e.evaluationLane?.resultState==='active').length;
   const unresolved=records.length-eligible.length-active;
   const found=eligible.length||active;
   if(!found)return '<tr><th scope="row">'+esc(label)+'</th><td data-cell-state="'+(records.length||!checked?'unknown':'unrun')+'">'+(records.length||!checked?'待核验':'未评估')+'</td></tr>';
   // No pooled headline across invocations: present denominators per exact receipt.
   const runs=eligible.map(e=>{
     const p=e.evaluationPresentation,score=evaluationScore(p);
     return '<button type="button" class="experiment-matrix-link" data-node="'+esc(e.id)+'" title="'+esc(evalReference(e))+'">'+esc(evalIdentityLabel(e)+' · '+(score||p.count+' 有效回合'))+'</button>';
   }).join('');
   return '<tr><th scope="row">'+esc(label)+'</th><td data-cell-state="'+(eligible.length?'recorded':'active')+'">'+runs+(active?'<span class="experiment-state">'+active+' 项评估中</span>':'')+(unresolved>0?'<small>另有 '+unresolved+' 条待核验</small>':'')+'</td></tr>';
 });
 return '<section class="experiment-matrix" aria-label="当前权重和任务的评估覆盖"><header><h3>评估覆盖</h3><p>每次评估单列分母，不合并不同协议。未评估项不会打开详情。</p></header><div class="experiment-matrix-scroll"><table><thead><tr><th scope="col">评估范围</th><th scope="col">已登记的评估</th></tr></thead><tbody>'+rows.join('')+'</tbody></table></div></section>';
}
function recordView(n){
 const graphMissing=directoryMode==='graph'&&!window.ResearchGraph;
 const intro=graphMissing?'<p class="experiment-context-note" role="status">关系图暂不可用，仍可通过实验导航打开原记录。可刷新后重试。</p>':'';
 if(!n)return intro+'<div class="experiment-empty"><b>当前范围暂无记录</b><p>在实验导航切换记录范围，或切换 Benchmark。</p></div>';
 const purpose=n.kind==='train'?(n.benchmark==='b1k2026'?trainingPurpose(n):n.description):n.kind==='eval'?n.evaluationPresentation?.title:n.kind==='checkpoint'?nodeStatus(n):n.legacyBenchmark?n.description:null;
 const trail=directoryTrail(n).slice(0,-1).map(visibleLabel).join(' / ');
 const archivedReason=archiveReason(n);
 const heading=intro+'<div class="folder-heading"><div><small class="experiment-eyebrow">'+esc(nodeTypes[n.kind])+'</small><h2>'+esc(visibleLabel(n))+'</h2>'+
   (trail?'<p class="experiment-context-note">'+esc(trail)+'</p>':'')+(purpose?'<p>'+esc(purpose)+'</p>':'')+'</div></div>'+
   (archivedReason?'<p class="experiment-context-note">已归档。'+esc(archivedReason)+'原始记录未改动。</p>':'');
 if(n.kind==='eval'){
   const p=n.evaluationPresentation||{},lane=n.evaluationLane||{},runState=lane.resultState;
   const score=n.engineeringEvaluation?null:evaluationScore(p);
   const cards=[['结果',score||(n.engineeringEvaluation?'无有效成绩':'尚无可核验成绩')],['有效 / 计划',p.count!=null?p.count+' / '+(p.total??'—'):'待核验'],['本回合步数上限',p.budget??'未记录']];
   const primary=n.engineeringEvaluation||n.pending||overviewActive.has(n.raw?.state||n.raw?.status)?'查看运行记录':'查看成绩与录像';
   return heading+'<div class="experiment-score">'+cards.map(([k,v])=>'<div><small>'+esc(k)+'</small><b>'+esc(v)+'</b></div>').join('')+'</div>'+
     (n.engineeringEvaluation?'<p class="experiment-context-note">此条是工程尝试或未产出有效回合的记录，不是任务失败成绩。</p>':runState==='partial'?'<p class="experiment-context-note">只显示已核验的有效回合，不代表计划全部完成。</p>':'')+
     '<button type="button" class="primary experiment-result" data-main-action="'+(n.engineeringEvaluation||n.pending||overviewActive.has(n.raw?.state||n.raw?.status)?'launch':'result')+'">'+primary+'</button>';
 }
 const hint=n.kind==='train'?(detailRequests.has(n.id)&&!checkpointByTraining.has(n.id)?'正在读取权重清单…':'按实际保存的训练步数组织；同一步的不同权重保留各自身份。'):
  n.kind==='checkpoint'?'在此权重下先选任务，再选完整任务或具体操作。':
  n.kind==='evaluation_lane'?'同一评估范围的每次运行保留独立记录。':null;
 const summaryRows=[
   ...(n.kind==='train'?[['已保存权重',n.children.filter(scope).length]]:[]),
   ...(n.kind==='checkpoint'?[['任务',n.children.filter(scope).length]]:[]),
   ...(n.kind==='evaluation_lane'?[['独立评估',n.children.filter(scope).length]]:[])
 ];
 return heading+(hint?'<p class="experiment-context-note">'+esc(hint)+'</p>':'')+
   (summaryRows.length?section('当前记录',summaryRows):'')+(n.kind==='task'?matrixForTask(n):'');
}
function saveSelection(){rememberExperiment(true);}
function navigate(p,target,n){const b=target?.benchmark||(benchmark!=='all'?benchmark:currentBenchmark(n||nodes.get(selected)));const q=new URLSearchParams({page:p,benchmark:b});if(target)q.set('lineage_target',JSON.stringify(target));if(selected)q.set('lineage_node',selected);location.assign('/?'+q);}
function openEvalRecord(n,action){
 if(n?.kind!=='eval')return;
 if(action==='result')return navigate('results',{type:'eval',benchmark:n.benchmark,run:n.run,folder:n.folder},n);
 if(action==='launch')return navigate('launch',{type:'launch-job',benchmark:n.benchmark,run:n.run||n.raw?.id,folder:n.folder},n);
}
function checkpointAvailable(n){const tr=getTrain(n);return n?.kind==='checkpoint'&&tr&&(checkpointByTraining.get(tr.id)||[]).some(c=>c.path===n.path);}
function deleteReason(n){
 const r=n.raw||{},tr=getTrain(n),job=detailCache.get(tr?.id)?.job||tr?.raw;
 if(n.kind==='checkpoint'){
   if(n.official)return '公共底座供多个实验共用，请在资源管理中管理。';
   if(!tr)return '未找到这份权重的训练记录，无法核对删除范围。';
   if(checkpointErrors.has(tr.id))return '读取权重失败，请点击“重新读取权重”重试。';
   if(!checkpointByTraining.has(tr.id))return '正在读取这次训练保存的权重…';
   if(!checkpointAvailable(n))return '这份权重已不存在；下级历史评估仍可查看或单独删除。';
   if(r.execution_can_delete===false||r.execution_can_delete==null&&job?.can_delete_checkpoint===false)return job?.checkpoint_delete_reason||'该训练暂不支持删除权重。';
   const active=physicalDescendants(n,'eval').filter(x=>!['complete','completed','failed','interrupted','paused','stopped','cancelled'].includes(x.raw.state||x.raw.status));
   if(active.length)return active.map(x=>x.title).join('、')+' 仍在运行，请先在推理评估页暂停并等待结束。';
   return null;
 }
 if(n.kind==='eval')return !['complete','completed','failed','interrupted','paused','stopped','cancelled'].includes(r.status||r.state)?'请先在运行页暂停并等待评估停止':n.benchmark==='b1k2026'?!r.management?.delete||!n.folder?'此记录未开放删除':null:n.benchmark==='b1k'&&n.folder?null:'此记录未开放删除';
 return '此节点不支持删除';
}
function taskName(value){return ({0:'打开收音机',40:'微波炉爆米花',turning_on_radio:'打开收音机',make_microwave_popcorn:'微波炉爆米花'})[value]??value;}
function taskTitle(n){
 const t=n.taskIdentity,k=t?.number;
 return k==null?n.title:'Task '+String(k).padStart(3,'0')+([0,40].includes(k)?' · '+taskName(k):'');
}
function actionButtons(actions){return actions.map(([a,t,primary,reason])=>'<button data-action="'+a+'" class="'+(a==='delete'?'danger':primary?'primary':'')+'" '+(reason||mutationBusy?'disabled':'')+' title="'+esc(reason||t)+'">'+esc(t)+'</button>').join('');}
const versionIntroCache=new Map();
function renderVersionIntro(n){
 const host=document.createElement('section');host.className='raw-record';host.dataset.versionIntro=n.version;
 const h=document.createElement('h3');h.textContent='版本介绍';host.append(h);
 const body=document.createElement('div');body.style.cssText='white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.65;font-size:13px';host.append(body);
 $('inspector').append(host);
 function show(record){
   if(!host.isConnected)return;
   body.replaceChildren();
   if(!record){body.textContent='尚未编写版本介绍。';return;}
   for(const line of record.markdown.split('\n')){
     if(!line.trim())continue;
     const heading=line.match(/^#{1,3}\s+(.*)$/);
     const el=document.createElement(heading?'h4':'p');
     el.textContent=heading?heading[1]:line;
     el.style.margin=heading?'12px 0 5px':'5px 0';
     body.append(el);
   }
 }
 const cached=versionIntroCache.get(n.version);
 if(cached){show(cached);return;}
 body.textContent='读取版本介绍…';
 api('/api/agent-experiments?'+new URLSearchParams({version_intro:n.version})).then(d=>{if(d.intro)versionIntroCache.set(n.version,d.intro);show(d.intro);}).catch(e=>{if(host.isConnected)body.textContent='读取失败：'+e.message;});
}
const legacyEvidenceReads=new Map();
function evaluationSource(n){
 if(n.kind!=='eval'||n.benchmark!=='b1k'||!n.folder||n.pending)return Promise.resolve(n.raw);
 if(legacyEvidenceReads.has(n.folder))return legacyEvidenceReads.get(n.folder);
 const request=api('/api/results?'+new URLSearchParams({view:'detail',folder:n.folder})).then(({run})=>{
   if(!run||run._folder!==n.folder)throw Error('原始评估身份不匹配');
   return run;
 }).finally(()=>legacyEvidenceReads.delete(n.folder));
 legacyEvidenceReads.set(n.folder,request);
 return request;
}
function details(n){
 if(!n){$('inspector').innerHTML='<div class="empty">选择节点</div>';return;}
 const r=n.raw||{},tr=getTrain(n),w=getWeight(n),d=detailCache.get(tr?.id)||{},pi=identity(r),p=r.parameter_summary||{};
 let rows=[],settings=[],main=[],more=[],management=[];
 if(['family','version','group','task','evaluation_lane','research','engineering'].includes(n.kind)){
   rows=[['训练次数',descendants(n,'train').length],['已发现权重',descendants(n,'checkpoint').length],['评估次数',descendants(n,'eval').length]];
   if(n.kind==='family')rows.unshift(['小版本',n.children.filter(scope).length]);
   if(n.children.filter(scope).length)main.push(['expand','展开目录']);
 }
 if(n.kind==='train'){
   const step=r.step??r.last?.step,total=r.max_steps??d.configuration?.optimizer_steps;
   rows=[['状态',stateLabel(r.status||r.state)],['任务',taskName(r.task??d.configuration?.tasks?.join(', '))],['训练进度',step==null?null:String(step)+(total!=null?' / '+total:'')+' 步'],['训练损失',lossText(n)],['保存的权重',checkpointByTraining.has(n.id)?checkpointByTraining.get(n.id).length+' 份':'读取中'],...(params.get('view')==='legacy'?[['实验备注',r.experiment_note??r.notes]]:[])];
   if(n.continuation){rows.splice(1,0,['来源训练',nodes.get(n.sourceTrainId)?.title||n.continuation.run],['来源权重',n.continuation.parent_checkpoint],['参数变化',n.description]);}
   else if(n.continuations?.length){
     rows.splice(1,0,['训练阶段',n.continuations.map((phase,index)=>'追加 '+(index+1)+'：'+
       (phase.parent_step!=null&&phase.max_steps!=null?phase.parent_step+' → '+phase.max_steps+' 步':phase.run||'已记录')).join('；')],
       ['阶段参数变化',n.continuations.map(phase=>phase.same_parameters===false?
         (phase.changed_parameters||[]).join('、')||'参数已变化':phase.same_parameters===true?'与父训练一致':'阶段参数待核验').join('；')]);
   }
   if(n.benchmark==='b1k2026')rows.unshift(['训练编号',stableTrainLabel(n)],['训练目的',trainingPurpose(n)],['原始备注',r.experiment_note||r.notes]);
   settings=[['设备',({a100:'A100',a6000:'RTX 6000 Ada',local:'4090'})[n.device]||n.device],['GPU',r.gpus],['学习率',p.learning_rate],['批次大小',p.global_decisions??p.global_decisions_max],['微调方式',p.fine_tuning_mode]];
   main.push(['training','训练详情',true]);
   if(d.analysis_report?.text)main.push(['report','下载训练报告']);
   more.push(['reload','重新读取权重']);
   if(n.benchmark==='b1k2026'||d.analysis_report?.text)more.push(['evidence','下载训练证据']);
 }
 if(n.kind==='engineering_run'||n.engEntry||(n.kind==='train'&&n.engineering&&n.benchmark==='b1k2026')){const e=n.engEntry||r;rows.unshift(['用途',e.purpose||r.notes],['测试版本',e.tested_version||n.version],['状态',stateLabel(r.state||e.status)],['实际步数',e.step],['源码摘要',e.source_sha256],['原工程身份',e.legacy_run_id],['关联正式训练',e.target_train_id]);if(e.report_available)main.unshift(['eng-report','下载工程报告',true]);if(e.target_train_id)main.push(['eng-related','定位关联训练']);}
 if(n.kind==='checkpoint'){
   const evaluations=descendants(n,'eval'),completed=evaluations.filter(x=>['complete','completed'].includes(x.raw.state||x.raw.status));
   rows=[['训练步数',r.step==null?null:r.step+' 步'],['训练损失',n.official?null:lossText(n)],['状态',n.official?'公共底座':nodeStatus(n)],['任务',(r.tasks||tr?.raw?.tasks)?.map(taskName)],['下级评估',evaluations.length+' 次'+(evaluations.length?' · '+completed.length+' 次已完成':'')]];
   if(tr&&checkpointAvailable(n))main.push(['evaluate','用此权重评估',true]);
   if(tr){management.push(['delete','删除权重…',false,deleteReason(n)]);if(!checkpointAvailable(n)||checkpointErrors.has(tr.id))main.push(['reload','重新读取权重']);}
   else if(n.official)main.push(['weights','管理公共模型资源']);
 }
 if(n.kind==='eval'){
   const s=summary(n),metrics=(r.native_metrics||[]).filter(x=>typeof x.success==='boolean'),successes=n.benchmark==='b1k2026'?metrics.filter(x=>x.success).length:r.successful_episodes;
   const adapter=window.workbenchBenchmarks?.get(n.benchmark)?.results,record=adapter?.normalize?adapter.normalize(r):r;
   const progress=record.mean_task_progress,coverage=record.task_progress_episodes,episodes=n.benchmark==='b1k2026'?n.evaluationPresentation?.count:s.episodes??record.completed_episodes;
   const progressText=finite(progress)?progress.toFixed(1)+'%'+(finite(coverage)&&coverage<episodes?'（'+coverage+' / '+episodes+' 回合有记录）':''):'未记录';
   rows=[['状态',stateLabel(s.state)],['任务',taskName(r.task_id??r.task)],['已完成回合',s.episodes],['计划回合',r.requested_episodes??r.rollouts],['成功率',n.benchmark==='b1k2026'?(n.evaluationLane?.outcomeConflict?'成绩冲突 · 待核验':n.engineeringEvaluation?'尚无成绩':evaluationScore(n.evaluationPresentation||{})||'尚无可核验成绩'):s.rate==null?'尚无成绩':pct(s.rate)+(successes!=null?'（'+successes+' / '+s.episodes+'）':'')],['平均累计任务进度',progressText],['运行备注',r.notes||r.configuration?.run_tag],['开始时间',r.started_at||r.created_at],['结束时间',r.finished_at||r.ended_at]];
   if(record._stage_summary){const d=record._stage_summary;rows=[['状态',stateLabel(s.state)],['评估方式','阶段诊断（非完整任务成绩）'],['任务',taskName(r.task_id??r.task)],['已记录 / 计划回合',(d.recorded_units??record.recorded_episodes)+' / '+(d.planned_units??record.requested_episodes)],['剩余回合',d.remaining_units],['并行环境',r.environment_count],['无效尝试',d.invalid_attempts],['运行备注',r.notes],['开始时间',r.started_at||r.created_at]];}
   if(n.benchmark==='b1k2026'){
     const p=n.evaluationPresentation||{},lane=n.evaluationLane||{};
     rows=[
       ['记录 ID',n.run||r.id],
       ['评估协议',lane.kind==='stage'?'阶段 · '+lane.label:lane.kind==='full'?'完整任务':lane.kind==='engineering'?'工程尝试':'待核验'],
       ['控制模式',pi.control_mode||r.control_mode],['随机种子',r.seed??r.configuration?.base_seed],['场景快照',r.evaluation_capture],
       ['开始时间',r.started_at||r.created_at],['回合数冲突',lane.countConflict?'有效回合待核验':null],
       ['有效 / 无效 / 未知 / 计划',[
         Number.isInteger(r.valid_episodes)?r.valid_episodes:'未知',
         Number.isInteger(r.invalid_episodes)?r.invalid_episodes:'未知',
         Number.isInteger(r.validity_unknown_episodes)?r.validity_unknown_episodes:'未知',
         Number.isInteger(r.planned_episodes)?r.planned_episodes:'未知'
       ].join(' / ')],
       ['登记来源',Array.isArray(r.sources)?r.sources.join('、'):null],
       ['身份歧义',r.identity_ambiguous===true?'同 ID 存在路径或结果身份冲突，保留为多条记录':null],
       ['成绩冲突',lane.outcomeConflict?'成功分子待核验':null],
       ['运行备注',r.notes||r.configuration?.run_tag],
       ...(graphActive()?[['状态',p.status],['有效 / 计划',p.progress],['结果',evaluationScore(p)]]:[])
     ];
   }
   if(r.detail_error)rows.push(['详情读取异常',r.detail_error]);
   const running=n.pending||overviewActive.has(r.state||r.status);
   if(graphActive())main.push([running||n.engineeringEvaluation?'launch':'result',running?'查看运行情况':n.engineeringEvaluation?'查看运行记录':'查看成绩与录像',true]);
   const archiveAction=hierarchy?.manualArchiveAction(n);
   if(archiveAction)main.push(['display-'+archiveAction, archiveAction==='archive'?'归档（仅展示）':'取消手动归档']);
   more.push(['export','导出评估记录']);
   management.push(['delete','删除此评估…',false,deleteReason(n)]);
 }
 if(n.legacyBenchmark){
   rows.push(['验证类型',legacyBenchmarkKinds[r.kind]],['登记时间',r.created_at]);
   main.push(['legacy-benchmark','查看原始报告与日志',true]);
 }
 if(n.kind==='eval'&&n.lineageStatus)rows.unshift(['归属',n.lineageStatus]);
 if(archiveReason(n))rows.unshift(['归档','已归档。'+archiveReason(n)+'原始记录未改动。']);
 if(n.kind==='document')main.push(['document','打开实验文档',true]);
 const technical=[['Benchmark',n.benchmark?benchmarks[n.benchmark]:null],['原始编号',n.run||n.folder],['权重路径',n.path||w?.path||pathValue(pi.checkpoint)],['输出目录',n.folder||r.output||r.artifact_path],['权重校验值',r.sha||r.checkpoint_sha256||pi.checkpoint_sha256||pi.training_identity?.checkpoint_sha256],['评估协议',r.protocol||r.evaluation_mode],['随机种子',r.seed??r.configuration?.base_seed],['指令模式',r.language?.mode||r.language_mode]];
 const source=n.kind==='train'?{job:r,executions:n.executions,configuration:d.configuration,checkpoint_index:d.checkpoint_index}:n.raw;
 const reason=['checkpoint','eval'].includes(n.kind)?deleteReason(n):null;
 const bindEvidence=n.kind==='eval'&&n.benchmark==='b1k2026'&&Boolean(w)&&Boolean(tr)&&!w.raw?.archivedReference&&!n.pending&&nodeZone(n)==='research'&&['full','stage'].includes(n.evaluationLane?.kind)&&['complete','partial'].includes(n.evaluationLane?.resultState)&&n.evaluationPresentation?.count>0&&/^[a-zA-Z0-9_-]{8,80}$/.test(n.run||'');
 $('inspector').innerHTML='<div class="identity"><small>'+esc(nodeTypes[n.kind])+'</small><h3>'+esc(visibleLabel(n))+'</h3></div>'+(main.length?'<div class="node-actions">'+actionButtons(main)+'</div>':'');
 if(bindEvidence){
   const holder=document.createElement('section');holder.id='experiment-paper-evidence';$('inspector').append(holder);
   window.WorkbenchPaperEvidence?.mount(holder,{evaluationId:n.run});
 }
 $('inspector').insertAdjacentHTML('beforeend',section(n.kind==='eval'?'身份与协议':'概况',rows));
 if(n.kind==='version'&&/^V0\.\d+$/.test(n.version)&&(benchmark==='b1k2026'||descendants(n,'train').some(t=>t.benchmark==='b1k2026')))renderVersionIntro(n);
 if(n.kind==='checkpoint'&&tr&&window.checkpointNotes){$('inspector').append(checkpointNoteEditor);window.checkpointNotes.bind(checkpointNoteEditor.id,tr.device,w.path);}
 if(settings.some(([,v])=>v!=null))$('inspector').insertAdjacentHTML('beforeend','<details class="raw-record"><summary>训练设置</summary>'+section('训练设置',settings)+'</details>');
 if(more.length)$('inspector').insertAdjacentHTML('beforeend','<details class="additional-actions raw-record"><summary>更多操作</summary><div class="node-actions">'+actionButtons(more)+'</div></details>');
 if(source)$('inspector').insertAdjacentHTML('beforeend','<details class="technical-record raw-record"><summary>技术信息</summary>'+section('标识与存储',technical)+'<button data-action="copy">复制路径 / 编号</button><details><summary>原始记录</summary><pre data-lazy-record></pre></details></details>');
 const rawPanel=$('inspector').querySelector('pre[data-lazy-record]');
 rawPanel?.parentElement.addEventListener('toggle',async()=>{
   if(!rawPanel.parentElement.open||rawPanel.dataset.loaded||rawPanel.dataset.loading)return;
   rawPanel.dataset.loading='true';
   try{
     const record=n.kind==='eval'?await evaluationSource(n):source;
     rawPanel.textContent=JSON.stringify(record,null,2);rawPanel.dataset.loaded='true';
   }catch(error){rawPanel.textContent='读取原始记录失败：'+error.message;}
   finally{delete rawPanel.dataset.loading;}
 });
 if(management.length)$('inspector').insertAdjacentHTML('beforeend','<details class="node-management raw-record"><summary>记录管理</summary><div class="node-actions">'+actionButtons(management)+'</div>'+(reason?'<p class="folder-hint">'+esc(reason)+'</p>':'')+'</details>');
}

const overviewStages=[
 ['full','完整任务'],['task040_a0a78df61be3','接近微波炉'],['task040_8f4e844fcf43','开门'],
 ['task040_ab4451098817','接近袋子'],['task040_1967bff4ce71','抓袋'],
 ['task040_614082a26265','运送袋子'],['task040_188a33b94c78','放入微波炉'],
 ['task040_ffd654eaff30','关门'],['task040_b57d225aa65a','开机']];
const overviewStageName=id=>overviewStages.find(x=>x[0]===id)?.[1]||id;
const overviewActive=new Set(['running','starting','queued','loading','initializing','submitted','stopping','resuming','waiting_for_gpus']);
const overviewWaiting=new Set(['waiting_resources','waiting_checkpoint','waiting_previous_evaluation','queued','pending','submitting','evaluating']);
const overviewQueueLabel=s=>({waiting_resources:'等待GPU',waiting_checkpoint:'等待权重',waiting_previous_evaluation:'等待前序评估',submitting:'提交中',evaluating:'等待启动回执',review:'待核对',history_missing:'旧记录，无可读结果',failed:'启动失败',existing:'已有记录',complete:'已完成'})[s]||stateLabel(s);
function renderTrainingOverview(n){
 const panel=$('train-overview');
 const show=n?.kind==='train'&&n.benchmark==='b1k2026'&&!n.engineering&&!comparisonOverview;
 panel.hidden=!show;
 if(!show)return;
 const runs=new Set([n.run,...(n.executions||[]).map(j=>j.run)].filter(Boolean));
 const evals=descendants(n,'eval').filter(x=>!x.engineeringEvaluation);
 const live=evals.filter(x=>overviewActive.has(x.raw?.state||x.raw?.status));
 // A step-only scheduling record is deliberately not inserted into any
 // checkpoint/task matrix: it may not identify a unique published artifact.
 const pending=(cache.evaluationCoverage||[]).filter(q=>runs.has(q.run)&&!q.job_id&&overviewWaiting.has(q.queue_state));
 if(!live.length&&!pending.length){panel.hidden=true;return;}
 const open=panel.querySelector('details')?.open?' open':'';
 panel.innerHTML='<details'+open+'><summary>本训练的运行与队列 <span>'+live.length+' 运行 · '+pending.length+' 等待</span></summary><div class="experiment-queue">'+
 live.map(e=>'<div><button type="button" data-node="'+esc(e.id)+'">'+esc(evaluationTitle(e))+'</button><small>'+esc(e.evaluationPresentation?.progress)+'</small></div>').join('')+
 pending.map(q=>'<div><span>'+esc((q.step??'—')+' 步 · '+(q.scope==='full'?'完整任务':q.scope==='stage'?(q.stage_ids||[]).map(overviewStageName).join(' / ')||'阶段评估':'训练计划'))+'</span><small>'+esc(overviewQueueLabel(q.queue_state))+'</small></div>').join('')+'</div></details>';
}
function evaluationTitle(e){return [evalIdentityLabel(e),e.evaluationPresentation?.title].filter(Boolean).join(' · ');}
function checkpointNotice(n){const tr=getTrain(n);if(!tr){status('');return;}const error=checkpointErrors.get(tr.id);status(error?tr.title+' · '+error+(checkpointByTraining.has(tr.id)?' 已保留上次读取的权重列表，操作前请重新读取核验。':' 可点击“重新读取权重”重试。'):'',!!error);}
function render(){
 if(workspaceSection==='paper')return;
 nav();drawTree();void readLegacyBenchmarkJobs();
 const n=nodes.get(selected),inComparison=directoryMode==='comparison';
 const group=inComparison&&comparisonOverview?comparisonGroups().find(g=>g.id===comparisonGroup):null;
 $('directory-mode').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.directoryMode===directoryMode)));
 $('experiment-search').disabled=inComparison;$('experiment-search-wrap').hidden=inComparison;
 const showGraph=graphActive()&&!requestedSelection;
 $('comparison-content').hidden=!group;$('content').hidden=!!group||showGraph;$('experiment-graph').hidden=!showGraph;
 if(showGraph)window.WorkbenchExperimentSubmissions?.show({host:$('experiment-submissions'),benchmark,zone:experimentKind});
 else $('experiment-submissions').hidden=true;
 if(!graphActive()){const center=$('title').closest('.center');center.classList.remove('rg-center');center.closest('.shell').classList.remove('rg-hide-left','rg-hide-right');}
 renderTrainingOverview(group||inComparison||requestedSelection?null:n);
 if(group){
   $('title').textContent='科研对照';
   if(!$('comparison-content').contains(document.activeElement)||$('comparison-content').dataset.group!==group.id){$('comparison-content').dataset.group=group.id;comparisonSummary(group);}
   return;
 }
 $('title').textContent=graphActive()&&!requestedSelection?'实验关系图':inComparison?'对照中的记录':'实验记录';
 if(requestedSelection){
   let exact='';
   try{const k=JSON.parse(requestedSelection);exact=Array.isArray(k)?String(k.at(-1)||''):'';}catch{}
   $('content').innerHTML='<div class="experiment-empty" role="status"><b>'+(catalogSettled&&!(requestedLegacyBenchmark()&&legacyBenchmarkReading)?'原始记录不可用':'正在读取原始记录')+'</b>'+(exact?'<p><code>'+esc(exact.slice(0,256))+'</code></p>':'')+'<p>没有替换成其他结果。可刷新后重试，或返回关系图。</p><button type="button" data-return-directory>返回关系图</button></div>';
   details(null);return;
 }
 if(graphActive()){
   if(!researchGraph)researchGraph=window.ResearchGraph.create($('experiment-graph'),{choose,load:loadCheckpoints,inspector:()=>$('inspector'),virtual:()=>{invalidateDeletion();},blocked:()=>mutationBusy||$('delete-dialog').open,newTraining:scheme=>navigate('training',{type:'new',page:'training',benchmark:currentBenchmark(nodes.get(selected)),research_scheme:scheme},nodes.get(selected))});
   const editing=$('inspector').contains(document.activeElement)&&document.activeElement?.closest('.rg-editor,.rg-membership');
   if(revealResearch||!editing&&!researchGraph.isVirtual())details(n);
   $('experiment-graph').closest('.center').classList.add('rg-center');
   // The older relation graph couples each visual column to a fixed node kind.
   // Its read-only projection retains its Task→Eval edges; the directory adds
   // the actual scope level without rewriting either research or physical IDs.
   const graphNodes=new Map([...nodes].filter(([,x])=>x.kind!=='evaluation_lane').map(([id,x])=>[
     id,{...x,parent:nodes.get(x.parent)?.kind==='evaluation_lane'?nodes.get(x.parent).parent:x.parent,
       children:x.children.flatMap(k=>nodes.get(k)?.kind==='evaluation_lane'?nodes.get(k).children:[k])}]));
   const graphSelection=n?.kind==='evaluation_lane'?n.parent:selected;
   researchGraph.update({nodes:graphNodes,scope,selected:graphSelection,benchmark,experimentKind,catalogSettled},{revealReal:revealResearch});revealResearch=false;
 }else {
   const focus=$('content').contains(document.activeElement)?document.activeElement?.dataset?.node:null;
   $('content').innerHTML=recordView(n);
   if(focus)[...$('content').querySelectorAll('[data-node]')].find(e=>e.dataset.node===focus)?.focus({preventScroll:true});
   details(n);
 }
 checkpointNotice(n);$('undo-checkpoint').hidden=!checkpointUndo;
}
function setMobileDirectory(open){
 const mobile=window.matchMedia('(max-width: 760px)').matches;
 $('experiment-workspace').dataset.mobileDirectory=String(Boolean(open));
 $('mobile-directory').setAttribute('aria-expanded',String(Boolean(open)));
 $('mobile-directory').textContent=open?'返回内容':'实验导航';
 if(mobile&&open)$('directory-mode').querySelector('[aria-pressed="true"],button')?.focus({preventScroll:true});
}
function loadRelated(n,options={}){
 const byLink=n?.provisionalOwner?nodes.get(n.provisionalOwner):null;
 const tr=getTrain(n)||byLink;
 if(tr)return loadCheckpoints(tr,options);
 if(!requestedSelection)return;
 try{
   const key=JSON.parse(requestedSelection);
   if(key[0]==='checkpoint'&&nodes.get(key[1])?.kind==='train')return loadCheckpoints(nodes.get(key[1]),options);
 }catch{}
}
function choose(id){
 id=resolvedNodeId(id)||id;
 const n=nodes.get(id);
 if(!n||!scope(id)||mutationBusy)return;
 comparisonOverview=false;invalidateDeletion();selected=id;requestedSelection=null;revealResearch=true;
 ancestors(n).forEach(x=>expanded.add(x.id));
 saveSelection();status('');setMobileDirectory(false);render();
 if(window.matchMedia('(max-width: 760px)').matches){$('title').focus({preventScroll:true});window.scrollTo({top:0});}
 void loadRelated(n);
}
async function loadCheckpoints(n,{force=false}={}){if(detailRequests.has(n.id))return detailRequests.get(n.id);if(!force&&checkpointByTraining.has(n.id)&&!checkpointErrors.has(n.id)&&Date.now()-(detailLoadedAt.get(n.id)||0)<45000)return;const generation=detailVersions.get(n.id)||0,identity=trainingIdentity(n);const stillCurrent=()=>generation===(detailVersions.get(n.id)||0)&&nodes.has(n.id)&&identity===trainingIdentity(nodes.get(n.id));const promise=(async()=>{try{const executions=n.executions||[n.raw];
 const parts=await Promise.all(executions.map(async j=>{
   const d=await api('/api/training/detail?'+new URLSearchParams({device:n.device,run:j.run||n.run,...(n.benchmark==='b1k'?{arm:n.arm}:{benchmark:'b1k2026'})}),60000);
   if(!Array.isArray(d.checkpoints)&&!Object.hasOwn(d,'checkpoint_index'))throw Error('权重列表响应不完整，请重新读取。');
   const idx=d.checkpoint_index;
   const published=Array.isArray(d.checkpoints)?d.checkpoints.filter(c=>c&&typeof c.path==='string'):n.benchmark==='b1k2026'?(idx?.complete===true&&idx.run_id===(j.training_run_id||j.run)&&typeof idx.checkpoint==='string'?[{path:idx.checkpoint,step:idx.optimizer_step,sha:idx.checkpoint_sha256,tasks:idx.tasks,language_mode:idx.language_mode,benchmark:'b1k2026'}]:[]):[];
   const historical=idx?.checkpoint;
   const archivedStep=typeof historical==='string'?/(?:^|\/)step(\d+)\/checkpoint$/.exec(historical):null;
   const archive=n.benchmark==='b1k2026'&&idx?.benchmark==='b1k2026'&&idx.complete===true&&
     typeof idx.checkpoint_sha256==='string'&&/^[a-f0-9]{64}$/.test(idx.checkpoint_sha256)&&
     archivedStep&&Number(archivedStep[1])===idx.optimizer_step&&idx.optimizer_step>0&&
     (idx.run_id===j.run||typeof j.training_run_id==='string'&&idx.run_id===j.training_run_id)&&
     executionForPath({executions:[j]},historical)&&!published.some(c=>c.path===historical)?
     {path:historical,step:idx.optimizer_step,sha:idx.checkpoint_sha256,execution_run:j.run||n.run,recordedOnly:true}:null;
   return {d,archive,checkpoints:published.map(c=>({...c,execution_run:j.run||n.run,execution_can_delete:d.job?.can_delete_checkpoint}))};
 }));
 if(!stillCurrent())return;
 const d=parts.at(-1).d,checkpoints=[...new Map(parts.flatMap(x=>x.checkpoints).map(c=>[c.path,c])).values()];
 const nextDetail={...d,lineageArchives:parts.flatMap(x=>x.archive?[x.archive]:[]),metrics:parts.flatMap(x=>(x.d.metrics||[]).filter(m=>finite(m.step)&&finite(m.loss)).map(m=>({step:m.step,loss:m.loss})))};
 const changed=checkpointErrors.has(n.id)||JSON.stringify(detailCache.get(n.id))!==JSON.stringify(nextDetail)||JSON.stringify(checkpointByTraining.get(n.id))!==JSON.stringify(checkpoints);
 detailCache.set(n.id,nextDetail);checkpointErrors.delete(n.id);detailLoadedAt.set(n.id,Date.now());checkpointByTraining.set(n.id,checkpoints);
 if(changed){
   const before=nodes.get(selected),waiting=before?.provisionalOwner===n.id;
   if(waiting)requestedSelection=selected;
   rebuild();
   if(workspaceSection==='experiment')render();
 }
 if(workspaceSection==='experiment'&&scope(n.id))checkpointNotice(nodes.get(selected));
 }catch(e){if(!stillCurrent())return;checkpointErrors.set(n.id,e.message);if(workspaceSection==='experiment'&&(getTrain(nodes.get(selected))?.id===n.id||nodes.get(selected)?.provisionalOwner===n.id)&&scope(n.id)){checkpointNotice(nodes.get(selected));if(!graphActive()||!researchGraph?.isVirtual()){details(nodes.get(selected));if(graphActive())researchGraph?.redrawDetail();}}}})();detailRequests.set(n.id,promise);checkpointNotice(nodes.get(selected));try{await promise;}finally{if(detailRequests.get(n.id)===promise)detailRequests.delete(n.id);}}
function catalogSignature(){return JSON.stringify({nativeCatalogRead,...cache,train:[...cache.train].sort((a,b)=>JSON.stringify([a.device,a.job.benchmark,a.job.run,a.job.arm]).localeCompare(JSON.stringify([b.device,b.job.benchmark,b.job.run,b.job.arm])))});}
async function refresh({automatic=false}={}){if(workspaceSection!=='experiment'||refreshing||mutationBusy||(automatic&&(document.hidden||$('delete-dialog').open)))return;invalidateDeletion();refreshing=true;$('refresh').disabled=true;void readLegacyBenchmarkJobs();const errors=[],optionalErrors=[];
 const requestedScope=benchmark,previousCache=automatic?catalogSignature():null,previousActive=getTrain(nodes.get(selected)),previousIdentity=trainingIdentity(previousActive);
 const readArchiveRevision=archiveRevision;
 const sources=[['a100','/api/training/jobs?device=a100'],['a100_2026','/api/training/jobs?device=a100&benchmark=b1k2026'],['a6000','/api/training/jobs?device=a6000'],['local','/api/training/jobs?device=local&benchmark=b1k2026'],['results','/api/results?view=summary'],['native','/api/launch/jobs?benchmark=b1k2026&view=catalog'],['launch','/api/launch/jobs?benchmark=b1k'],['libero','/api/benchmarks/jobs'],['experiments','/api/agent-experiments?view=catalog'],['engineering','/api/engineering-catalog']].filter(([key])=>requestedScope==='all'||(requestedScope==='b1k2026'?['a100_2026','local','native','engineering']:requestedScope==='b1k'?['a100','a6000','results','launch','experiments']:requestedScope==='libero'?['libero']:[]).includes(key));
 try{await Promise.all(sources.map(async ([key,url])=>{try{const d=await api(url,key==='a6000'?5000:18000);if(key==='a100'||key==='a100_2026'||key==='a6000'||key==='local'){if(!Array.isArray(d.jobs))throw Error('缺少 jobs');const device=key.replace('_2026','');const wanted=key==='a100_2026'||key==='local'?'b1k2026':'b1k';cache.train=cache.train.filter(x=>!(x.device===device&&(x.job.benchmark||'b1k')===wanted)).concat(d.jobs.filter(job=>(job.benchmark||'b1k')===wanted).map(job=>({device,job})));}else{const rows=key==='results'?d.runs:key==='experiments'?d.experiments:d.jobs;if(!Array.isArray(rows))throw Error('记录格式错误');if(key==='native'&&readArchiveRevision!==archiveRevision)return;cache[key]=rows;if(key==='native'){nativeCatalogRead=true;if(Array.isArray(d.evaluation_coverage))cache.evaluationCoverage=d.evaluation_coverage;}}}catch(e){if(key==='native')nativeCatalogRead=false;(key==='a6000'?optionalErrors:errors).push(key+'：'+e.message);}}));
 if(requestedScope!==benchmark)return;
 catalogSettled=true;
 const changed=!automatic||first||previousCache!==catalogSignature();
 if(changed){rebuild();if(workspaceSection==='experiment')render();}
 if(workspaceSection!=='experiment')return;
 const selectedBefore=nodes.get(selected);
 await loadRelated(selectedBefore);
 const unresolved=[...nodes.values()].filter(n=>n.kind==='train'&&n.benchmark==='b1k2026'&&!n.engineering&&!checkpointByTraining.has(n.id)&&!detailRequests.has(n.id)&&!checkpointErrors.has(n.id));
 for(let i=0;i<unresolved.length&&workspaceSection==='experiment';i+=3)await Promise.all(unresolved.slice(i,i+3).map(n=>loadCheckpoints(n)));
 const active=getTrain(nodes.get(selected));if(workspaceSection==='experiment'&&active&&active.id!==getTrain(selectedBefore)?.id){
   const terminal=['complete','completed','failed','paused','cancelled','stopped'].includes(active.raw?.state||active.raw?.status);
   const activeChanged=previousActive?.id!==active.id||previousIdentity!==trainingIdentity(active);
   if(!automatic||!terminal||activeChanged||checkpointErrors.has(active.id)||Date.now()-(detailLoadedAt.get(active.id)||0)>=120000)void loadCheckpoints(active,{force:!automatic||activeChanged});
 }
 $('source-state').textContent=errors.length?'部分来源不可查 · '+errors.length+' 项':'已同步 · '+new Date().toLocaleTimeString();$('source-state').title=[...errors,...optionalErrors.map(x=>'可选设备 · '+x)].join('；');
 }finally{$('refresh').disabled=false;refreshing=false;if(requestedScope!==benchmark)void refresh();}}
async function post(path,body){const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),data=await response.json();if(!response.ok||data.error)throw Error(data.error||'操作失败');return data;}
async function changeDisplayArchive(n,operation) {
 if(hierarchy?.manualArchiveAction(n)!==operation || mutationBusy)return;
 const id=n.raw.id;
 mutationBusy=true;
 try{
   const receipt=await post('/api/workbench/evaluation-display-archive',{
     operation,job_ids:[id],...(operation==='archive'?{reason:'工作台手动归档，仅影响展示。'}:{})});
   const blocked=receipt.skipped?.[id];
   if(blocked)throw Error('未更改展示归档：'+({active:'评估仍活跃',ambiguous:'登记身份不唯一',
     unverified:'终态未核验',not_registered:'作业未登记'}[blocked]||blocked));
   const entry=receipt.entries[id];
   archiveRevision++;
   cache.native=cache.native.map(r=>r.id===id?{...r,display_archived:!!entry,display_archive_reason:entry?.reason??null}:r);
   mutationBusy=false;
   rebuild();
   // Refresh only this directory, never navigate/reload a result, iframe or media source.
   if(workspaceSection==='experiment'){
     const media=[...document.querySelectorAll('#content video,#inspector video')].find(v=>!v.paused&&!v.ended);
     if(media){drawTree();media.addEventListener('pause',()=>{if(workspaceSection==='experiment')render();},{once:true});}
     else render();
     status(entry?'已移入展示归档，原始记录未变。':'已取消手动归档，原始分类未变。');
   }
 }catch(e){status(e.message,true);}
 finally{mutationBusy=false;}
}
function invalidateDeletion(){deletion=null;if($('delete-dialog').open)$('delete-dialog').close();}
function download(text,name,type){const url=URL.createObjectURL(new Blob([text],{type})),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function deleteMode(){
 const weight=deletion?.kind==='checkpoint',cascade=weight&&$('delete-children').checked;
 $('delete-permanent').disabled=cascade;if(cascade)$('delete-permanent').checked=true;
 $('delete-confirm').textContent=weight?cascade?'永久删除权重及下级评估':$('delete-permanent').checked?'永久删除此权重':'移入回收目录':'永久删除此评估';
}
async function previewDelete(){
 const target=deletion;if(!target||mutationBusy)return;
 const generation=(target.generation||0)+1;target.generation=generation;target.ready=false;
 const cascade=target.kind==='checkpoint'&&$('delete-children').checked;
 delete target.request.expected_checkpoint;delete target.request.expected_subtree;
 delete target.request.include_evaluations;delete target.request.permanent;
 if(cascade)Object.assign(target.request,{include_evaluations:true,permanent:true});
 $('delete-confirm').disabled=true;$('delete-error').textContent='';$('delete-warning').textContent='正在核对删除范围和使用情况…';$('delete-targets').innerHTML='';deleteMode();
 try{
   const preview=target.kind==='eval'&&target.benchmark==='b1k'?null:await post(target.endpoint,{...target.request,preview:true});
   if(deletion!==target||target.generation!==generation||selected!==target.id||benchmark!==target.scope)return;
   if(target.kind==='checkpoint'){
     if(!preview?.expected_checkpoint)throw Error('未能确认权重，请重新读取后重试。');
     target.request.expected_checkpoint=preview.expected_checkpoint;
     if(cascade){
       if(preview.include_evaluations!==true||!preview.expected_subtree||!Array.isArray(preview.evaluations))throw Error('当前服务尚未加载合并删除功能。可以取消勾选，先单独管理权重和评估。');
       target.request.expected_subtree=preview.expected_subtree;
       preview.evaluations.sort((a,b)=>a.folder.localeCompare(b.folder,undefined,{numeric:true}));
       $('delete-targets').innerHTML='<b>将删除 1 份权重、'+preview.evaluations.length+' 次评估：</b><ul><li>'+esc(target.title)+'</li>'+preview.evaluations.map(row=>'<li>'+esc(display.directory(row).at(-1).label+' · '+(taskName(row.task)||'任务未记录'))+'</li>').join('')+'</ul>';
     }
   }else if(target.benchmark==='b1k2026'){
     if(!preview?.expected_output||!preview?.expected_cleanup_digest)throw Error('未能核对评估目录，请重新预览。');
     Object.assign(target.request,{expected_output:preview.expected_output,expected_cleanup_digest:preview.expected_cleanup_digest});
   }
   $('delete-warning').textContent=target.kind==='checkpoint'?cascade?'这份权重及上面列出的评估结果、录像、记录将永久删除，无法恢复。其他训练和权重不受影响。':((preview.warning||'')+' 仅处理所选权重，下级评估保留。默认移入回收目录，可撤销；永久删除无法恢复。'):'这一次评估的成绩、录像和备注将永久删除，无法恢复。权重不受影响。';
   target.ready=true;$('delete-confirm').disabled=false;
 }catch(e){if(deletion===target&&target.generation===generation){$('delete-warning').textContent='';$('delete-error').textContent=e.message;}}
}
async function openDelete(n){
 if(mutationBusy||refreshing||deleteReason(n))return;
 invalidateDeletion();const tr=getTrain(n),adapter=window.workbenchBenchmarks?.get(n.benchmark)?.results;
 const target={id:n.id,parent:n.parent,scope:benchmark,kind:n.kind,benchmark:n.benchmark,title:n.title,
   endpoint:n.kind==='checkpoint'?'/api/training/checkpoint-delete':'/api/launch/delete',
   request:n.kind==='checkpoint'?{device:tr.device,benchmark:n.benchmark,run:executionRun(n),arm:tr.arm,checkpoint:n.path}:adapter?.controlRequest?adapter.controlRequest(adapter.normalize(n.raw)):{run:n.folder}};
 deletion=target;$('delete-title').textContent=n.kind==='checkpoint'?'删除权重':'删除评估';$('delete-name').textContent=ancestors(n).map(x=>x.title).join(' / ');$('delete-path').textContent=n.path||n.folder;
 $('delete-mode').hidden=n.kind!=='checkpoint';$('delete-permanent').checked=false;$('delete-permanent').disabled=false;$('delete-close').disabled=false;
 const canCascade=n.kind==='checkpoint'&&n.benchmark==='b1k2026';
 $('delete-children-option').hidden=!canCascade;$('delete-children').checked=canCascade&&n.children.length>0;
 $('delete-path-details').open=false;$('delete-dialog').showModal();await previewDelete();
}
async function confirmDelete(event){
 event.preventDefault();const target=deletion,n=nodes.get(selected);
 if(!target?.ready||mutationBusy||refreshing||target.id!==selected||target.scope!==benchmark||!n||deleteReason(n))return;
 mutationBusy=true;for(const id of ['delete-confirm','delete-close','delete-permanent','delete-children','benchmark-choice','refresh'])$(id).disabled=true;
 $('delete-error').textContent='';
 try{
   const request=target.kind==='eval'&&target.benchmark==='b1k'?target.request:{...target.request,confirm:true,...(target.kind==='checkpoint'?{permanent:$('delete-permanent').checked}:{})};
   const result=await post(target.endpoint,request);
   checkpointUndo=result.status==='trashed'?{...result,...target.request}:checkpointUndo;
   $('operation-result').textContent=(result.message||(result.status==='trashed'?'权重已移入回收目录（仍占磁盘），可撤销。':'已永久删除所选权重。'))+(result.failure?' '+result.failure:'');
   if(target.kind==='checkpoint'){const owner=getTrain(n);if(owner)invalidateTrainingDetails(owner.id);}
   selected=target.parent;invalidateDeletion();mutationBusy=false;await refresh();saveSelection();
 }catch(e){$('delete-error').textContent=e.message+'；操作结果不明时先刷新核对，勿重复提交。';target.ready=false;}
 finally{mutationBusy=false;for(const id of ['delete-close','delete-permanent','delete-children','benchmark-choice','refresh'])$(id).disabled=false;$('delete-confirm').disabled=!deletion?.ready;details(nodes.get(selected));researchGraph?.redrawDetail();$('undo-checkpoint').hidden=!checkpointUndo;}
}
async function undoCheckpoint(){const target=checkpointUndo;if(!target||mutationBusy)return;mutationBusy=true;$('undo-checkpoint').disabled=true;
 try{await post('/api/registry/storage',{action:'restore',host:({a100:'A100',a6000:'A6000',local:'4090'})[target.device],path:target.checkpoint,token:target.token});checkpointUndo=null;for(const n of nodes.values())if(n.kind==='train'&&n.device===target.device)invalidateTrainingDetails(n.id);$('operation-result').textContent='已恢复权重：'+target.checkpoint;mutationBusy=false;await refresh();}
 catch(e){$('operation-result').textContent='恢复失败：'+e.message;}finally{mutationBusy=false;$('undo-checkpoint').disabled=false;$('undo-checkpoint').hidden=!checkpointUndo;}}
$('open-device-dialog').onclick=()=>{$('device-dialog').showModal();void window.workbenchShell.devices.refresh();};$('close-device-dialog').onclick=()=>$('device-dialog').close();
$('nav').onclick=e=>{const b=e.target.closest('[data-page]');if(b&&b.dataset.page!=='experiment')navigate(b.dataset.page);};
$('benchmark-choice').onchange=e=>{invalidateDeletion();benchmark=e.target.value;catalogSettled=false;requestedSelection=null;revealResearch=true;if(directoryMode==='comparison'){comparisonGroup=null;comparisonOverview=false;void readComparisons(true);}if(selected&&!scope(selected))selected=null;rebuild();if(selected)ancestors(nodes.get(selected)).forEach(x=>expanded.add(x.id));saveSelection();render();void refresh();};
$('tree').onclick=e=>{if(directoryMode==='comparison'){comparisonClick(e);return;}const exp=e.target.closest('[data-expand]');if(exp){const id=exp.dataset.expand,n=nodes.get(id);if(expanded.has(id))expanded.delete(id);else{expanded.add(id);if(n?.kind==='train')void loadCheckpoints(n);}drawTree();return;}const b=e.target.closest('[data-node]');if(!b)return;
 const id=resolvedNodeId(b.dataset.node)||b.dataset.node;
 if(!nodes.has(id)||!scope(id)||mutationBusy)return;
 directoryMode='physical';experimentRoute.searchParams.delete('view');choose(id);
};
$('content').onclick=e=>{
 const back=e.target.closest('[data-return-directory]');if(back){requestedSelection=null;directoryMode='graph';revealResearch=true;saveSelection();render();return;}
 const action=e.target.closest('[data-main-action]');
 if(action&&!mutationBusy){const n=nodes.get(selected);if(n?.kind==='eval')openEvalRecord(n,action.dataset.mainAction);return;}
 const b=e.target.closest('[data-node]');if(b)choose(b.dataset.node);
};
$('mobile-directory').onclick=()=>setMobileDirectory($('experiment-workspace').dataset.mobileDirectory!=='true');
$('experiment-search').oninput=e=>{directorySearch=e.target.value.trim().slice(0,120);drawTree();};
$('experiment-search').addEventListener('keydown',e=>{if(e.key==='Escape'&&e.target.value){e.target.value='';directorySearch='';drawTree();}});
$('train-overview').onclick=e=>{const b=e.target.closest('[data-node]');if(b)choose(b.dataset.node);};
$('experiment-kind').onclick=e=>{const b=e.target.closest('[data-experiment-kind]');if(!b||mutationBusy||$('delete-dialog').open||b.dataset.experimentKind===experimentKind)return;invalidateDeletion();requestedSelection=null;experimentKind=b.dataset.experimentKind;if(directoryMode==='comparison'&&!comparisonGroups().some(g=>g.id===comparisonGroup)){comparisonGroup=null;comparisonOverview=false;void readComparisons(true);}if(selected&&!scope(selected))selected=null;rebuild();revealResearch=true;if(selected)ancestors(nodes.get(selected)).forEach(n=>expanded.add(n.id));saveSelection();render();};
$('engineering').onchange=e=>{invalidateDeletion();includeEngineering=e.target.checked;if(selected&&!scope(selected)){selected=null;rebuild();revealResearch=true;}render();};
$('directory-mode').onclick=e=>{
 const b=e.target.closest('[data-directory-mode]');if(!b||mutationBusy||comparisonSaving||$('delete-dialog').open)return;
 const next=b.dataset.directoryMode;
 if(directoryMode===next&&!requestedSelection){if(next==='graph')setMobileDirectory(false);return;}
 invalidateDeletion();requestedSelection=null;directoryMode=next;
 rememberExperiment(true);
 if(directoryMode==='comparison'){comparisonOverview=!!comparisonGroup;setMobileDirectory(false);render();void readComparisons(true);return;}
 comparisonOverview=false;revealResearch=true;setMobileDirectory(false);render();
 if(window.matchMedia('(max-width: 760px)').matches)$('title').focus({preventScroll:true});
};
$('comparison-content').onclick=comparisonClick;
$('collapse').onclick=()=>{if(directoryMode==='comparison')comparisonExpanded.clear();else expanded.clear();drawTree();};$('refresh').onclick=()=>void refresh();
$('delete-close').onclick=invalidateDeletion;$('delete-dialog').onclose=()=>{if(!$('delete-dialog').open)deletion=null;};$('delete-dialog').oncancel=e=>{if(mutationBusy)e.preventDefault();else deletion=null;};$('delete-permanent').onchange=deleteMode;$('delete-children').onchange=()=>{deleteMode();void previewDelete();};$('delete-form').onsubmit=e=>void confirmDelete(e);$('undo-checkpoint').onclick=()=>void undoCheckpoint();
$('inspector').onclick=async e=>{
 const paperLink=e.target.closest('[data-paper-evidence-paper-link]');
 if(paperLink&&e.button===0&&!e.ctrlKey&&!e.metaKey&&!e.shiftKey&&!e.altKey&&!mutationBusy){
   try{
     const dest=new URL(paperLink.href,location.origin);
     if(dest.origin===location.origin&&dest.pathname==='/workbench'&&dest.searchParams.get('section')==='paper'&&dest.searchParams.has('revision')&&dest.hash){
       e.preventDefault();paperRoute=workspaceUrl(dest.href,'paper');workspaceLinks();openWorkspace('paper');return;
     }
   }catch{}
 }
 const button=e.target.closest('[data-action]'),a=button?.dataset.action,n=nodes.get(selected);
 if(!a||!n||button.disabled||mutationBusy||comparisonOverview&&directoryMode==='comparison'||graphActive()&&researchGraph?.isVirtual())return;const tr=getTrain(n),w=getWeight(n);
 if(a==='display-archive'||a==='display-unarchive'){await changeDisplayArchive(n,a.slice('display-'.length));return;}
 if(a==='legacy-benchmark'&&n.legacyBenchmark&&legacyBenchmarkRun.test(n.run)){location.assign('/api/benchmarks/detail?'+new URLSearchParams({run:n.run}));return;}
 if(a==='eng-report'){try{const d=await api('/api/engineering-catalog?'+new URLSearchParams({report:n.engEntry.eng_id}));download(d.report,n.engEntry.eng_id+'_report.md','text/markdown;charset=utf-8');}catch(e){status(e.message,true);}return;}
 if(a==='eng-related'){const target=[...nodes.values()].find(x=>x.kind==='train'&&!x.engineering&&x.run===n.engEntry?.target_train_id);if(target){experimentKind='all';const id=target.id;rebuild();choose(id);}else status('关联正式训练暂未读取',true);return;}
 if(a==='delete'){void openDelete(n);return;}
 if(a==='expand'){expanded.add(n.id);drawTree();return;}
 if(a==='reload'&&tr){await loadCheckpoints(tr,{force:true});return;}
 if(a==='export'){try{const data=await evaluationSource(n);download(JSON.stringify(data,null,2),(n.run||'evaluation').replace(/[^a-z0-9_.-]/gi,'_')+'.json','application/json');}catch(error){status(error.message,true);}return;}
 if(a==='report'){download(detailCache.get(tr.id).analysis_report.text,(tr.activeRun||tr.run)+'__training_report.md','text/markdown;charset=utf-8');return;}
 if(a==='evidence'){location.assign('/api/training/evidence?'+new URLSearchParams({device:tr.device,benchmark:tr.benchmark,run:executionRun(n),arm:tr.arm||''}));return;}
 if(a==='copy'){try{await navigator.clipboard.writeText(n.path||n.folder||n.run);status('已复制路径 / 身份');}catch{status('无法访问剪贴板，请从节点详情复制。',true);}return;}
 if(a==='document'){location.assign('/ai?'+new URLSearchParams({experiment:n.experiment,benchmark:currentBenchmark(n)}));return;}
 if(a==='training'&&tr)navigate('training',{type:'train',benchmark:tr.benchmark,device:tr.device,run:executionRun(n),arm:tr.arm},tr);
 if(a==='evaluate'&&tr&&w)navigate('launch',{type:'checkpoint',benchmark:n.benchmark,device:tr.device,run:executionRun(n),arm:tr.arm,path:w.path,checkpoint_sha256:w.raw?.sha,tasks:w.raw?.tasks,language_mode:w.raw?.language_mode},tr);
 if(a==='result'||a==='launch')openEvalRecord(n,a);
 if(a==='weights')navigate('registry',{type:'resource',benchmark:n.benchmark,path:n.path},n);
 if(a==='new-training')navigate('training',{type:'new',page:'training',benchmark:currentBenchmark(n)},n);
};
window.addEventListener('checkpoint-notes-updated',()=>{if(researchGraph)render();});
setupWorkspaces();if(workspaceSection==='experiment'&&directoryMode==='comparison')void readComparisons();void refresh();setInterval(()=>{if(workspaceSection!=='experiment')return;void refresh({automatic:true});if(directoryMode==='comparison'&&!document.hidden&&!$('comparison-content').contains(document.activeElement))void readComparisons();},45000);
document.addEventListener('visibilitychange',()=>{if(!document.hidden)void refresh({automatic:true});});
})();
