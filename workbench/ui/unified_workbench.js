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
   for(const key of section==='paper'?['paper','revision','mode','baseline']:['benchmark','node','view']){
     if(source.searchParams.has(key))route.searchParams.set(key,source.searchParams.get(key));
   }
   if(section==='paper')route.hash=source.hash;
 }catch{}
 return route;
}
let experimentRoute=workspaceUrl(fromPaper?history.state?.workbenchExperiment:location.href,'experiment');
let paperRoute=workspaceUrl(fromPaper?location.href:history.state?.workbenchPaper,'paper');
let params=experimentRoute.searchParams, workspaceSection=null;
let benchmark=Object.hasOwn(benchmarks,params.get('benchmark'))?params.get('benchmark'):'all';
let selected=params.get('node'),expanded=new Set(),nodes=new Map(),roots=[],refreshing=false,first=true,includeEngineering=false,experimentKind='all';
let cache={train:[],results:[],native:[],libero:[],experiments:[],launch:[],engineering:[],evaluationCoverage:[]};
const detailCache=new Map(),detailRequests=new Map(),checkpointByTraining=new Map();
const detailLoadedAt=new Map(),detailVersions=new Map();
function invalidateTrainingDetails(id){detailVersions.set(id,(detailVersions.get(id)||0)+1);detailRequests.delete(id);detailLoadedAt.delete(id);detailCache.delete(id);checkpointByTraining.delete(id);checkpointErrors.delete(id);}
function trainingIdentity(n){return JSON.stringify((n?.executions||[n?.raw]).map(j=>[j?.run,j?.state||j?.status,j?.step,j?.validation_revision,j?.checkpoint_interval]));}
const checkpointNoteEditor=document.createElement('div');checkpointNoteEditor.id='experiment-checkpoint-note';
const checkpointErrors=new Map();
let deletion=null,mutationBusy=false,checkpointUndo=null;
let graphFocus=null,graphObserver=null,wireFrame=0;
let researchGraph=null, revealResearch=false;
let directoryMode='physical',comparisonGroup=null,comparisonOverview=false,comparisonData=null,comparisonError='',comparisonReading=false,comparisonReadAt=0;
const comparisonExpanded=new Set();
let comparisonBatches=[],comparisonBatchError='',comparisonSaving=false;

const nodeTypes={family:'版本系列',version:'小版本',train:'训练',checkpoint:'权重',task:'任务',eval:'评估',group:'分组',document:'文档',research:'科研实验',engineering:'工程实验',engineering_run:'工程记录'};
const display=window.workbenchBenchmarks.display;
const pathValue=v=>typeof v==='string'?v:typeof v?.path==='string'?v.path:typeof v?.checkpoint==='string'?v.checkpoint:typeof v?.directory==='string'?v.directory:null;
function status(msg,error=false){$('message').className='notice'+(error?' error':'');$('message').textContent=msg||'';}
async function api(path,timeout=18000){const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),timeout);try{const r=await fetch(path,{cache:'no-store',signal:controller.signal});const d=await r.json();if(!r.ok||d.error)throw Error(d.error||('HTTP '+r.status));return d;}catch(e){if(e.name==='AbortError')throw Error('读取超时，请检查设备连接后重试；不代表权重损坏。');if(e.name==='TypeError')throw Error('工作台连接中断，请检查网络后重试；尚不能判断权重是否可读。');if(e.name==='SyntaxError')throw Error('返回的记录不完整，请重新读取；尚不能判断权重是否可读。');throw e;}finally{clearTimeout(timer);}}
function add(n,parent){if(nodes.has(n.id))return nodes.get(n.id);n.children=[];n.parent=parent?.id||null;nodes.set(n.id,n);if(parent)parent.children.push(n.id);else roots.push(n.id);return n;}
function versionNode(v){const family=v.match(/^V\d+/)?.[0];const parent=family?add({id:jsonKey('family',family),kind:'family',title:family}):null;return add({id:jsonKey('version',v),kind:'version',title:v,version:v},parent);}
function weightNode(parent,path,meta){return add({id:jsonKey('checkpoint',parent.id,path),kind:'checkpoint',title:meta.step!=null?display.directoryLabel('step',meta.step):meta.title||String(path).split('/').filter(Boolean).pop()||'权重',path,version:parent.version,benchmark:meta.benchmark||parent.benchmark,device:parent.device,train:parent.kind==='train'?parent.id:null,raw:meta,official:meta.official===true},parent);}
function ordinal(n){
 if(n.kind==='train'&&Number.isInteger(n.continuation?.experiment_training_number))return n.continuation.experiment_training_number;
 const r=n.raw||{};
 if(n.kind==='eval'&&Object.hasOwn(r,'evaluation_number'))return Number.isInteger(r.evaluation_number)&&r.evaluation_number>0?r.evaluation_number:null;
 const pattern=n.kind==='train'?/(?:^|__|\/)train(\d+)(?=__|\/|$)/i:/(?:^|\/)eval(\d+)(?=\/|$)/i;
 const match=[n.run,n.folder,r.folder,r.output,r.artifact_path].filter(x=>typeof x==='string').map(x=>x.match(pattern)).find(Boolean);
 const value=match?Number(match[1]):Number(n.kind==='train'?(r.formal_training_number??r.train_number):(r.evaluation_number??r.eval_number));
 return Number.isInteger(value)&&value>0?value:null;
}
function compareNodes(a,b){const order=['research','engineering','family','version','train','engineering_run','checkpoint','task','eval','group','document'];return order.indexOf(a.kind)-order.indexOf(b.kind)||(a.kind==='checkpoint'?(Number(a.raw.step??Infinity)-Number(b.raw.step??Infinity)):(ordinal(a)??Infinity)-(ordinal(b)??Infinity))||a.title.localeCompare(b.title,undefined,{numeric:true})||a.id.localeCompare(b.id);}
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
function nativeCheckpointOwner(candidates,path,sha){
 if(typeof sha!=='string'||! /^[a-f0-9]{64}$/.test(sha))return null;
 const exact=candidates.filter(n=>(checkpointByTraining.get(n.id)||[]).some(c=>c.path===path&&(c.sha||c.checkpoint_sha256)===sha));
 return exact.length===1?exact[0]:null;
}
function evaluationPresentation(n){
 const r=n.raw||{},adapter=window.workbenchBenchmarks?.get(n.benchmark)?.results,record=adapter?.normalize?adapter.normalize(n.benchmark==='libero'?{job:r}:r):r;
 const stage=r.stage_protocol==='diagnostic-stage-v1'||r.stage_summary?.protocol==='diagnostic-stage-v1'||Boolean(record._stage_summary);
 const d=r.stage_summary||record._stage_summary||{},state=r.state||r.status||record.status;
 const count=r.valid_episodes??(stage?d.recorded_units:record.completed_episodes??r.completed_episodes??r.recorded_episodes);
 const total=r.planned_episodes??(stage?d.planned_units:r.requested_episodes??r.rollouts??(n.benchmark==='b1k'?record.requested_episodes:undefined));
 const known=Number.isFinite(count)&&Number.isFinite(total)&&total>0;
 const incomplete=known?count<total:!['complete','completed'].includes(state);
 const entries=Array.isArray(d.stages)?d.stages:[];
 const names=entries.map(x=>typeof x==='string'?x:x.label||x.name||x.stage_id).filter(Boolean);
 const ids=r.stage_plan?.selection?.stage_ids||r.stage_selection?.stage_ids||[];
 const stageLabels={open_microwave:'开微波炉门',open_door:'开门',grasp_bag:'抓袋',grasp_popcorn_bag:'抓袋',close_door:'关门',turn_on_microwave:'开机'};
 const title=r.evaluation_purpose||(stage?'阶段 · '+((names.length?names:Array.isArray(ids)?ids:[]).map(x=>stageLabels[x]||x).join(' / ')||'阶段诊断'):'完整任务');
 const units=Array.isArray(d.units)?d.units:[];
 const validMetrics=Array.isArray(r.native_metrics)?r.native_metrics.filter(m=>m.valid===true&&typeof m.success==='boolean'):[];
 const success=stage?(units.length&&units.every(u=>Number.isInteger(u.success)&&u.success>=0&&Number.isInteger(u.valid)&&u.success<=u.valid)&&units.reduce((a,u)=>a+u.valid,0)===count?units.reduce((a,u)=>a+u.success,0):null):(validMetrics.length&&validMetrics.length===count?validMetrics.filter(m=>m.success).length:null);
 const physical=r.physical_evaluation_name||String(n.folder||r.output||'').replace(/\/+$/,'').split('/').pop();
 const physicalId=/^eval\d+$/i.test(physical)?physical:null;
 const provisional=r.evaluation_category==='running'&&!(Number.isInteger(count)&&count>0);
 const actualState=stateLabel(state);
 const categoryStatus=({partial:'部分完成',no_valid_result:'无有效结果',engineering:'工程验证',unverified:'待核验'})[r.evaluation_category];
 const status=categoryStatus?(actualState&&actualState!==categoryStatus&&actualState!=='未记录'?categoryStatus+' / '+actualState:categoryStatus):actualState;
 return {stage,incomplete,title,count,total,success,physicalId,provisional,progress:known?count+' / '+total+' 回合':Number.isFinite(count)?count+' 回合（计划待核验）':incomplete?'未完成':'回合数待核验',budget:r.evaluation_budget_steps,status};
}
function rebuild(){
  const previous=selected;nodes=new Map();roots=[];
  const trainIds=new Map(), registered=new Map(cache.engineering.filter(e=>e.legacy_run_id).map(e=>[e.legacy_run_id,e])), represented=new Set();
  const engineeringRoot=()=>add({id:jsonKey('engineering','b1k2026'),kind:'engineering',title:'工程实验',benchmark:'b1k2026'});
  for(const row of cache.train){
    if((row.job.model_version||row.job.version)==='V_1_2')continue;
    const j=row.job,v=version(j.model_version||j.version),native=j.benchmark==='b1k2026',eng=native&&j.category==='engineering_test',entry=eng?registered.get(j.run):null,parent=eng?engineeringRoot():versionNode(v),id=entry?jsonKey('engineering_run','b1k2026',entry.eng_id):jsonKey('train',row.device,j.run,j.arm);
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
    const raw=identity(r),p={...raw,checkpoint:pathValue(raw.checkpoint)},v=version(r.version||p.version),parent=versionNode(v);
    let candidates=(trainIds.get(p.training_id)||[]).filter(n=>n.version===v&&n.benchmark==='b1k');
    if(candidates.length>1&&p.checkpoint){const byPath=candidates.filter(n=>(checkpointByTraining.get(n.id)||[]).some(c=>c.path===p.checkpoint));if(byPath.length===1)candidates=byPath;}
    let owner;
    if(candidates.length===1&&p.checkpoint)owner=weightNode(candidates[0],p.checkpoint,{step:p.checkpoint_step,benchmark:'b1k',recordedReference:true});
    else if(p.checkpoint&&p.method==='official')owner=weightNode(parent,p.checkpoint,{title:'官方权重',official:true,benchmark:'b1k'});
    else owner=add({id:jsonKey('unlinked',v,'b1k'),kind:'group',title:'未关联评估',version:v,benchmark:'b1k'},parent);
    add({id:jsonKey('eval','b1k',r._folder),kind:'eval',title:'Task '+(r.task_id??r.configuration?.task_id??'—')+' · '+(r.method||p.method||String(r._folder||'').split('/').pop()),version:v,benchmark:'b1k',folder:r._folder,raw:r,engineering:r.evaluation_mode==='fast-debug'},owner);
  }
  for(const r of cache.launch.filter(j=>j.kind!=='b1k2026_websocket'&&!cache.results.some(x=>x._folder===j.folder))){
    if(r.version==='V_1_2')continue;
    const raw=identity(r),p={...raw,checkpoint:pathValue(raw.checkpoint)},v=version(r.version||p.version),parent=versionNode(v),candidates=(trainIds.get(p.training_id)||[]).filter(n=>n.version===v&&n.benchmark==='b1k');
    const owner=candidates.length===1&&p.checkpoint?weightNode(candidates[0],p.checkpoint,{step:p.checkpoint_step,benchmark:'b1k',recordedReference:true}):add({id:jsonKey('unlinked',v,'b1k'),kind:'group',title:'未关联评估',version:v,benchmark:'b1k'},parent);
    add({id:jsonKey('job','b1k',r.id,r.device),kind:'eval',title:'Task '+(r.task_id??'—')+' · '+(r.group||'评估作业'),version:v,benchmark:'b1k',run:r.id,raw:r,pending:true},owner);
  }
  for(const r of cache.native){
    if(r.version==='V_1_2')continue;
    const raw=identity(r),p={...raw,checkpoint:pathValue(raw.checkpoint)},v=version(r.version),parent=versionNode(v);
    let owner;
    const ti=raw.training_identity, candidates=ti?.complete===true&&typeof ti.run_id==='string'?(trainIds.get(ti.run_id)||[]).filter(n=>n.benchmark==='b1k2026'&&n.version===v):[];
    const evalSha=ti?.checkpoint_sha256||r.checkpoint_sha256||raw.checkpoint_sha256;
    const training=p.checkpoint&&(!r.checkpoint_sha256||r.checkpoint_sha256===evalSha)?nativeCheckpointOwner(candidates,p.checkpoint,evalSha):null;
    if(training&&Number.isInteger(ti.optimizer_step)&&ti.optimizer_step>0)owner=weightNode(training,p.checkpoint,{step:ti.optimizer_step,benchmark:'b1k2026',sha:ti.checkpoint_sha256,execution_run:executionForPath(training,p.checkpoint)?.run,recordedReference:true});
    else if(ti?.run_id&&registered.has(ti.run_id))owner=nodes.get(jsonKey('engineering_run','b1k2026',registered.get(ti.run_id).eng_id));
    else if((r.official===true||p.method==='official')&&p.checkpoint)owner=weightNode(parent,p.checkpoint,{title:'官方 Radio 权重',official:true,benchmark:'b1k2026',sha:r.checkpoint_sha256});
    else {
      const historical=add({id:jsonKey('unlinked',v,'b1k2026'),kind:'group',title:'历史 / 权重身份待核验',version:v,benchmark:'b1k2026'},parent);
      const runLabel=String(ti?.run_id||p.checkpoint||'').match(/train(\d+)/i);
      const label=(runLabel?'Train'+runLabel[1]:'未知训练')+' · '+(evalSha?String(evalSha).slice(0,8):'无权重哈希');
      owner=add({id:jsonKey('historical-eval',historical.id,ti?.run_id||p.checkpoint,evalSha||r.id),kind:'group',title:label,version:v,benchmark:'b1k2026'},historical);
    }
    add({id:jsonKey('eval','b1k2026',r.id),kind:'eval',title:(r.task_id==='turning_on_radio'?'Radio':r.task_id||'原生评估')+' · '+({official_default:'默认指令',task_description:'任务原文'}[r.language?.mode]||'指令未记录')+(r.attempt?' · '+r.attempt:''),version:v,benchmark:'b1k2026',run:r.id,folder:r.folder,raw:r},owner);
  }
  for(const r of cache.libero.filter(j=>j.kind?.startsWith('libero'))){
    const v=version(r.config?.version||r.version),parent=versionNode(v);
    const group=add({id:jsonKey('unlinked',v,'libero'),kind:'group',title:'LIBERO · 未关联记录',version:v,benchmark:'libero'},parent);
    add({id:jsonKey('eval','libero',r.id),kind:'eval',title:r.title||r.kind,version:v,benchmark:'libero',run:r.id,raw:r,engineering:r.kind==='libero'||r.config?.max_steps>0},group);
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
      n.engineeringEvaluation=['engineering','no_valid_result'].includes(n.raw.evaluation_category);
      const owner=nodes.get(n.parent),task=display.directory(n.raw).find(x=>x.kind==='task');
      if(!task)continue;
      const group=add({id:jsonKey('task',owner.id,task.label),kind:'task',title:task.label,version:n.version,benchmark:n.benchmark},owner);
      owner.children=owner.children.filter(id=>id!==n.id);group.children.push(n.id);n.parent=group.id;
    }
  }
  // Keep diagnostic attempts addressable, but out of the normal numbered list.
  for(const n of [...nodes.values()]){
    if(n.kind!=='eval'||!n.engineeringEvaluation)continue;
    const owner=nodes.get(n.parent);
    if(!owner)continue;
    const group=add({id:jsonKey('group',owner.id,'evaluation-attempts'),kind:'group',title:'工程 / 无效尝试',benchmark:n.benchmark,version:n.version,engineeringAttempts:true},owner);
    owner.children=owner.children.filter(id=>id!==n.id);
    if(!group.children.includes(n.id))group.children.push(n.id);
    n.parent=group.id;
  }
  if(benchmark==='b1k2026'){const researchRoots=roots.filter(id=>nodes.get(id).kind!=='engineering'&&nodes.get(id).children.some(child=>{const x=nodes.get(child);return x.benchmark==='b1k2026'||descendants(x,'train').some(t=>t.benchmark==='b1k2026')||descendants(x,'eval').some(t=>t.benchmark==='b1k2026')}));if(researchRoots.length){const research=add({id:jsonKey('research','b1k2026'),kind:'research',title:'科研实验',benchmark:'b1k2026'});for(const id of researchRoots){nodes.get(id).parent=research.id;research.children.push(id);}roots=roots.filter(id=>!researchRoots.includes(id));}engineeringRoot();}
  for(const n of nodes.values())n.children.sort((a,b)=>compareNodes(nodes.get(a),nodes.get(b)));
  roots.sort((a,b)=>nodes.get(b).title.localeCompare(nodes.get(a).title,undefined,{numeric:true}));
  if(selected&&nodes.has(selected)&&scope(selected)){}else if(previous&&nodes.has(previous)&&scope(previous))selected=previous;
  else {selected=roots.filter(matchesBranch).flatMap(id=>nodes.get(id).children).find(id=>nodes.get(id).kind==='version'&&scope(id))||roots.find(matchesBranch)||null;}
  if(previous!==selected&&selected)ancestors(nodes.get(selected)).forEach(n=>expanded.add(n.id));
  if(first&&selected){
    const root=nodes.get(selected);
    if(params.get('view')==='legacy'&&!params.has('node')&&root.kind==='version'){
      const child=root.children.map(id=>nodes.get(id)).find(n=>scope(n.id)&&n.kind==='train')||root.children.map(id=>nodes.get(id)).find(n=>scope(n.id)&&n.kind==='checkpoint');
      if(child)selected=child.id;
    }
    ancestors(nodes.get(selected)).forEach(n=>expanded.add(n.id));first=false;
  }
}
function visibleSelf(n){if(n.benchmark&&benchmark!=='all'&&n.benchmark!==benchmark)return false;const eng=n.kind==='engineering'||ancestors(n).some(x=>x.kind==='engineering');if(benchmark==='b1k2026'){if(experimentKind==='research'&&eng)return false;if(experimentKind==='engineering'&&!eng)return false;return true;}return eng||includeEngineering||!n.engineering;}
function scope(id){const n=nodes.get(id);if(!n||!visibleSelf(n))return false;if(n.benchmark)return true;if(n.kind==='document')return true;return n.children.some(scope)||n.kind==='group'&&n.id==='documents';}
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
 if(selected)experimentRoute.searchParams.set('node',selected);else experimentRoute.searchParams.delete('node');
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
   const script=document.createElement('script');script.src='/paper_workspace.js?ui=1';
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
 else document.title='4090 工作台';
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
 const target=Object.hasOwn(benchmarks,q.get('benchmark'))?q.get('benchmark'):'all';
 if(benchmark===target&&(selected===requested||!requested))return;
 if(benchmark!==target&&directoryMode==='comparison'){comparisonGroup=null;comparisonOverview=false;}
 benchmark=target;params=q;selected=requested;
 rebuild();if(selected)ancestors(nodes.get(selected)).forEach(n=>expanded.add(n.id));render();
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
 $('experiment-kind').hidden=benchmark!=='b1k2026';$('experiment-kind').querySelectorAll('[data-experiment-kind]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.experimentKind===experimentKind)));$('legacy-engineering').hidden=benchmark==='b1k2026';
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
   const budget=Number.isInteger(p.budget)?p.budget+'步':null;
   return '<span class="tree-evaluation"><span class="tree-evaluation-name">'+esc(shortName+' · '+p.title)+'</span><small>'+esc([p.status,p.progress,evaluationScore(p)].filter(Boolean).join(' · '))+'</small><small>'+esc([budget,when,evalReference(n)].filter(Boolean).join(' · '))+'</small></span>';
 }
 if(n.kind==='train'&&n.benchmark==='b1k2026'){
   const purpose=trainingPurpose(n);
   const waiting=(cache.evaluationCoverage||[]).filter(x=>x.run===n.run&&!x.job_id&&x.queue_state==='waiting_checkpoint');
   const waitingText=waiting.length?'待权重：'+[...new Set(waiting.map(x=>x.step/1000+'k'))].join('、'):'';
   const label=stableTrainLabel(n);
   const progress=Number.isInteger(r.step)?r.step.toLocaleString('en-US')+'步':null;
   const when=r.started_at||r.created_at||r.start_time;
   const hashes=(checkpointByTraining.get(n.id)||[]).filter(c=>c.sha||c.checkpoint_sha256);
   const latest=hashes.sort((a,b)=>(b.step||0)-(a.step||0))[0];
   const shortSha=latest?String(latest.sha||latest.checkpoint_sha256).slice(0,8):null;
   return '<span class="tree-evaluation"><span class="tree-evaluation-name">'+esc(label+' · '+(purpose.length>42?purpose.slice(0,41)+'…':purpose))+'</span><small>'+esc([stateLabel(r.status||r.state),progress,when?String(when).slice(0,16):null,shortSha?'SHA '+shortSha:null,waitingText].filter(Boolean).join(' · '))+'</small></span>';
 }
 if(n.kind==='checkpoint'&&n.benchmark==='b1k2026'){
   const jobs=descendants(n,'eval').filter(x=>!x.engineeringEvaluation);
   const completed=jobs.filter(x=>x.raw?.evaluation_category==='complete'||(!x.raw?.evaluation_category&&['complete','completed'].includes(x.raw?.state)&&!x.evaluationPresentation?.incomplete)).length;
   const active=jobs.filter(x=>x.raw?.evaluation_category==='running'||(!x.raw?.evaluation_category&&['running','starting','queued','stopping','loading','initializing'].includes(x.raw?.state))).length;
   const tr=getTrain(n);
   const queued=(cache.evaluationCoverage||[]).filter(x=>x.run===tr?.run&&Number(x.step)===Number(r.step)&&!x.job_id&&['waiting_resources','waiting_checkpoint','waiting_previous_evaluation','queued','pending'].includes(x.queue_state)).length;
   const partial=jobs.filter(x=>x.raw?.evaluation_category==='partial').length;
   const other=Math.max(0,jobs.length-completed-active-partial);
   const engineering=descendants(n,'eval').filter(x=>x.engineeringEvaluation).length;
   const parts=[completed?completed+'项完成':null,active?active+'项评估中':null,queued?queued+'项待评':null,partial?partial+'项部分完成':null,other?other+'项待核验/其他':null].filter(Boolean);
   const full=jobs.filter(x=>!x.evaluationPresentation?.stage&&x.raw?.evaluation_category==='complete').length;
   const stages=jobs.filter(x=>x.evaluationPresentation?.stage&&x.raw?.evaluation_category==='complete').length;
   const scopeText=[full?'全任务 '+full:null,stages?'阶段 '+stages:null,engineering?'工程记录 '+engineering:null].filter(Boolean).join(' · ');
   return '<span class="tree-evaluation"><span class="tree-evaluation-name">'+esc(checkpointLabel(n))+'</span><small>'+esc(parts.join(' · ')||'尚无正式评估')+'</small>'+(scopeText?'<small>'+esc(scopeText)+'</small>':'')+'</span>';
 }
 return '<span class="tree-name">'+esc(n.title)+'</span>';
}
function pendingEvaluationRows(n){
 if(n.kind!=='checkpoint'||n.benchmark!=='b1k2026')return '';
 const tr=getTrain(n),names={'task040_1967bff4ce71':'抓袋','task040_8f4e844fcf43':'开门','task040_ffd654eaff30':'关门','task040_b57d225aa65a':'开机'};
 const states={waiting_resources:'等待资源',waiting_checkpoint:'等待权重',waiting_previous_evaluation:'等待前序评估',queued:'排队',pending:'待调度'};
 const rows=(cache.evaluationCoverage||[]).filter(x=>x.run===tr?.run&&Number(x.step)===Number(n.raw?.step)&&!x.job_id&&states[x.queue_state]);
 return rows.map(x=>'<li class="tree-pending"><span>'+esc((x.scope==='stage'?(x.stage_ids||[]).map(id=>names[id]||'阶段').join('、')||'阶段评估':'完整任务')+(x.door_condition?' · 门'+(x.door_condition==='open'?'打开':'关闭')+'干预':''))+'</span><small>'+esc([states[x.queue_state],x.requested?x.requested+'回合':null,x.budget?x.budget+'步':null].filter(Boolean).join(' · '))+'</small></li>').join('');
}
function treeHTML(ids){return '<ul>'+ids.filter(matchesBranch).map(id=>{const n=nodes.get(id),children=n.children.filter(matchesBranch),open=expanded.has(id),pending=pendingEvaluationRows(n),hasChildren=children.length||pending;return '<li><div class="tree-row kind-'+n.kind+'"><button class="toggle" data-expand="'+esc(id)+'" aria-expanded="'+open+'" aria-label="'+(open?'收起':'展开')+esc(n.title)+'" '+(!hasChildren&&n.kind!=='train'?'disabled':'')+'>'+(hasChildren||n.kind==='train'?(open?'▾':'▸'):'·')+'</button><button class="pick '+(selected===id?'active':'')+'" data-kind="'+n.kind+'" data-node="'+esc(id)+'" '+(selected===id?'aria-current="true"':'')+' title="'+esc((n.description||n.title)+' · '+nodeStatus(n))+'">'+treeRowLabel(n)+(children.length?'<span class="count">'+children.length+'</span>':'')+'</button></div>'+(open&&hasChildren?treeHTML(children)+(pending?'<ul>'+pending+'</ul>':''):'')+'</li>';}).join('')+'</ul>';}

function comparisonGroups(){return (comparisonData?.comparisons||[]).filter(g=>(benchmark==='all'||g.scope===benchmark)&&(experimentKind==='all'||benchmark!=='b1k2026'||g.kind===experimentKind));}
function comparisonBranchKey(group,id){return JSON.stringify([group,id]);}
function comparisonVisible(id){const n=nodes.get(id);return !!n&&(benchmark==='all'||!n.benchmark||n.benchmark===benchmark);}
function comparisonRecordName(id){const k=JSON.parse(id);return k[0]==='train'?k[2]:k.slice(-1)[0];}
function comparisonBatchForEval(n){const eid=n?.run||n?.raw?.id;return comparisonBatches.find(p=>Object.values(p.items||{}).some(i=>i.evaluation_id===eid));}
function comparisonTitle(n){const tr=getTrain(n),w=getWeight(n);if(n.benchmark!=='b1k2026')return n.kind==='train'?[n.version,n.title].join(' / '):[tr?.version||n.version,tr?.title,n.kind==='eval'?w?.title:null,n.title].filter(Boolean).join(' / ');return n.kind==='train'?n.version+' / '+stableTrainLabel(n)+' · '+trainingPurpose(n):n.kind==='checkpoint'?[(tr?.version||n.version),tr?stableTrainLabel(tr):null,checkpointLabel(n)].filter(Boolean).join(' / '):n.kind==='eval'?[(tr?.version||n.version),tr?stableTrainLabel(tr):null,w?checkpointLabel(w):null,evalIdentityLabel(n),n.evaluationPresentation?.title,evalReference(n)].filter(Boolean).join(' / '):n.title;}
function comparisonRow(group,id,member=null,depth=0){
 const n=nodes.get(id);if(!n||!comparisonVisible(id))return member?'<li class="comparison-unavailable"><small>'+esc(member.role)+' · '+esc(comparisonRecordName(id))+'（记录待读取）</small></li>':'';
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
function drawTree(){const el=$('tree'),html=(directoryMode==='comparison'?comparisonTreeHTML():treeHTML(roots))||'<div class="empty">暂无记录</div>';if(el._treeHTML===html)return;const scroll=el.scrollTop;el.innerHTML=html;el._treeHTML=html;el.scrollTop=scroll;}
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
 return '<div class="comparison-member"><div><b>'+esc(m.role)+'</b><small>'+esc(m.note)+'</small></div><div>'+ (available?'<button data-compare-node="'+esc(m.record)+'" data-compare-owner="'+esc(group.id)+'">'+esc(comparisonTitle(n))+'</button><small>'+esc(nodeStatus(n))+'</small>':'<small>记录待读取 · '+esc(comparisonRecordName(m.record))+'</small>')+'</div></div>';
 }).join('');
 const fields=[['科研目的','purpose'],['变化变量','variable'],['评估协议','protocol'],['评价指标','metrics'],['阶段结论','conclusion']];
 const options=[...nodes.values()].filter(n=>['train','checkpoint','eval','engineering_run'].includes(n.kind)&&(!n.benchmark||n.benchmark===group.scope)&&!group.members.some(m=>m.record===n.id)).sort(compareNodes);
 $('comparison-content').innerHTML='<div class="comparison-heading"><h2>'+esc(group.title)+'</h2><small>'+ (group.kind==='engineering'?'工程验收 · 不计正式成绩':'科研对照 · 配对条件需核验')+'</small></div><dl class="kv comparison-kv">'+fields.map(([label,key])=>'<dt>'+label+'</dt><dd>'+esc(group[key]||'待补充')+'</dd>').join('')+'</dl><h3>实验成员与证据</h3><div class="comparison-members">'+rows+'</div><p class="folder-hint">展开左侧训练可查看原有 checkpoint 与评估。成员引用不意味着全部历史评估均为严格配对。</p>'+batchHTML(group)+'<details class="comparison-edit"><summary>编辑对照说明与成员</summary><form id="comparison-form"><label>标题<input name="title" maxlength="120" value="'+esc(group.title)+'" required></label>'+fields.map(([label,key])=>'<label>'+label+'<textarea name="'+key+'" rows="2">'+esc(group[key])+'</textarea></label>').join('')+'<button type="submit">保存说明</button></form><form id="comparison-member-form"><label>关联已有记录<select name="record" required><option value="">选择训练、权重或评估</option>'+options.map(n=>'<option value="'+esc(n.id)+'">'+esc(comparisonTitle(n))+'</option>').join('')+'</select></label><label>实验角色<input name="role" placeholder="对照组 / 实验组 / 诊断证据" maxlength="80" required></label><label>备注<input name="note" maxlength="4000"></label><button type="submit">添加引用</button></form><div class="comparison-removals">'+group.members.map(m=>'<button data-compare-remove="'+esc(m.record)+'" data-compare-owner="'+esc(group.id)+'">移除 '+esc(m.role+' · '+(nodes.has(m.record)?comparisonTitle(nodes.get(m.record)):comparisonRecordName(m.record)))+'</button>').join('')+'</div></details>';
 $('inspector').innerHTML='<div class="identity"><h3>'+esc(group.title)+'</h3><small>'+esc(group.id)+' · '+group.members.length+' 条直接引用</small></div><p class="folder-hint">此视图仅引用真实记录。点击左侧训练、权重或评估，仍进入原有详情。</p>';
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
 if(g){comparisonGroup=g.dataset.compareGroup;comparisonOverview=true;comparisonExpanded.add(comparisonGroup);invalidateDeletion();render();return;}
 if(n){pickComparisonRecord(n.dataset.compareNode,n.dataset.compareOwner);return;}
 if(e.target.closest('[data-compare-refresh]'))void readComparisons(true);
}

function descendants(n,kind){return n?(n.kind===kind?[n]:[]).concat(n.children.flatMap(id=>descendants(nodes.get(id),kind))).filter(x=>visibleSelf(x)):[];}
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
function nodeSummary(n){
 const r=n.raw||{};
 if(n.kind==='train'){const s=trainingStats(n);return [stateLabel(r.status||r.state),finite(s.step)?s.step+(finite(s.total)?' / '+s.total:'')+' 步':'步数未记录',lossText(n)];}
 if(n.kind==='checkpoint')return [n.official?'官方底座':lossText(n),descendants(n,'eval').length+' 次评估'];
 if(n.kind==='eval'){
   const s=summary(n),adapter=window.workbenchBenchmarks?.get(n.benchmark)?.results,record=adapter?.normalize?adapter.normalize(r):r;
   if(record._stage_summary){const d=record._stage_summary;return [stateLabel(s.state),'已记录 '+(d.recorded_units??record.recorded_episodes)+' / '+(d.planned_units??record.requested_episodes)+' 回合','阶段诊断 · 剩余 '+(d.remaining_units??'未记录')+' 回合'+(r.environment_count?' · '+r.environment_count+' 个环境':'')];}
   const total=record.requested_episodes??r.requested_episodes??r.rollouts,episodes=s.episodes??record.completed_episodes;
   const progress=record.mean_task_progress,coverage=record.task_progress_episodes;
   const points=(record._episodes||[]).filter(x=>n.benchmark==='b1k2026'?x.valid===true:x.valid!==false),steps=points.map(x=>x.sim_steps).filter(finite);
   const measured=finite(progress)?'累计任务进度 '+progress.toFixed(1)+'%'+(coverage<episodes?'（'+coverage+' / '+episodes+' 回合有记录）':''):
     episodes===0?'未产生成绩':'任务进度未记录'+(steps.length?' · 平均 '+Math.round(steps.reduce((a,b)=>a+b,0)/steps.length)+' 步 / 回合':'');
   return [stateLabel(s.state),episodes!=null?'完成 '+episodes+(finite(total)?' / '+total:'')+' 回合':'回合数未记录',measured];
 }
 if(n.kind==='version')return [n.children.length+' 项直接记录'];
 return [];
}
function nodeStatus(n){
 const r=n.raw||{};
 if(n.kind==='checkpoint'){const tr=getTrain(n);return n.official?'官方权重':!tr?'历史引用':checkpointErrors.has(tr.id)?'未能刷新 · 待核验':!checkpointByTraining.has(tr.id)?'待核验':r.recordedReference?'权重已不在发布列表':'已发布';}
 if(['train','eval','engineering_run'].includes(n.kind))return stateLabel(r.status||r.state);
 return n.children.filter(scope).length+' 项';
}
function nodeMeta(n){
 const r=n.raw||{},p=r.parameter_summary||{};
 if(n.kind==='train')return [({a100:'A100',a6000:'RTX 6000 Ada',local:'4090'})[n.device]||n.device,taskName(r.task??r.tasks?.join(', ')),r.step!=null?r.step+' 步':null].filter(Boolean).join(' · ');
 if(n.kind==='eval'){const s=summary(n);if(n.benchmark==='b1k2026'&&n.evaluationPresentation)return [n.evaluationPresentation.title,n.evaluationPresentation.status,n.evaluationPresentation.progress,n.evaluationPresentation.budget?n.evaluationPresentation.budget+'步':null].filter(Boolean).join(' · ');return [taskName(r.task_id??r.task)??'任务未记录',s.episodes!=null?s.episodes+' 回合':null,s.rate!=null?'成功率 '+pct(s.rate):null].filter(Boolean).join(' · ');}
 if(n.kind==='checkpoint'||n.kind==='task')return descendants(n,'eval').length+' 次评估';
 return ['train','checkpoint','eval'].map(k=>descendants(n,k).length+' '+nodeTypes[k]).join(' · ');
}
function lineage(n){
 if(!n)return '<div class="empty">从左侧选择实验记录</div>';
 const focused=nodes.get(graphFocus);
 const chain=focused&&scope(focused.id)&&ancestors(focused).some(x=>x.id===n.id)?ancestors(focused):ancestors(n),levels=[];
 const tip=chain.at(-1);
 for(let i=0;i<chain.length;i++){
   const focus=chain[i],parent=chain[i-1];
   const siblings=parent?parent.children.map(id=>nodes.get(id)).filter(x=>scope(x.id)):[focus];
   let group=siblings.slice(0,3);
   if(!group.some(x=>x.id===focus.id))group=group.slice(0,2).concat(focus);
   levels.push({group,focus:focus.id,more:Math.max(0,siblings.length-group.length)});
 }
 const children=tip.children.map(id=>nodes.get(id)).filter(x=>scope(x.id));
 if(children.length)levels.push({group:children.slice(0,3),focus:null,more:Math.max(0,children.length-3)});
 return '<div class="lineage graph" id="lineage-graph"><svg class="graph-wires" aria-hidden="true"></svg>'+levels.map((level,i)=>{
  const kinds=[...new Set(level.group.map(x=>x.kind))],label=kinds.length===1?nodeTypes[kinds[0]]:'关联记录';
  return '<div class="graph-row"><div class="graph-label">'+esc(label)+(level.more?'<small>+'+level.more+'</small>':'')+'</div><div class="lineage-level" style="--columns:'+level.group.length+'">'+level.group.map(x=>'<button class="lineage-node kind-'+x.kind+' '+(x.id===selected?'active':x.id===level.focus?'branch':'')+'" data-node="'+esc(x.id)+'" data-kind="'+x.kind+'" aria-pressed="'+(x.id===selected)+'" title="'+esc(nodeTypes[x.kind]+' · '+x.title)+'"><span class="node-type">'+esc(nodeTypes[x.kind])+'</span><b>'+esc(x.title)+'</b>'+nodeSummary(x).map(text=>'<small>'+esc(text)+'</small>').join('')+'</button>').join('')+'</div></div>';
 }).join('')+'</div>';
}
function drawWires(){
 const graph=$('lineage-graph');if(!graph)return;
 const svg=graph.querySelector('.graph-wires'),bounds=graph.getBoundingClientRect();
 if(!svg||!bounds.width||!bounds.height)return;
 svg.setAttribute('viewBox','0 0 '+bounds.width+' '+bounds.height);
 const rendered=new Map([...graph.querySelectorAll('.lineage-node')].map(el=>[el.dataset.node,el]));
 const branch=new Set(ancestors(nodes.get(selected)).map(n=>n.id));
 const ns='http://www.w3.org/2000/svg',fragment=document.createDocumentFragment();
 for(const [id,child] of rendered){
   const parentId=nodes.get(id)?.parent,parent=rendered.get(parentId);
   if(!parent)continue;
   const a=parent.getBoundingClientRect(),b=child.getBoundingClientRect();
   const x1=a.left+a.width/2-bounds.left,y1=a.bottom-bounds.top,x2=b.left+b.width/2-bounds.left,y2=b.top-bounds.top;
   if(y2<=y1)continue;
   const mid=(y1+y2)/2,edge=document.createElementNS(ns,'path');
   edge.setAttribute('d','M '+x1+' '+y1+' V '+mid+' H '+x2+' V '+y2);
   edge.setAttribute('class','graph-edge'+(branch.has(id)&&branch.has(parentId)?' selected-edge':''));
   edge.dataset.parent=parentId;edge.dataset.child=id;fragment.append(edge);
 }
 svg.replaceChildren(fragment);
}
function scheduleWires(){
 if(wireFrame)cancelAnimationFrame(wireFrame);
 wireFrame=requestAnimationFrame(()=>{wireFrame=0;drawWires();});
}
function observeGraph(){
 graphObserver?.disconnect();
 const graph=$('lineage-graph');if(!graph)return;
 if(typeof ResizeObserver==='function'){graphObserver=new ResizeObserver(scheduleWires);graphObserver.observe(graph);graph.querySelectorAll('.lineage-node').forEach(el=>graphObserver.observe(el));}
 scheduleWires();
}
window.addEventListener('resize',scheduleWires);
function folderView(n){
 if(!n)return '<div class="empty">暂无实验记录</div>';
 const children=n.children.filter(scope).map(id=>nodes.get(id)),parent=nodes.get(n.parent);
 const heading='<div class="folder-heading"><div><h2>'+esc(n.title)+'</h2><small>'+esc(nodeTypes[n.kind]+' · '+nodeMeta(n))+'</small></div>'+(parent?'<button data-node="'+esc(parent.id)+'">↑ 上一级</button>':'')+'</div>';
 const hint=n.kind==='train'?'<p class="folder-hint">'+(detailRequests.has(n.id)&&!checkpointByTraining.has(n.id)?'正在加载权重列表…':'权重按累计 optimizer step 排序；评估保留目录中的真实序号。')+'</p>':'';
 const list=children.length?'<div class="folder-list" role="list">'+children.map(x=>'<button class="folder-entry" role="listitem" data-node="'+esc(x.id)+'" data-kind="'+x.kind+'"><span class="entry-icon" aria-hidden="true">'+(x.children.length||['family','version','train','group'].includes(x.kind)?'▸':'·')+'</span><span class="entry-main"><b>'+esc(x.title)+'</b><small>'+esc(nodeMeta(x))+'</small></span><span class="entry-state">'+esc(nodeStatus(x))+'</span><span class="entry-type">'+esc(nodeTypes[x.kind])+'</span></button>').join('')+'</div>':'<div class="empty">'+(n.kind==='eval'?'此节点为单次评估，详情和操作见节点详情。':n.kind==='checkpoint'?'此权重暂无评估记录。':n.kind==='train'?'尚未读取到已发布权重。':'暂无下级记录。')+'</div>';
 return heading+hint+list;
}
function saveSelection(){rememberExperiment(true);}
function navigate(p,target,n){const b=target?.benchmark||(benchmark!=='all'?benchmark:currentBenchmark(n||nodes.get(selected)));const q=new URLSearchParams({page:p,benchmark:b});if(target)q.set('lineage_target',JSON.stringify(target));if(selected)q.set('lineage_node',selected);location.assign('/?'+q);}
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
   const active=descendants(n,'eval').filter(x=>!['complete','completed','failed','interrupted','paused','stopped','cancelled'].includes(x.raw.state||x.raw.status));
   if(active.length)return active.map(x=>x.title).join('、')+' 仍在运行，请先在推理评估页暂停并等待结束。';
   return null;
 }
 if(n.kind==='eval')return !['complete','completed','failed','interrupted','paused','stopped','cancelled'].includes(r.status||r.state)?'请先在运行页暂停并等待评估停止':n.benchmark==='b1k2026'?!r.management?.delete||!n.folder?'此记录未开放删除':null:n.benchmark==='b1k'&&n.folder?null:'此记录未开放删除';
 return '此节点不支持删除';
}
function taskName(value){return ({0:'打开收音机',40:'微波炉爆米花',turning_on_radio:'打开收音机',make_microwave_popcorn:'微波炉爆米花'})[value]??value;}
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
function details(n){
 if(!n){$('inspector').innerHTML='<div class="empty">选择节点</div>';return;}
 const r=n.raw||{},tr=getTrain(n),w=getWeight(n),d=detailCache.get(tr?.id)||{},pi=identity(r),p=r.parameter_summary||{};
 let rows=[],settings=[],main=[],more=[],management=[];
 if(['family','version','group','task','research','engineering'].includes(n.kind)){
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
   const progress=record.mean_task_progress,coverage=record.task_progress_episodes,episodes=s.episodes??record.completed_episodes;
   const progressText=finite(progress)?progress.toFixed(1)+'%'+(finite(coverage)&&coverage<episodes?'（'+coverage+' / '+episodes+' 回合有记录）':''):'未记录';
   rows=[['状态',stateLabel(s.state)],['任务',taskName(r.task_id??r.task)],['已完成回合',s.episodes],['计划回合',r.requested_episodes??r.rollouts],['成功率',s.rate==null?'尚无成绩':pct(s.rate)+(successes!=null?'（'+successes+' / '+s.episodes+'）':'')],['平均累计任务进度',progressText],['运行备注',r.notes||r.configuration?.run_tag],['开始时间',r.started_at||r.created_at],['结束时间',r.finished_at||r.ended_at]];
   if(record._stage_summary){const d=record._stage_summary;rows=[['状态',stateLabel(s.state)],['评估方式','阶段诊断（非完整任务成绩）'],['任务',taskName(r.task_id??r.task)],['已记录 / 计划回合',(d.recorded_units??record.recorded_episodes)+' / '+(d.planned_units??record.requested_episodes)],['剩余回合',d.remaining_units],['并行环境',r.environment_count],['无效尝试',d.invalid_attempts],['运行备注',r.notes],['开始时间',r.started_at||r.created_at]];}
   if(n.benchmark==='b1k2026'&&n.evaluationPresentation)rows.unshift(['显示编号',evalIdentityLabel(n)],['固定记录身份',evalReference(n)],['完整作业 ID',n.run||r.id],['评估用途',n.evaluationPresentation.title],['评估状态',n.evaluationPresentation.status],['有效 / 计划',n.evaluationPresentation.progress],['有效回合成绩',evaluationScore(n.evaluationPresentation)],['单回合预算',r.evaluation_budget_steps],['场景快照',r.evaluation_capture]);
   if(r.detail_error)rows.push(['详情读取异常',r.detail_error]);
   const running=n.pending||['running','queued','starting','submitted','initializing','stopping','loading','resuming','waiting_for_gpus'].includes(r.state||r.status);
   main.push([running?'launch':'result',running?'查看运行情况':'查看成绩与录像',true]);
   more.push(['export','导出评估记录']);
   management.push(['delete','删除此评估…',false,deleteReason(n)]);
 }
 if(n.kind==='document')main.push(['document','打开实验文档',true]);
 const technical=[['Benchmark',n.benchmark?benchmarks[n.benchmark]:null],['原始编号',n.run||n.folder],['权重路径',n.path||w?.path||pathValue(pi.checkpoint)],['输出目录',n.folder||r.output||r.artifact_path],['权重校验值',r.sha||r.checkpoint_sha256||pi.checkpoint_sha256||pi.training_identity?.checkpoint_sha256],['评估协议',r.protocol||r.evaluation_mode],['随机种子',r.seed??r.configuration?.base_seed],['指令模式',r.language?.mode||r.language_mode]];
 const source=n.kind==='train'?{job:r,executions:n.executions,configuration:d.configuration,checkpoint_index:d.checkpoint_index}:n.raw;
 const reason=['checkpoint','eval'].includes(n.kind)?deleteReason(n):null;
 $('inspector').innerHTML='<div class="identity"><h3>'+esc(n.title)+'</h3></div>'+section('概况',rows)+'<div class="node-actions">'+actionButtons(main)+'</div>';
 if(n.kind==='version'&&/^V0\.\d+$/.test(n.version)&&(benchmark==='b1k2026'||descendants(n,'train').some(t=>t.benchmark==='b1k2026')))renderVersionIntro(n);
 if(n.kind==='checkpoint'&&tr&&window.checkpointNotes){$('inspector').append(checkpointNoteEditor);window.checkpointNotes.bind(checkpointNoteEditor.id,tr.device,w.path);const fold=checkpointNoteEditor.querySelector('details');if(fold)fold.open=true;}
 if(settings.some(([,v])=>v!=null))$('inspector').insertAdjacentHTML('beforeend','<details class="raw-record"><summary>训练设置</summary>'+section('训练设置',settings)+'</details>');
 if(more.length)$('inspector').insertAdjacentHTML('beforeend','<details class="additional-actions raw-record"><summary>更多操作</summary><div class="node-actions">'+actionButtons(more)+'</div></details>');
 if(source)$('inspector').insertAdjacentHTML('beforeend','<details class="technical-record raw-record"><summary>技术信息</summary>'+section('标识与存储',technical)+'<button data-action="copy">复制路径 / 编号</button><details><summary>原始记录</summary><pre data-lazy-record></pre></details></details>');
 const rawPanel=$('inspector').querySelector('pre[data-lazy-record]');if(rawPanel){rawPanel.parentElement.addEventListener('toggle',()=>{if(rawPanel.parentElement.open&&!rawPanel.textContent)rawPanel.textContent=JSON.stringify(source,null,2);});}
 if(management.length)$('inspector').insertAdjacentHTML('beforeend','<div class="node-management"><div class="node-actions">'+actionButtons(management)+'</div>'+(reason?'<p class="folder-hint">'+esc(reason)+'</p>':'')+'</div>');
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
function overviewModel(weights,evaluations,coverage,runIds,startedAt,loaded=false){
 const published=weights.filter(w=>!w.raw?.recordedReference&&w.raw?.step!=null);
 const links=new Set(runIds);
 const rows=[],archived=[];
 const seen=new Set();
 for(const e of evaluations){
   const r=e.raw||{},p=e.evaluationPresentation||{},w=e.weight;
   const id=e.run||r.id||e.id;
   if(seen.has(id))continue;seen.add(id);
   const step=w?.raw?.step??r.policy_identity?.training_identity?.optimizer_step;
   const sha=r.checkpoint_sha256||r.policy_identity?.training_identity?.checkpoint_sha256;
   const current=published.find(x=>x.path===w?.path);
   const currentSha=current?.raw?.sha||current?.raw?.checkpoint_sha256;
   const old=(sha&&currentSha&&sha!==currentSha)||(!current&&loaded)||(!current&&startedAt&&r.started_at&&String(r.started_at).slice(0,10)<String(startedAt).slice(0,10));
   const ids=r.evaluation_stage_ids||r.stage_plan?.selection?.stage_ids||[];
   const category=r.evaluation_category, state=r.state||r.status;
   const explicitEngineering=category==='engineering'||r.engineering_smoke===true||r.research_denominator_eligible===false;
   const capture=r.native_diagnostics;
   const diag=capture&&typeof capture==='object'?'视觉 '+(capture.stride?'每'+capture.stride+'步':'')+(capture.max_samples?' / '+capture.max_samples+'次':''):r.evaluation_request?.native_diagnostics===false?'仅视频':capture===false?'仅视频':'未记录';
   const row={id,nodeId:e.id,step,path:w?.path,sha,scope:p.stage?'stage':'full',ids:p.stage?ids:['full'],title:p.title,
     condition:r.evaluation_condition,valid:Number.isInteger(p.count)?p.count:null,planned:Number.isInteger(p.total)?p.total:null,
     success:p.success,budget:p.budget??(r.evaluation_protocol?.timeout_basis==='human_demo_mean'&&r.evaluation_protocol?.timeout_multiplier? r.evaluation_protocol.timeout_multiplier+'×示教均长':null),seed:r.seed,capture:r.evaluation_capture,diag,state,category,explicitEngineering,
     env:r.environment_count,gpu:r.gpus,policyGPU:r.policy_identity?.gpu_index,host:r.policy_host,port:r.policy_port,
     control:r.policy_identity?.control_mode,started:r.started_at,label:r.display_evaluation_name||e.title,notes:r.notes};
   (old?archived:rows).push(row);
 }
 const actualIds=new Set(rows.concat(archived).map(r=>r.id));
 const queues=coverage.filter(q=>links.has(q.run)&&!actualIds.has(q.job_id)&&!['cancelled','history_missing','history_unverified'].includes(q.queue_state)).map(q=>({
   id:q.plan_id+'-'+q.step,step:q.step,scope:q.scope,ids:q.scope==='full'?['full']:q.stage_ids||[],
   title:q.scope==='full'?'完整任务':q.scope==='training'?'匹配训练范围':(q.stage_ids||[]).map(overviewStageName).join('、')||'阶段任务',
   condition:q.door_condition,budget:q.budget,planned:q.requested,seed:q.seed,capture:q.capture_job_id,
   diag:q.diagnostic_mode==='video'?'仅视频':q.diagnostic_mode==='vision'?'视觉诊断':'未记录',
   state:q.queue_state,message:q.message,pool:q.inference_gpus,dual:q.require_dual_environment,queue:true,linkedMissing:!!q.job_id}));
 const eligible=rows.filter(r=>!r.explicitEngineering);
 const valid=eligible.reduce((n,r)=>n+(r.valid||0),0);
 const active=rows.filter(r=>overviewActive.has(r.state));
 const pending=queues.filter(r=>overviewWaiting.has(r.state));
 const attempts=rows.filter(r=>!r.explicitEngineering&&r.valid===0&&!overviewActive.has(r.state));
 const steps=[...new Set([...published.map(w=>w.raw.step),...rows.map(r=>r.step),...queues.map(r=>r.step)].filter(Number.isInteger))].sort((a,b)=>a-b);
 return {rows,archived,queues,eligible,valid,active,pending,attempts,steps,published,full:eligible.filter(r=>r.scope==='full').reduce((n,r)=>n+(r.valid||0),0)};
}
function renderTrainingOverview(n){
 const panel=$('train-overview');if(!panel)return;
 const show=n?.kind==='train'&&n.benchmark==='b1k2026'&&!n.engineering&&!comparisonOverview;
 panel.hidden=!show;if(!show)return;
 // Walk unfiltered descendants; changing left-side filters cannot change totals.
 const walk=(x,kind)=>!x?[]:(x.kind===kind?[x]:[]).concat(x.children.flatMap(id=>walk(nodes.get(id),kind)));
 const loaded=checkpointByTraining.has(n.id), weights=walk(n,'checkpoint').map(w=>{
   const cp=(checkpointByTraining.get(n.id)||[]).find(c=>c.path===w.path);
   return cp?{...w,raw:{...w.raw,...cp,recordedReference:false}}:w;
 });
 const evaluations=walk(n,'eval').map(e=>({...e,weight:getWeight(e)}));
 const model=overviewModel(weights,evaluations,cache.evaluationCoverage||[],[n.run,...(n.executions||[]).map(j=>j.run)],n.raw.started_at||n.raw.created_at,loaded);
 const stats=trainingStats(n),stepLabel=x=>Number.isInteger(x)?(x%1000===0?x/1000+'K':String(x)):'未知';
 const val=x=>x==null?'—':String(x);
 const count=(r)=>r.valid==null?'待核验':r.valid+' / '+val(r.planned);
 const conditions={open:'门打开',closed:'门关闭'};
 const badge=(r)=>r.queue?overviewQueueLabel(r.state):r.explicitEngineering?'工程验证':r.category==='no_valid_result'?'无有效结果 / '+stateLabel(r.state):stateLabel(r.state);
 const statusTone=r=>r.queue?'pending':overviewActive.has(r.state)?'live':r.category==='complete'?'done':r.valid===0?'bad':'partial';
 const summaryCell=(label,value)=>'<div class="ov-stat"><small>'+esc(label)+'</small><b>'+esc(value)+'</b></div>';
 const rowHTML=r=>'<tr><td>'+esc(stepLabel(r.step))+'</td><td>'+(r.nodeId?'<button class="ov-link" data-node="'+esc(r.nodeId)+'">'+esc(r.label||r.id)+'</button>':esc('计划 '+String(r.id).slice(0,8)))+'<small>'+esc(r.title||'未记录')+'</small></td><td>'+esc(conditions[r.condition]||'原始状态')+'<small>'+esc(r.capture||'—')+'</small></td><td>'+esc(val(r.budget))+'<small>种子 '+esc(val(r.seed))+'</small></td><td>'+esc(r.diag)+'</td><td>'+esc(r.queue?'— / '+val(r.planned):count(r))+'<small>'+esc(r.valid>0&&Number.isInteger(r.success)?'成功 '+r.success+'/'+r.valid:'')+'</small></td><td><span class="ov-state '+statusTone(r)+'">'+esc(badge(r))+'</span><small>'+esc(r.queue?(r.message||''):r.started||'')+'</small></td><td>'+esc(r.queue?'推理池 '+(r.pool?.join(', ')||'自动')+(r.dual?' · 双环境':''):('仿真 '+(Array.isArray(r.gpu)?r.gpu.join(', '):val(r.gpu))+' · '+val(r.env)+'环境'))+'<small>'+esc(r.queue?'':('推理 GPU '+val(r.policyGPU)+' · 端口 '+val(r.port)))+'</small></td></tr>';
 const table=rows=>'<div class="ov-scroll"><table class="ov-table"><thead><tr><th>权重</th><th>评估 / 范围</th><th>场景条件</th><th>步数预算</th><th>诊断</th><th>有效 / 计划</th><th>状态</th><th>部署</th></tr></thead><tbody>'+rows.map(rowHTML).join('')+'</tbody></table></div>';
 const matrix='<div class="ov-scroll"><table class="ov-table ov-matrix"><thead><tr><th>评估范围</th>'+model.steps.map(step=>'<th>'+esc(stepLabel(step))+'<small>'+esc(model.published.some(w=>w.raw.step===step)?'权重已发布':loaded?'未发现权重':'待读取')+'</small></th>').join('')+'</tr></thead><tbody>'+overviewStages.map(([id,label])=>'<tr><th>'+esc(label)+'</th>'+model.steps.map(step=>{
   // A multi-stage sequence is not a standalone test of each constituent skill.
   const matches=r=>r.step===step&&r.ids.length===1&&r.ids[0]===id;
   const rows=model.eligible.filter(matches),qs=model.queues.filter(matches);
   const completed=rows.filter(r=>r.category==='complete').length,partial=rows.filter(r=>r.valid>0&&r.category!=='complete').length;
   const active=rows.filter(r=>overviewActive.has(r.state)).length,waiting=qs.filter(r=>overviewWaiting.has(r.state)).length;
   const zero=rows.filter(r=>r.valid===0&&!overviewActive.has(r.state)).length;
   return '<td>'+esc([completed?completed+'组完成':null,partial?partial+'组有部分结果':null,active?active+'组运行':null,waiting?waiting+'组排队':null,zero?zero+'组无结果':null].filter(Boolean).join(' · ')||(rows.length||qs.length?'待核验':'未评估'))+'</td>';
 }).join('')+'</tr>').join('')+'</tbody></table></div>';
 const live=model.active.map(r=>'<div class="ov-live"><b>'+esc(stepLabel(r.step)+' · '+r.title)+'</b><span>'+esc(count(r)+' 回合 · '+badge(r))+'</span><small>'+esc('仿真 GPU '+val(r.gpu)+' / '+val(r.env)+'环境 · 推理 GPU '+val(r.policyGPU)+' / 端口 '+val(r.port)+' · '+val(r.control))+'</small></div>').join('');
 const history=model.rows.filter(r=>!overviewActive.has(r.state)&&!r.explicitEngineering&&r.valid!==0).sort((a,b)=>(a.step||0)-(b.step||0)||String(a.started).localeCompare(String(b.started)));
 const errors=model.rows.filter(r=>r.explicitEngineering||r.valid===0&&!overviewActive.has(r.state));
 const title=n.version+' / '+stableTrainLabel(n);
 panel.innerHTML='<div class="ov-heading"><div><h2>'+esc(title)+' · 评估总览</h2><small>'+esc(trainingPurpose(n))+'</small></div><span>'+esc(stateLabel(n.raw.state||n.raw.status)+' · '+val(stats.step)+' / '+val(stats.total)+' 步')+'</span></div>'+
 '<div class="ov-stats">'+summaryCell('有效回合',model.valid)+summaryCell('完整 / 阶段',model.full+' / '+(model.valid-model.full))+summaryCell('运行 / 排队',model.active.length+' / '+model.pending.length)+summaryCell('无有效结果',model.attempts.length)+'</div>'+
 (!loaded?'<p class="ov-note">权重列表尚未核验，当前先展示已登记的记录和计划；历史同名权重可能需要进一步核对。</p>':'')+
 '<h3>覆盖矩阵 <small>按权重 × 独立评估范围；多阶段组合在明细中单列</small></h3>'+matrix+
 '<h3>正在运行</h3>'+(live||'<p class="ov-note">当前没有活动评估。</p>')+
 (model.active.length?table(model.active):'')+
 '<h3>待执行计划 / 待核对</h3>'+(model.queues.length?table(model.queues):'<p class="ov-note">无未关联计划。</p>')+
 '<h3>已产生结果</h3>'+(history.length?table(history):'<p class="ov-note">尚无有效结果。</p>')+
 (errors.length?'<details class="ov-fold"><summary>工程记录 / 无有效结果（'+errors.length+'组）</summary>'+table(errors)+'</details>':'')+
 (model.archived.length?'<details class="ov-fold"><summary>历史 / 当前权重身份未核验（'+model.archived.length+'组，暂不计入当前统计）</summary>'+table(model.archived)+'</details>':'')+
 '<p class="ov-note">有效回合为实际完成次数，不是去重场景数；不同快照、预算、门状态和诊断配置不能直接合并成功率。未知参数显示 —，不会按默认值补造历史。</p>';
}

function checkpointNotice(n){const tr=getTrain(n);if(!tr){status('');return;}const error=checkpointErrors.get(tr.id);status(error?tr.title+' · '+error+(checkpointByTraining.has(tr.id)?' 已保留上次读取的权重列表，操作前请重新读取核验。':' 可点击“重新读取权重”重试。'):'',!!error);}
function render(){nav();drawTree();const n=nodes.get(selected);const group=directoryMode==='comparison'&&comparisonOverview?comparisonGroups().find(g=>g.id===comparisonGroup):null;
 $('directory-mode').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.directoryMode===directoryMode)));
 $('comparison-content').hidden=!group;$('content').hidden=!!group;renderTrainingOverview(group?null:n);
 if(group){$('title').textContent='科研对照';$('crumb').textContent=group.title;if(!$('comparison-content').contains(document.activeElement)||$('comparison-content').dataset.group!==group.id){$('comparison-content').dataset.group=group.id;comparisonSummary(group);}return;}
 $('title').textContent='实验谱系';$('crumb').innerHTML=n?ancestors(n).map(x=>'<button data-node="'+esc(x.id)+'">'+esc(x.title)+'</button>').join('<span> / </span>'):'';
 if(window.ResearchGraph&&params.get('view')!=='legacy'){
   if(!researchGraph)researchGraph=window.ResearchGraph.create($('content'),{choose,load:loadCheckpoints,inspector:()=>$('inspector'),virtual:()=>{invalidateDeletion();},blocked:()=>mutationBusy||$('delete-dialog').open,newTraining:scheme=>navigate('training',{type:'new',page:'training',benchmark:currentBenchmark(nodes.get(selected)),research_scheme:scheme},nodes.get(selected))});
   const editing=$('inspector').contains(document.activeElement)&&document.activeElement?.closest('.rg-editor,.rg-membership');
   if(revealResearch||!editing&&(!researchGraph.isVirtual()))details(n);
   researchGraph.update({nodes,scope,selected,benchmark,experimentKind},{revealReal:revealResearch});revealResearch=false;
 }else{$('content').innerHTML=lineage(n)+(n?'<details class="folder-secondary"><summary>当前节点下级目录 · '+n.children.filter(scope).length+' 项</summary>'+folderView(n)+'</details>':'');observeGraph();details(n);}
 checkpointNotice(n);$('undo-checkpoint').hidden=!checkpointUndo;
}
function choose(id){const n=nodes.get(id);if(!n||!scope(id)||mutationBusy)return;comparisonOverview=false;invalidateDeletion();selected=id;revealResearch=true;ancestors(n).forEach(x=>expanded.add(x.id));const old=nodes.get(graphFocus);if(!old||!ancestors(old).some(x=>x.id===id))graphFocus=id;saveSelection();status('');render();const tr=getTrain(n);if(tr)void loadCheckpoints(tr);}
async function loadCheckpoints(n,{force=false}={}){if(detailRequests.has(n.id))return detailRequests.get(n.id);if(!force&&checkpointByTraining.has(n.id)&&!checkpointErrors.has(n.id)&&Date.now()-(detailLoadedAt.get(n.id)||0)<45000)return;const generation=detailVersions.get(n.id)||0,identity=trainingIdentity(n);const stillCurrent=()=>generation===(detailVersions.get(n.id)||0)&&nodes.has(n.id)&&identity===trainingIdentity(nodes.get(n.id));const promise=(async()=>{try{const executions=n.executions||[n.raw];
 const parts=await Promise.all(executions.map(async j=>{
   const d=await api('/api/training/detail?'+new URLSearchParams({device:n.device,run:j.run||n.run,...(n.benchmark==='b1k'?{arm:n.arm}:{benchmark:'b1k2026'})}),60000);
   if(!Array.isArray(d.checkpoints)&&!Object.hasOwn(d,'checkpoint_index'))throw Error('权重列表响应不完整，请重新读取。');
   const idx=d.checkpoint_index;
   const published=Array.isArray(d.checkpoints)?d.checkpoints.filter(c=>c&&typeof c.path==='string'):n.benchmark==='b1k2026'?(idx?.complete===true&&idx.run_id===(j.training_run_id||j.run)&&typeof idx.checkpoint==='string'?[{path:idx.checkpoint,step:idx.optimizer_step,sha:idx.checkpoint_sha256,tasks:idx.tasks,language_mode:idx.language_mode,benchmark:'b1k2026'}]:[]):[];
   return {d,checkpoints:published.map(c=>({...c,execution_run:j.run||n.run,execution_can_delete:d.job?.can_delete_checkpoint}))};
 }));
 if(!stillCurrent())return;
 const d=parts.at(-1).d,checkpoints=[...new Map(parts.flatMap(x=>x.checkpoints).map(c=>[c.path,c])).values()];
 const nextDetail={...d,metrics:parts.flatMap(x=>(x.d.metrics||[]).filter(m=>finite(m.step)&&finite(m.loss)).map(m=>({step:m.step,loss:m.loss})))};
 const changed=checkpointErrors.has(n.id)||JSON.stringify(detailCache.get(n.id))!==JSON.stringify(nextDetail)||JSON.stringify(checkpointByTraining.get(n.id))!==JSON.stringify(checkpoints);
 detailCache.set(n.id,nextDetail);checkpointErrors.delete(n.id);detailLoadedAt.set(n.id,Date.now());checkpointByTraining.set(n.id,checkpoints);
 if(changed){rebuild();if(scope(n.id))render();}
 if(scope(n.id))checkpointNotice(nodes.get(selected));
 }catch(e){if(!stillCurrent())return;checkpointErrors.set(n.id,e.message);if(getTrain(nodes.get(selected))?.id===n.id&&scope(n.id)){checkpointNotice(nodes.get(selected));if(!researchGraph?.isVirtual()){details(nodes.get(selected));researchGraph?.redrawDetail();}}}})();detailRequests.set(n.id,promise);checkpointNotice(nodes.get(selected));try{await promise;}finally{if(detailRequests.get(n.id)===promise)detailRequests.delete(n.id);}}
function catalogSignature(){return JSON.stringify({...cache,train:[...cache.train].sort((a,b)=>JSON.stringify([a.device,a.job.benchmark,a.job.run,a.job.arm]).localeCompare(JSON.stringify([b.device,b.job.benchmark,b.job.run,b.job.arm])))});}
async function refresh({automatic=false}={}){if(workspaceSection!=='experiment'||refreshing||mutationBusy||(automatic&&(document.hidden||$('delete-dialog').open)))return;invalidateDeletion();refreshing=true;$('refresh').disabled=true;const errors=[],optionalErrors=[];
 const requestedScope=benchmark,previousCache=automatic?catalogSignature():null,previousActive=getTrain(nodes.get(selected)),previousIdentity=trainingIdentity(previousActive);
 const sources=[['a100','/api/training/jobs?device=a100'],['a100_2026','/api/training/jobs?device=a100&benchmark=b1k2026'],['a6000','/api/training/jobs?device=a6000'],['local','/api/training/jobs?device=local&benchmark=b1k2026'],['results','/api/results'],['native','/api/launch/jobs?benchmark=b1k2026&view=catalog'],['launch','/api/launch/jobs?benchmark=b1k'],['libero','/api/benchmarks/jobs'],['experiments','/api/agent-experiments'],['engineering','/api/engineering-catalog']].filter(([key])=>requestedScope==='all'||(requestedScope==='b1k2026'?['a100_2026','local','native','engineering']:requestedScope==='b1k'?['a100','a6000','results','launch','experiments']:requestedScope==='libero'?['libero']:[]).includes(key));
 try{await Promise.all(sources.map(async ([key,url])=>{try{const d=await api(url,key==='a6000'?5000:18000);if(key==='a100'||key==='a100_2026'||key==='a6000'||key==='local'){if(!Array.isArray(d.jobs))throw Error('缺少 jobs');const device=key.replace('_2026','');const wanted=key==='a100_2026'||key==='local'?'b1k2026':'b1k';cache.train=cache.train.filter(x=>!(x.device===device&&(x.job.benchmark||'b1k')===wanted)).concat(d.jobs.filter(job=>(job.benchmark||'b1k')===wanted).map(job=>({device,job})));}else{const rows=key==='results'?d.runs:key==='experiments'?d.experiments:d.jobs;if(!Array.isArray(rows))throw Error('记录格式错误');cache[key]=rows;if(key==='native'&&Array.isArray(d.evaluation_coverage))cache.evaluationCoverage=d.evaluation_coverage;}}catch(e){(key==='a6000'?optionalErrors:errors).push(key+'：'+e.message);}}));
 if(requestedScope!==benchmark)return;
 const requested=first?params.get('node'):null;let loadedTraining=null;
 const changed=!automatic||first||previousCache!==catalogSignature();
 if(changed){rebuild();render();}
 const unresolved=[...nodes.values()].filter(n=>n.kind==='train'&&n.benchmark==='b1k2026'&&!n.engineering&&!checkpointByTraining.has(n.id)&&!detailRequests.has(n.id)&&!checkpointErrors.has(n.id));
 for(let i=0;i<unresolved.length;i+=3)await Promise.all(unresolved.slice(i,i+3).map(n=>loadCheckpoints(n)));
 if(requested&&!nodes.has(requested)){try{const key=JSON.parse(requested);if(key[0]==='checkpoint'&&nodes.get(key[1])?.kind==='train'){const owner=nodes.get(key[1]);await loadCheckpoints(owner);loadedTraining=owner.id;if(nodes.has(requested)&&scope(requested))choose(requested);}}catch{}}
 const active=getTrain(nodes.get(selected));if(active&&active.id!==loadedTraining){
   const terminal=['complete','completed','failed','paused','cancelled','stopped'].includes(active.raw?.state||active.raw?.status);
   const activeChanged=previousActive?.id!==active.id||previousIdentity!==trainingIdentity(active);
   if(!automatic||!terminal||activeChanged||checkpointErrors.has(active.id)||Date.now()-(detailLoadedAt.get(active.id)||0)>=120000)void loadCheckpoints(active,{force:!automatic||activeChanged});
 }
 $('source-state').textContent=errors.length?'部分来源不可查 · '+errors.length+' 项':'已同步 · '+new Date().toLocaleTimeString();$('source-state').title=[...errors,...optionalErrors.map(x=>'可选设备 · '+x)].join('；');
 }finally{$('refresh').disabled=false;refreshing=false;if(requestedScope!==benchmark)void refresh();}}
async function post(path,body){const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),data=await response.json();if(!response.ok||data.error)throw Error(data.error||'操作失败');return data;}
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
$('benchmark-choice').onchange=e=>{invalidateDeletion();benchmark=e.target.value;revealResearch=true;if(directoryMode==='comparison'){comparisonGroup=null;comparisonOverview=false;void readComparisons(true);}if(selected&&!scope(selected))selected=null;rebuild();if(selected)ancestors(nodes.get(selected)).forEach(x=>expanded.add(x.id));saveSelection();render();void refresh();};
$('tree').onclick=e=>{if(directoryMode==='comparison'){comparisonClick(e);return;}const exp=e.target.closest('[data-expand]');if(exp){const id=exp.dataset.expand,n=nodes.get(id);if(expanded.has(id))expanded.delete(id);else{expanded.add(id);if(n?.kind==='train')void loadCheckpoints(n);}drawTree();return;}const b=e.target.closest('[data-node]');if(b)choose(b.dataset.node);};
$('content').onclick=e=>{const b=e.target.closest('[data-node]');if(b)choose(b.dataset.node);};
$('train-overview').onclick=e=>{const b=e.target.closest('[data-node]');if(b)choose(b.dataset.node);};
$('crumb').onclick=e=>{const b=e.target.closest('[data-node]');if(b)choose(b.dataset.node);};
$('experiment-kind').onclick=e=>{const b=e.target.closest('[data-experiment-kind]');if(!b||mutationBusy||$('delete-dialog').open||b.dataset.experimentKind===experimentKind)return;invalidateDeletion();experimentKind=b.dataset.experimentKind;if(directoryMode==='comparison'&&!comparisonGroups().some(g=>g.id===comparisonGroup)){comparisonGroup=null;comparisonOverview=false;void readComparisons(true);}if(selected&&!scope(selected))selected=null;rebuild();revealResearch=true;if(selected)ancestors(nodes.get(selected)).forEach(n=>expanded.add(n.id));saveSelection();render();};
$('engineering').onchange=e=>{invalidateDeletion();includeEngineering=e.target.checked;if(selected&&!scope(selected)){selected=null;rebuild();revealResearch=true;}render();};
$('directory-mode').onclick=e=>{const b=e.target.closest('[data-directory-mode]');if(!b||mutationBusy||comparisonSaving||$('delete-dialog').open||directoryMode===b.dataset.directoryMode)return;invalidateDeletion();directoryMode=b.dataset.directoryMode;if(directoryMode==='comparison'){comparisonOverview=!!comparisonGroup;render();void readComparisons(true);}else{comparisonOverview=false;revealResearch=true;render();}};
$('comparison-content').onclick=comparisonClick;
$('collapse').onclick=()=>{if(directoryMode==='comparison')comparisonExpanded.clear();else expanded.clear();drawTree();};$('refresh').onclick=()=>void refresh();
$('delete-close').onclick=invalidateDeletion;$('delete-dialog').onclose=()=>{if(!$('delete-dialog').open)deletion=null;};$('delete-dialog').oncancel=e=>{if(mutationBusy)e.preventDefault();else deletion=null;};$('delete-permanent').onchange=deleteMode;$('delete-children').onchange=()=>{deleteMode();void previewDelete();};$('delete-form').onsubmit=e=>void confirmDelete(e);$('undo-checkpoint').onclick=()=>void undoCheckpoint();
$('inspector').onclick=async e=>{const button=e.target.closest('[data-action]'),a=button?.dataset.action,n=nodes.get(selected);if(!a||!n||button.disabled||mutationBusy||comparisonOverview&&directoryMode==='comparison'||researchGraph?.isVirtual())return;const tr=getTrain(n),w=getWeight(n);
 if(a==='eng-report'){try{const d=await api('/api/engineering-catalog?'+new URLSearchParams({report:n.engEntry.eng_id}));download(d.report,n.engEntry.eng_id+'_report.md','text/markdown;charset=utf-8');}catch(e){status(e.message,true);}return;}
 if(a==='eng-related'){const target=[...nodes.values()].find(x=>x.kind==='train'&&!x.engineering&&x.run===n.engEntry?.target_train_id);if(target){experimentKind='all';const id=target.id;rebuild();choose(id);}else status('关联正式训练暂未读取',true);return;}
 if(a==='delete'){void openDelete(n);return;}
 if(a==='expand'){expanded.add(n.id);drawTree();return;}
 if(a==='reload'&&tr){await loadCheckpoints(tr,{force:true});return;}
 if(a==='export'){download(JSON.stringify(n.raw,null,2),(n.run||'evaluation').replace(/[^a-z0-9_.-]/gi,'_')+'.json','application/json');return;}
 if(a==='report'){download(detailCache.get(tr.id).analysis_report.text,(tr.activeRun||tr.run)+'__training_report.md','text/markdown;charset=utf-8');return;}
 if(a==='evidence'){location.assign('/api/training/evidence?'+new URLSearchParams({device:tr.device,benchmark:tr.benchmark,run:executionRun(n),arm:tr.arm||''}));return;}
 if(a==='copy'){try{await navigator.clipboard.writeText(n.path||n.folder||n.run);status('已复制路径 / 身份');}catch{status('无法访问剪贴板，请从节点详情复制。',true);}return;}
 if(a==='document'){location.assign('/ai?'+new URLSearchParams({experiment:n.experiment,benchmark:currentBenchmark(n)}));return;}
 if(a==='training'&&tr)navigate('training',{type:'train',benchmark:tr.benchmark,device:tr.device,run:executionRun(n),arm:tr.arm},tr);
 if(a==='evaluate'&&tr&&w)navigate('launch',{type:'checkpoint',benchmark:n.benchmark,device:tr.device,run:executionRun(n),arm:tr.arm,path:w.path,checkpoint_sha256:w.raw?.sha,tasks:w.raw?.tasks,language_mode:w.raw?.language_mode},tr);
 if(a==='result')navigate('results',{type:'eval',benchmark:n.benchmark,run:n.run,folder:n.folder},n);
 if(a==='launch')navigate('launch',{type:'launch-job',benchmark:n.benchmark,run:n.run||n.raw?.id,folder:n.folder},n);
 if(a==='weights')navigate('registry',{type:'resource',benchmark:n.benchmark,path:n.path},n);
 if(a==='new-training')navigate('training',{type:'new',page:'training',benchmark:currentBenchmark(n)},n);
};
window.addEventListener('checkpoint-notes-updated',()=>{if(researchGraph)render();});
setupWorkspaces();render();void refresh();setInterval(()=>{if(workspaceSection!=='experiment')return;void refresh({automatic:true});if(directoryMode==='comparison'&&!document.hidden&&!$('comparison-content').contains(document.activeElement))void readComparisons();},45000);
document.addEventListener('visibilitychange',()=>{if(!document.hidden)void refresh({automatic:true});});
})();
