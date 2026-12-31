(() => {
function startBenchmarkWorkbench(shared) {
const {benchmarkEscape, benchmarkNumber, benchmarkMetrics, benchmarkTable}=shared;
const benchmarkIsStaleEvaluation=code=>code==='history_missing'||code==='evaluation_not_registered';
function benchmarkPruneStaleEvaluationURL(href,original,code,browserHistory){
  if(!benchmarkIsStaleEvaluation(code))return false;
  const url=new URL(href);
  if(url.searchParams.get('lineage_target')!==original)return false;
  url.searchParams.delete('lineage_target');
  url.searchParams.delete('lineage_node');
  browserHistory.replaceState(null,'',url);
  return true;
}

/* Full-task flow comparison reads the registered per-episode evidence; never
   infer a closed-loop stage result from an independent-stage success rate. */
const benchmarkTask40FlowStages=[
  ['near_microwave','接近微波炉'],['open','门曾打开'],['near_countertop','接近放袋台面'],
  ['held','抓持确认'],['inside','袋曾进入炉腔'],['released_inside','松爪后暂留（三采样）'],
  ['stable_inside','稳定放置（持续 1 秒）'],['placement_lost','松爪后失去炉内状态'],['inside_terminal','终态袋仍在炉内'],
  ['closed_inside','袋在炉内时关门'],['ready_start','正确启动'],['early_start','提前启动'],['cooked','熟化']
];
const benchmarkOrderedStages=benchmarkTask40FlowStages.filter(([id])=>!['early_start','released_inside','placement_lost','inside_terminal'].includes(id));
const benchmarkA4Version='task40-research-matrix-v2';
const benchmarkFailureGroups=[
 ['定位与接近（抓取证据）',[['grasp_attempt_failed','抓取尝试未抓住']]],
 ['运动执行受阻',[['tracking_stall','指令持续但关节停滞'],['tracking_resistance','跟踪阻力候选'],['tracking_lag','跟踪滞后'],['joint_limit','实际关节越限'],['base_motion_blocked','底盘受阻'],['contact_associated_blockage','接触伴随受阻'],['door_motion_stalled','门运动停滞']]],
 ['阶段衔接 / 操作未完成',[['premature_toggle','提前启动'],['premature_button_approach','提前接近按钮候选'],['door_closed_before_placement','未放袋即关门'],['release_outside','炉外松爪'],['placement_lost','放置丢失'],['placement_attempt_unfinished','放置未完成'],['door_open_unfinished','开门未完成'],['door_close_unfinished','关门未完成']]],
 ['异常恢复失败',[['no_retry_observed','失败后未检出重试']]]
];
const benchmarkOperationMVP=[["prediction_deviation","预测偏差（同刻目标）"],["execution_anomaly","全回合执行异常"],["execution_in_operation","操作窗口内执行异常（共现）"],["grasp_miss","闭爪后未检出抓持"],["placement_lost","松爪后放置丢失"],["physical_early_start","实际提前启动（意图未知）"],["stage_miscut","策略阶段误切"],["no_retry_window","短窗未见新闭爪或进展"],["physical_recovery","物理目标恢复（不等于重试）"]];
const benchmarkExtraSymptoms=[['behavior_idle','停滞候选'],['behavior_oscillation','振荡候选']];
function benchmarkOrderedDepth(flow){
  if(!Array.isArray(flow?.ordered)||!flow.events||!Object.values(flow.events).some(e=>['observed','not_observed'].includes(e?.status)))return null;
  if(flow.ordered.length>benchmarkOrderedStages.length)return null;
  let previous=-1;
  for(let i=0;i<flow.ordered.length;i++){
    const e=flow.ordered[i];
    if(e.id!==benchmarkOrderedStages[i][0]||!Number.isInteger(e.tick)||!Number.isInteger(e.after_tick)||e.tick<=previous||e.after_tick<previous||e.after_tick>=e.tick)return null;
    previous=e.tick;
  }
  return flow.ordered.length;
}
function benchmarkDiagnosticCounts(diagnoses,kinds){
  let observed=0,candidate=0,covered=0;
  for(const d of diagnoses){
    const entries=kinds.map(k=>d?.kinds?.[k]).filter(Boolean);
    if(entries.some(e=>e.eligible===true||e.observed===true||e.candidate===true))covered++;
    if(entries.some(e=>e.observed===true))observed++;
    else if(entries.some(e=>e.candidate===true))candidate++;
  }
  return {observed,candidate,covered,unknown:diagnoses.length-covered};
}
function benchmarkTask40FlowSummary(pages){
  if(!Array.isArray(pages)||!pages.length)throw Error('缺少完整任务流程记录');
  const total=pages[0].total,all=pages.flatMap(p=>p.rows||[]);
  if(!Number.isInteger(total)||total<0||pages.some(p=>p.schema!=='task40-full-flow-v1'||p.total!==total||!Array.isArray(p.rows))||
    all.length!==total||all.some(r=>typeof r.key!=='string'||!r.key)||new Set(all.map(r=>r.key)).size!==all.length)throw Error('完整任务回合记录不完整或重复');
  const valid=all.filter(r=>r.valid===true),invalid=all.filter(r=>r.valid===false).length;
  const flows=valid.map(r=>r.flow?.schema==='task40-full-flow-v1'?r.flow:null);
  const values=flows.map(f=>f?.legacy_progress).filter(v=>typeof v==='number'&&Number.isFinite(v)&&v>=0&&v<=100);
  const events=Object.fromEntries(benchmarkTask40FlowStages.map(([id])=>{
    const observed=flows.filter(f=>f?.events?.[id]?.status==='observed').length;
    const notObserved=flows.filter(f=>f?.events?.[id]?.status==='not_observed').length;
    return [id,{observed,notObserved,unknown:valid.length-observed-notObserved}];
  }));
  const verified=pages.every(p=>p.revision===pages[0].revision&&p.research_matrix?.version===benchmarkA4Version);
  if(pages.some(p=>p.research_matrix?.version===benchmarkA4Version)&&!verified)throw Error('完整任务数据版本已更新，请刷新后查看');
  const merge=(group,id,fields)=>Object.fromEntries(fields.map(k=>[k,pages.reduce((n,p)=>n+(p.research_matrix?.[group]?.[id]?.[k]||0),0)]));
  const depths=flows.map(benchmarkOrderedDepth);
  const knownDepths=depths.filter(v=>v!==null);
  const ordered=Object.fromEntries(benchmarkOrderedStages.map(([id],i)=>{
    const eligible=depths.filter(d=>d!==null&&d>=i).length;
    const reached=depths.filter(d=>d!==null&&d>i).length;
    const unknown=flows.filter((f,j)=>depths[j]===i&&f?.events?.[id]?.status!=='not_observed').length;
    return [id,{eligible,reached,unknown}];
  }));
  const door={not_moved:0,partial:0,near_full:0,unknown:0};
  for(const f of flows){const b=f?.door?.bin;door[Object.hasOwn(door,b)?b:'unknown']++;}
  const diagnoses=flows.map(f=>f?.diagnosis?.schema==='task40-failure-diagnosis-v1'?f.diagnosis:null);
  const groupCounts=benchmarkFailureGroups.map(([label,kinds])=>({label,...benchmarkDiagnosticCounts(diagnoses,kinds.map(([id])=>id))}));
  const kindCounts=Object.fromEntries([...benchmarkFailureGroups.flatMap(([,kinds])=>kinds),...benchmarkExtraSymptoms].map(([id])=>[id,benchmarkDiagnosticCounts(diagnoses,[id])]));
  const recovery={recovered:0,not_recovered:0,unknown:0,retry_observed:0};
  for(const d of diagnoses)for(const key of Object.keys(recovery)){
    const n=d?.recovery?.[key];if(Number.isInteger(n)&&n>=0)recovery[key]+=n;
  }
  const operationMVP=Object.fromEntries(benchmarkOperationMVP.map(([id])=>{
    const c={confirmed:0,candidate:0,not_observed:0,unknown:0,not_applicable:0};
    for(const f of flows){const s=f?.operation_mvp?.labels?.[id]?.status;c[Object.hasOwn(c,s)?s:'unknown']++;}
    return [id,c];
  }));
  const firstUnverified=Object.fromEntries(benchmarkOrderedStages.map(([id],i)=>[id,depths.filter(d=>d===i).length]));
  const steps=valid.map(r=>r.steps).filter(v=>Number.isInteger(v)&&v>0);
  const scenes=new Set(valid.map(r=>r.instance_id).filter(v=>v!=null));
  return {total,valid:valid.length,invalid,unknownValidity:total-valid.length-invalid,
    mean:values.length?values.reduce((a,b)=>a+b,0)/values.length:null,
    max:values.length?Math.max(...values):null,progressCount:values.length,events,ordered,door,groupCounts,kindCounts,recovery,
    diagnosisCount:diagnoses.filter(Boolean).length,operationMVP,firstUnverified,evidenceRows:valid,
    verified,official:verified?merge('events','official_success',['observed','not_observed','unknown']):null,
    nativeMotion:verified?Object.fromEntries([...benchmarkFailureGroups.flatMap(([,ks])=>ks),...benchmarkExtraSymptoms].map(([id])=>[id,merge('motion',id,['confirmed','candidate_only','not_observed','unknown'])])):null,
    orderedMean:knownDepths.length?knownDepths.reduce((a,b)=>a+b,0)/knownDepths.length:null,
    orderedMax:knownDepths.length?Math.max(...knownDepths):null,orderedCount:knownDepths.length,
    scenes:scenes.size,sceneCount:valid.filter(r=>r.instance_id!=null).length,
    seeds:valid.filter(r=>r.seed!=null).length,
    steps:steps.length?[Math.min(...steps),Math.max(...steps)]:null,stepCount:steps.length};
}
const benchmarkFlowReadable=r=>r?.stage==='full'&&r.id&&!r.condition&&['complete','completed','existing'].includes(r.state)&&r.valid>0;
const benchmarkFlowCandidates=rows=>rows.filter(r=>r.stage==='full'&&!r.condition);
function benchmarkFlowDefault(rows){
  return rows.find(benchmarkFlowReadable)||rows[0]||null;
}
const benchmarkFlowPercent=v=>v==null?'—':Number(v.toFixed(2))+'%';
function benchmarkTask40FlowTable(columns,diagnosisMode=false){
  const esc=benchmarkEscape;
  if(!columns.length)return '<p class="subtle">尚无完整任务评估记录。</p>';
  const header=columns.map(c=>{
    const selected=c.record,options=c.candidates.filter(r=>r.id).map(r=>
      '<option value="'+esc(r.id)+'"'+(r.id===selected?.id?' selected':'')+'>'+esc(r.name+' · '+(r.valid??0)+'/'+(r.requested??'—')+' · '+(benchmarkFlowReadable(r)?'已完成':r.state==='failed'?'评估失败':r.state||'未完成'))+'</option>').join('');
    const m=c.summary;
    const facts=m?['有效 '+m.valid+'/'+m.total+(m.invalid?' · 无效 '+m.invalid:'')+(m.unknownValidity?' · 有效性未知 '+m.unknownValidity:''),
      '进度可读 '+m.progressCount+'/'+m.valid,
      '实例 '+m.scenes+' 个'+(m.sceneCount<m.valid?'（部分未知）':''),
      '种子可读 '+m.seeds+'/'+m.valid,
      m.steps?'实跑 '+(m.steps[0]===m.steps[1]?m.steps[0]:m.steps.join('–'))+' 步'+(m.stepCount<m.valid?'（部分未知）':''):'',
      selected?.budget!=null?'预算 '+selected.budget+' 步':'预算未登记',selected?.requested!==10||m.valid!==10?'非标准10回合':'',selected?.executionMode?'执行 '+selected.executionMode:''].filter(Boolean).join(' · '):'';
    return '<th scope="col"><strong>'+esc(c.label)+'</strong>'+
      (options?'<select data-rm-flow-batch="'+esc(c.key)+'" aria-label="'+esc(c.label+' 完整任务评估批次')+'">'+options+'</select>':'<small>无已登记批次</small>')+
      (m?'<small class="rf-meta">'+esc(facts)+'</small>':'<small class="rf-meta">'+esc(c.status||'未评估')+'</small>')+
      (selected?.id?'<button type="button" data-rm-eval="'+esc(selected.id)+'" title="'+esc(selected.id)+'">查看评估</button>':'')+'</th>';
  }).join('');
  const metric=(label,render,extra='')=>'<tr class="'+extra+'"><th scope="row">'+esc(label)+'</th>'+columns.map(c=>'<td>'+(c.summary?render(c.summary,c):'<span class="rf-muted">—</span>')+'</td>').join('')+'</tr>';
  const bar=(value,label,detail='')=>'<div class="rf-value"><strong>'+esc(label)+'</strong>'+(detail?'<small>'+esc(detail)+'</small>':'')+'</div>'+
    (value==null?'':'<span class="rf-bar" aria-hidden="true"><i style="width:'+Math.max(0,Math.min(100,value))+'%"></i></span>');
  const anchors=(m,c,id,mode='event')=>{
    if(!c.record?.id)return '';
    const rows=m.evidenceRows.map(r=>{
      const f=r.flow||{}, d=f.diagnosis||{}, k=d.kinds?.[id], e=f.events?.[id]?.first;
      const candidates=mode==='mvp'?[[f.operation_mvp?.labels?.[id]?.status==='confirmed'?'确认':'候选',f.operation_mvp?.labels?.[id]?.tick]]:mode==='motion'?[['确认',k?.first_observed_tick],['候选',k?.first_candidate_tick??(!k?.observed?k?.first_tick:null)]]:
        mode==='recovery'?Object.entries(d.recovery_first_tick||{}).map(([name,tick])=>[name==='recovered'?'已恢复':name==='not_recovered'?'未恢复':'未知',tick]):
        [[e?.source==='legacy_predicate'?'旧判据':'原生',e?.tick]];
      return candidates.filter(([,tick])=>Number.isInteger(tick)).map(([kind,tick])=>
         '<button type="button" data-rm-eval="'+esc(c.record.id)+'" data-rm-episode="'+esc(r.key)+'" data-rm-tick="'+tick+'">回合 '+esc(r.episode_index??r.instance_id??'—')+' · '+tick+' 步 · '+esc(kind)+'</button>').join('');
    }).join('');
    return rows?'<details class="rf-evidence"><summary>回合证据</summary>'+rows+'</details>':'';
  };
  const scores=metric('有序阶段推进（均值）',m=>bar(m.orderedMean==null?null:100*m.orderedMean/benchmarkOrderedStages.length,
    m.orderedMean==null?'—':Number(m.orderedMean.toFixed(2))+'/'+benchmarkOrderedStages.length,
    '可读 '+m.orderedCount+'/'+m.valid),'rf-score')+
    metric('有序阶段推进（最远）',m=>bar(m.orderedMax==null?null:100*m.orderedMax/benchmarkOrderedStages.length,
    m.orderedMax==null?'—':m.orderedMax+'/'+benchmarkOrderedStages.length),'rf-score')+
    metric('历史平均任务进度',m=>bar(m.mean,benchmarkFlowPercent(m.mean),m.progressCount<m.valid?'部分回合可读':''),'rf-score')+
    metric('历史最高任务进度',m=>bar(m.max,benchmarkFlowPercent(m.max)),'rf-score');
  const events=benchmarkTask40FlowStages.map(([id,label])=>metric(label,(m,c)=>{
    const e=m.events[id],known=m.valid-e.unknown;
    return bar(known>0?100*e.observed/known:null,known>0?e.observed+'/'+known:'—',e.unknown?e.unknown+' 回合未知':'')+anchors(m,c,id);
  })).join('')+metric('官方成功率（原口径）',m=>{
    const o=m.official,n=(o?.observed||0)+(o?.not_observed||0);
    return o?bar(n?100*o.observed/n:null,n?o.observed+'/'+n:'—',o.unknown?o.unknown+' 回合未知':''):'—';
  });
  const section=label=>'<tr><th colspan="'+(columns.length+1)+'" scope="colgroup" style="background:var(--wb-hover,transparent)">'+esc(label)+'</th></tr>';
  const ordered=benchmarkOrderedStages.map(([id,label])=>metric(label,m=>{
    const o=m.ordered[id];return bar(o.eligible?100*o.reached/o.eligible:null,o.eligible?o.reached+'/'+o.eligible:'—',
      [o.unknown?o.unknown+' 回合顺序或证据未知':'',m.firstUnverified[id]?m.firstUnverified[id]+' 回合止于此':''].filter(Boolean).join(' · '));
  })).join('');
  const door=[['not_moved','基本未拉动（<3°）'],['partial','打开但未到位（3–<87°）'],['near_full','接近完全打开（≥87°）'],['unknown','门角度证据不足']].map(([id,label])=>metric(label,m=>
    bar(m.valid?100*m.door[id]/m.valid:null,id==='unknown'||m.door.unknown<m.valid?m.door[id]+'/'+m.valid:'—'))).join('');
  const diagnose=(m,c)=>bar(c.covered?100*c.observed/m.valid:null,c.covered?c.observed+' 确认 · '+c.candidate+' 候选':'—',
    '有检测依据（至少一项） '+c.covered+'/'+m.valid);
  const diagnosis=diagnosisMode?section('操作级诊断（仅物理证据；候选与未知分列）')+
    benchmarkOperationMVP.map(([id,label])=>metric(label,(m,c)=>{const a=m.operationMVP?.[id];if(!a)return '—';const known=a.confirmed+a.not_observed;
      return bar(known?100*a.confirmed/known:null,known?a.confirmed+'/'+known+' 确认':'—',a.candidate+' 候选 · '+a.unknown+' 未知 · '+a.not_applicable+' 不适用')+anchors(m,c,id,'mvp');})).join('')+
    section('失效类型（同回合可多标签；候选不算确认）')+
    metric('诊断记录可读',m=>bar(m.valid?100*m.diagnosisCount/m.valid:null,m.diagnosisCount+'/'+m.valid))+
    benchmarkFailureGroups.map(([label,kinds],i)=>metric(label,m=>diagnose(m,m.groupCounts[i]),'rf-score')+
      kinds.map(([id,l])=>metric('　'+l,(m,c)=>{const k=m.nativeMotion?.[id];return (k?bar(null,k.confirmed+' 确认 · '+k.candidate_only+' 候选','有依据 '+(m.valid-k.unknown)+'/'+m.valid+' · 未知 '+k.unknown):diagnose(m,m.kindCounts[id]))+anchors(m,c,id,'motion');})).join('')).join('')+
    section('其他症状（不能单独证明恢复失败）')+
    benchmarkExtraSymptoms.map(([id,label])=>metric(label,(m,c)=>diagnose(m,m.kindCounts[id])+anchors(m,c,id,'motion'))).join('')+
    section('失败后的物理目标恢复（按已识别机会，不按回合）')+
    metric('已恢复 / 可判断机会',(m,c)=>{const r=m.recovery,n=r.recovered+r.not_recovered;return bar(n?100*r.recovered/n:null,n?r.recovered+'/'+n:'—',r.unknown+' 机会未知')+anchors(m,c,null,'recovery');})+
    metric('检出重试次数',m=>bar(null,m.recovery.recovered+m.recovery.not_recovered+m.recovery.unknown?String(m.recovery.retry_observed):'—','仅现有抓取检测器'))+
    metric('持袋下垂 · P50 / P95 / 持续性',m=>bar(null,'—',m.valid+' 回合未知；缺同一步世界末端目标／实测／重力匹配')):
    '';
  const columnsTable=(label,body,key)=>'<section class="rm-training-table rm-flow-table" data-rm-training="'+key+'"><h3>'+label+'</h3>'+
    '<p class="rf-note">每列对应一次完整任务评估。主指标是已验证的有序阶段数（保守下界，不是官方成功率）；条件推进分母为已证实完成前序的回合，证据缺失单列。门角峰值不等于持续开门达标，候选不等于碰撞；定位栏只统计已检出的抓取失败，历史未记录精确把手距离不能判定定位失败。历史进度仅参考；同场景、种子、预算才可严格对照。</p>'+
    '<div class="rm-scroll"><table><thead><tr><th scope="col">评估项目</th>'+header+'</tr></thead><tbody>'+body+'</tbody></table></div></section>';
  const behavior=columnsTable('实际行为事件',events,'full-task-flow')+
    '<details class="rm-flow-details"><summary>有序阶段条件推进与历史进度</summary>'+
    columnsTable('有序阶段条件推进',scores+ordered+section('门开度峰值分布')+door,'full-task-ordered')+'</details>';
  return behavior+(diagnosisMode?columnsTable('运动执行与恢复 · 完整任务失效诊断',diagnosis,'full-task-motion'):'');
}
if(typeof module!=='undefined' && module.exports) module.exports={benchmarkMetrics,benchmarkTable,benchmarkPruneStaleEvaluationURL,benchmarkTask40FlowSummary,benchmarkTask40FlowTable,benchmarkFlowCandidates,benchmarkFlowDefault,benchmarkFlowReadable};
else Object.assign(globalThis,{benchmarkEscape,benchmarkNumber,benchmarkMetrics,benchmarkTable,benchmarkPruneStaleEvaluationURL});

(() => {
  if(typeof window==='undefined') return;
  const holder=document.createElement('div');
  holder.innerHTML=window.__benchmarkHTML;
  delete window.__benchmarkHTML;
  const style=holder.querySelector('style');document.head.appendChild(style);
  const workspace=holder.querySelector('#bench-workspace'), resultSwitch=holder.querySelector('#bench-result-switch'), checks=holder.querySelector('#bench-code-checks');
  document.getElementById('page-results').before(resultSwitch,workspace);
  document.getElementById('page-training').before(checks);

  const el=id=>document.getElementById(id), escape=benchmarkEscape;
  const titles={b1k2026:'BEHAVIOR-1K 2026',b1k:'BEHAVIOR-1K 2025',libero:'LIBERO',mikasa:'MIKASA-Robo',simpler:'SimplerEnv'};
  const status={starting:'启动中',running:'运行中',stopping:'停止中',stopped:'已停止',complete:'检查通过',failed:'检查失败',interrupted:'运行中断'};
  const requestedBenchmark=new URL(location.href).searchParams.get('benchmark');
  let benchmark=Object.hasOwn(titles,requestedBenchmark)?requestedBenchmark:'b1k2026';
  let page=new URL(location.href).searchParams.get('page')||'results', resultMode='policy', selectedId=null, detail=null;
  let sharedLiberoResults=[];
  let nativeRecords=[], nativeJobs=[], nativeSelected=null, nativeRefresh=null, nativeVideo='', nativeEpisode=0, nativeTab='episodes';
  let nativeRefreshedAt=0, nativeSelectionRevision=0, nativeDirectJob=null;
  function nativePollDue(){
    const row=window.workbenchResults?.current();
    return !pollRead && nativeActive(row?._raw?.state) && row._raw.id!==terminalPollId && Date.now()-nativeRefreshedAt>=5000;
  }
  const nativeUnavailableIds=new Set();
  const reviewReads=new Map();
  let reviewRevision=0;
  function invalidateReview(run){reviewRevision++;reviewReads.delete(run);}
  async function humanReview(run,ttl=30000){
    const old=reviewReads.get(run);
    if(old&&Date.now()-old.at<ttl)return old.promise;
    const promise=(async()=>{const response=await fetch('/api/workbench/episode-annotations?'+new URLSearchParams({run}),{cache:'no-store',signal:AbortSignal.timeout(12000)});
      const data=await response.json();if(!response.ok||data.error)throw Error(data.error||'回合标注读取失败');return data;})();
    reviewReads.set(run,{at:Date.now(),promise});
    try{return await promise;}catch(error){if(reviewReads.get(run)?.promise===promise)reviewReads.delete(run);throw error;}
  }
  async function hydrateAnnotations(records){
    const hydrate=async record=>{
      try{
        const current=window.workbenchResults?.current()?._folder;
        const terminal=['complete','completed','failed','stopped','cancelled','paused'].includes(record.status);
        const data=await humanReview(record._folder,terminal&&record._folder!==current?120000:30000);
        window.workbenchBenchmarks.annotate(record,data.annotations||{});
        for(const e of record._episodes||[]){
          const value=data.episodes?.[(record._benchmark==='b1k2026'?'native:':'')+e._annotation_key];
          if(value){e.notes=value.notes?.notes??e.notes??'';e.human_reviewed=Boolean(value.reviewed)&&!value.needs_update;e.human_review_needs_update=Boolean(value.needs_update);}
        }
        return record;
      }
      catch(error){record._annotation_error=error.message;return record;}
    };
    // Bound concurrent I/O and prioritize the selected evaluation.
    const current=window.workbenchResults?.current()?._folder;
    const ordered=[...records].sort((a,b)=>Number(b._folder===current)-Number(a._folder===current));
    let cursor=0;
    await Promise.all(Array.from({length:Math.min(4,ordered.length)},async()=>{
      while(cursor<ordered.length)await hydrate(ordered[cursor++]);
    }));
    return records;
  }
  function exportRecord(record,kind){
    const blob=new Blob([JSON.stringify({schema:1,benchmark:kind,exported_at:new Date().toISOString(),record},null,2)],{type:'application/json;charset=utf-8'});
    const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=String(record.job?.id||record.id||'analysis').replace(/[^A-Za-z0-9_.-]/g,'_')+'__analysis.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  let options=null, jobs=[], busy=false, refreshing=false, tab='metrics', optionsAt=0;
  const selection={};
  const running=s=>['starting','running','stopping'].includes(s);
  const currentKind=()=>benchmark==='b1k'?'code':benchmark;
  const isNative=()=>(benchmark==='b1k' && (page!=='results'||resultMode==='policy')) || (benchmark==='b1k2026' && page==='launch');
  function message(id,text,error=false){el(id).textContent=text;el(id).className='bench-message'+(error?' error':'');}
  async function api(action,body){
    const response=await fetch('/api/benchmarks/'+action,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{cache:'no-store'});
    const data=await response.json();if(!response.ok)throw Error(data.error || '请求失败');return data;
  }
  function route(nextPage){
    page=nextPage;

    if(benchmark==='b1k2026'&&page!=='results')el('video-player').pause();
    if(page==='registry'){
      workspace.hidden=true;checks.hidden=true;resultSwitch.hidden=true;return false;
    }
    if(benchmark==='libero'){
      workspace.hidden=true;checks.hidden=true;resultSwitch.hidden=true;
      for(const name of ['training','launch','results'])el('page-'+name).hidden=name!==page;
      if(page==='launch'){
        window.liberoWorkflow?.mountLaunch();
        updateLaunchForm();void loadOptions();void refreshLaunchJobs();
      }
      if(page==='results'){window.workbenchResults?.set(sharedLiberoResults);void refresh();}
      return page!=='training';
    }
    if(benchmark==='b1k2026'){
      workspace.hidden=true;checks.hidden=true;resultSwitch.hidden=true;
      for(const name of ['training','launch','results'])el('page-'+name).hidden=name!==page;
      if(el('service-overview'))el('service-overview').hidden=false;
      if(el('gpu-overview'))el('gpu-overview').hidden=false;
      stopPreview();
      if(page==='launch'){
        if(!['new','resume'].includes(el('launch-kind').value))el('launch-kind').value='new';
        for(const option of el('inference-device').options)option.hidden=option.disabled=!['local','a100'].includes(option.value);
        if(!['local','a100'].includes(el('inference-device').value)){
          void selectInferenceDevice('a100');
        }
        if(Number(el('inference-port').value)<8000)el('inference-port').value='8033';
        updateInferenceDiagnostics();
        if(!['local','a6000'].includes(el('launch-device').value)){
          el('launch-device').value='local';
          if(typeof launchOptions!=='undefined')launchOptions=null;
        }
        for(const option of el('launch-kind').options)option.hidden=option.disabled=!['new','resume'].includes(option.value);
        updateLaunchForm();
      }
      if(page==='results'){el('result-compare-panel').open=false;renderNativeResults();void refreshNative();}
      return page==='results';
    }
    for(const option of el('launch-kind').options)option.hidden=option.disabled=false;
    for(const option of el('inference-device').options)option.hidden=option.disabled=option.value==='local';
    if(el('inference-device').value==='local'){
      el('inference-port').value='5557';el('launch-host').value='172.28.62.17';el('launch-port').value='5556';
      void selectInferenceDevice('a100');
    }
    updateInferenceDiagnostics();
    if(page!=='results')el('bench-pane-cameras').querySelector('video')?.pause();
    const native=isNative();
    for(const name of ['training','launch','results']) el('page-'+name).hidden=!(native && name===page);
    workspace.hidden=native;
    for(const name of ['training','launch','results']) el('bench-'+name).hidden=native || name!==page;
    checks.hidden=!(benchmark==='b1k' && page==='training');
    resultSwitch.hidden=!(benchmark==='b1k' && page==='results');
    el('bench-policy-results').setAttribute('aria-pressed',String(resultMode==='policy'));
    el('bench-code-results').setAttribute('aria-pressed',String(resultMode==='code'));
    if(el('service-overview'))el('service-overview').hidden=false;
    if(el('gpu-overview'))el('gpu-overview').hidden=false;
    if(!native){stopPreview();el('video-player').pause();}
    if(benchmark==='b1k' && !native){
      el('bench-results-title').textContent='BEHAVIOR-1K · 开发快测';
      el('bench-results-subtitle').textContent='开发快测与正式策略评估分开记录。';
    }
    if(!native || !checks.hidden)void refresh();
    return !native;
  }
  function changeBenchmark(initial=false,updateURL=true,nextPage=page){
    selection[currentKind()]=selectedId;
    const previousBenchmark=benchmark;
    benchmark=el('benchmark-choice').value;
    if(initial || previousBenchmark!==benchmark){

      el('run-search').value='';el('status-filter').value='';el('evaluation-action-message').textContent='';
      if(previousBenchmark==='b1k2026'||benchmark==='b1k2026'){
        const player=el('video-player');stopPreview();player.pause();player.removeAttribute('src');player.load();
        nativeVideo='';videoRun=null;videoFile=null;nativeTab='episodes';
      }
    }
    document.body.dataset.benchmark=benchmark;
    if(previousBenchmark!==benchmark){
      inferenceDraftRevision++;
      inferenceActivity=null;inferenceStatusTarget=null;el('inference-status-dialog').close();
      launchOptions=null;embeddedPreviewKey=null;nativeCheckpointIdentity=null;
      launchJobSnapshot=[];launchDeviceErrors={};allInferenceJobs=[];allInferenceErrors={};
      inferenceOptions=null;inferenceLoading=false;inferenceJobs=[];pendingInference=null;launchServices=[];launchServiceChoice=null;
      el('inference-target-hint').textContent='就绪后自动关联评估';
      for(const id of ['inference-checkpoint','inference-source','inference-python'])el(id).value='';
      selectLaunchView('overview');
      window.workbenchResults?.set([]);renderLaunchOverview();
    }
    if(updateURL){const url=new URL(location.href);url.searchParams.set('benchmark',benchmark);if(previousBenchmark!==benchmark){url.searchParams.delete('lineage_target');url.searchParams.delete('lineage_node');}history.replaceState(null,'',url);}
    el('page-tab-ai').href='/workbench?'+new URLSearchParams({benchmark});
    if(benchmark==='b1k2026'){
      el('benchmark-capability').textContent='N1.7 原生训练记录与评估已接入；正式训练能力以接口为准';
      el('benchmark-choice').title=el('benchmark-capability').textContent;
      el('benchmark-description').textContent='';
      document.querySelector('.page-foot').textContent='GR00T N1.7 · B1K-2026';
      if(initial)route(nextPage);else selectPage(nextPage,updateURL);return;
    }
    selectedId=selection[currentKind()]||null;detail=null;
    if(previousBenchmark!==benchmark){window.workbenchResults?.set([]);if(benchmark==='b1k')void window.refresh();}
    const available=benchmark==='b1k'?'训练、策略推理与闭环评估已接入':benchmark==='libero'?'示教准备、训练与策略评估已接入 · 本机单卡':'环境、训练与策略接口待接入';
    el('benchmark-capability').textContent=available;
    el('benchmark-choice').title=available;
    document.querySelector('.page-foot').textContent=benchmark==='b1k'?'GR00T N1.6 · B1K-2025 · 调试记录与正式评估分别标记':titles[benchmark]+' · '+available;
    el('benchmark-description').textContent=benchmark==='b1k'?'沿用现有数据、权重与评估记录；训练页提供开发快测。':benchmark==='libero'?'Franka 末端控制 · 固定初态 · 双相机；结果与 B1K 独立。':'保留相同三步流程，接入后在当前 benchmark 下操作。';
    for(const name of ['training','launch','results']) el('bench-'+name+'-title').textContent=titles[benchmark]+' · '+{training:'训练',launch:'推理评估',results:'评估结果'}[name];
    el('bench-training-description').textContent=benchmark==='libero'?'当前已接通 LIBERO 环境检查。LIBERO 示教数据、动作归一化和 Franka 机器人接口尚未接入训练器。':titles[benchmark]+' 的数据、机器人接口和训练配置尚未接入。';
    el('bench-training-next').textContent=benchmark==='libero'?'先检查环境，再准备示教与策略适配。':'可以切换到已接入的 benchmark 继续使用工作台。';
    el('bench-policy-title').textContent=benchmark==='libero'?'GR00T / Memory · LIBERO':'推理接口待接入';
    el('bench-policy-description').textContent=benchmark==='libero'?'选择 LIBERO 训练权重，自动加载策略并评估，结束后释放模型。':'当前没有可启动的策略与环境。';
    el('bench-libero-form').hidden=benchmark!=='libero';el('bench-not-connected').hidden=benchmark==='libero';
    el('bench-gpu-refresh').hidden=benchmark!=='libero';
    el('bench-results-subtitle').textContent=benchmark==='b1k'?'开发快测与正式策略评估分开记录。':benchmark==='libero'?'数据准备、训练、策略评估分别记录；短回合调试不计入完整时长成功率。':'该 benchmark 暂无已接入的运行记录。';
    el('bench-pane-cameras').querySelector('video')?.pause();
    stopPreview();el('video-player').pause();
    if(initial)route(nextPage);else selectPage(nextPage,updateURL);
    renderList();renderDetail();
    if(isNative())void window.refresh();
  }
  // Native records use the shared result adapter for review and preview.
  const nativeResultJob=()=>window.workbenchResults?.current()?._raw||null;
  function nativeSetTab(name){window.workbenchResults?.tab(name);}
  function renderNativeResults(directoryOnly=false,inspectedMember=null){
    if(benchmark!=='b1k2026')return;
    const target=nativeSelected&&nativeRecords.find(r=>r._raw.id===nativeSelected||r._logical_batch?.job_ids.includes(nativeSelected));
    window.workbenchResults?.set(nativeRecords,target?target._folder:undefined,directoryOnly,inspectedMember);
    if(!directoryOnly)renderLaunchTemplates();
    nativeSelected=null;
  }
  // Compact Train-level matrix; protocol details remain available on demand.
  let matrixCoverage=[],matrixRun='',matrixPeer='',matrixPeer2='',matrixPeer3='',matrixView='checkpoint',matrixMetric='success',matrixStep='',matrixSelection='',matrixCatalog=[],matrixCatalogAt=0,matrixCatalogRead=null,matrixRegistry=[],matrixWeights=[],matrixShowNavigation=false;
  const matrixFlowBatch=new Map(),matrixFlowCache=new Map();
  let matrixFlowQueue=Promise.resolve(),matrixFlowWanted=new Set();
  const matrixStatus={complete:'已完成',completed:'已完成',existing:'已完成',running:'评估中',evaluating:'评估中',starting:'启动中',submitting:'提交中',waiting_resources:'等待资源',waiting_checkpoint:'等待权重',waiting_previous_evaluation:'等待前序',queued:'排队中',review:'待核查',history_missing:'旧记录，无可读结果',paused:'已暂停',failed:'失败',stopped:'已停止',interrupted:'中断'};
  const matrixActive=new Set(['running','evaluating','starting','submitting','waiting_resources','waiting_checkpoint','waiting_previous_evaluation','queued','pending','resume_queued','resume_submitting']);
  const matrixFormal=r=>r&&['complete','completed','existing'].includes(r.state)&&r.requested>0&&r.valid===r.requested&&r.success!=null;
  const matrixRoot=run=>String(run||'').replace(/__(append|correction)\d+$/,'');
  const matrixLabel=run=>matrixRoot(run).replace(/^b1k2026__v0__v(\d)(\d)__train(\d+)$/,'V$1.$2 / Train$3');
  const matrixStepLabel=step=>step%1000===0?step/1000+'k':String(step);
  async function loadMatrixCatalog(){
    if(matrixCatalogRead||Date.now()-matrixCatalogAt<30000)return;
    matrixCatalogRead=(async()=>{
      const adapter=window.workbenchBenchmarks.get('b1k2026').training;
      const registryRead=fetch('/api/b1k2026/stages/options?task=40&device=local',{cache:'no-store',signal:AbortSignal.timeout(20000)}).then(r=>r.json()).then(d=>{if(d.available&&Array.isArray(d.stages))matrixRegistry=d.stages.filter(s=>typeof s.stage_id==='string'&&typeof s.label==='string');}).catch(()=>{});
      const weightsRead=fetch('/api/inference/options?device=a100&benchmark=b1k2026',{cache:'no-store',signal:AbortSignal.timeout(25000)}).then(r=>r.json()).then(d=>{if(Array.isArray(d.checkpoints))matrixWeights=d.checkpoints;}).catch(()=>{});
      const results=await Promise.allSettled(adapter.devices.map(async device=>{
        const r=await fetch(adapter.api('jobs',device),{cache:'no-store',signal:AbortSignal.timeout(20000)});
        const d=await r.json();if(!r.ok||!Array.isArray(d.jobs))throw Error('训练列表不可查');
        return adapter.jobs(d.jobs);
      }));
      const found=results.filter(r=>r.status==='fulfilled').flatMap(r=>r.value);
      if(results.some(r=>r.status==='fulfilled')){matrixCatalog=found;matrixCatalogAt=Date.now();}
      await Promise.all([registryRead,weightsRead]);
    })();
    try{await matrixCatalogRead;}finally{matrixCatalogRead=null;}
  }
  function matrixModel(){
    const api=window.trainingEvaluationMatrix;if(!api)return null;
    const adapter=window.workbenchBenchmarks?.get('b1k2026')?.results;
    const allowed=job=>adapter&&typeof window.workbenchResults?.researchVisible==='function'
      ?window.workbenchResults.researchVisible(adapter.normalize(job))
      :!job.engineering_only&&!job.engineering_smoke&&job.research_denominator_eligible!==false&&
        !['engineering','no_valid_result','unverified','archived'].includes(job.evaluation_category);
    const includeArchived=el('result-show-archived').checked;
    const archivedIds=new Set(nativeJobs.filter(job=>job.display_archived===true).map(job=>job.id));
    const visibleJobs=nativeJobs.filter(job=>(includeArchived||job.display_archived!==true)&&allowed(job));
    const visibleIds=new Set(visibleJobs.map(job=>job.id));
    const hiddenIds=new Set(nativeJobs.filter(job=>!visibleIds.has(job.id)).map(job=>job.id));
    const exclusions=new Set(['review','failed','blocked','no_valid_result','history_missing','history_unverified','unverified','submission_unknown']);
    const coverage=matrixCoverage.filter(q=>!hiddenIds.has(q.job_id)&&!exclusions.has(q.queue_state)&&q.engineering_only!==true&&q.research_denominator_eligible!==false);
    const rows=api.matrixRows({jobs:visibleJobs,evaluation_coverage:coverage})
      .map(row=>archivedIds.has(row.id)?{...row,name:'已归档 · '+row.name}:row);
    const groups=new Map();
    const add=(run,step,note)=>{
      if(!/^b1k2026__v0__v\d{2}__train\d+(?:__(?:append|correction)\d+)?$/.test(String(run)))return;
      const key=matrixRoot(run);if(!groups.has(key))groups.set(key,{key,runs:new Set(),steps:new Set(),note:''});
      const g=groups.get(key);g.runs.add(run);
      if(Number.isInteger(step)&&step>0)g.steps.add(step);
      if(note)g.note=note;
    };
    rows.forEach(r=>add(r.run,r.step));
    for(const point of matrixWeights){const id=api.matrixIdentity({checkpoint:point.path});if(id)add(id.run,id.step);}
    for(const j of matrixCatalog){
      const run=j.run||j.id;
      if(!['formal_training','additive_training'].includes(j.category)||!(j.tasks||[j.task??j.task_id]).map(String).includes('40'))continue;
      add(run,null,j.experiment_note||j.notes);
      for(const step of j.checkpoint_steps||[])add(run,Number(step));
      const point=api.matrixIdentity(j);if(point)add(point.run,point.step);
    }
    return {api,rows,groups:[...groups.values()].sort((a,b)=>matrixLabel(a.key).localeCompare(matrixLabel(b.key),undefined,{numeric:true}))};
  }

  const matrixFlowMode=()=>matrixMetric==='flow'||matrixMetric==='diagnosis';
  const matrixFlowKey=id=>matrixMetric==='diagnosis'?'diagnosis:'+id:id;
  async function readMatrixFlow(id,diagnosis=false){
    const pages=[];let offset=0;
    do{
      const response=await fetch('/api/task40-flow?'+new URLSearchParams({run:'b1k2026/'+id,offset:String(offset),...(diagnosis?{diagnosis:'1'}:{})}),
        {cache:'no-store',signal:AbortSignal.timeout(60000)});
      const data=await response.json();
      if(!response.ok||data.error)throw Error(data.error||'完整任务流程读取失败');
      if(data.schema!=='task40-full-flow-v1'||data.offset!==offset||!Array.isArray(data.rows))throw Error('完整任务流程格式异常');
      pages.push(data);
      const next=data.next_offset;
      if(next==null)break;
      if(!Number.isInteger(next)||next<=offset||next!==offset+data.rows.length||next>=data.total)throw Error('完整任务流程分页异常');
      offset=next;
    }while(true);
    return benchmarkTask40FlowSummary(pages);
  }
  function requestMatrixFlow(key,host){
    const diagnosis=key.startsWith('diagnosis:'),id=diagnosis?key.slice(10):key;
    if(matrixFlowCache.has(key))return;
    const entry={state:'loading'};
    matrixFlowCache.set(key,entry);
    matrixFlowQueue=matrixFlowQueue.catch(()=>{}).then(async()=>{
      if(!matrixFlowWanted.has(key)||!matrixFlowMode()||benchmark!=='b1k2026'||page!=='results'||!el('result-compare-panel')?.open){
        if(matrixFlowCache.get(key)===entry)matrixFlowCache.delete(key);
        return;
      }
      try{entry.summary=await readMatrixFlow(id,diagnosis);entry.state='ready';}
      catch(error){entry.state='error';entry.message=error.message||'读取失败';}
      finally{
        if(matrixFlowWanted.has(key)&&matrixFlowMode()&&benchmark==='b1k2026'&&page==='results'&&el('result-compare-panel')?.open)paintResultMatrix(host);
      }
    });
  }
  function fullFlowColumns(api,rows,columns){
    return columns.map(col=>{
      const key=col.g.key+'|'+col.step,candidates=benchmarkFlowCandidates(api.matrixCell(rows,[...col.g.runs],col.step,'full'));
      const record=candidates.find(r=>r.id&&r.id===matrixFlowBatch.get(key))||benchmarkFlowDefault(candidates);
      const entry=record&&matrixFlowCache.get(matrixFlowKey(record.id));
      const status=record?(benchmarkFlowReadable(record)?entry?.state==='ready'?'已读取':entry?.state==='error'?'读取失败 · '+entry.message:'正在读取流程…':matrixStatus[record.state]||'未完成'):'未评估';
      return {key,label:matrixLabel(col.g.key)+' · '+matrixStepLabel(col.step),candidates,record,status,summary:entry?.state==='ready'&&benchmarkFlowReadable(record)?entry.summary:null};
    });
  }
  function matrixStyle(){
    if(document.getElementById('compact-result-matrix-style'))return;
    const style=document.createElement('style');style.id='compact-result-matrix-style';
    style.textContent=`
#page-results #result-compare-panel[data-matrix="true"][open]{padding:10px 12px}
#page-results #result-compare-panel[data-matrix="true"]>summary{margin-bottom:8px}
#result-compare-content .rm-head{align-items:center;gap:8px;margin:0 0 8px;flex-wrap:wrap}
#result-compare-content .rm-head h2{font-size:15px;margin:0;line-height:1.4}
#result-compare-content .rm-summary{font-size:11px;color:var(--muted);font-variant-numeric:tabular-nums;display:flex;gap:9px;flex-wrap:wrap}
#result-compare-content .rm-summary b{color:var(--ink)}
#result-compare-content .rm-controls{align-items:center;gap:6px;margin:0 0 6px;padding:0;background:none}
#result-compare-content .rm-controls label{flex-direction:row;align-items:center;gap:4px;white-space:nowrap}
#result-compare-content .rm-controls select{font-size:11px;min-height:26px;max-width:180px;padding:2px 5px}
#result-compare-content .rm-controls button{font-size:11px;min-height:26px;padding:2px 6px}
#result-compare-content .rm-scroll{max-height:none;width:100%;overflow:auto;border-radius:5px}
#result-compare-content .rm-training-table{margin:0 0 12px}
#result-compare-content .rm-training-table h3{font-size:12px;font-weight:650;display:flex;align-items:center;gap:8px;margin:6px 0 4px;color:var(--ink)}
#result-compare-content .rm-training-table h3 small{font-size:10px;font-weight:400;color:var(--muted)}
#result-compare-content .rm-scroll table{width:100%;table-layout:fixed}
#result-compare-content .rm-scroll th,#result-compare-content .rm-scroll td{min-width:68px;padding:2px 3px;vertical-align:middle}
#result-compare-content .rm-scroll thead th{padding:4px 3px;font-size:11px;line-height:1.3}
#result-compare-content .rm-scroll th:first-child{min-width:68px;width:94px;padding:3px 6px;font-size:11px}
#result-compare-content .rm-scroll tr:last-child th,#result-compare-content .rm-scroll tr:last-child td{border-top:0}
#result-compare-content .rm-scroll tr.rm-full th,#result-compare-content .rm-scroll tr.rm-full td{border-bottom:1px solid var(--line)}
#result-compare-content .rm-column-sub{display:block;font-size:10px;font-weight:400;color:var(--muted);white-space:nowrap}
#result-compare-content .rm-cell{min-height:28px;height:auto;flex-direction:row;gap:4px;border-radius:3px;padding:3px 4px;line-height:1.2;white-space:nowrap}
#result-compare-content .rm-cell strong{font-size:12px;font-weight:650}
#result-compare-content .rm-cell small{font-size:10px;line-height:1.15}
#result-compare-content .rm-cell[data-state="done"],#result-compare-content .rm-cell[data-state="partial"],#result-compare-content .rm-cell[data-state="active"]{background:transparent;border-color:var(--line);color:var(--ink)}
#result-compare-content .rm-cell[data-state] strong{color:var(--ink)}
#result-compare-content .rm-cell[data-state="active"]{border-style:solid;background:var(--wb-hover,transparent)}
#result-compare-content .rm-cell[data-state="empty"]{background:transparent;border:1px dashed var(--line)}
#result-compare-content .rm-cell[data-state="empty"] strong{color:var(--muted)}
#result-compare-content .rm-legend i[data-state]{background:transparent;border-color:var(--line)}
#result-compare-content .rm-legend{gap:9px;margin:6px 0;font-size:10px}
#result-compare-content .rm-legend i{width:9px;height:9px}
#result-compare-content .rm-hint,#result-compare-content .rm-selected{padding:6px 0;margin:0;font-size:11px}
#result-compare-content .rm-record{padding:6px 0}
#result-compare-content .rm-record p{margin:3px 0 0}
#result-compare-content .rm-flow-table table{table-layout:fixed;min-width:810px}
#result-compare-content .rm-flow-table th,#result-compare-content .rm-flow-table td{padding:7px 9px;overflow-wrap:anywhere;white-space:normal;overflow:hidden}
#result-compare-content .rm-flow-table th:first-child{min-width:140px;width:140px}
#result-compare-content .rm-flow-table thead th{vertical-align:top}
#result-compare-content .rm-flow-table th select{box-sizing:border-box;display:block;width:100%;max-width:210px;margin:5px auto 2px;font-size:11px}
#result-compare-content .rm-flow-table th button{display:block;margin:4px auto 0;font-size:10px;min-height:24px}
#result-compare-content .rf-meta{display:block;font-size:10px;color:var(--muted);font-weight:400;max-width:210px;white-space:normal;line-height:1.4;margin:3px auto}
#result-compare-content .rf-note{margin:5px 0 10px;color:var(--muted);font-size:11px;line-height:1.5}
#result-compare-content .rf-value{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;font-variant-numeric:tabular-nums}
#result-compare-content .rf-value small,#result-compare-content .rf-muted{max-width:100%;white-space:normal;color:var(--muted);font-size:10px;font-weight:400}
#result-compare-content .rf-bar{display:block;height:4px;background:var(--line);margin:4px 0 0;border-radius:3px;overflow:hidden}
#result-compare-content .rf-bar i{display:block;height:100%;background:#4b84b6;border-radius:3px}
#result-compare-content .rf-evidence summary,#result-compare-content .rm-flow-details summary{cursor:pointer;color:var(--muted);font-size:11px;padding:4px}
#result-compare-content .rf-evidence button{display:block;max-width:100%;white-space:normal;text-align:left;margin:3px 0}
#result-compare-content .rf-score td{background:var(--wb-hover,transparent)}
#result-compare-content .rf-score .rf-value strong{font-size:15px}
@media(max-width:780px){#result-compare-content .rm-controls select{max-width:145px}#result-compare-content .rm-scroll th,#result-compare-content .rm-scroll td{min-width:62px}#result-compare-content .rm-scroll th:first-child{min-width:64px}}
`;
    document.head.appendChild(style);
  }
  function matrixDisplay(r,metric){
    if(!r)return {value:'—',sub:'',state:'empty',score:''};
    const active=matrixActive.has(r.state),formal=matrixFormal(r);
    const running=['running','evaluating','starting','submitting'].includes(r.state);
    const pct=r.success!=null&&r.valid>0?Math.round(100*r.success/r.valid):null;
    let value='—',sub='';
    if(active){value=running?(r.valid??0)+'/'+(r.requested??10):'排队';sub=running?'运行':'';}
    else if(metric==='coverage')value=(r.valid??0)+'/'+(r.requested??'—');
    else if(metric==='success'&&r.stage==='full')value=r.progress==null?'—':Math.round(r.progress)+'%';
    else if(metric==='success'&&pct!==null)value=pct+'%';
    else if(metric==='drift'||metric==='limits')value=r[metric]!=null&&r.valid>0?r[metric]+'/'+r.valid:'未统计';
    if(!active&&!formal){sub=(r.valid??0)+'/'+(r.requested??10);if(metric==='success'||!r.valid){value=matrixStatus[r.state]||'未完成';if(['complete','completed','existing'].includes(r.state))value='不足10';if(!r.valid)sub='';}}
    return {value,sub,state:active?'active':formal?'done':'partial',score:formal&&metric==='success'&&pct!==null?(pct<30?'low':pct<80?'mid':'high'):''};
  }
  function replaceMatrixMarkup(host,html){
    if(host._matrixHTML===html)return;
    const active=host.ownerDocument.activeElement;
    const key=node=>node?.id?'id:'+node.id:node?.dataset?.rmFlowBatch!=null?'flow:'+node.dataset.rmFlowBatch:node?.dataset?.rmCell!=null?'cell:'+node.dataset.rmCell:node?.dataset?.rmEval!=null?'eval:'+node.dataset.rmEval:null;
    const focusKey=active&&host.contains(active)?key(active):null;
    const scroll=new Map([...host.querySelectorAll('[data-rm-training]')].map(s=>[s.dataset.rmTraining,{left:s.querySelector('.rm-scroll')?.scrollLeft||0,top:s.querySelector('.rm-scroll')?.scrollTop||0}]));
    host.innerHTML=html;
    host._matrixHTML=html;
    if(focusKey){
      [...host.querySelectorAll('select[id],button[id],[data-rm-cell],[data-rm-eval],[data-rm-flow-batch]')].find(node=>key(node)===focusKey)?.focus({preventScroll:true});
    }
    host.querySelectorAll('[data-rm-training]').forEach(s=>{const pane=s.querySelector('.rm-scroll');if(pane){const saved=scroll.get(s.dataset.rmTraining);pane.scrollLeft=saved?.left||0;pane.scrollTop=saved?.top||0;}});
  }
  function paintResultMatrix(host,requestedRun){
    if(!host)return;
    matrixStyle();
    const model=matrixModel();
    if(!model){host._matrixHTML=null;host.textContent='评估矩阵模块尚未加载，请刷新工作台。';return;}
    const {api,rows,groups}=model;
    if(requestedRun&&groups.some(g=>g.key===matrixRoot(requestedRun))&&matrixRun!==matrixRoot(requestedRun)){matrixRun=matrixRoot(requestedRun);matrixSelection='';}
    if(!groups.some(g=>g.key===matrixRun))matrixRun=groups.find(g=>rows.some(r=>matrixRoot(r.run)===g.key&&matrixActive.has(r.state)))?.key||groups.at(-1)?.key||'';
    const own=groups.find(g=>g.key===matrixRun);
    if(!own){host._matrixHTML=null;host.innerHTML='<h2>评估能力矩阵</h2><p class="subtle">暂无关联训练或评估记录。</p>';return;}
    const others=groups.filter(g=>g.key!==own.key);
    if(!others.some(g=>g.key===matrixPeer))matrixPeer='';
    if(!others.some(g=>g.key===matrixPeer2)||matrixPeer2===matrixPeer)matrixPeer2='';
    if(matrixView==='compare'&&!matrixPeer&&others.length)matrixPeer=others.find(g=>matrixLabel(g.key).split(' / ')[0]!==matrixLabel(own.key).split(' / ')[0])?.key||others[0].key;
    if(!others.some(g=>g.key===matrixPeer3)||[matrixPeer,matrixPeer2].includes(matrixPeer3))matrixPeer3='';
    const compared=[own,...[matrixPeer,matrixPeer2,matrixPeer3].map(key=>others.find(g=>g.key===key)).filter(Boolean)];
    const steps=[...new Set(compared.flatMap(g=>[...g.steps]))].sort((a,b)=>a-b);
    if(matrixStep!=='all'&&!steps.includes(Number(matrixStep)))matrixStep='all';
    const tableGroups=matrixView==='compare'?compared:[own];
    const tableSteps=matrixView==='compare'?(matrixStep==='all'?steps:[Number(matrixStep)]):[...own.steps].sort((a,b)=>a-b);
    const columns=tableGroups.flatMap(g=>tableSteps.map(step=>({g,step,label:matrixStepLabel(step)})));
    const shortNames={'task040_a0a78df61be3':'移动至微波炉','task040_8f4e844fcf43':'开门','task040_ab4451098817':'移动至袋子','task040_1967bff4ce71':'抓袋','task040_614082a26265':'持袋移动','task040_188a33b94c78':'放袋','task040_ffd654eaff30':'关门','task040_b57d225aa65a':'开机'};
    const core=['full','task040_8f4e844fcf43','task040_1967bff4ce71','task040_188a33b94c78','task040_ffd654eaff30','task040_b57d225aa65a'];
    const names=new Map(Object.entries(shortNames));
    for(const stage of matrixRegistry)if(!names.has(stage.stage_id))names.set(stage.stage_id,stage.label);
    for(const row of rows.filter(r=>compared.some(g=>g.runs.has(r.run))))if(row.stage!=='full'&&!names.has(row.stage))names.set(row.stage,row.stage);
    names.set('full','完整任务');
    const extra=[...names.keys()].filter(id=>!core.includes(id));
    const stageRows=[...core,...(matrixShowNavigation?extra:[])].map(id=>[id,names.get(id)]);
    const cells=[];
    // A door-intervention or short diagnostic is not a substitute for the standard row.
    const representative=matches=>matches.find(r=>!r.condition&&matrixFormal(r))||matches.find(r=>!r.condition&&matrixActive.has(r.state))||matches.find(r=>!r.condition)||null;
    const renderBody=tableColumns=>stageRows.map(([stage,label])=>'<tr'+(stage==='full'?' class="rm-full"':'')+'><th scope="row">'+escape(label)+'</th>'+tableColumns.map(col=>{
      const matches=api.matrixCell(rows,[...col.g.runs],col.step,stage),baseline=matrixView==='compare'?representative(api.matrixCell(rows,[...own.runs],col.step,stage)):null;
      const protocol=api.matrixProtocolKey(baseline),matched=protocol&&matches.find(r=>!r.condition&&matrixFormal(r)&&api.matrixProtocolKey(r)===protocol&&r.requested===baseline.requested&&r.valid===baseline.valid);
      const peer=matrixView==='compare'&&col.g!==own,r=peer?(matched||representative(matches)):representative(matches),different=peer&&matrixFormal(baseline)&&matrixFormal(r)&&!matched;
      const d=matrixDisplay(r,matrixMetric),key=col.g.key+'|'+col.step+'|'+stage;
      const state=different?'partial':d.state;
      cells.push({key,label,col,matches,state,formal:matrixFormal(r)});
      const description=[matrixLabel(col.g.key),matrixStepLabel(col.step),label,d.value,d.sub,different?'协议待对齐':'',matches.length?matches.length+'条记录':''].filter(Boolean).join(' · ');
      return '<td><button type="button" class="rm-cell" data-rm-cell="'+escape(key)+'" data-state="'+state+'" data-score="'+d.score+'" title="'+escape(description)+'" aria-label="'+escape(description)+'" aria-pressed="'+String(key===matrixSelection)+'"><strong>'+escape(d.value)+'</strong>'+(d.sub||different?'<small>'+escape(different?'协议不同':d.sub)+'</small>':'')+'</button></td>';
    }).join('')+'</tr>').join('');
    const table=tableGroups.map((g,i)=>{
      const tableColumns=columns.filter(col=>col.g===g);
      const body=renderBody(tableColumns);
      return '<section class="rm-training-table" data-rm-training="'+escape(g.key)+'"><h3>'+escape(matrixLabel(g.key))+'<small>'+ (i===0?'当前训练':'对照 '+i) +'</small></h3><div class="rm-scroll"><table><thead><tr><th scope="col">评估项目</th>'+tableColumns.map(col=>'<th scope="col">'+escape(col.label)+'<span class="rm-column-sub">'+cells.filter(c=>c.col===col&&c.formal).length+'/'+stageRows.length+' 完成</span></th>').join('')+'</tr></thead><tbody>'+body+'</tbody></table></div></section>';
    }).join('');
    const flowMode=matrixFlowMode(),flowColumns=flowMode?fullFlowColumns(api,rows,columns):[];
    matrixFlowWanted=new Set(flowColumns.filter(c=>benchmarkFlowReadable(c.record)).map(c=>matrixFlowKey(c.record.id)));
    const done=cells.filter(c=>c.formal).length,active=cells.filter(c=>c.state==='active').length,partial=cells.filter(c=>!c.formal&&c.state==='partial').length,missing=cells.filter(c=>c.state==='empty').length;
    const opts=(list,value,empty)=> (empty?'<option value="">'+escape(empty)+'</option>':'')+list.map(g=>'<option value="'+escape(g.key)+'" '+(g.key===value?'selected':'')+'>'+escape(matrixLabel(g.key))+'</option>').join('');
    const control='<div class="rm-controls"><label>当前训练<select id="rm-run">'+opts(groups,own.key)+'</select></label><div class="rm-toggle"><button id="rm-single" type="button" aria-pressed="'+String(matrixView==='checkpoint')+'">单训练</button><button id="rm-compare" type="button" aria-pressed="'+String(matrixView==='compare')+'">训练对照</button></div><label>指标<select id="rm-metric">'+[['success','任务进度 / 阶段成功率'],['flow','完整任务阶段达成'],['diagnosis','完整任务失效诊断'],['drift','漂移回合'],['limits','关节越限'],['coverage','评估进度']].map(([v,l])=>'<option value="'+v+'" '+(matrixMetric===v?'selected':'')+'>'+l+'</option>').join('')+'</select></label><button id="rm-flow" type="button" aria-pressed="'+String(flowMode)+'">完整任务流程</button><button id="rm-navigation" type="button" '+(flowMode?'hidden ':'')+'aria-pressed="'+String(matrixShowNavigation)+'">'+(matrixShowNavigation?'收起导航':'导航 +'+extra.length)+'</button><button id="rm-refresh" type="button">刷新</button></div>'+
      (matrixView==='compare'?'<div class="rm-controls"><label>对照训练<select id="rm-peer">'+opts(others.filter(g=>![matrixPeer2,matrixPeer3].includes(g.key)),matrixPeer,'选择对照')+'</select></label><label>第二对照<select id="rm-peer2">'+opts(others.filter(g=>![matrixPeer,matrixPeer3].includes(g.key)),matrixPeer2,'不添加')+'</select></label><label>第三对照<select id="rm-peer3">'+opts(others.filter(g=>![matrixPeer,matrixPeer2].includes(g.key)),matrixPeer3,'不添加')+'</select></label><label>权重<select id="rm-step"><option value="all" '+(matrixStep==='all'?'selected':'')+'>全部</option>'+steps.map(s=>'<option value="'+s+'" '+(String(s)===matrixStep?'selected':'')+'>'+matrixStepLabel(s)+'</option>').join('')+'</select></label></div>':'');
    const selected=cells.find(c=>c.key===matrixSelection);if(matrixSelection&&!selected)matrixSelection='';
    const detail=selected?'<div class="rm-selected" role="region" aria-label="选中评估详情"><strong>'+escape(matrixLabel(selected.col.g.key)+' · '+matrixStepLabel(selected.col.step)+' · '+selected.label)+'</strong>'+(selected.matches.length?selected.matches.map((r,i)=>'<div class="rm-record"><div><b>'+escape(r.name)+'</b> · '+escape(matrixStatus[r.state]||r.state||'未知')+'<p>'+escape([r.valid!=null?'有效 '+r.valid+'/'+(r.requested??'—'):null,r.stage==='full'&&r.progress!=null?'任务进度 '+Math.round(r.progress)+'%':r.success!=null&&r.valid>0?'成功 '+r.success+'/'+r.valid:null,r.drift!=null?'漂移 '+r.drift:'漂移未统计',r.limits!=null?'越限 '+r.limits:'越限未统计'].filter(Boolean).join(' · '))+'</p><p>'+escape([r.protocol,r.seed!=null?'Seed '+r.seed:null,r.budget!=null?r.budget+'步':null,r.condition?'门状态 '+r.condition:null,r.capture?'快照 '+r.capture:null].filter(Boolean).join(' · '))+'</p></div>'+(r.id?'<button type="button" data-rm-eval="'+escape(r.id)+'" title="评估记录 '+escape(r.id)+'">查看评估</button>':'')+'</div>').join(''):'<p class="subtle">该能力尚无评估记录。</p>')+'</div>':'<p class="rm-hint">点击任一单元格，查看该能力的全部评估和录像入口。</p>';
    const html=flowMode?'<div class="rm-head"><h2>'+(matrixMetric==='diagnosis'?'完整任务失效诊断':'完整任务阶段达成')+'</h2><div class="rm-summary">已读取 '+flowColumns.filter(c=>c.summary).length+'/'+flowColumns.length+' 列</div></div>'+control+benchmarkTask40FlowTable(flowColumns,matrixMetric==='diagnosis'):
      '<div class="rm-head"><h2>评估能力矩阵</h2><div class="rm-summary"><span>已完成 <b>'+done+'/'+cells.length+'</b></span><span>进行中 <b>'+active+'</b></span><span>未完成 <b>'+partial+'</b></span><span>缺失 <b>'+missing+'</b></span><span>剩余 <b>'+(cells.length-done)+'</b></span></div></div>'+control+(columns.length?table:'<p class="subtle">尚无可显示的 checkpoint。</p>')+'<div class="rm-legend"><span>完整任务：平均任务进度；专项：10回合成功率</span><span><i data-state="active"></i> 运行 / 排队</span><span><i data-state="partial"></i> 不完整 / 协议不同</span><span><i data-state="empty"></i> 未评估</span></div>'+detail;
    replaceMatrixMarkup(host,html);
    const change=(id,fn)=>{const e=host.querySelector('#'+id);if(e)e.onchange=()=>{fn(e.value);matrixSelection='';paintResultMatrix(host);};};
    function enterFlow(){
      if(matrixView==='checkpoint'){
        matrixView='compare';
        matrixStep=String([...own.steps].sort((a,b)=>b-a)[0]||steps.at(-1)||'all');
      }else if(matrixStep==='all')matrixStep=String(steps.at(-1)||'all');
      const peerCandidates=others.map(g=>({g,r:api.matrixCell(rows,[...g.runs],Number(matrixStep),'full').find(benchmarkFlowReadable)}))
        .filter(v=>v.r).sort((a,b)=>String(b.r.updated||'').localeCompare(String(a.r.updated||'')));
      if(!matrixPeer)matrixPeer=peerCandidates[0]?.g.key||'';
      if(!matrixPeer2)matrixPeer2=peerCandidates.find(v=>v.g.key!==matrixPeer)?.g.key||'';
      if(!matrixPeer3)matrixPeer3=peerCandidates.find(v=>![matrixPeer,matrixPeer2].includes(v.g.key))?.g.key||'';
      matrixMetric='diagnosis';
    }
    change('rm-run',v=>matrixRun=v);change('rm-peer',v=>matrixPeer=v);change('rm-peer2',v=>matrixPeer2=v);change('rm-peer3',v=>matrixPeer3=v);change('rm-step',v=>matrixStep=v);
    change('rm-metric',v=>{if(v==='flow'||v==='diagnosis'){enterFlow();matrixMetric=v;}else matrixMetric=v;});
    host.querySelector('#rm-flow').onclick=()=>{if(flowMode)matrixMetric='success';else enterFlow();matrixSelection='';paintResultMatrix(host);};
    host.querySelectorAll('[data-rm-flow-batch]').forEach(select=>select.onchange=()=>{matrixFlowBatch.set(select.dataset.rmFlowBatch,select.value);paintResultMatrix(host);});
    for(const id of matrixFlowWanted)requestMatrixFlow(id,host);
    host.querySelector('#rm-single').onclick=()=>{matrixView='checkpoint';matrixSelection='';paintResultMatrix(host);};
    host.querySelector('#rm-compare').onclick=()=>{matrixView='compare';matrixSelection='';paintResultMatrix(host);};
    host.querySelector('#rm-navigation').onclick=()=>{matrixShowNavigation=!matrixShowNavigation;matrixSelection='';paintResultMatrix(host);};
    host.querySelector('#rm-refresh').onclick=async()=>{matrixCatalogAt=0;if(flowMode)for(const id of matrixFlowWanted)if(matrixFlowCache.get(id)?.state!=='loading')matrixFlowCache.delete(id);await Promise.all([loadMatrixCatalog(),refreshNative()]);paintResultMatrix(host);};
    host.querySelectorAll('[data-rm-cell]').forEach(b=>b.onclick=()=>{matrixSelection=matrixSelection===b.dataset.rmCell?'':b.dataset.rmCell;paintResultMatrix(host);const detail=host.querySelector('.rm-selected');if(detail&&typeof detail.scrollIntoView==='function'&&!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches)detail.scrollIntoView({block:'nearest',behavior:'smooth'});});

    host.querySelectorAll('[data-rm-eval]').forEach(button=>button.onclick=async()=>{
      try{if(await window.benchmarkWorkbench.selectRun({run:button.dataset.rmEval})===false)return;
        if(button.dataset.rmEpisode)window.workbenchResults?.flowEvidence(button.dataset.rmEpisode,Number(button.dataset.rmTick));}
      catch(error){
        if(benchmarkIsStaleEvaluation(error.code)){showAvailableResults();const message=el('evaluation-action-message');if(message)message.textContent='原评估记录已失效，请在矩阵中选择仍可读取的评估。';}
        else el('evaluation-action-message').textContent=error.message;
      }
    });
  }
  let matrixFirstOpen=true;
  function showResultMatrix(host,run){
    // Translate the selected Train node once; refreshes preserve user's filters.
    if(run&&matrixRoot(run)!==matrixRun){matrixRun=matrixRoot(run);matrixView='checkpoint';matrixSelection='';}
    function paintOpening(){
      paintResultMatrix(host);
      const flow=host?.querySelector('#rm-flow');
      if(matrixFirstOpen&&flow){
        matrixFirstOpen=false;
        if(!matrixFlowMode())flow.click();
      }
    }
    paintOpening();
    if(Date.now()-matrixCatalogAt>=30000)void loadMatrixCatalog().then(()=>{if(el('result-compare-panel')?.open&&benchmark==='b1k2026')paintOpening();});
  }
  function showAvailableResults(){
    const panel=el('result-compare-panel');
    if(!panel||benchmark!=='b1k2026'||page!=='results')return;
    panel.open=true;panel.dataset.matrix='true';
    showResultMatrix(el('result-compare-content'));
  }
  function replaceCoverageLedger(data){
    matrixCoverage=Array.isArray(data)?data:[];
    document.getElementById('native-evaluation-coverage')?.remove();
    const panel=el('result-compare-panel');
    if(panel?.open&&panel.dataset.matrix==='true')paintResultMatrix(el('result-compare-content'));
  }
  function normalizeNativeJob(adapter,job){
    const row=adapter.normalize(job);
    return {...row,_facts:[...(row._facts||[]),['正式评估编号',job.display_evaluation_name],['评估用途',job.evaluation_purpose],['场景快照',job.evaluation_capture],['单回合步数预算',job.evaluation_budget_steps],['有效回合',job.valid_episodes],['计划回合',job.planned_episodes]]};
  }
  const isNativeResultJob=job=>job?.kind==='b1k2026_websocket'&&job.version!=='V_1_2';
  // Order reads and writes by request start, not completion. A delayed receipt
  // must never hide a job a newer read already saw running again.
  const displaySnapshots=new Map(),displayReadErrors=new Set();
  let displayRevision=0,displayPending=null,displayNotice=null,catalogArchiveError=false;
  function rememberDisplay(job,revision,readError=false){
    const previous=displaySnapshots.get(job.id);
    if(previous?.revision>revision)return;
    if(readError){
      displayReadErrors.add(job.id);
      // On overlay failure the API fills in false. It is not an unarchive.
      // A known active job must still become visible even on this path.
      if(!nativeActive(job.state))return;
    }else displayReadErrors.delete(job.id);
    const archived=job.display_archived===true;
    displaySnapshots.set(job.id,{revision,state:job.state??previous?.state,display_archived:archived,
      display_archive_reason:archived?job.display_archive_reason:null});
  }
  function projectedJob(job){
    if(job.identity_ambiguous)return job;
    const snapshot=displaySnapshots.get(job.id),state=snapshot?.state??job.state;
    if(!snapshot||(job.state===state&&job.display_archived===snapshot.display_archived&&job.display_archive_reason===snapshot.display_archive_reason))return job;
    return {...job,state,display_archived:snapshot.display_archived,display_archive_reason:snapshot.display_archive_reason};
  }
  function displayOperation(record){
    if(!resultsVisible()||record?._benchmark!=='b1k2026'||record._logical_batch)return null;
    const raw=record._raw;
    const action=job=>window.WBExperimentHierarchy?.manualArchiveAction({kind:'eval',benchmark:'b1k2026',raw:job});
    const catalog=nativeJobs.find(j=>j.id===raw.id);
    if(!catalog||catalog.identity_ambiguous)return null;
    const operation=action(raw);
    return operation==='archive'&&action(catalog)!==operation?null:operation;
  }
  function renderDisplayArchive(){
    const record=window.workbenchResults?.current();
    const raw=resultsVisible()&&record?._benchmark==='b1k2026'&&!record._logical_batch?record._raw:null;
    const button=el('result-display-archive'),reason=el('result-archive-reason');
    const operation=displayOperation(record),archived=raw?.display_archived===true;
    button.hidden=!raw;
    button.disabled=!operation||displayPending!==null;
    button.textContent=raw&&displayPending===raw.id?'处理中…':archived?'取消归档':'归档';
    button.title=operation?'只影响列表展示，保留原始结果和录像':'仅可归档身份明确、已结束的评估';
    button.onclick=event=>{if(!(event?.detail>1))return changeDisplayArchive(raw?.id,operation);};
    reason.hidden=!archived;
    reason.textContent=archived?'已归档 · '+(raw.display_archive_reason||'手动展示归档'):'';
    el('result-archive-warning').textContent=catalogArchiveError||displayReadErrors.has(raw?.id)
      ?'展示归档读取失败，归档状态可能不完整。请刷新重试。':'';
    el('result-archive-message').textContent=raw&&displayNotice?.id===raw.id?displayNotice.message:'';
  }
  async function changeDisplayArchive(id,operation){
    const record=window.workbenchResults?.current();
    if(displayPending!==null||!operation||record?._raw?.id!==id||displayOperation(record)!==operation)return;
    const revision=++displayRevision;
    displayPending=id;displayNotice=null;renderDisplayArchive();
    try{
      const archive=operation==='archive';
      const response=await fetch('/api/workbench/evaluation-display-archive',{
        method:'POST',headers:{'Content-Type':'application/json'},signal:AbortSignal.timeout(30000),
        body:JSON.stringify({operation,job_ids:[id],...(archive?{reason:'结果分析页手动归档，仅影响展示。'}:{})})});
      const data=await response.json();
      if(!response.ok||data.error)throw Error(data.error||'展示归档请求失败');
      const skipped=Object.hasOwn(data.skipped||{},id)&&data.skipped[id];
      if(skipped)throw Error('未更改展示归档：'+({active:'评估仍活跃',ambiguous:'登记身份不唯一',
        unverified:'终态未核验',not_registered:'作业未登记'}[skipped]||skipped));
      const entry=Object.hasOwn(data.entries||{},id)?data.entries[id]:undefined;
      const acknowledged=[data.changed,data.unchanged].some(ids=>Array.isArray(ids)&&ids.includes(id));
      if(data.operation!==operation||!data.entries||!acknowledged||
        (archive?entry?.job_id!==id||typeof entry.reason!=='string':entry!==undefined))
        throw Error('展示归档回执不完整，请刷新核对');
      rememberDisplay({id,display_archived:archive,display_archive_reason:entry?.reason},revision);
      publishNative(true);
    }catch(error){
      displayNotice={id,message:error.message};
    }finally{
      displayPending=null;renderDisplayArchive();
    }
  }
  async function readNativeResultJob(id,catalog=false){
    if(typeof id!=='string'||!/^[-a-zA-Z0-9_]{1,128}$/.test(id))throw Error('评估作业编号无效');
    const params=new URLSearchParams({benchmark:'b1k2026',job_id:id,...(catalog?{view:'catalog'}:{})});
    const revision=++displayRevision;
    const response=await fetch('/api/launch/jobs?'+params,{cache:'no-store',signal:AbortSignal.timeout(30000)});
    const data=await response.json();
    if(!response.ok||!Array.isArray(data.jobs))throw Error(data.error||'评估详情读取失败，请重试');
    const matches=data.jobs.filter(job=>isNativeResultJob(job)&&job.id===id);
    if(matches.length>1)throw Error('评估作业编号不唯一');
    if(matches.length===1){
      if(catalog)return matches[0]; // Caption polling needs the live state, not a cached detail.
      rememberDisplay(matches[0],revision,data.display_archive_error);
      return projectedJob(matches[0]);
    }
    if(Object.keys(data.device_errors||{}).length)throw Error('评估设备未能返回记录，请重试');
    const history=data.historical_reference;
    if(history?.job_id===id){
      const label=[history.run?matrixLabel(history.run):null,
        Number.isInteger(history.step)?matrixStepLabel(history.step):null,
        history.state==='failed'?'评估失败':null].filter(Boolean).join(' · ');
      throw Object.assign(new Error((label?label+'。':'')+'仅保留调度记录，原始评估结果不可读。'),{code:'history_missing'});
    }
    throw Object.assign(new Error('找不到原生评估记录：'+id),{code:'evaluation_not_registered'});
  }
  const nativeActive=state=>['running','starting','stopping','queued'].includes(state);
  const detailRows=new Map(),detailReads=new Map(),detailErrors=new Set();
  let manifests=[],pollRead=null,pollSignature='',terminalPollId=null;
  const resultsVisible=()=>benchmark==='b1k2026'&&page==='results';
  function publishNative(directoryOnly=false){
    if(!resultsVisible())return;
    const adapter=window.workbenchBenchmarks.get('b1k2026').results;
    nativeJobs=nativeJobs.map(projectedJob);
    const physical=nativeJobs.map(job=>{
      const row=detailRows.get(job.id)||normalizeNativeJob(adapter,job),raw=projectedJob(row._raw);
      return raw===row._raw?row:{...row,_raw:raw,status:raw.state??row.status};
    });
    // A compact stage row does not contain evidence to verify a continuation.
    // A logical batch borrows its first job's raw fields. Never transfer that
    // job's archive flag to its siblings or bury a separately archived member.
    const available=manifests.filter(m=>(m.parts?.map(p=>p.job_id)||m.job_ids||[])
      .every(id=>detailRows.has(id)&&!displaySnapshots.get(id)?.display_archived));
    nativeRecords=adapter.group(physical,available);
    // Keep a playing member in the inspector only. Its batch owns the directory entry.
    const viewed=window.workbenchResults?.current();
    const grouped=viewed&&!nativeSelected&&!viewed._logical_batch&&
      nativeRecords.some(r=>r._logical_batch?.job_ids.includes(viewed._raw?.id));
    renderNativeResults(directoryOnly,grouped?physical.find(r=>r._folder===viewed._folder):null);
  }
  function loadDetail(id,verified){
    if(detailReads.has(id))return detailReads.get(id);
    const adapter=window.workbenchBenchmarks.get('b1k2026').results,rev=reviewRevision;
    const pending=(async()=>{
      const job=verified||await readNativeResultJob(id);
      if(!resultsVisible()||rev!==reviewRevision||nativeUnavailableIds.has(id))return;
      // Show the episode list and video first; legacy metrics / notes are not a first-paint barrier.
      detailRows.set(id,normalizeNativeJob(adapter,job));publishNative();
      const row=normalizeNativeJob(adapter,await adapter.enrich(job));
      await hydrateAnnotations([row]);
      if(!resultsVisible()||rev!==reviewRevision||nativeUnavailableIds.has(id))return;
      detailRows.set(id,row);publishNative();
    })().catch(error=>{
      if(rev!==reviewRevision)return;
      detailErrors.add(id);
      if(resultsVisible()&&window.workbenchResults?.current()?._raw?.id===id)
        el('evaluation-action-message').textContent='详情读取失败，点击刷新重试：'+error.message;
    }).finally(()=>{if(detailReads.get(id)===pending)detailReads.delete(id);});
    detailReads.set(id,pending);return pending;
  }
  function ensureNativeDetail(row){
    if(!resultsVisible()||!row?._raw?.id||row._benchmark!=='b1k2026')return;
    const id=row._raw.id;
    if(!detailRows.has(id)&&!detailErrors.has(id)&&!detailReads.has(id))void loadDetail(id);
  }
  async function pollNative(){
    if(!resultsVisible()||!nativePollDue())return;
    const visible=window.workbenchResults.current(),id=visible._raw.id,rev=nativeSelectionRevision;
    nativeRefreshedAt=Date.now();
    pollRead=readNativeResultJob(id,true);
    try{
      const job=await pollRead;
      if(!resultsVisible()||rev!==nativeSelectionRevision||window.workbenchResults.current()?._folder!==visible._folder)return;
      const done=job.completed_episodes??job.stage_summary?.recorded_units??job.valid_episodes??0;
      const planned=job.requested_episodes??job.stage_summary?.planned_units??job.rollouts??'—';
      const tick=job.live_stage_progress?.map?.(env=>env.tick??env.control_tick).filter(x=>x!=null).join('/');
      const signature=JSON.stringify([id,job.state,done,planned,tick]);
      if(!nativeActive(job.state))terminalPollId=id;
      if(signature!==pollSignature){
        pollSignature=signature;
        el('caption').textContent='评估 '+id+' · '+job.state+' · '+done+'/'+planned+' 回合'+(tick?' · 步 '+tick:'')+' · 点击刷新查看最新记录';
      }
    }catch{/* Best-effort progress. Never discard the inspected recording on a transport error. */}
    finally{pollRead=null;}
  }
  async function refreshNative(manual=false){
    if(nativeRefresh)return nativeRefresh;
    const selectedId=window.workbenchResults?.current()?._raw?.id;
    if(manual){reviewRevision++;nativeSelectionRevision++;terminalPollId=null;pollSignature='';displayNotice=null;
      detailReads.clear();reviewReads.clear();detailErrors.clear();}
    nativeRefresh=(async()=>{
      try{
        const revision=++displayRevision;
        const response=await fetch('/api/launch/jobs?benchmark=b1k2026&view=catalog',{cache:'no-store',signal:AbortSignal.timeout(60000)}),data=await response.json();
        if(!response.ok||!Array.isArray(data.jobs))throw Error(data.error||'2026 评估记录不可查');
        if(!resultsVisible())return;
        catalogArchiveError=Boolean(data.display_archive_error);
        nativeJobs=data.jobs.filter(job=>isNativeResultJob(job)&&!nativeUnavailableIds.has(job.id));
        for(const job of nativeJobs)rememberDisplay(job,revision,catalogArchiveError);
        if(nativeDirectJob&&!nativeJobs.some(job=>job.id===nativeDirectJob.id))nativeJobs.push(nativeDirectJob);
        nativeJobs.sort((a,b)=>(b.started_at||'').localeCompare(a.started_at||''));
        nativeRefreshedAt=Date.now();
        const ids=new Set(nativeJobs.map(j=>j.id));
        for(const id of detailRows.keys())if(!ids.has(id))detailRows.delete(id);
        publishNative();
        replaceCoverageLedger(data.evaluation_coverage);
        if(manual&&ids.has(selectedId))await loadDetail(selectedId);
        if(!resultsVisible())return;
        const adapter=window.workbenchBenchmarks.get('b1k2026').results;
        // Only registered members of explicit legacy batches need joint hydration.
        // Never fan out across unrelated historical evaluations.
        manifests=await adapter.batches().catch(()=>[]);
        if(!resultsVisible())return;
        const members=new Set(manifests.flatMap(m=>m.parts?.map(p=>p.job_id)||m.job_ids||[]));
        await window.workbenchBenchmarks.mapBounded([...members].filter(id=>ids.has(id)&&!detailRows.has(id)),2,id=>loadDetail(id));
        if(manifests.length)publishNative();
      }catch(error){if(resultsVisible())el('evaluation-action-message').textContent='读取失败：'+error.message;}
    })();
    try{await nativeRefresh;}finally{nativeRefresh=null;}
  }
  function updateGPUs(){
    for(const id of ['bench-gpu','bench-code-gpu']){
      const select=el(id), previous=select.value;
      select.innerHTML=(options?.gpus||[]).map(g=>'<option value="'+g.index+'">GPU '+g.index+' · 可用 '+(g.free_mb/1024).toFixed(1)+' / '+(g.total_mb/1024).toFixed(0)+' GiB</option>').join('') || '<option value="">GPU 不可用</option>';
      if((options?.gpus||[]).some(g=>String(g.index)===previous))select.value=previous;
      else if(options?.gpus.length)select.value=String([...options.gpus].sort((a,b)=>b.free_mb-a.free_mb)[0].index);
    }
  }
  function updateTasks(){
    const suite=options?.suites.find(s=>s.id===el('bench-suite').value);
    el('bench-tasks').innerHTML=(suite?.tasks||[]).map(t=>'<option value="'+t.id+'"'+(t.id===0?' selected':'')+'>Task'+t.id+' · '+escape(t.name)+'</option>').join('');
  }
  async function loadOptions(){
    options=await api('options');optionsAt=Date.now();updateGPUs();
    if(!el('bench-suite').options.length){el('bench-suite').innerHTML=options.suites.map(s=>'<option value="'+s.id+'">LIBERO '+escape(s.title)+'</option>').join('');updateTasks();}
    window.liberoWorkflow?.options(options);setButtons();
  }
  function setButtons(){
    const anyRunning=jobs.some(j=>!j.legacy&&running(j.status));
    for(const [id,kind] of [['bench-code-start',el('bench-code-kind').value]]){
      const item=options?.catalog.find(c=>c.id===kind);
      el(id).disabled=busy||anyRunning||!item?.available||!options?.gpus.length;
      el(id).title=anyRunning?'已有快速检查运行中':!item?.available?'缺少依赖：'+(item?.missing||[]).join('、'):'';
    }

    window.liberoWorkflow?.buttons({busy,anyRunning,options});
  }
  async function refresh(){
    if(benchmark==='b1k2026')return page==='results'?refreshNative():undefined;
    if(benchmark==='libero'&&page==='launch')return refreshLaunchJobs();
    if(refreshing)return;refreshing=true;
    try{
      if(!options)await loadOptions();
      const scope=benchmark,previous=jobs;const catalog=await api('jobs');
      if(scope!==benchmark)return;jobs=catalog.jobs;
      if(benchmark==='libero'&&page==='results'){
        const candidates=jobs.filter(j=>j.kind==='libero_eval');
        const records=await Promise.all(candidates.map(j=>api('detail?run='+encodeURIComponent(j.id))));
        if(scope!==benchmark||page!=='results')return;
        const revision=reviewRevision,hydrated=await hydrateAnnotations(records.map(window.workbenchBenchmarks.get('libero').results.normalize).filter(Boolean));
        if(scope!==benchmark||page!=='results'||revision!==reviewRevision)return;
        sharedLiberoResults=hydrated;window.workbenchResults?.set(sharedLiberoResults);setButtons();return;
      }
      if(Date.now()-optionsAt>20000 || previous.some(j=>running(j.status)&&jobs.some(n=>n.id===j.id&&!running(n.status))))await loadOptions();
      renderList();setButtons();
      if(selectedId){const requested=selectedId;const result=await api('detail?run='+encodeURIComponent(requested));if(requested===selectedId){detail=result;renderDetail();}}
    }catch(error){message(benchmark==='libero'?'evaluation-action-message':page==='training'?'bench-code-message':page==='launch'?'bench-libero-message':'bench-detail-message',error.message,true);}
    finally{refreshing=false;}
  }
  function renderList(){
    const filter=el('bench-search').value.toLowerCase();
    const visible=jobs.filter(j=>benchmark==='b1k'?['network','action','v2_training_smoke','v2_label_audit','v2_state_decode','v2_labels_export','v2_train'].includes(j.kind):benchmark==='libero'?j.kind.startsWith('libero'):false)
      .filter(j=>(j.title+' '+(j.config.notes||'')+' '+j.id).toLowerCase().includes(filter));
    if(!visible.some(j=>j.id===selectedId)){selectedId=visible[0]?.id||null;detail=null;}
    el('bench-run-count').textContent=visible.length+' 条';
    if(!isNative())el('caption').textContent=titles[benchmark]+' · 自动刷新 · '+visible.length+' 条运行记录';
    el('bench-job-list').innerHTML=visible.map(j=>'<button class="bench-job" type="button" data-run="'+j.id+'" aria-selected="'+String(j.id===selectedId)+'"><span class="bench-job-top"><strong>'+escape(j.title)+'</strong><span class="bench-status '+j.status+'">'+escape(jobStatus(j))+'</span></span><small>'+escape(j.created_at)+(j.legacy?' · 已有验收报告':j.kind==='libero_dataset'?' · 数据准备':' · GPU '+j.config.gpu)+'</small>'+(j.config.notes?'<small>'+escape(j.config.notes)+'</small>':'')+'</button>').join('') || '<div class="bench-empty">当前 benchmark 暂无匹配记录。<br>运行完成后会自动出现在这里。</div>';
  }
  function jobStatus(job){return job.kind.startsWith('libero_')?({complete:'已完成',failed:'运行失败'}[job.status]||status[job.status]||job.status):(status[job.status]||job.status);}
  function renderDetail(){shared.renderBenchmarkDetail(detail,selectedId,{el,jobStatus,running,message,escape});}
  function showCodeResults(){resultMode='code';selectPage('results');el('bench-results-title').textContent='BEHAVIOR-1K · 开发快测';}
  async function launch(kind,preview=false){
    const isCode=kind!=='libero', target=isCode?'bench-code-message':'bench-libero-message';
    const payload=isCode?{kind,gpu:Number(el('bench-code-gpu').value),notes:el('bench-code-notes').value,
      ...(kind==='action'?{steps:Number(el('bench-code-steps').value),arm:el('bench-arm').value}:{})}:
      {kind,gpu:Number(el('bench-gpu').value),suite:el('bench-suite').value,tasks:[...el('bench-tasks').selectedOptions].map(o=>Number(o.value)),steps:Number(el('bench-steps').value),seed:Number(el('bench-seed').value),notes:el('bench-notes').value};
    return run(payload,target,preview);
  }
  async function run(payload,target,preview=false){
    const isCode=['network','action'].includes(payload.kind);
    busy=true;setButtons();message(target,preview?'正在检查配置…':'正在启动…');
    try{
      const result=await api(preview?'preview':'start',payload);
      if(preview){message(target,result.title+' · '+result.stages.length+' 个阶段'+(payload.kind==='libero_dataset'?' · 配置可用':' · GPU '+result.config.gpu+'\n'+(result.ready?'显存满足运行要求。':'可用显存不足，请选择其他 GPU。')),!result.ready);}
      else{selectedId=result.job.id;detail=result;selection[currentKind()]=selectedId;message(target,'已启动，进度与结果自动保存。');
        el('bench-last-run').textContent='最近启动：'+result.job.id;
        jobs=[result.job,...jobs];if(isCode)showCodeResults();else selectPage('results');renderList();renderDetail();}
    }catch(error){message(target,error.message,true);}
    finally{busy=false;setButtons();}
  }
  el('benchmark-choice').onchange=()=>changeBenchmark();

  el('bench-to-launch').onclick=()=>selectPage('launch');el('bench-to-results').onclick=()=>selectPage('results');
  el('bench-run-new').onclick=async()=>{selectPage(benchmark==='b1k'?'training':'launch');if(benchmark==='b1k'){await window.trainingDashboard?.open();el('train-new')?.click();checks.open=true;}};
  el('bench-switch-libero').onclick=()=>{el('benchmark-choice').value='libero';changeBenchmark();};
  el('bench-policy-results').onclick=()=>{resultMode='policy';selectPage('results');};
  el('bench-code-results').onclick=showCodeResults;el('bench-code-history').onclick=showCodeResults;
  el('bench-suite').onchange=updateTasks;
  el('bench-gpu-refresh').onclick=()=>loadOptions().catch(e=>message('bench-libero-message',e.message,true));
  el('bench-code-kind').onchange=()=>{const action=el('bench-code-kind').value==='action';el('bench-arm-field').hidden=!action;el('bench-code-steps-field').hidden=!action;setButtons();};

  el('bench-code-form').onsubmit=e=>{e.preventDefault();void launch(el('bench-code-kind').value);};
  el('bench-search').oninput=()=>{renderList();void refresh();};
  el('bench-job-list').onclick=e=>{const button=e.target.closest('[data-run]');if(button){selectedId=button.dataset.run;detail=null;renderList();renderDetail();void refresh();}};
  document.querySelectorAll('[data-bench-tab]').forEach(button=>button.onclick=()=>{tab=button.dataset.benchTab;if(tab!=='cameras')el('bench-pane-cameras').querySelector('video')?.pause();document.querySelectorAll('[data-bench-tab]').forEach(b=>b.setAttribute('aria-selected',String(b.dataset.benchTab===tab)));for(const name of ['metrics','cameras','logs'])el('bench-pane-'+name).hidden=name!==tab;});
  el('bench-export').onclick=()=>{if(detail&&detail.job.id===selectedId)exportRecord(detail,benchmark);};
  el('bench-stop').onclick=async()=>{if(!detail)return;el('bench-stop').disabled=true;try{await api('stop',{run:detail.job.id});await refresh();}catch(e){message('bench-detail-message',e.message,true);el('bench-stop').disabled=false;}};
  function cancelPendingSelection(){nativeSelectionRevision++;}
  window.benchmarkWorkbench={showResultMatrix,showAvailableResults,renderDisplayArchive,cancelPendingSelection,selectRun:async target=>{
    if(benchmark==='b1k2026'){
      const revision=++nativeSelectionRevision;
      // Recheck even visible rows: a tab may have cached a now-removed result.
      const current=()=>revision===nativeSelectionRevision&&benchmark==='b1k2026'&&page==='results';
      let job;
      try{job=await readNativeResultJob(target.run);}
      catch(error){
        if(!current())return false;
        if(benchmarkIsStaleEvaluation(error.code)){
          nativeUnavailableIds.add(target.run);detailRows.delete(target.run);
          if(nativeDirectJob?.id===target.run)nativeDirectJob=null;
          nativeJobs=nativeJobs.filter(row=>row.id!==target.run);
          nativeRecords=nativeRecords.filter(row=>row._raw.id!==target.run&&!row._logical_batch?.job_ids.includes(target.run));
          // Invalidate an in-flight enrichment pass so it cannot put the stale row back.
          reviewRevision++;
          renderNativeResults();
        }
        throw error;
      }
      if(!current())return false;
      nativeUnavailableIds.delete(job.id);
      const adapter=window.workbenchBenchmarks.get('b1k2026').results;
      if(window.workbenchResults?.accessible?.(adapter.normalize(job))===false){
        el('result-compare-panel').open=false;
        window.rememberWorkbenchTarget?.(null);
        renderNativeResults();return false;
      }
      nativeDirectJob=job;
      if(!nativeJobs.some(row=>row.id===job.id))nativeJobs=[job,...nativeJobs];
      detailRows.set(job.id,normalizeNativeJob(adapter,job));
      el('result-compare-panel').open=false;el('run-search').value='';el('status-filter').value='';
      nativeSelected=target.run;nativeEpisode=0;nativeTab='episodes';publishNative();
      void loadDetail(job.id,job);
    }
    else if(benchmark==='libero'){await refresh();window.workbenchResults.select('libero/'+target.run);}
    else throw Error('当前 Benchmark 尚未支持该记录');
  },restoreFromURL:()=>{
    const requested=new URLSearchParams(location.search).get('benchmark');
    const target=Array.from(el('benchmark-choice').options).some(option=>option.value===requested)?requested:'b1k2026';
    el('benchmark-choice').value=target;
    if(target!==benchmark)changeBenchmark(false,false,workbenchPageFromURL());
    else selectPage(workbenchPageFromURL(),false);
  },invalidateReview,route,isNative,refresh,nativePollDue,pollNative,ensureNativeDetail,refreshNative,current:()=>benchmark,renderNativeResults,nativeSetTab,nativeResultJob,run,loadOptions,options:()=>options,updateButtons:setButtons,trainingReady:()=>{const slot=el('train-development-slot');if(slot){slot.append(checks);checks.open=false;}return route(page);}};
  el('benchmark-choice').value=benchmark;
  if(typeof agentBoardPage==='undefined'||!agentBoardPage)changeBenchmark(true);
  setInterval(()=>{if(page==='results'&&window.workbenchResults?.current())return;if(!document.hidden&&(!workspace.hidden||(benchmark==='b1k'&&!checks.hidden&&checks.open)))void refresh();},4000);
})();
}
if (typeof module !== 'undefined' && module.exports) {
  const located=typeof __filename==='string' && __filename.endsWith('/benchmark_workbench.js');
  startBenchmarkWorkbench(require(located?'./benchmark_results_shared.js':process.cwd()+'/workbench/ui/benchmark_results_shared.js'));
} else if (globalThis.__memoryvlaBenchmarkResults) {
  startBenchmarkWorkbench(globalThis.__memoryvlaBenchmarkResults);
} else if (typeof document !== 'undefined' && document.currentScript?.src) {
  const helper=document.createElement('script');
  helper.src=new URL('./benchmark_results_shared.js',document.currentScript.src).href;
  helper.onload=()=>startBenchmarkWorkbench(globalThis.__memoryvlaBenchmarkResults);
  document.head.appendChild(helper);
}
})();
