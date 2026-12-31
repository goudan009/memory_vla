/* Benchmark boundary. UI components consume these contracts, never raw native records. */
(function(root){
  'use strict';
  const registry=new Map();
  const live=new Set(['starting','running','training','stopping']);
  const mean=values=>values.length?values.reduce((a,b)=>a+b,0)/values.length:null;
  const finite=value=>typeof value==='number'&&Number.isFinite(value);
  const endpoint=(prefix,action,device,benchmark)=>prefix+action+(action.includes('?')?'&':'?')+new URLSearchParams({device,...(benchmark?{benchmark}:{})});
  const readonly={can_stop:false,can_cancel:false,can_delete:false,resume:{available:false}};
  const versionLabel=value=>String(value??'未登记版本').toUpperCase()==='ACT'?'ACT':String(value??'未登记版本').replace(/^V_?(\d+(?:_\d+)*)$/i,(_,v)=>'V'+v.replaceAll('_','.'));
  function continuationIdentity(job){
    if(job?.benchmark!=='b1k2026'||job.category!=='additive_training'||typeof job.training_run_id!=='string')return null;
    const m=String(job.run||'').match(/^(b1k2026__v0__v00__train\d{3,})__(append|correction)(\d{3})$/);
    if(!m||m[1]!==job.training_run_id||job.experiment_continuation?.parent_run&&job.experiment_continuation.parent_run!==m[1])return null;
    const suffix='/'+m[1].match(/train\d+$/)[0]+'/continuations/'+m[2]+m[3];
    if(typeof job.output!=='string'||!job.output.replace(/\/+$/,'').endsWith(suffix))return null;
    return {run:m[1],kind:m[2],phase:m[3]};
  }
  function trainingGroups(rows){
    const key=(device,run,arm)=>JSON.stringify([device,run,arm]);
    const map=new Map(rows.map(row=>[key(row.device,row.job.run,row.job.arm),{...row,parent:row.job,executions:[row.job]}]));
    for(const row of rows){
      const c=continuationIdentity(row.job);if(!c)continue;
      const root=map.get(key(row.device,c.run,row.job.arm));
      if(!root||root.job.benchmark!=='b1k2026'||root.job.category!=='formal_training'||root.job.version!==row.job.version)continue;
      if(row.job.output.replace(/\/+$/,'')!==root.job.output?.replace(/\/+$/,'')+'/continuations/'+c.kind+c.phase)continue;
      root.executions.push(row.job);map.delete(key(row.device,row.job.run,row.job.arm));
    }
    return [...map.values()].map(row=>{
      row.executions.sort((x,y)=>(Number(continuationIdentity(x)?.phase)||0)-(Number(continuationIdentity(y)?.phase)||0));
      const active=row.executions.filter(j=>['starting','running','training','initializing','validating','submitted','resuming','stopping','queued','waiting_for_gpus'].includes(j.status||j.state)).at(-1);
      return {...row,job:active||row.executions.at(-1)};
    });
  }
  const projectedTrainNumber=(raw,physical)=>{
    if(Number.isInteger(raw?.display_train_number))return raw.display_train_number;
    const version=String(raw?.version||raw?.model_version||'').toUpperCase();
    if(version==='V_0_0'&&Number.isInteger(physical)&&physical>=8)return physical-7;
    return null;
  };
  const trainingLabel=job=>{
    if(job?.display_train_label)return job.display_train_label;
    const physical=job?.formal_training_number??job?.train_number,display=projectedTrainNumber(job,physical);
    if(Number.isInteger(display))return '训练'+String(display).padStart(2,'0');
    if(job?.numbering_view==='historical'&&Number.isInteger(physical))return '历史 train'+String(physical).padStart(3,'0');
    return Number.isInteger(physical)?'训练'+String(physical).padStart(2,'0'):'训练记录';
  };
  const directoryLabel=(kind,value)=>['family','version'].includes(kind)?'V_'+String(value).replace(/^V[_ ]?/i,'').replaceAll('.','_'):
    kind==='step'?'step_'+String(value).padStart(6,'0'):['train','task','eval'].includes(kind)?kind+'_'+String(value).padStart(3,'0'):String(value);
  // Display aliases only: identity, navigation keys and on-disk paths stay unchanged.
  function directory(record,mode='eval'){
    const raw=record._raw||record,p=record.policy_identity||raw.policy_identity||record.configuration?.policy_identity||{},ti=p.training_identity||raw.training_identity||raw.serve_spec?.training_identity||{};
    if(raw.method_family==='ACT'||raw.version==='ACT'){
      const engineering=String(raw.run||raw.training_id||raw.id||'ACT').match(/engineering\d+$/)?.[0]||'工程训练';
      return [{kind:'family',label:'ACT'},{kind:'version',label:'ACT 工程'},{kind:'train',label:engineering}];
    }
    const path=v=>typeof v==='string'?v:v?.path;
    const paths=[raw.folder,raw.output,raw.artifact_path,record.path,record._folder,ti.run_id,p.training_id,raw.run,raw.run_id,path(p.checkpoint),path(raw.checkpoint)].filter(v=>typeof v==='string');
    const number=kind=>paths.map(v=>v.match(new RegExp('(?:^|/|__)'+kind+'_?(\\d+)(?=/|__|$)','i'))).find(Boolean)?.[1];
    const v=String(record.version||record.model_version||raw.version||p.version||'未登记版本'),match=v.match(/^V[_ ]?(\d+)(?:[._](\d+(?:[._]\d+)*))?$/i);
    const result=[];const push=(kind,label)=>result.push({kind,label});
    if(match)push('family',directoryLabel('family',match[1]));
    push('version',match?directoryLabel('version',v):v);
    const train=number('train')??raw.formal_training_number??raw.train_number;
    const displayedTrain=projectedTrainNumber(raw,train);
    if(displayedTrain!=null)push('train',directoryLabel('train',displayedTrain));
    else if(raw?.numbering_view==='historical'||String(raw?.version||raw?.model_version||'').toUpperCase()==='V_0_0'&&Number.isInteger(train)&&train<8)push('train','history_'+String(train).padStart(3,'0'));
    else if(train!=null)push('train',directoryLabel('train',train));
    else if(raw.official===true||p.method==='official'||paths.some(v=>/(?:^|\/)official(?:\/|$)/.test(v)))push('official','official');
    else if(mode!=='train')push('group','未关联记录');
    if(mode==='train'){
      if(train==null)push('train',String(raw.run||raw.training_id||raw.id||'未登记训练'));
      return result;
    }
    const step=number('step')??p.checkpoint_step??ti.optimizer_step??raw.step;
    if(step!=null)push('step',directoryLabel('step',step));
    if(mode==='checkpoint')return result;
    const task=number('task')??record.task_id??raw.task_id??raw.task;
    if(task!=null)push('task',/^\d+$/.test(String(task))?directoryLabel('task',task):'task_'+task);
    const evaluation=number('eval')??raw.evaluation_number??raw.eval_number;
    push('eval',evaluation!=null?directoryLabel('eval',evaluation):String(raw.id||record.name||record._folder||raw.folder||'未登记评估').split('/').pop());
    return result;
  }
  function matchesSearch(record,search,extra=[]){
    const raw=record._raw||record,pi=record.policy_identity||raw.policy_identity||record.configuration?.policy_identity||{};
    const fold=value=>String(value??'').toLowerCase().replace(/\bv_?(\d+)[._](\d+)\b/g,'v$1.$2').replace(/\b(train|step|task|eval)[_\s-]*(\d+)/g,(_,kind,n)=>kind+String(Number(n)));
    return fold([record._folder,raw.folder,raw.output,raw.id,pi.training_id,pi.training_identity?.run_id,typeof pi.checkpoint==='string'?pi.checkpoint:pi.checkpoint?.path,...directory(record).map(n=>n.label),...extra].join(' ')).includes(fold(search).trim());
  }
  function evaluationLabels(records){
    return new Map(records.map(r=>[r._folder,r._logical_batch?'配对评估组 · '+r.requested_episodes+'态':directory(r).at(-1).label]));
  }
  // Evaluations inherit their exact training membership; legacy eval links are ignored.
  function researchMembership(record,graph,{inherit=true}={}){
    const raw=record?._raw||record||{},scope=record?._benchmark||raw.benchmark||'b1k';
    const pi=record?.policy_identity||record?.configuration?.policy_identity||raw.policy_identity||{},ti=pi.training_identity||{};
    const run=ti.run_id||pi.training_id;
    const links=(graph?.links||[]).filter(x=>x.scope===scope);
    const candidates=inherit&&run?links.filter(x=>{try{const p=JSON.parse(x.record);return p[0]==='train'&&p[2]===run&&(!ti.device||p[1]===ti.device)&&(!pi.method||pi.method==='self_trained'||p[3]===pi.method);}catch{return false;}}):[];
    if(candidates.length!==1)return null;
    const link=candidates[0],items=new Map((graph?.items||[]).filter(x=>x.scope===scope).map(x=>[x.id,x])),seen=new Set(),titles=[];
    let id=link.scheme;
    while(id&&!seen.has(id)){
      seen.add(id);const item=items.get(id);
      if(item){titles.unshift(item.title);id=item.parent;continue;}
      try{const root=JSON.parse(id);if(root[0]==='version'||root[0]==='engineering'&&root[1]===scope)return {...link,source:'train',nature:root[0]==='version'?'research':'engineering',root:id,label:titles.join(' / ')};}catch{}
      break;
    }
    return null;
  }
  function liberoPoints(d){
    const report=d?.reports?.find(r=>r.data?.type==='libero_train')?.data;
    if(report?.training)return report.training;
    return (d?.log||'').split('\n').flatMap(line=>{try{const p=JSON.parse(line);return finite(p.step)&&finite(p.loss)?[p]:[];}catch{return [];}});
  }
  // Legacy snapshots may expose only the scheduler horizon as max_steps.
  // The current execution limit is the earlier of the configured budget and a manual pause.
  function nativeBudget(j={},c={}){
    const positive=n=>Number.isInteger(n)&&n>0;
    const horizon=[j.scheduler_max_steps,c.optimizer_steps,c.request?.finetune?.max_steps,j.max_steps].find(positive);
    const limits=[horizon,j.planned_stop_steps,c.request?.stop_after_steps].filter(positive);
    const planned=limits.length?Math.min(...limits):null;
    const targets=[planned,j.stop_after_step,j.max_steps].filter(positive);
    const target=targets.length?Math.min(...targets):null;
    return {max_steps:target,planned_stop_steps:planned,scheduler_max_steps:horizon??null};
  }
  function nativeJob(j,d){
    if(j.benchmark!=='b1k2026')throw Error('训练记录 Benchmark 不匹配');
    const c=d?.configuration||{},f=c.request?.finetune||{},last=d?.metrics?.at(-1),loss=d?.metrics?.filter(m=>finite(m.loss)).at(-1);
    return {...readonly,...j,training_id:j.run,train_number:j.formal_training_number||j.train_number,model_version:j.version,method:'baseline',status:j.state,
      category:j.category==='engineering_test'?'engineering_preflight':j.category,
      tasks:c.tasks||j.tasks,task:(c.tasks||j.tasks||[]).join('_')||j.task,
      gpus:Array.isArray(j.gpus)?j.gpus.join(','):j.gpu_index==null?null:String(j.gpu_index),...nativeBudget(j,c),
      last:last?{loss:loss?.loss,loss_step:loss?.step,seconds:last.step_seconds,decisions_per_second_end_to_end:last.samples_per_second,throughput_unit:'样本 / 秒',peak_allocated_gib:finite(last.cuda_peak_bytes)?last.cuda_peak_bytes/1024**3:null}:j.last,
      parameter_summary:d?{learning_rate:f.learning_rate,global_decisions:c.batch?.effective,checkpoint:c.request?.base_checkpoint}:j.parameter_summary,
      method:j.method_family==='ACT'?'ACT':'baseline',delete_block_reason:j.delete_block_reason||''};
  }
  function nativeDetail(d){
    const c=d.configuration||{},q=c.request||{},f=q.finetune||{},i=d.checkpoint_index;
    const points=(d.metrics||[]).filter(m=>finite(m.step)&&finite(m.loss)).map(m=>[m.step,m.loss]);
    // lr_used is the LR of the completed optimizer step; lr is the next scheduler value.
    // Historical logs may not contain global norms or masked component loss; preserve missingness.
    const series=read=>(d.metrics||[]).flatMap(m=>finite(m.step)&&finite(read(m))?[[m.step,read(m)]]:[]);
    const diagnostic_series={learning_rate:series(m=>m.lr_used),gradient_norm:series(m=>m.global_gradient_norm)};
    for(const key of ['base','torso','left_arm','right_arm','left_gripper','right_gripper'])diagnostic_series[key]=series(m=>m.flow_loss?.[key]);
    const checkpoints=d.checkpoints??(i?.complete===true&&i.run_id===(d.job?.training_run_id||d.job?.run)&&typeof i.checkpoint==='string'?[{path:i.checkpoint,step:i.optimizer_step,sha:i.checkpoint_sha256,tasks:i.tasks,language_mode:i.language_mode}]:[]);
    const recent=(d.metrics||[]).filter(m=>finite(m.step_seconds)&&m.step_seconds>0).slice(-20),last=d.metrics?.at(-1),average=mean(recent.map(m=>m.step_seconds));
    const budget=nativeBudget(d.job,c);
    const remaining=finite(budget.max_steps)&&finite(d.job?.step)?Math.max(0,budget.max_steps-d.job.step):null;
    return {...d,config:c,notes:d.job?.notes,loss_series:points,curve:points,epochs:d.epochs||[],validation:d.validation||[],validation_scope:'fixed_heldout',
      curve_metadata:{has_epochs:!!d.epochs?.length,epochs_label:'Epoch 训练统计',
        epochs_curve_label:'完整 Epoch 训练 Loss 均值',include_partial_epochs:false,
        steps_label:'实际记录点 Loss',blocks_label:'实际记录点 Loss'},checkpoints,diagnostic_series,
      timing:{last_step_seconds:last?.step_seconds,elapsed_seconds:last?.elapsed_seconds,recent_mean_step_seconds:average,recent_samples:recent.length,
        remaining_steps:remaining,eta_seconds:live.has(d.job?.state)&&remaining!=null&&average!=null?remaining*average:null,scope:'recorded_training_intervals'},
      training_parameters:{values:{steps:budget.planned_stop_steps,scheduler_steps:budget.scheduler_max_steps,stop_after_step:d.job?.stop_after_step,learning_rate:f.learning_rate,warmup_ratio:f.warmup_ratio,weight_decay:f.weight_decay,
        accumulation:c.batch?.accumulation??f.gradient_accumulation_steps,microbatch:c.batch?.microbatch,global_decisions:c.batch?.effective,seed:q.seed,gpus:q.gpus||[q.gpu_index],
        tasks:c.tasks,checkpoint_interval:c.continuation?.checkpoint_policy?.mode==='steps'?null:f.save_steps,
        checkpoint_policy:c.continuation?.checkpoint_policy,dataset:q.data_manifest,gradient_checkpointing:q.gradient_checkpointing,
        observation_stride:q.observation_stride??1,sampling_phase:q.sampling_phase??0,
        raw_frames:d.sampling?.raw_frames,stride1_anchors:d.sampling?.stride1_anchors,effective_anchors:d.sampling?.effective_anchors,
        consumed_decisions:d.sampling?.consumed_decisions,sampling_equivalent_epoch:d.sampling?.sampling_equivalent_epoch,
        scheduler:q.training?.lr_scheduler_type,
        native_tuning:{tune_llm:f.tune_llm,tune_visual:f.tune_visual,tune_projector:f.tune_projector,tune_diffusion_model:f.tune_diffusion_model}},
        sources:['job.json','metrics.jsonl','checkpoint_index.json']},initial_weights:{checkpoint:c.continuation?.parent_checkpoint??q.base_checkpoint,label:'GR00T N1.7',mode:c.continuation?'追加训练：保留优化器与采样进度':null}};
  }
  function liberoJob(j,d){
    const c=j.config||{},report=d?.reports?.find(r=>r.data?.type==='libero_train')?.data,points=liberoPoints(d);
    return {...j,...readonly,run:j.id,arm:c.arm==='memory'?'memory_v1':'baseline',training_id:j.id,model_version:c.version||'未登记版本',
      method:c.arm||'baseline',status:j.status,tasks:c.tasks,task:(c.tasks||[]).join('_'),gpus:String(c.gpu),
      step:report?.steps??points.at(-1)?.step??j.progress?.step??j.step,max_steps:c.steps,notes:c.notes,
      last:points.length?{loss:points.at(-1).loss}:null,
      parameter_summary:{learning_rate:c.learning_rate,checkpoint:c.checkpoint},delete_block_reason:'此后端尚未提供训练记录删除接口'};
  }
  function liberoDetail(d){
    const c=d.job.config||{},r=d.reports?.find(r=>r.data?.type==='libero_train')?.data,points=liberoPoints(d).filter(p=>finite(p.loss)&&finite(p.step)).map(p=>[p.step,p.loss]);
    return {...d,config:c,notes:c.notes,log_tail:d.log,curve:points,loss_series:points,epochs:[],validation:[],validation_scope:'unrecorded',
      curve_metadata:{has_epochs:false,steps_label:'实际记录点 Loss'},checkpoints:r?.checkpoint?[{path:r.checkpoint,step:r.steps}]:[],
      training_parameters:{values:{...c,checkpoint_interval:c.save_interval},sources:['plan.json','training.json']},initial_weights:{checkpoint:c.checkpoint}};
  }
  function resultRecord(benchmark,j,episodes,extra={}){
    const valid=episodes.filter(e=>benchmark==='b1k2026'?e.valid===true:e.valid!==false),known=valid.filter(e=>typeof e.success==='boolean'),qs=valid.map(e=>e.q_score).filter(finite);
    const invalid=benchmark==='b1k2026'?episodes.filter(e=>e.valid===false).length:episodes.length-valid.length;
    const validityUnknown=benchmark==='b1k2026'?episodes.filter(e=>e.valid!==true&&e.valid!==false).length:0;
    const videos=episodes.filter(e=>e.video_file).map(e=>e.video_file);
    return {_benchmark:benchmark,_raw:j,_folder:benchmark+'/'+j.id,_capabilities:{preview:false,review:false,manage:false},
      version:j.version||j.policy_identity?.version||'未登记版本',task_id:j.task_id??j.config?.tasks?.join(', '),group:j.policy_identity?.method||j.config?.arm||'baseline',
      status:j.state||j.status,started_at:j.started_at||j.created_at,elapsed_wall_s:j.elapsed_wall_s??j.elapsed_seconds,configuration:j.config||{},policy_identity:j.policy_identity,
      _episodes:episodes,_videos:videos,_video_episodes:Object.fromEntries(episodes.filter(e=>e.video_file).map(e=>[e.video_file,e])),
      _logs:{'运行日志':j.log_tail||''},completed_episodes:valid.length,recorded_episodes:episodes.length,invalid_episodes:invalid,validity_unknown_episodes:validityUnknown,
      successful_episodes:known.filter(e=>e.success).length,success_rate:valid.length&&known.length===valid.length?known.filter(e=>e.success).length/valid.length:null,
      mean_q_score:mean(qs),q_score_episodes:qs.length,
      mean_task_progress:mean(valid.map(e=>e.task_progress).filter(finite)),
      task_progress_episodes:valid.filter(e=>finite(e.task_progress)).length,
      total_action_steps:episodes.reduce((n,e)=>n+(e.sim_steps||0),0),
      requested_episodes:j.rollouts??1,protocol:{id:j.protocol||j.kind},...extra};
  }
  function nativeResult(j){
    const rawIdentity=j.policy_identity||{},training=rawIdentity.training_identity||{};
    const identity={...rawIdentity,checkpoint:typeof rawIdentity.checkpoint==='string'?rawIdentity.checkpoint:rawIdentity.checkpoint?.path,
      training_id:rawIdentity.training_id||training.run_id,checkpoint_step:rawIdentity.checkpoint_step??training.optimizer_step,
      source_digest:rawIdentity.source_digest||rawIdentity.source?.revision};
    const artifacts=(j.artifacts||[]).filter(a=>{
      try{const base=root.location?.origin||'http://workbench.invalid',u=new URL(a.url,base);return u.origin===base&&u.pathname==='/api/launch/artifact';}catch{return false;}
    }).map(a=>{
      // Older running managers advertised only evalNNN for V0.1. Bind links to
      // the registered owning directory, not a basename shared by checkpoints.
      if(!/^Output\/B1k2026\/v0\/v0[01]\//.test(j.folder||''))return a;
      return {...a,url:'/api/launch/artifact?'+new URLSearchParams({run:j.folder,path:a.path})};
    });
    const videos=artifacts.filter(a=>a.path?.endsWith('.mp4'));
    const metrics=j.native_metrics||[];
    const episodes=metrics.map((m,i)=>({...m,episode_index:i+1,sim_steps:m.steps,
      simulator_time_s:m.time?.simulator_time,
      termination_label:({success:'完整成功',timeout:'达到超时上限',terminated:'环境终止'})[m.termination_reason],
      _annotation_key:j.native_episode_keys?.[i],video_file:(videos.find(a=>a.path===(j.native_episode_videos?.[i]||j.native_episode_keys?.[i]?.replace(/(^|\/)json\//,'$1videos/').replace(/\.json$/,'.mp4')))||(!j.native_episode_keys?.[i]&&metrics.length===1&&videos.length===1?videos[0]:null))?.path}));
    const metricFields=[{key:'duration_s',label:'实际耗时',unit:'秒'},
      {key:'simulator_time_s',label:'仿真时长',unit:'秒'},
      ...['base','left','right'].map((part,i)=>({key:'distance_'+part,label:['底座移动','左手移动','右手移动'][i],unit:'米'})),
      {key:'normalized_time',label:'归一化时间效率',unit:'人类演示 / 本回合'},
      ...['base','left','right'].map((part,i)=>({key:'normalized_distance_'+part,label:['底座','左手','右手'][i]+'距离效率',unit:'人类演示 / 本回合'}))];
    for(const e of episodes){
      // Old native task_progress is goal progress, never GR00T Task Progress.
      e.cumulative_goal_progress=e.task_progress??null;
      e.cumulative_goal_progress_definition=e.task_progress_definition??null;
      e.final_goal_progress=e.current_task_progress??null;
      e.task_progress=e.legacy_task_progress??null;
      e.task_progress_definition=e.legacy_task_progress_definition??null;
      e.normalized_time=e.time?.normalized_time;
      for(const part of ['base','left','right']){
        e['distance_'+part]=e.agent_distance?.[part];
        e['normalized_distance_'+part]=e.normalized_agent_distance?.[part];
      }
      const timeline=e.progress_timeline&&j.native_episode_keys?.[e.episode_index-1]?.replace(/json\/[^/]+$/,e.progress_timeline);
      e.progress_timeline_url=artifacts.find(a=>a.path===timeline)?.url;
    }
    const diagnostic=j.stage_summary?.protocol==='diagnostic-stage-v1'?j.stage_summary:null;
    const isDiagnostic=j.stage_protocol==='diagnostic-stage-v1'||Boolean(diagnostic);
    const resultEpisodes=isDiagnostic?(j.stage_records||[]).map((m,i)=>{
      const failedStage=(m.stages||[]).find(x=>x.status==='failed');
      const reason=failedStage?.reason||m.termination_reason;
      const poseTimeout=reason==='stage_timeout'&&['task040_a0a78df61be3','task040_ab4451098817'].includes(failedStage?.stage_id);
      const labels={stage_timeout:'阶段超时',native_termination:'环境终止',native_termination_before_stage:'环境提前终止',stage_precondition_false:'阶段前置条件未满足'};
      return {...m,episode_index:i+1,sim_steps:m.steps,termination_reason:reason,
        success:m.valid===true?m.sequence_success:undefined,
        termination_label:m.valid===false?'无效快照或环境':m.sequence_success?'阶段成功':poseTimeout?'示教终姿未命中':labels[reason]||'阶段未成功',
        video_file:videos.find(a=>a.path===m.video_ref)?.path,_annotation_key:m.unit_id};
    }):episodes;
    // The evaluator backend version can differ from the model being evaluated.
    // Only a registered native checkpoint path may override the old display label.
    const ckpath=value=>typeof value==='string'?value:value?.path;
    const versionPaths=[ckpath(j.checkpoint),identity.checkpoint].map(value=>typeof value==='string'&&value.match(/(?:^|\/)Output\/B1k2026\/v0\/v(\d)(\d)\/train\d+(?:\/continuations\/(?:append|correction)\d+)?\/step\d+\/checkpoint\/?$/i)).filter(Boolean);
    const versions=new Set(versionPaths.map(m=>'V_'+m[1]+'_'+m[2]));
    const weightVersion=versions.size===1?[...versions][0]:versions.size>1?'权重版本待核对':null;
    const owns=(key)=>Object.prototype.hasOwnProperty.call(j,key);
    const summaryCounts={};
    const detailValid=episodes.filter(e=>e.valid===true).length;
    const detailSuccessKnown=episodes.filter(e=>e.valid===true).every(e=>typeof e.success==='boolean');
    const detailSuccess=episodes.filter(e=>e.valid===true&&e.success===true).length;
    const trustedCount=key=>owns(key)&&(j[key]===null||Number.isSafeInteger(j[key])&&j[key]>=0);
    for(const key of ['valid_episodes','invalid_episodes','validity_unknown_episodes','successful_episodes']){
      if(!owns(key))continue;
      const value=j[key];
      if(value===null||Number.isSafeInteger(value)&&value>=0)summaryCounts[key]=value;
    }
    if(!metrics.length&&(!owns('validity_unknown_episodes')||
        !(j.validity_unknown_episodes===null||Number.isSafeInteger(j.validity_unknown_episodes)&&j.validity_unknown_episodes>=0)))
      summaryCounts.validity_unknown_episodes=null;
    const summaryValid=trustedCount('valid_episodes')?j.valid_episodes:detailValid;
    const summarySuccess=trustedCount('successful_episodes')?j.successful_episodes:detailSuccessKnown?detailSuccess:null;
    const hasSummaryRate=owns('success_rate');
    const summaryRate=j.success_rate;
    const summaryRateValid=typeof summaryRate==='number'&&Number.isFinite(summaryRate)&&summaryRate>=0&&summaryRate<=1;
    const denominatorValid=Number.isSafeInteger(summaryValid)&&summaryValid>0;
    const summaryCountsConsistent=!Number.isSafeInteger(summarySuccess)||summarySuccess<=summaryValid;
    const rateCountConsistent=!summaryRateValid||!Number.isSafeInteger(summarySuccess)||Math.abs(summaryRate-summarySuccess/summaryValid)<1e-12;
    const detailCountsConsistent=!metrics.length||!trustedCount('valid_episodes')||j.valid_episodes===detailValid;
    const detailSuccessConsistent=!metrics.length||!trustedCount('successful_episodes')||j.successful_episodes===null||!detailSuccessKnown||j.successful_episodes===detailSuccess;
    const projectedRate=hasSummaryRate
      ?summaryRateValid&&denominatorValid&&summaryCountsConsistent&&rateCountConsistent&&detailCountsConsistent&&detailSuccessConsistent?summaryRate:null
      :undefined;
    return resultRecord('b1k2026',j,resultEpisodes,{...(weightVersion&&j.method_family!=='ACT'&&j.version!=='ACT'?{version:weightVersion}:{}),evaluation_mode:isDiagnostic?'diagnostic-stage':'native-eval',policy_identity:identity,
      progress_completed_episodes:j.completed_episodes,
      episode_validity:j.episode_validity,
      ...(!metrics.length&&trustedCount('valid_episodes')?{completed_episodes:j.valid_episodes}:{}),
      ...summaryCounts,
      ...(hasSummaryRate?{success_rate:projectedRate}:{}),
      evaluation_category:j.evaluation_category,
      continuous_boundary_protocol:j.continuous_boundary_protocol,
      continuous_boundary:j.continuous_boundary,
      continuous_boundary_observation_records:j.continuous_boundary_observation_records,
      legacy_shadow:j.legacy_shadow,
      execution_summary:j.execution_summary,
      ...(j.paired_instance_evaluation?{paired_instance_evaluation:true}:{}),
      ...(isDiagnostic?{_stage_summary:diagnostic||{protocol:'diagnostic-stage-v1',units:[],stages:[],transitions:[]},protocol:{id:'diagnostic-stage-v1'},success_rate:null,successful_episodes:null,mean_q_score:null,q_score_episodes:0,mean_task_progress:null,task_progress_episodes:0}:{}),
      mean_cumulative_goal_progress:mean(episodes.filter(e=>e.valid===true).map(e=>e.cumulative_goal_progress).filter(finite)),
      mean_final_goal_progress:mean(episodes.filter(e=>e.valid===true).map(e=>e.final_goal_progress).filter(finite)),
      _task_progress:{label:'任务进度',description:'任务进度复用 GR00T 2025 原始累计检查项。累计目标达成率与最终目标达成率为原生目标条件统计，不与任务进度混用。'},
      _metric_fields:metricFields,
      _efficiency:metricFields.map(f=>{const values=episodes.filter(e=>e.valid===true).map(e=>e[f.key]).filter(finite);return {...f,value:mean(values),count:values.length};}),
      _evaluation_protocol:j.evaluation_protocol||episodes.find(e=>e.evaluation_protocol)?.evaluation_protocol,
      _camera_layout:{head:[1/3,0,2/3,1],left_wrist:[0,0,1/3,1/2],right_wrist:[0,1/2,1/3,1/2]},
      _capabilities:{preview:true,review:true,manage:Boolean(j.management?.delete),resume:Boolean(j.management?.append||j.management?.resume_remaining),pause:Boolean(j.management?.pause)},
      per_gpu:j.per_gpu,
      task_id:j.language?.task_index??rawIdentity.language?.task_index??({turning_on_radio:0,make_microwave_popcorn:40})[j.task_id]??j.task_id,
      _video_urls:Object.fromEntries(videos.map(a=>[a.path,a.url])),
      _facts:[['指令模式',j.language?.mode],['任务指令',j.language?.text_prompt],['RTC',j.rtc===false?'关闭':j.rtc===true?'开启':null],[isDiagnostic?'重建诊断示教':'公共测试序号',isDiagnostic?j.stage_plan?.source_episode_id:j.instance],['尝试编号',j.attempt],['录像倍速',j.record_video===false?'不录制':j.video_speedup==null?null:j.video_speedup+' 倍'],['权重 SHA256',j.checkpoint_sha256||j.policy_identity?.checkpoint_sha256],['运行备注',j.notes],['归档目录',j.folder]],
      configuration:{run_tag:j.notes,policy_identity:identity,
        policy_server:rawIdentity.host&&rawIdentity.port?rawIdentity.host+':'+rawIdentity.port:undefined,
        mode:(j.gpus?.length||1)>1?'dual':'single',n_envs_per_gpu:(j.environment_count??1)/(j.gpus?.length||1),gpus:j.gpus,inference_gpu:rawIdentity.gpu_index,
        base_seed:j.seed,seed_mode:j.seed==null?undefined:'sequence',
        repetitions:j.requested_rounds??(j.rollouts==null?undefined:Math.ceil(j.rollouts/(j.environment_count||1)))}});
  }
  // Native rollout JSONs are sealed at episode end. Read them once when an older
  // running dashboard has not yet loaded the richer server-side metric adapter.
  const nativeMetricCache=new Map();
  const nativeMetricPending=new Map();
  async function mapBounded(items,limit,fn){
    const results=new Array(items.length);let cursor=0;
    await Promise.all(Array.from({length:Math.min(limit,items.length)},async()=>{
      while(cursor<items.length){const i=cursor++;results[i]=await fn(items[i],i);}
    }));
    return results;
  }
  async function cachedNativeMetric(key,read){
    const previous=nativeMetricCache.get(key);
    if(previous&&Date.now()-previous.at<120000){
      nativeMetricCache.delete(key);nativeMetricCache.set(key,previous);return previous.raw;
    }
    if(nativeMetricPending.has(key))return nativeMetricPending.get(key);
    const pending=(async()=>{
      const raw=await read();
      nativeMetricCache.delete(key);nativeMetricCache.set(key,{raw,at:Date.now()});
      while(nativeMetricCache.size>128)nativeMetricCache.delete(nativeMetricCache.keys().next().value);
      return raw;
    })();
    nativeMetricPending.set(key,pending);
    try{return await pending;}finally{if(nativeMetricPending.get(key)===pending)nativeMetricPending.delete(key);}
  }
  function groupNativeResults(records,manifests=[]){
    const byId=new Map(records.map(r=>[r._raw.id,r])),used=new Set(),groups=[];
    const fingerprint=r=>JSON.stringify([r.version,r._raw.checkpoint_sha256,r.policy_identity?.checkpoint,
      r._raw.protocol,r._raw.rtc,r._raw.language,r._raw.policy_identity?.control_mode,
      r._raw.policy_identity?.source_digest,r._raw.source_revision,r._raw.evaluation_protocol,
      r._raw.stage_plan?.registry_sha256,r._raw.stage_plan?.selection]);
    for(const manifest of manifests){
      if(manifest.schema&&manifest.schema!=='b1k2026-logical-stage-batch-v1')continue;
      const id=manifest.logical_batch||manifest.id,parts=manifest.parts;
      const ids=parts?parts.map(p=>p.job_id):manifest.job_ids;
      if(!id||!Array.isArray(ids)||ids.length<2||new Set(ids).size!==ids.length)continue;
      const members=ids.map(key=>byId.get(key));
      if(members.some(r=>!r||used.has(r._raw.id)||r.evaluation_mode!=='diagnostic-stage'))continue;
      if(new Set(members.map(fingerprint)).size!==1)continue;
      if(manifest.checkpoint_sha256&&manifest.checkpoint_sha256!==members[0]._raw.checkpoint_sha256)continue;
      if(parts&&parts.some((p,i)=>p.output!==members[i]._raw.folder||!Array.isArray(p.sources)||
        members[i]._episodes.some(e=>{const n=p.sources.indexOf(e.source_episode_id);return n<0||p.seeds?.[n]!==e.seed||!Number.isInteger(p.budgets?.[n])||e.sim_steps>p.budgets[n];})))continue;
      const all=members.flatMap(r=>r._episodes);
      if(manifest.source_records&&(all.length!==manifest.source_records.length||manifest.source_records.some(t=>{
        const r=members.find(r=>r._raw.id===t.job_id),e=r?._episodes.find(e=>e.unit_id===t.unit_id);
        return !e||e.source_episode_id!==t.source_episode_id||e.seed!==t.seed||e.state_ref!==t.state_ref;
      })))continue;
      if(new Set(all.map(e=>e.source_episode_id)).size!==all.length)continue;
      const first=members[0],episodes=[],urls={};
      for(const r of members)for(const e of r._episodes){
        const file=e.video_file?r._raw.id+'/'+e.video_file:undefined;
        if(file)urls[file]=r._video_urls[e.video_file];
        episodes.push({...e,episode_index:episodes.length+1,video_file:file,
          _origin_run:r._folder,_origin_index:e.episode_index,_origin_annotation_key:e._annotation_key,
          _diagnostic_run:r._folder,_diagnostic_episode_key:'native:'+e._annotation_key,
          _annotation_key:r._raw.id+':'+e._annotation_key});
      }
      const valid=episodes.filter(e=>e.valid===true),success=valid.filter(e=>e.success===true).length;
      const summary={...first._stage_summary,planned_units:manifest.planned_valid,recorded_units:episodes.length,
        remaining_units:Math.max(0,manifest.planned_valid-valid.length),invalid_attempts:members.reduce((n,r)=>n+(r._stage_summary?.invalid_attempts||0),0)};
      for(const key of ['units','stages','transitions']){
        const map=new Map();
        for(const r of members)for(const row of r._stage_summary?.[key]||[]){
          const k=JSON.stringify([row.execution,row.stage_id,row.from_stage,row.to_stage]);
          const target=map.get(k)||{};
          for(const [field,v] of Object.entries(row))if(typeof v==='number'&&!field.includes('rate'))target[field]=(target[field]||0)+v;else if(typeof v!=='number')target[field]=v;
          map.set(k,target);
        }
        summary[key]=[...map.values()].map(row=>({...row,success_rate:row.valid?row.success/row.valid:null,
          planned_success_rate:row.valid?row.success/row.valid:null,attempted_success_rate:row.attempted?row.success/row.attempted:null,
          conditional_success_rate:row.attempted?row.success/row.attempted:null}));
      }
      groups.push({...first,_folder:'b1k2026/batch:'+id,_logical_batch:{id,job_ids:ids},
        _episodes:episodes,_videos:Object.keys(urls),_video_urls:urls,_video_episodes:Object.fromEntries(episodes.filter(e=>e.video_file).map(e=>[e.video_file,e])),
        _stage_summary:summary,requested_episodes:manifest.planned_valid,recorded_episodes:episodes.length,
        completed_episodes:valid.length,invalid_episodes:episodes.length-valid.length,successful_episodes:success,
        success_rate:valid.length?success/valid.length:null,status:members.every(r=>r.status==='complete')?'complete':'running',
        _capabilities:{...first._capabilities,preview:false,manage:false,resume:false,pause:false},
        _facts:[...first._facts,['逻辑评估批次',id],['原始作业',ids.join(', ')]],
        total_action_steps:episodes.reduce((n,e)=>n+(e.sim_steps||0),0)});
      ids.forEach(key=>used.add(key));
    }
    return [...groups,...records.filter(r=>!used.has(r._raw.id))];
  }
  async function loadNativeBatches(read=async url=>{
    const r=await root.fetch(url,{cache:'no-store',signal:AbortSignal.timeout(15000)});
    if(!r.ok)throw Error('逻辑批次清单读取失败');return r.json();
  }){
    const manifests=[];
    for(const version of ['v00','v01']){
      const path='/nvme3/projects/memory_vla/Output/B1k2026/v0/'+version+'/workflow';
      const url=p=>'/api/registry/storage?'+new URLSearchParams({action:'browse',host:'4090',path:p,query:'tenstate',limit:500});
      const directory=await read(url(path));
      for(const file of directory.entries||[]){
        if(file.type!=='file'||!file.name.endsWith('.json'))continue;
        const value=await read(url(file.path));
        if(value.truncated||!value.preview)continue;
        try{
          const m=JSON.parse(value.preview);
          if(m.schema==='b1k2026-logical-stage-batch-v1'&&m.logical_batch&&m.parts?.every(p=>p.job_id))manifests.push(m);
          else if(m.schema==='b1k2026-logical-evaluation-summary-v1'&&m.records?.length){
            manifests.push({schema:'b1k2026-logical-stage-batch-v1',id:m.run_id+'-step'+m.checkpoint_step+'-'+m.plan,
              checkpoint_sha256:m.checkpoint_sha256,planned_valid:m.planned,job_ids:[...new Set(m.records.map(r=>r.job_id))],source_records:m.records});
          }
        }catch{}
      }
    }
    return manifests;
  }
  async function enrichNativeResult(job,read=async url=>{
    const response=await root.fetch(url,{cache:'no-store',signal:AbortSignal.timeout(12000)});
    if(!response.ok)throw Error('原生回合指标读取失败');
    return response.json();
  }){
    const metrics=await mapBounded(job.native_metrics||[],2,async(m,i)=>{
      if(Object.hasOwn(m,'time')&&Object.hasOwn(m,'legacy_task_progress'))return m;
      const key=job.native_episode_keys?.[i]||job.native_results?.[i];
      const artifact=(job.artifacts||[]).find(a=>a.path===key);
      if(!artifact)return m;
      let url;
      try{url=new URL(artifact.url,root.location?.origin||'http://workbench.invalid');}catch{return m;}
      if(url.origin!==(root.location?.origin||'http://workbench.invalid')||url.pathname!=='/api/launch/artifact')return m;
      try{
        // Legacy artifact links may use a repeated evalNNN basename. Bind
        // the cache to the registered job, not just the advertised URL.
        const cacheKey=JSON.stringify([job.id,job.folder,job.checkpoint_sha256,url.href]);
        const raw=await cachedNativeMetric(cacheKey,()=>read(artifact.url));
        return {...m,time:raw.time,agent_distance:raw.agent_distance,normalized_agent_distance:raw.normalized_agent_distance,
          ...Object.fromEntries(['task_progress','current_task_progress','task_progress_definition','task_conditions',
            'duration_s','termination_reason','evaluation_protocol','progress_timeline','legacy_task_progress','legacy_task_progress_definition','legacy_task_progress_source','legacy_task_progress_status','legacy_task_progress_error','legacy_task_checks'].map(k=>[k,raw.workbench?.[k]]))};
      }catch{return m;}
    });
    return {...job,native_metrics:metrics};
  }
  // Read only the selected evaluation's registered artifacts. An unreadable log
  // is an observation error, never evidence that the evaluation itself failed.
  async function nativeRuntime(job,read=async url=>{
    const response=await root.fetch(url,{cache:'no-store',signal:AbortSignal.timeout(8000)});
    if(!response.ok)throw Error('日志暂不可读（'+response.status+'）');
    const limit=2*1024*1024;
    if(Number(response.headers.get('Content-Length'))>limit){await response.body?.cancel();throw Error('日志较大，请打开完整日志');}
    const reader=response.body.getReader(),decoder=new TextDecoder();let size=0,text='';
    try{while(true){const {done,value}=await reader.read();if(done)break;size+=value.byteLength;if(size>limit)throw Error('日志较大，请打开完整日志');text+=decoder.decode(value,{stream:true});}return text+decoder.decode();}
    finally{await reader.cancel();}
  }){
    const artifacts=(job.artifacts||[]).filter(a=>{
      if(!/^(?:env\d+\/)?evaluator(?:-parent)?\.log$/.test(a.path||''))return false;
      try{const base=root.location?.origin||'http://workbench.invalid',url=new URL(a.url,base);return url.origin===base&&url.pathname==='/api/launch/artifact';}catch{return false;}
    }).sort((a,b)=>a.path.localeCompare(b.path,undefined,{numeric:true}));
    return Promise.all(artifacts.map(async a=>{
      const env=a.path.match(/^(env(\d+))\//),parent=a.path.endsWith('evaluator-parent.log');
      const row={label:env?'环境 '+env[2]+(parent?' · 启动日志':''):'评估主进程',env:env?.[1],parent,url:a.url};
      try{
        const text=(await read(a.url)).replace(/\x1b\[[0-?]*[ -/]*[@-~]/g,'');
        const phase=/Loaded \d+ policy instance/.test(text)?'策略已载入，等待回合记录':/Imported scene/.test(text)?'场景已载入，正在准备机器人':/Welcome to OmniGibson/.test(text)?'正在加载仿真场景':/Starting OmniGibson/.test(text)?'正在启动仿真器':text.trim()?'进程已输出日志':'等待进程输出';
        return {...row,text,phase};
      }catch(error){return {...row,error:error.message};}
    }));
  }
  // Selected running stage only. Telemetry is not a completed result or a success score.
  async function observeNativeStage(job,read=async url=>{
    const response=await root.fetch(url,{cache:'no-store',signal:AbortSignal.timeout(8000)});
    if(!response.ok)throw Error('环境记录暂不可读');
    const limit=2*1024*1024;
    if(Number(response.headers.get('Content-Length'))>limit){await response.body?.cancel();throw Error('记录较大，请打开原始记录查看');}
    const reader=response.body.getReader(),decoder=new TextDecoder();let size=0,text='';
    try{while(true){const {done,value}=await reader.read();if(done)break;size+=value.byteLength;if(size>limit)throw Error('记录较大，请打开原始记录查看');text+=decoder.decode(value,{stream:true});}return text+decoder.decode();}
    finally{await reader.cancel();}
  }){
    if(job.stage_protocol!=='diagnostic-stage-v1'||!live.has(job.state))return [];
    const completed=new Set((job.stage_records||[]).map(x=>x.unit_id)),environments=new Map();
    for(const unit of job.stage_plan?.units||[]){
      if(completed.has(unit.unit_id))continue;
      const filename=(unit.attempt_artifact_id||unit.unit_id)+'.jsonl';
      const artifact=(job.artifacts||[]).find(a=>a.path?.endsWith('/progress/'+filename)||a.path==='progress/'+filename);
      if(!artifact)continue;
      const env=artifact.path.match(/^(env\d+)\//)?.[1]||'env01';
      if(environments.has(env))continue;
      try{const base=root.location?.origin||'http://workbench.invalid',url=new URL(artifact.url,base);if(url.origin!==base||url.pathname!=='/api/launch/artifact')continue;}catch{continue;}
      environments.set(env,{unit,artifact});
    }
    return Promise.all([...environments].map(async([env,{unit,artifact}])=>{
      const stages=unit.stages||[],budgets=stages.map(s=>unit.budgets?.[s.occurrence_id]);
      const row={env,unit_id:unit.unit_id,seed:unit.seed,stage_id:stages.length===1?stages[0].stage_id:null,stage_ids:stages.map(s=>s.stage_id),max_steps:budgets.length&&budgets.every(finite)?budgets.reduce((a,b)=>a+b,0):null,url:artifact.url};
      try{
        const text=await read(artifact.url);let last=null,start=null;
        // The native trace uses one monotonic clock per unit. Do not infer wall
        // time from simulator ticks or from the browser clock.
        for(const line of text.split('\n')){try{
          const p=JSON.parse(line);
          if(p.event==='unit_start'&&p.unit_id===unit.unit_id&&finite(p.monotonic_s))start=p.monotonic_s;
          if(finite(p.control_tick))last=p;
        }catch{}}
        const elapsed=finite(start)&&finite(last?.monotonic_s)&&last.monotonic_s>=start?last.monotonic_s-start:null;
        return {...row,action_steps:last?.control_tick??null,elapsed_s:elapsed,observed_at:Date.now()};
      }catch(error){return {...row,error:error.message};}
    }));
  }
  function liberoResult(d){
    const j=d.job,r=d.reports?.find(r=>r.data?.type==='libero_eval')?.data||{};
    const episodes=(r.episodes||[]).map((e,i)=>({...e,episode_index:i+1,instance_id:e.initial_state_index,sim_steps:e.steps,video_file:e.video,
      _annotation_key:'task:'+e.task+':trial:'+e.trial+':initial:'+e.initial_state_index}));
    return resultRecord('libero',j,episodes,{version:r.version||j.config?.version||'未登记版本',evaluation_mode:r.mode==='debug'?'fast-debug':'official-eval',
      _review_scope:'libero:'+(r.suite||j.config?.suite),
      task_id:r.tasks?.join(', ')||j.config?.tasks?.join(', '),requested_episodes:r.requested_episodes??(j.config?.trials||1)*(j.config?.tasks?.length||1),
      success_rate:r.mode==='debug'?null:r.success_rate??null,mean_q_score:null,
      _capabilities:{preview:false,review:true,manage:false},
      _logs:{'运行日志':d.log||''},_facts:[['套件',r.suite],['回合步数上限',r.horizon],['运行备注',j.config?.notes]],
      _video_urls:Object.fromEntries(episodes.filter(e=>e.video_file).map(e=>[e.video_file,'/api/benchmarks/video?'+new URLSearchParams({run:j.id,file:e.video_file})])),
      policy_identity:{checkpoint:j.config?.checkpoint,training_id:r.training_id,method:r.arm}});
  }
  function matchingNativeServices(policy,services=[]){
    if(!policy)return [];
    return services.filter(j=>j.benchmark==='b1k2026'&&j.state==='ready'&&
      (j.host!==policy.host||Number(j.port)!==Number(policy.port))&&
      j.checkpoint_sha256===policy.checkpoint_sha256&&j.task_name===policy.task_name&&
      j.language?.mode===policy.language?.mode);
  }
  function nativeServiceCapacity(policy){return (policy?.serve_spec||policy)?.session_isolation==='connection-v1'?4:1;}
  function nativeEnvironmentCount(mode){return {single1:1,single2:2,dual1:2,dual2:4}[mode]||1;}
  function nativeLaunchRequest(values,{policy,identity,services=[]}){
    if(!policy||policy.benchmark!=='b1k2026'||policy.state!=='ready')throw Error('请先启动推理，或选择已就绪的推理服务');
    const task={0:'turning_on_radio',40:'make_microwave_popcorn'}[values.task];
    if(!task||task!==policy.task_name)throw Error('评估任务必须与所选推理服务一致');
    if(!['single1','single2','dual1','dual2'].includes(values.mode))throw Error('请选择有效运行方式');
    const count=nativeEnvironmentCount(values.mode),selfTrained=policy.method==='self_trained';
    const act=policy.method_family==='ACT'||policy.version==='ACT'||policy.method==='act'||identity?.method_family==='ACT';
    const stage=values.stage_selection;
    const scope=identity?.training_scope||policy?.serve_spec?.training_scope||policy?.training_scope;
    if(selfTrained&&scope?.kind==='unknown')throw Error('训练数据范围待核实，无法评估');
    if(selfTrained&&scope?.kind==='stage'&&(!stage||!stage.stage_ids?.length||stage.registry_sha256!==scope.registry_sha256||stage.language!==scope.language||stage.stage_ids.some(id=>!scope.stage_ids.includes(id))))throw Error('该权重仅允许评估训练阶段：'+scope.label);
    if(stage&&values.mode!=='single1'&&values.mode!=='single2')throw Error('阶段诊断支持单卡单环境或单卡双环境');
    const seed=Number(values.seed),instance=Number(values.instance),attempt=Number(values.attempt);
    const gpu=Number(values.gpu_index),port=Number(policy.port),notes=String(values.notes||'').trim();
    let rollouts=Number(values.repetitions??1);
    const videoSteps=Number(values.video_steps_per_render??24);
    if(Object.hasOwn(values,'episodes')){
      const episodes=Number(values.episodes);
      if(!Number.isSafeInteger(episodes)||episodes<1)throw Error('评估总回合数须为正整数');
      if(episodes%count!==0)throw Error('当前 '+count+' 环境需要总回合数为 '+count+' 的倍数，不会自动增加回合');
      rollouts=episodes/count;
    }
    if(!Number.isSafeInteger(rollouts)||rollouts<1||!Number.isSafeInteger(videoSteps)||videoSteps<1)throw Error('评估回合数和录像采样间隔须为正整数');
    if(String(values.seed).trim()===''||!Number.isInteger(seed)||seed<0||seed>2**32-count)throw Error('环境种子须为 uint32 整数，多环境须预留递增空间');
    if(String(values.instance).trim()===''||!Number.isInteger(instance)||instance<0||instance>19)throw Error('公共测试实例须为 0–19 的整数');
    if(!Number.isInteger(attempt)||attempt<1||attempt>99)throw Error('尝试编号须为 1–99 的整数');
    if(values.gpu_index===''||!Number.isInteger(gpu)||gpu<0||!notes)throw Error('请选择 GPU 并填写简短版本备注');
    if(!Number.isInteger(port)||port<1024||port>65535)throw Error('策略端口须为 1024–65535 的整数');
    if(act){
      if(task!=='make_microwave_popcorn'||count!==1)throw Error('ACT 当前只支持 Task40 单卡单环境评估');
      const checkpoint=identity?.checkpoint||(typeof policy.checkpoint==='string'?policy.checkpoint:policy.checkpoint?.path);
      const sha=identity?.checkpoint_sha256||policy.checkpoint_sha256;
      if(!checkpoint||!sha||sha!==policy.checkpoint_sha256)throw Error('ACT 权重、SHA256 与推理服务不一致');
      return {method_family:'ACT',version:'ACT',benchmark:'b1k2026',protocol:'b1k2026_websocket',task,
        instance,seed,rollouts,gpu_index:gpu,policy_host:policy.host,policy_port:port,
        use_existing_policy:true,video_steps_per_render:videoSteps,record_video:values.record_video,
        notes,attempt,model_role:'act',language_mode:'none',engineering_only:true,
        checkpoint,checkpoint_sha256:sha};
    }
    if(selfTrained&&(!identity?.checkpoint||!identity.checkpoint_sha256||
        identity.checkpoint!==policy.checkpoint||identity.checkpoint_sha256!==policy.checkpoint_sha256||!identity.tasks?.includes(Number(values.task))))
      throw Error('训练权重、SHA256 与任务必须匹配所选推理服务');
    if(!selfTrained&&task!=='turning_on_radio')throw Error('官方权重只支持 Radio 任务');
    const request={version:policy.version||'V_0_0',benchmark:'b1k2026',protocol:'b1k2026_websocket',task,instance,seed,
      rollouts,gpu_index:gpu,policy_host:policy.host,policy_port:port,use_existing_policy:true,video_steps_per_render:videoSteps,
      record_video:values.record_video,notes,attempt,model_role:selfTrained?'self_trained':'official',
      language_mode:identity?.language_mode||policy.language?.mode||'task_description'};
    if(selfTrained)Object.assign(request,{checkpoint:identity.checkpoint,checkpoint_sha256:identity.checkpoint_sha256,engineering_only:true});
    if(stage)request.stage_selection=stage;
    if(count>1){
      const raw=stage?Array(count).fill(values.instance):[values.instance,values.second_instance,values.third_instance,values.fourth_instance].slice(0,count);
      const instances=raw.map(Number);
      if(raw.some(v=>v==null||String(v).trim()==='')||instances.some(i=>!Number.isInteger(i)||i<0||i>19)||(!stage&&new Set(instances).size!==count))
        throw Error('每个环境需要不同的有效测试实例（0–19）');
      if(nativeServiceCapacity(policy)>=count){
        request.policy_endpoints=Array.from({length:count},()=>({host:policy.host,port}));
      }else{
        if(stage)throw Error('阶段双环境需要 connection-v1 共享推理服务');
        if(count!==2)throw Error('当前服务为旧版单环境服务，请启动新版共享服务后选择四环境');
        const second=matchingNativeServices(policy,services).find(j=>!Object.hasOwn(values,'second_service')||j.host+':'+j.port===values.second_service);
        if(!second)throw Error('当前是旧版单环境服务，请启动新版共享服务；也可选择第二个同身份旧服务');
        request.policy_endpoints=[{host:policy.host,port},{host:second.host,port:Number(second.port)}];
      }
      request.instances=instances;
      request.environment_gpus=values.mode.startsWith('dual')?(count===4?[0,0,1,1]:[0,1]):Array(count).fill(gpu);
    }
    return request;
  }
  function nativeResumeRequest(record,{policy,services=[],secondService,additional}){
    if(!record?._capabilities?.resume)throw Error('请选择支持追加回合的原生评估');
    const original=record._raw;
    if(original.paired_instance_evaluation&&additional!=null)throw Error('配对 Task40 续评只补缺失场景，不接受追加回合数');
    if(!policy||policy.state!=='ready'||policy.benchmark!=='b1k2026'||
       policy.checkpoint_sha256!==original.checkpoint_sha256||policy.task_name!==original.task_id||
       policy.language?.mode!==original.language?.mode)throw Error('请选择与原评估同权重、同任务和指令的就绪推理服务');
    const request={benchmark:'b1k2026',resume_from:original.folder||record._folder,policy_host:policy.host,policy_port:Number(policy.port)};
    if(additional!=null){if(original.stage_protocol==='diagnostic-stage-v1')throw Error('阶段诊断只能补完原计划，追加次数请新建评估');if(!Number.isSafeInteger(additional)||additional<1)throw Error('追加回合数须为正整数');request.additional_episodes=additional;}
    const count=original.environment_count||original.request?.policy_endpoints?.length||original.parallel_environments?.length||1;
    if(count>1){
      if(nativeServiceCapacity(policy)>=count)request.policy_endpoints=Array.from({length:count},()=>({host:policy.host,port:Number(policy.port)}));
      else{
        if(count!==2)throw Error('四环境继续评估需要新版共享推理服务');
        const second=matchingNativeServices(policy,services).find(j=>secondService===undefined||j.host+':'+j.port===secondService);
        if(!second)throw Error('当前是旧版单环境服务，请启动新版共享服务；也可选择第二个同身份旧服务');
        request.policy_endpoints=[{host:policy.host,port:Number(policy.port)},{host:second.host,port:Number(second.port)}];
      }
    }
    return request;
  }
  const legacy={id:'b1k',label:'BEHAVIOR-1K 2025',training:{devices:['a100','a6000'],api:(a,d)=>endpoint('/api/training/',a,d),job:j=>j,detail:d=>d,options:o=>o,jobs:rows=>rows.filter(j=>!j.benchmark||j.benchmark==='b1k')},results:{managed:true},launch:{selfManaged:false,api:'/api/launch/jobs'}};
  const native={id:'b1k2026',label:'BEHAVIOR-1K 2026',training:{devices:['a100','local'],summaryDetails:j=>live.has(j.state),api:(a,d)=>endpoint('/api/training/',a,d,'b1k2026'),job:nativeJob,detail:nativeDetail,
    jobs:rows=>rows.filter(j=>j.benchmark==='b1k2026'&&j.category!=='engineering_test'&&j.version!=='V_1_2'),options:o=>({...o,model_versions:o.registered_model_versions||o.model_versions,
      datasets:(o.datasets||[]).flatMap(d=>(d.tasks||[d.task??d.task_id]).filter(Number.isInteger).map(task=>({...d,task,task_name:d.task_name||d.name||({0:'turning_on_radio',40:'make_microwave_popcorn'})[task]||'未记录任务',can_prepare:false}))),
      checkpoints:o.request_template?[{path:o.request_template.base_checkpoint,label:'官方通用 GR00T-N1.7-3B',native_stage1:true}]:[]})},results:{managed:true,normalize:nativeResult,group:groupNativeResults,batches:loadNativeBatches,enrich:enrichNativeResult,observe:observeNativeStage,runtime:nativeRuntime,controlRequest:r=>({benchmark:'b1k2026',run:r._raw.folder||r._folder})},launch:{selfManaged:false,api:'/api/launch/jobs?benchmark=b1k2026',request:nativeLaunchRequest,resumeRequest:nativeResumeRequest,
        matchingServices:matchingNativeServices,serviceCapacity:nativeServiceCapacity,environmentCount:nativeEnvironmentCount,
        form:{modes:['single1','single2','dual1','dual2'],presets:['official-eval'],devices:['local','a6000'],episodesPerEnvironment:5,
          hidden:['launch-template','launch-instances0','launch-instances1','launch-seed-mode','launch-wait','launch-diagnostics'],lockIdentity:true}}};
  const libero={id:'libero',label:'LIBERO',training:{devices:['local'],summaryDetails:j=>live.has(j.status),api:(a)=>'/api/benchmarks/'+a.replace(/([?&])arm=[^&]*/,'$1').replace(/[?&]$/,''),job:liberoJob,detail:liberoDetail,
    jobs:rows=>rows.filter(j=>j.kind==='libero_train'),options:(o,context={})=>{
      const suite=o.suites.find(s=>s.id===context.suite)||o.suites[0];
      return {...o,single_gpu:true,selected_suite:suite?.id,model_versions:{},
        datasets:(suite?.tasks||[]).map(t=>({...o.libero.datasets.find(d=>d.suite===suite.id&&d.task===t.id),task:t.id,task_name:t.name,can_prepare:true})),
        checkpoints:[{path:o.libero.base_checkpoint,label:'通用 GR00T N1.6 · 新建训练'},...o.libero.checkpoints.filter(c=>c.resumable)]};
    }},results:{managed:false,normalize:liberoResult},launch:{selfManaged:true,api:'/api/benchmarks/jobs',normalize:d=>{const j=d.job,c=j.config||{};return {...j,_benchmark:'libero',_title:j.title||'LIBERO',state:j.status,device:'local',gpus:[c.gpu],task_id:c.tasks?.join(', '),folder:'libero/'+j.id,result_ready:j.kind==='libero_eval',log_tail:d.log,started_at:j.created_at,notes:c.notes};}}};
  function register(adapter){if(!adapter?.id||!adapter.training||!adapter.results)throw Error('Benchmark 适配器缺少 id、training 或 results');registry.set(adapter.id,adapter);}
  [legacy,native,libero].forEach(register);
  function annotate(record,values={}){
    for(const e of record._episodes||[]){const value=values[e._annotation_key];if(!value)continue;e.notes=e.notes??value.notes??'';e.annotation=value;
      e.human_reviewed=Boolean(e.human_reviewed);}
    return record;
  }
  const api={register,annotate,mapBounded,display:{version:versionLabel,training:trainingLabel,evaluations:evaluationLabels,directory,directoryLabel,matchesSearch,researchMembership,continuationIdentity,trainingGroups},get:id=>{if(!registry.has(id))throw Error('Benchmark 尚未接入：'+id);return registry.get(id);},list:()=>[...registry.values()],live};
  if(typeof module!=='undefined')module.exports=api;
  root.workbenchBenchmarks=api;
})(typeof window==='undefined'?globalThis:window);
