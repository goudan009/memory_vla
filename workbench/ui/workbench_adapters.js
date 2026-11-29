/* Benchmark boundary. UI components consume these contracts, never raw native records. */
(function(root){
  'use strict';
  const registry=new Map();
  const live=new Set(['starting','running','training','stopping']);
  const mean=values=>values.length?values.reduce((a,b)=>a+b,0)/values.length:null;
  const finite=value=>typeof value==='number'&&Number.isFinite(value);
  const endpoint=(prefix,action,device,benchmark)=>prefix+action+(action.includes('?')?'&':'?')+new URLSearchParams({device,...(benchmark?{benchmark}:{})});
  const readonly={can_stop:false,can_cancel:false,can_delete:false,resume:{available:false}};
  const versionLabel=value=>String(value??'未登记版本').replace(/^V_?(\d+(?:_\d+)*)$/i,(_,v)=>'V'+v.replaceAll('_','.'));
  const trainingLabel=job=>Number.isInteger(job?.formal_training_number??job?.train_number)?'训练'+String(job.formal_training_number??job.train_number).padStart(2,'0'):'训练记录';
  function evaluationLabels(records){
    const groups=new Map(),labels=new Map();
    for(const r of records){
      const identity=r.policy_identity||r.configuration?.policy_identity||{};
      const key=JSON.stringify([r._benchmark||'b1k',r.version,identity.checkpoint||null,identity.checkpoint?identity.training_id||null:null]);
      if(!groups.has(key))groups.set(key,[]);
      groups.get(key).push(r);
    }
    const order=r=>String(r.started_at||r._raw?.created_at||r._raw?.id||r._folder);
    for(const members of groups.values())members.sort((a,b)=>order(a).localeCompare(order(b),undefined,{numeric:true})||a._folder.localeCompare(b._folder)).forEach((r,i)=>labels.set(r._folder,'评估'+String(i+1).padStart(2,'0')));
    return labels;
  }
  function liberoPoints(d){
    const report=d?.reports?.find(r=>r.data?.type==='libero_train')?.data;
    if(report?.training)return report.training;
    return (d?.log||'').split('\n').flatMap(line=>{try{const p=JSON.parse(line);return finite(p.step)&&finite(p.loss)?[p]:[];}catch{return [];}});
  }
  function nativeJob(j,d){
    if(j.benchmark!=='b1k2026')throw Error('训练记录 Benchmark 不匹配');
    const c=d?.configuration||{},f=c.request?.finetune||{},last=d?.metrics?.at(-1),loss=d?.metrics?.filter(m=>finite(m.loss)).at(-1);
    return {...j,...readonly,training_id:j.run,train_number:j.formal_training_number||j.train_number,model_version:j.version,method:'baseline',status:j.state,
      category:j.category==='engineering_test'?'engineering_preflight':j.category,
      tasks:c.tasks||j.tasks,task:(c.tasks||j.tasks||[]).join('_')||j.task,
      gpus:Array.isArray(j.gpus)?j.gpus.join(','):j.gpu_index==null?null:String(j.gpu_index),max_steps:c.optimizer_steps??j.max_steps,
      last:last?{loss:loss?.loss,loss_step:loss?.step,seconds:last.step_seconds,decisions_per_second_end_to_end:last.samples_per_second,throughput_unit:'样本 / 秒',peak_allocated_gib:finite(last.cuda_peak_bytes)?last.cuda_peak_bytes/1024**3:null}:j.last,
      parameter_summary:d?{learning_rate:f.learning_rate,global_decisions:c.batch?.effective,checkpoint:c.request?.base_checkpoint}:j.parameter_summary,
      delete_block_reason:'此后端尚未提供与当前页面兼容的记录管理接口'};
  }
  function nativeDetail(d){
    const c=d.configuration||{},q=c.request||{},f=q.finetune||{},i=d.checkpoint_index;
    const points=(d.metrics||[]).filter(m=>finite(m.step)&&finite(m.loss)).map(m=>[m.step,m.loss]);
    const checkpoints=i?.complete===true&&i.run_id===d.job?.run&&typeof i.checkpoint==='string'?[{path:i.checkpoint,step:i.optimizer_step,sha:i.checkpoint_sha256,tasks:i.tasks,language_mode:i.language_mode}]:[];
    const recent=(d.metrics||[]).filter(m=>finite(m.step_seconds)&&m.step_seconds>0).slice(-20),last=d.metrics?.at(-1),average=mean(recent.map(m=>m.step_seconds));
    const remaining=finite(c.optimizer_steps)&&finite(d.job?.step)?Math.max(0,c.optimizer_steps-d.job.step):null;
    return {...d,config:c,notes:d.job?.notes,loss_series:points,curve:points,epochs:[],validation:[],validation_scope:'unrecorded',
      curve_metadata:{has_epochs:false,steps_label:'实际记录点 Loss',blocks_label:'实际记录点 Loss'},checkpoints,
      timing:{last_step_seconds:last?.step_seconds,elapsed_seconds:last?.elapsed_seconds,recent_mean_step_seconds:average,recent_samples:recent.length,
        remaining_steps:remaining,eta_seconds:live.has(d.job?.state)&&remaining!=null&&average!=null?remaining*average:null,scope:'recorded_training_intervals'},
      training_parameters:{values:{steps:c.optimizer_steps,learning_rate:f.learning_rate,warmup_ratio:f.warmup_ratio,weight_decay:f.weight_decay,
        accumulation:f.gradient_accumulation_steps,microbatch:c.batch?.microbatch,global_decisions:c.batch?.effective,seed:q.seed,gpus:q.gpus||[q.gpu_index],
        tasks:c.tasks,checkpoint_interval:f.save_steps,dataset:q.data_manifest,gradient_checkpointing:q.gradient_checkpointing,
        native_tuning:{tune_llm:f.tune_llm,tune_visual:f.tune_visual,tune_projector:f.tune_projector,tune_diffusion_model:f.tune_diffusion_model}},
        sources:['job.json','metrics.jsonl','checkpoint_index.json']},initial_weights:{checkpoint:q.base_checkpoint,label:'GR00T N1.7',mode:null}};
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
    const valid=episodes.filter(e=>e.valid!==false),known=valid.filter(e=>typeof e.success==='boolean'),qs=valid.map(e=>e.q_score).filter(finite);
    const videos=episodes.filter(e=>e.video_file).map(e=>e.video_file);
    return {_benchmark:benchmark,_raw:j,_folder:benchmark+'/'+j.id,_capabilities:{preview:false,review:false,manage:false},
      version:j.version||j.policy_identity?.version||'未登记版本',task_id:j.task_id??j.config?.tasks?.join(', '),group:j.policy_identity?.method||j.config?.arm||'baseline',
      status:j.state||j.status,started_at:j.started_at||j.created_at,elapsed_wall_s:j.elapsed_wall_s??j.elapsed_seconds,configuration:j.config||{},policy_identity:j.policy_identity,
      _episodes:episodes,_videos:videos,_video_episodes:Object.fromEntries(episodes.filter(e=>e.video_file).map(e=>[e.video_file,e])),
      _logs:{'运行日志':j.log_tail||''},completed_episodes:valid.length,recorded_episodes:episodes.length,invalid_episodes:episodes.length-valid.length,
      successful_episodes:known.filter(e=>e.success).length,success_rate:known.length?known.filter(e=>e.success).length/known.length:null,
      mean_q_score:mean(qs),q_score_episodes:qs.length,total_action_steps:episodes.reduce((n,e)=>n+(e.sim_steps||0),0),
      requested_episodes:j.rollouts??1,protocol:{id:j.protocol||j.kind},...extra};
  }
  function nativeResult(j){
    const rawIdentity=j.policy_identity||{},training=rawIdentity.training_identity||{};
    const identity={...rawIdentity,checkpoint:typeof rawIdentity.checkpoint==='string'?rawIdentity.checkpoint:rawIdentity.checkpoint?.path,
      training_id:rawIdentity.training_id||training.run_id,checkpoint_step:rawIdentity.checkpoint_step??training.optimizer_step,
      source_digest:rawIdentity.source_digest||rawIdentity.source?.revision};
    const artifacts=(j.artifacts||[]).filter(a=>{
      try{const base=root.location?.origin||'http://workbench.invalid',u=new URL(a.url,base);return u.origin===base&&u.pathname==='/api/launch/artifact';}catch{return false;}
    });
    const videos=artifacts.filter(a=>a.path?.endsWith('.mp4'));
    const metrics=j.native_metrics||[];
    const episodes=metrics.map((m,i)=>({...m,episode_index:i+1,sim_steps:m.steps,
      _annotation_key:j.native_episode_keys?.[i],video_file:(videos.find(a=>String(a.path).includes('_'+m.instance_id+'_'))||(metrics.length===1&&videos.length===1?videos[0]:null))?.path}));
    return resultRecord('b1k2026',j,episodes,{evaluation_mode:'native-eval',policy_identity:identity,
      task_id:j.language?.task_index??rawIdentity.language?.task_index??({turning_on_radio:0,make_microwave_popcorn:40})[j.task_id]??j.task_id,
      _video_urls:Object.fromEntries(videos.map(a=>[a.path,a.url])),
      _facts:[['指令模式',j.language?.mode],['任务指令',j.language?.text_prompt],['RTC',j.rtc===false?'关闭':j.rtc===true?'开启':null],['公共测试序号',j.instance],['尝试编号',j.attempt],['权重 SHA256',j.checkpoint_sha256||j.policy_identity?.checkpoint_sha256],['运行备注',j.notes],['归档目录',j.folder]],
      configuration:{run_tag:j.notes,policy_identity:identity,
        policy_server:rawIdentity.host&&rawIdentity.port?rawIdentity.host+':'+rawIdentity.port:undefined,
        mode:'single',n_envs_per_gpu:1,gpus:j.gpus,inference_gpu:rawIdentity.gpu_index}});
  }
  function liberoResult(d){
    const j=d.job,r=d.reports?.find(r=>r.data?.type==='libero_eval')?.data||{};
    const episodes=(r.episodes||[]).map((e,i)=>({...e,episode_index:i+1,instance_id:e.initial_state_index,sim_steps:e.steps,video_file:e.video,
      _annotation_key:'task:'+e.task+':trial:'+e.trial+':initial:'+e.initial_state_index}));
    return resultRecord('libero',j,episodes,{version:r.version||j.config?.version||'未登记版本',evaluation_mode:r.mode==='debug'?'fast-debug':'official-eval',
      task_id:r.tasks?.join(', ')||j.config?.tasks?.join(', '),requested_episodes:r.requested_episodes??(j.config?.trials||1)*(j.config?.tasks?.length||1),
      success_rate:r.mode==='debug'?null:r.success_rate??null,mean_q_score:null,
      _logs:{'运行日志':d.log||''},_facts:[['套件',r.suite],['回合步数上限',r.horizon],['运行备注',j.config?.notes]],
      _video_urls:Object.fromEntries(episodes.filter(e=>e.video_file).map(e=>[e.video_file,'/api/benchmarks/video?'+new URLSearchParams({run:j.id,file:e.video_file})])),
      policy_identity:{checkpoint:j.config?.checkpoint,training_id:r.training_id,method:r.arm}});
  }
  const legacy={id:'b1k',label:'BEHAVIOR-1K 2025',training:{devices:['a100','a6000'],api:(a,d)=>endpoint('/api/training/',a,d),job:j=>j,detail:d=>d,options:o=>o,jobs:rows=>rows.filter(j=>!j.benchmark||j.benchmark==='b1k')},results:{managed:true},launch:{selfManaged:false,api:'/api/launch/jobs'}};
  const native={id:'b1k2026',label:'BEHAVIOR-1K 2026',training:{devices:['a100','local'],summaryDetails:j=>live.has(j.state),api:(a,d)=>endpoint('/api/training/',a,d,'b1k2026'),job:nativeJob,detail:nativeDetail,
    jobs:rows=>rows.filter(j=>j.benchmark==='b1k2026'&&j.category!=='engineering_test'&&j.version!=='V_1_2'),options:o=>({...o,model_versions:o.registered_model_versions||o.model_versions,
      datasets:(o.datasets||[]).flatMap(d=>(d.tasks||[d.task??d.task_id]).filter(Number.isInteger).map(task=>({...d,task,task_name:d.task_name||d.name||({0:'turning_on_radio',40:'make_microwave_popcorn'})[task]||'未记录任务',can_prepare:false}))),
      checkpoints:o.request_template?[{path:o.request_template.base_checkpoint,label:'官方通用 GR00T-N1.7-3B',native_stage1:true}]:[]})},results:{managed:false,normalize:nativeResult},launch:{selfManaged:false,api:'/api/launch/jobs?benchmark=b1k2026'}};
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
    for(const e of record._episodes||[]){const value=values[e._annotation_key]||{};e.notes=value.notes||'';e.human_reviewed=['notes','stage','cause','reason'].some(k=>Boolean(value[k]));e.annotation=value;}
    return record;
  }
  const api={register,annotate,display:{version:versionLabel,training:trainingLabel,evaluations:evaluationLabels},get:id=>{if(!registry.has(id))throw Error('Benchmark 尚未接入：'+id);return registry.get(id);},list:()=>[...registry.values()],live};
  if(typeof module!=='undefined')module.exports=api;
  root.workbenchBenchmarks=api;
})(typeof window==='undefined'?globalThis:window);
