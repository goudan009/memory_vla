/* Training page shares the existing workbench, without loading model libraries. */
function recommendTraining({datasets = [], gpus = [], checkpoint, fine_tuning_mode = 'action_full',
  arm = 'memory_v1', validation_enabled = true, validation_percent = 10, seed = 42}) {
  const unavailable = reason => ({supported:false, reason});
  if (!['action_full','full','custom','lora'].includes(fine_tuning_mode)) return unavailable('请选择已支持的微调方式。');
  if (!datasets.length) return unavailable('请选择训练任务。');
  if (!gpus.length) return unavailable('已选 ' + datasets.length + ' 个任务；请选择训练 GPU 后生成推荐。');
  const profile = checkpoint?.training_profile;
  if (!profile || !['base','behavior','trained'].includes(profile.kind))
    return unavailable('自定义权重尚无模型信息；请选已登记的 GR00T 权重，或关闭自动推荐后手动填写。');
  if (datasets.some(data => !data.training_profile?.total_windows))
    return unavailable('所选任务尚缺轨迹长度统计；数据准备完成后会自动生成推荐。');
  const memoryGB = Math.min(...gpus.map(gpu => gpu.total_mb / 1024));
  if (!Number.isFinite(memoryGB)) return unavailable('正在等待训练 GPU 的显存信息。');
  if (memoryGB < 39) return unavailable('当前全参数微调暂无适用于这组显存容量的推荐；可换用至少 40 GiB 的训练卡，或关闭自动推荐手动配置。');
  const windows = Math.max(1, Math.floor(4 / gpus.length)) * gpus.length;
  const percent = validation_enabled ? validation_percent : 0;
  if (!Number.isInteger(percent) || percent < 0 || percent > 50 || (validation_enabled && percent < 1))
    return unavailable('验证比例请填写 1–50 的整数。');
  const rows = datasets.map(data => {
    const stats = data.training_profile;
    const exact = percent === stats.validation_percent && seed === stats.split_seed;
    const trainWindows = percent === 0 ? stats.total_windows : exact ? stats.train_windows : stats.total_windows * (1 - percent/100);
    return {task:data.task, train_windows:Math.ceil(trainWindows),
      train_episodes:Math.round(stats.total_episodes * (1 - percent/100)), estimated:percent !== 0 && !exact};
  });
  if (rows.some(row => windows > row.train_episodes)) return unavailable('训练卡数超过可分配的训练 Episode 数，请减少训练卡数。');
  const passes = {base:10, behavior:6, trained:4}[profile.kind];
  const steps = Math.max(1000, Math.ceil(datasets.length * Math.max(...rows.map(row => row.train_windows)) / windows * passes / 1000) * 1000);
  const existingMemory = arm === 'memory_v1' && profile.memory_enabled;
  const values = {steps, learning_rate:profile.kind === 'trained' ? 5e-6 : 1e-5,
    global_windows_per_step:windows, microbatch:memoryGB >= 79 ? 4 : 2,
    memory_length:existingMemory ? profile.memory_length : 64,
    memory_conditioning:existingMemory ? profile.memory_conditioning : 'residual',
    memory_residual_readout:existingMemory ? profile.memory_residual_readout : 'delta',
    memory_cognitive_residual_projection:existingMemory ? (profile.memory_cognitive_residual_projection ?? false) : false,
    memory_cognitive_residual_scope:existingMemory ? (profile.memory_cognitive_residual_scope ?? 'eos') : 'eos',
    image_augmentation:true, seed, validation_interval:datasets.length > 1 ? 3000 : 1000,
    disable_early_stopping:true};
  if (fine_tuning_mode !== 'action_full') values.microbatch = 1;
  if (fine_tuning_mode === 'full') values.learning_rate = profile.kind === 'trained' ? 1e-6 : 2e-6;
  const notes = [
    ({base:'通用 GR00T 起点',behavior:'已在 B1K 微调的起点',trained:'已训练权重；新建优化器'})[profile.kind] +
      '：以最长任务约 ' + passes + ' 遍作为首轮预算，按任务等频采样，步数向上取整至 1000。',
    gpus.length + ' 张训练卡，全局 ' + windows + ' 窗口（最多 ' + windows*32 + ' 决策 / 步）；Microbatch ' + values.microbatch + ' 按最小单卡显存推荐。增加 GPU 不等同于增加全局 Batch。',
    rows.map(row => 'Task' + row.task + ' 约 ' + (steps/datasets.length*windows/row.train_windows).toFixed(1) + ' 遍').join('；') + '。短尾窗口和调度会使实际遍数略有差异。',
    validation_enabled ? '每 ' + values.validation_interval + ' 步完整验证，每 1000 步保存；关闭自动早停，执行所设预算。' : '已关闭验证，全部示教参与训练。',
    '这是当前训练器的起始建议，需用验证与任务成功率选权重。Baseline / Memory 使用相同训练预算便于对比。'
  ];
  if (rows.some(row => row.estimated)) notes.push('验证比例或种子已变化，训练窗口数按总长度估算；实际划分以检查配置结果为准。');
  if (existingMemory) notes.push('沿用所选记忆权重的容量和接入方式；新建 Residual Memory 请从官方 GR00T 起点开始。');
  if (fine_tuning_mode !== 'action_full') notes.push('当前微调方式可能对 Eagle 反传，Microbatch 从 1 起步；实际显存取决于解冻组件与 LoRA 目标，需检查配置。');
  return {supported:true, values, notes, tasks:rows, target_passes:passes};
}
function smoothTrainingCurve(points, weight) {
  // Bias-corrected EMA; smoothing is display-only and never mutates recorded loss.
  let total = 0, normalization = 0;
  return points.map(point => {
    total = weight * total + (1 - weight) * point[1];
    normalization = weight * normalization + (1 - weight);
    return [point[0], total / normalization, point[2]];
  });
}
// Zoom only changes the viewport; compute EMA on the entire series before cropping.
function trainingCurveViewport(points, weight, range, showRaw, axis='local') {
  const trend=smoothTrainingCurve(points,weight);
  if(!points.length)return null;
  const first=points[0][0],last=points[points.length-1][0];
  let start=first,end=last;
  if(range.kind==='recent')start=Math.max(first,last-range.steps);
  else if(range.kind==='custom'){start=range.start;end=range.end;}
  const indexes=[];
  for(let i=0;i<points.length;i++)if(points[i][0]>=start&&points[i][0]<=end)indexes.push(i);
  const raw=indexes.map(i=>points[i]),smooth=indexes.map(i=>trend[i]);
  if(!indexes.length)return {start,end,raw,smooth,first,last};
  const values=showRaw&&weight>0?[...raw,...smooth]:smooth;
  let low=Infinity,high=-Infinity;
  for(const p of values){low=Math.min(low,p[1]);high=Math.max(high,p[1]);}
  const spread=high-low;
  const padding=spread>0?Math.max(spread*.1,Number.EPSILON*Math.max(Math.abs(low),Math.abs(high),1)*8):Math.max(Math.abs(high)*.025,1e-10);
  low=axis==='zero'?Math.min(0,low-padding):Math.max(0,low-padding);
  high+=padding;
  if(high<=low)high=low+padding;
  const x0=start===end?Math.max(0,start-0.5):start,x1=start===end?end+0.5:end;
  return {start,end,x0,x1,low,high,raw,smooth,first,last};
}

const evaluationMatrixStages = [
 ['task040_a0a78df61be3','移动至微波炉'],['task040_8f4e844fcf43','开门'],
 ['task040_ab4451098817','移动至物料'],['task040_1967bff4ce71','抓袋'],
 ['task040_614082a26265','移动至放置处'],['task040_188a33b94c78','放入'],
 ['task040_ffd654eaff30','关门'],['task040_b57d225aa65a','按按钮'],['full','完整任务']
];
const matrixInteger = v => Number.isInteger(v)&&v>=0?v:null;
function matrixIdentity(j){
  const p=j.policy_identity||{},t=p.training_identity||j.training_identity||{};
  const run=t.run_id||p.training_id||j.run_id;
  const step=Number(t.optimizer_step??p.checkpoint_step??j.optimizer_step);
  if(typeof run==='string'&&/^b1k2026__v0__v\d{2}__train\d+(?:__(?:append|correction)\d+)?$/.test(run)&&Number.isInteger(step)&&step>0)return {run,step};
  const path=typeof j.checkpoint==='string'?j.checkpoint:(p.checkpoint?.path||p.checkpoint||j.folder||j.output||'');
  const m=typeof path==='string'&&path.match(/(?:^|\/)Output\/B1k2026\/v0\/v(\d{2})\/(train\d+)(?:\/continuations\/((?:append|correction)\d+))?\/step(\d+)(?:\/|$)/);
  return m?{run:'b1k2026__v0__v'+m[1]+'__'+m[2]+(m[3]?'__'+m[3]:''),step:Number(m[4])}:null;
}
function matrixRows(data){
  const rows=[],jobs=Array.isArray(data?.jobs)?data.jobs:[],coverage=Array.isArray(data?.evaluation_coverage)?data.evaluation_coverage:[];
  const byJob=new Map(coverage.filter(r=>r.job_id).map(r=>[r.job_id,r]));
  for(const j of jobs){
    if(j.engineering_smoke||j.research_denominator_eligible===false)continue;
    const task=j.language?.task_index??j.policy_identity?.language?.task_index??j.task_id;
    if(task!=null&&![40,'40','task040','make_microwave_popcorn'].includes(task))continue;
    const q=byJob.get(j.id)||{},identity=matrixIdentity(j)||(q.run&&Number(q.step)>0?{run:q.run,step:Number(q.step)}:null);
    if(!identity)continue;
    const selection=j.stage_plan?.selection||j.request?.stage_selection||{};
    const ids=selection.stage_ids||j.evaluation_stage_ids||q.stage_ids||[];
    const diagnostic=j.stage_protocol==='diagnostic-stage-v1'||j.stage_summary?.protocol==='diagnostic-stage-v1'||ids.length>0||q.scope==='stage';
    if(diagnostic&&!ids.length)continue;
    const requested=matrixInteger(j.planned_episodes??q.requested??j.requested_rounds??j.rollouts);
    if(requested!==null&&requested<10)continue; // engineering/short evaluations are archived from the formal matrix
    for(const stage of diagnostic?ids:['full']){
      if(stage==='task040_8f4e844fcf43'&&j.stage_plan?.door_completion?.protocol!=='demonstrated-door-angle-v1')continue;
      const summary=(j.stage_summary?.stages||[]).find(s=>s.stage_id===stage&&s.execution===(selection.execution||'independent'));
      const episodes=(diagnostic?j.stage_records:j.native_metrics)||j.episodes||[];
      const validEpisodes=episodes.filter(e=>e.valid===true||(!diagnostic&&e.valid!==false&&typeof e.success==='boolean'));
      const stageRecords=validEpisodes.filter(e=>(e.stages||[]).some(s=>s.stage_id===stage));
      const valid=diagnostic?(matrixInteger(summary?.valid)??(stageRecords.length||null)??(ids.length===1?matrixInteger(j.valid_episodes)??matrixInteger(q.valid):null)):
        matrixInteger(j.valid_episodes)??matrixInteger(q.valid)??(validEpisodes.length||null);
      const success=diagnostic?(matrixInteger(summary?.success)??(stageRecords.length&&stageRecords.length===valid?stageRecords.filter(e=>e.stages.some(s=>s.stage_id===stage&&s.status==='success')).length:null)??(ids.length===1?matrixInteger(j.metrics?.episodes_successful)??(validEpisodes.length===valid&&validEpisodes.length>0&&validEpisodes.every(e=>typeof e.sequence_success==='boolean')?validEpisodes.filter(e=>e.sequence_success).length:null):null)):
        matrixInteger(j.successful_episodes)??matrixInteger(j.metrics?.episodes_successful)??(validEpisodes.length&&validEpisodes.length===valid&&validEpisodes.every(e=>typeof e.success==='boolean')?validEpisodes.filter(e=>e.success).length:null);
      const progressValues=validEpisodes.map(e=>e.legacy_task_progress).filter(v=>typeof v==='number'&&Number.isFinite(v));
      const progress=!diagnostic&&progressValues.length===valid&&valid>0?progressValues.reduce((a,b)=>a+b,0)/valid:null;
      const observed=key=>{const values=validEpisodes.map(e=>e[key]);return values.length&&values.length===valid&&values.every(x=>typeof x==='boolean')?values.filter(Boolean).length:null;};
      rows.push({...identity,stage,id:j.id,name:j.display_evaluation_name||q.evaluation_name||j.id,state:j.state||q.queue_state,
        valid,success,progress,requested,doorCompletion:j.stage_plan?.door_completion||null,
        drift:matrixInteger(j.drift_episodes)??observed('drift_detected'),
        limits:matrixInteger(j.joint_limit_episodes)??observed('joint_limit_violation'),
        protocol:diagnostic?(selection.execution||'independent'):'full',
        language:selection.language||j.language?.mode||null,
        seed:j.seed??q.seed??null,budget:j.evaluation_budget_steps??j.stage_plan?.stage_budget_steps??q.budget??null,
        condition:j.evaluation_condition??j.stage_plan?.door_condition??q.door_condition??null,
        capture:j.evaluation_capture??j.stage_plan?.bundle_job??q.capture_job_id??null,
        instance:diagnostic?null:j.instance??null,
        executionMode:j.control_mode??j.policy_identity?.control_mode??null,
        environmentInstances:diagnostic?null:(j.parallel_environments||[]).map(e=>e.instance),
        sha:j.checkpoint_sha256||j.policy_identity?.checkpoint_sha256||null,
        updated:j.updated_at||j.started_at||''});
    }
  }
  for(const q of coverage){
    if(q.job_id&&jobs.some(r=>r.id===q.job_id))continue;
    if(matrixInteger(q.requested)!==null&&q.requested<10)continue;
    if(!q.run||!Number.isInteger(Number(q.step))||Number(q.step)<=0||q.scope==='training'||['cancelled','complete','existing','history_missing','history_unverified'].includes(q.queue_state))continue;
    for(const stage of q.scope==='stage'?(q.stage_ids||[]):['full']){
      rows.push({run:q.run,step:Number(q.step),stage,id:null,name:q.evaluation_name||'评估计划',state:q.queue_state,valid:matrixInteger(q.valid),success:null,requested:matrixInteger(q.requested),
        drift:null,limits:null,protocol:q.scope==='stage'?'independent':'full',seed:q.seed??null,budget:q.budget??null,condition:q.door_condition??null,capture:q.capture_job_id??null,updated:''});
    }
  }
  return rows;
}
function matrixProtocolKey(r){
  if(!r||r.seed==null||!r.language||!r.protocol||!r.executionMode)return null;
  if(r.stage!=='full'&&(r.capture==null||r.budget==null))return null;
  if(r.stage==='full'&&r.instance==null)return null;
  return JSON.stringify([r.protocol,r.language,r.seed,r.budget,r.condition,r.capture,r.instance,r.executionMode,r.environmentInstances||[],r.doorCompletion?.protocol||null,r.doorCompletion?.target_rad??null,r.doorCompletion?.tolerance_rad??null]);
}
function matrixCell(rows,runIds,step,stage){
  const matches=rows.filter(r=>runIds.includes(r.run)&&r.step===step&&r.stage===stage);
  const rank=r=>['complete','completed','existing'].includes(r.state)&&r.valid===10&&r.requested===10&&r.success!==null?0:
    ['running','evaluating','starting','queued','submitting','waiting_resources','waiting_checkpoint','waiting_previous_evaluation'].includes(r.state)?1:
    ['complete','completed','existing'].includes(r.state)?2:3;
  return matches.sort((a,b)=>rank(a)-rank(b)||Number(!!a.condition)-Number(!!b.condition)||Number(a.protocol==='continuous')-Number(b.protocol==='continuous')||String(b.updated).localeCompare(String(a.updated))||String(a.id||'').localeCompare(String(b.id||'')));
}

if (typeof module !== 'undefined' && module.exports) module.exports = {recommendTraining, smoothTrainingCurve, trainingCurveViewport, matrixIdentity, matrixRows, matrixCell, matrixProtocolKey};
if(typeof window!=='undefined')window.trainingEvaluationMatrix={matrixIdentity,matrixRows,matrixCell,matrixProtocolKey,stages:evaluationMatrixStages};
(() => {
  if (typeof window === 'undefined') return;
  const pageHTML = window.__grootTrainingPageHTML;
  delete window.__grootTrainingPageHTML;
  const el = id => document.getElementById(id);
  const esc = text => String(text ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmt = value => value == null ? '—' : Number(value).toPrecision(5);
  const timeSpan = value => {
    if (value == null || !Number.isFinite(value) || value < 0) return '—';
    const seconds = Math.floor(value), hours = Math.floor(seconds/3600), minutes = Math.floor(seconds/60)%60;
    return hours ? hours + ' 时 ' + minutes + ' 分' : minutes ? minutes + ' 分 ' + seconds%60 + ' 秒' : seconds + ' 秒';
  };
  const stateLabels = {training:'训练中',running:'运行中',submitted:'已提交',initializing:'初始化中',resuming:'正在恢复',
    completed:'已完成',complete:'已完成',failed:'异常退出',stopped:'已停止',validating:'验证中',
    queued:'排队中',paused:'已暂停',cancelled:'已取消',waiting_for_four_runs:'等待前四组训练及验证',waiting_for_gpus:'等待GPU释放',
    converting:'转换中',syncing:'传输中',starting:'准备启动',not_prepared:'待准备'};
  const stateName = state => stateLabels[state] || state || '等待记录';
  const stateBadge = state => '<span class="status ' + (state === 'failed' ? 'failed' :
    ['complete','completed'].includes(state) ? 'complete' :
    ['queued','waiting_for_four_runs','waiting_for_gpus'].includes(state) ? 'queue' :
    ['paused','cancelled','stopped','not_prepared'].includes(state) ? 'paused' : 'running') + '">' + esc(stateName(state)) + '</span>';
  let mounted = false, options = null, jobs = [], chosen = null, detail = null, busy = false, refreshing = false, view = 'overview', lastOptionsAt = 0, recommendation = null, jobActionBusy = false;
  let researchScheme=null;
  async function bindResearchScheme(context,run,arm){
    if(!run||!arm)throw Error('提交回执缺少精确训练身份，请在实验管理中手动归属');
    for(let attempt=0;attempt<2;attempt++){
      const response=await fetch('/api/research-graph',{cache:'no-store'}),graph=await response.json();
      if(!response.ok||graph.error)throw Error(graph.error||'研究图谱不可查');
      if(!graph.items?.some(i=>i.id===context.id&&i.kind==='scheme'&&i.scope===context.scope))throw Error('研究方案已变更，请手动归属');
      const record=JSON.stringify(['train',context.device,run,arm]);
      graph.links=graph.links.filter(l=>!(l.scope===context.scope&&l.record===record));
      graph.links.push({scope:context.scope,record,scheme:context.id});
      const saved=await fetch('/api/research-graph',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(graph)});
      if(saved.status===409&&attempt===0)continue;
      const result=await saved.json();
      if(!saved.ok||result.error)throw Error(result.error||'研究归属保存失败');
      const verified=await fetch('/api/research-graph',{cache:'no-store'}),current=await verified.json();
      if(!verified.ok||!current.links?.some(l=>l.scope===context.scope&&l.record===record&&l.scheme===context.id))throw Error('研究归属未核实，请手动核对');
      return;
    }
  }
  let trainingDevice = 'a100', refreshPromise=null, switchingDevice=false, trainingSource='all';
  let jobDevices=['a100','a6000'], dashboardBenchmark='b1k', jobSnapshots=new Map();
  const is2026=()=>dashboardBenchmark==='b1k2026';
  const isLibero=()=>dashboardBenchmark==='libero';
  const adapter=()=>window.workbenchBenchmarks.get(dashboardBenchmark).training;
  const display=()=>window.workbenchBenchmarks.display;
  const jobTitle=job=>display().version(jobVersion(job))+' · '+display().training(job);
  const adaptNativeJob=(j,d)=>adapter().job(j,d);
  const adaptNativeDetail=d=>adapter().detail(d);
  const trainingDrafts=new Map();
  let formDefaults=null,restoreDraft=false,scopeGeneration=0;
  let additionalTrainingContext=null;
  const additionalTrainingScope=()=>JSON.stringify([dashboardBenchmark,window.benchmarkWorkbench?.current()||dashboardBenchmark,trainingDevice,chosen?.run,chosen?.arm,scopeGeneration]);
  const additionalTrainingJob=()=>additionalTrainingContext?.scope===additionalTrainingScope()?additionalTrainingContext.job:null;
  let validationPreview=null,validationBusy=false,validationRenderScope=null;
  let trainingStages=null;
  const validationScope=()=>JSON.stringify([dashboardBenchmark,trainingDevice,chosen?.run]);
  function invalidateValidation(){validationPreview=null;el('train-fixed-validation-start').disabled=true;el('train-fixed-validation-status').textContent='';}
  function validationRequest(){return {run:chosen?.run,checkpoint:el('train-fixed-validation-checkpoint').value,gpu:Number(el('train-fixed-validation-gpu').value)};}
  function renderFixedValidation(){
    if(validationRenderScope!==validationScope()){invalidateValidation();validationRenderScope=validationScope();}
    const supported=!!detail?.validation_capabilities?.available;
    el('train-fixed-validation').hidden=!supported;
    if(!supported){invalidateValidation();return;}
    const select=el('train-fixed-validation-checkpoint'),previous=select.value;
    const optionHTML=(detail.checkpoints||[]).map(p=>'<option value="'+esc(p.path)+'">step '+esc(p.step)+'</option>').join('');
    if(select._optionHTML!==optionHTML){select.innerHTML=optionHTML;select._optionHTML=optionHTML;if([...select.options].some(o=>o.value===previous))select.value=previous;}
    const signature=validationScope()+JSON.stringify(validationRequest());
    if(validationPreview&&validationPreview.signature!==signature)invalidateValidation();
    el('train-fixed-validation-check').disabled=validationBusy||!select.value;
    el('train-fixed-validation-start').disabled=validationBusy||!validationPreview;
    el('train-fixed-validation-jobs').innerHTML=(detail.validation_jobs||[]).map(j=>{
      const p=j.progress,live=['starting','running','stopping'].includes(j.status);
      return '<p title="'+esc(j.id)+'">step '+esc(j.config?.step)+' · '+esc(({starting:'启动中',running:'验证中',complete:'已完成',failed:'失败',interrupted:'中断',stopped:'已停止'})[j.status]||j.status)+(p?' · '+esc(p.completed)+' / '+esc(p.total)+' 样本':'')+(j.error?' · '+esc(j.error):'')+(live?'<button type="button" data-validation-stop="'+esc(j.id)+'">停止验证</button>':'')+'</p>';
    }).join('')||'<p class="train-hint">暂无验证结果</p>';
    el('train-fixed-validation-jobs').querySelectorAll('[data-validation-stop]').forEach(button=>button.onclick=async()=>{
      const scope=validationScope();button.disabled=true;
      try{await api('validation-stop',{run:chosen.run,job_id:button.dataset.validationStop});if(scope===validationScope())await loadDetail();}
      catch(error){if(scope===validationScope())el('train-fixed-validation-status').textContent=error.message;}
    });
  }
  async function runFixedValidation(start){
    if(validationBusy||!detail?.validation_capabilities?.available||!chosen)return;
    const scope=validationScope(),request=validationRequest(),signature=scope+JSON.stringify(request);
    if(start&&validationPreview?.signature!==signature)return;
    const expected=validationPreview?.sha;
    validationBusy=true;el('train-fixed-validation-check').disabled=true;el('train-fixed-validation-start').disabled=true;
    el('train-fixed-validation-status').textContent=start?'正在提交验证…':'正在检查权重、数据和GPU容量…';
    try{
      const result=await api(start?'validation-start':'validation-preview',{...request,...(start?{expected_checkpoint_sha256:expected}:{})});
      if(scope!==validationScope()||JSON.stringify(request)!==JSON.stringify(validationRequest()))return;
      if(start){invalidateValidation();el('train-fixed-validation-status').textContent='验证已提交';await loadDetail();}
      else if(result.ready){validationPreview={signature,sha:result.config.checkpoint_sha256};el('train-fixed-validation-status').textContent='检查通过 · step '+result.config.step+' · GPU '+request.gpu;}
      else{invalidateValidation();el('train-fixed-validation-status').textContent='GPU 显存不足，请更换 GPU 或稍后重试。';}
    }catch(error){if(scope===validationScope()){invalidateValidation();el('train-fixed-validation-status').textContent=error.message;}}
    finally{validationBusy=false;if(scope===validationScope()){el('train-fixed-validation-check').disabled=!el('train-fixed-validation-checkpoint').value;el('train-fixed-validation-start').disabled=!validationPreview;}}
  }
  let activeDraftVersion='';
  const draftKey=(version=el('train-version')?.value||activeDraftVersion)=>dashboardBenchmark+'/'+trainingDevice+'/'+version;
  function formValues(){
    return [...el('train-form').querySelectorAll('input[id],select[id],textarea[id]')]
      .filter(input=>input.id!=='train-device')
      .map(input=>[input.id,{value:input.value,checked:input.checked,
        selected:input.multiple?[...input.selectedOptions].map(o=>o.value):null}]);
  }
  function applyFormValues(values,editableOnly=false){
    for(const [id,value] of values||[]){
      const input=el(id);if(!input||(editableOnly&&input.disabled))continue;
      if(input.tagName==='SELECT'){
        if(!value.selected&&![...input.options].some(option=>option.value===value.value))continue;
        for(const option of input.options)option.selected=value.selected?value.selected.includes(option.value):option.value===value.value;
      }else{input.value=value.value;if(input.type==='checkbox'||input.type==='radio')input.checked=value.checked;}
    }
  }
  function saveTrainingDraft(key=draftKey(), version=null){
    const values=formValues();
    if(version)for(const row of values)if(row[0]==='train-version')row[1].value=version;
    trainingDrafts.set(key,{values,tasks:options?selectedDatasets().map(d=>d.task):null,gpus:options?selectedGPUs():null});
  }
  function resetTrainingScope(){
    researchScheme=null;
    additionalTrainingContext=null;
    trainingStages?.dispose();
    scopeGeneration++;detailReadGeneration++;lastDetailPoll=null;trainingDetailReads.clear();
    invalidateValidation();
    applyFormValues(formDefaults);restoreDraft=true;
    deleteTarget=null;checkpointDeleteTarget=null;checkpointUndo=null;
    for(const id of ['train-delete-dialog','train-checkpoint-delete-dialog','train-checkpoint-detail-dialog','train-action-dialog'])if(el(id).open)el(id).close();
    el('train-checkpoint-undo').hidden=true;
    invalidatePlan();
  }
  function restoreTrainingDraft(){
    if(!restoreDraft)return;
    restoreDraft=false;
    activeDraftVersion=el('train-version').value||activeDraftVersion;
    const draft=trainingDrafts.get(draftKey());if(!draft)return;
    applyFormValues(draft.values);
    if(n17Mode()&&!n17FormalLocked())el('train-lr').value=el('train-n17-lr-choice').value;
    if(draft.tasks&&!el('train-dataset').disabled)for(const option of el('train-dataset').options)option.selected=draft.tasks.includes(options.datasets[Number(option.value)].task);
    if(draft.gpus)el('train-gpus').querySelectorAll('input:not(:disabled)').forEach(input=>input.checked=draft.gpus.includes(Number(input.value)));
    renderCheckpointChoices();renderTaskChoices();datasetHint();updateBatch();invalidatePlan();
  }
  function configureBenchmark(next){
    researchScheme=null;
    saveTrainingDraft();resetTrainingScope();
    dashboardBenchmark=next;jobDevices=[...adapter().devices];
    checkedTrainingKey=null;wasNative=false;
    el('train-checkpoint').value='';
    el('train-auto-recommend').checked=next==='b1k';el('train-validation-enabled').checked=next==='b1k';
    el('train-gpus').querySelectorAll('input').forEach(input=>{input.checked=false;input.disabled=false;});
    trainingDevice=jobDevices[0];jobSnapshots.clear();jobs=[];chosen=null;detail=null;options=null;lastOptionsAt=0;
    versionOpen.clear();taskOpen.clear();historyLimit.clear();returnTrainingTarget=null;trainingSource='all';
    el('train-device').innerHTML=jobDevices.map(d=>'<option value="'+d+'">'+esc(deviceName(d))+'</option>').join('');
    el('train-device').value=trainingDevice;
    el('train-device-label').textContent=deviceLabel();
    el('train-device-hint').hidden=next!=='b1k2026';
    el('train-device-hint').textContent='读取训练能力…';
    el('train-new').disabled=next==='b1k2026';
    el('train-new').title=next==='b1k2026'?'等待当前设备能力查询':'';
    el('train-sync-once').disabled=el('train-autosync').disabled=next!=='b1k';
    el('train-sync-once').title=el('train-autosync').title=next==='b1k'?'':'此后端未提供同步接口';
    if(next==='b1k2026'){
      for(const id of ['train-test-id','train-experiment-id','train-run-number'])el(id).value='';
      el('train-version').value='V_0_0';
    }
    selectView('overview');
  }
  const liveStates=new Set(['training','running','submitted','initializing','starting','stopping','validating','resuming','queued','waiting_for_gpus','waiting_for_four_runs','converting','syncing']);
  const queueStates=new Set(['queued','waiting_for_gpus','waiting_for_four_runs']);
  const deviceName=d=>d==='local'?'4090':d==='a100'?'A100':'RTX 6000 Ada';
  let setupStep = 0, checkedTrainingKey=null,previewActRunId=null,returnTrainingTarget=null;
  const setupLabels = ['实验与模型','训练数据','计算资源','训练参数'];
  let deleteTarget = null;
  let checkpointDeleteTarget = null, checkpointUndo = null;
  let logSource = 'training';
  const detailTabs = ['matrix','curve','info','controls','logs'];

  let matrixData=null,matrixRead=null,matrixAt=0,matrixError='',matrixOwner='',matrixPeers=['',''],matrixMode='checkpoints',matrixStep='',matrixMetric='success',matrixSelected=null;
  const matrixStates={complete:'已完成',completed:'已完成',existing:'已有结果',running:'评估中',evaluating:'评估中',starting:'启动中',submitting:'提交中',queued:'排队',waiting_resources:'等待资源',waiting_checkpoint:'等待权重',waiting_previous_evaluation:'等待前序',review:'待核查',paused:'已暂停',failed:'失败',stopped:'已停止',interrupted:'中断',cancelled:'已取消'};
  function mountEvaluationMatrix(){
    if(el('train-tab-matrix'))return;
    const button=document.createElement('button');button.id='train-tab-matrix';button.type='button';button.role='tab';button.dataset.trainTab='matrix';button.setAttribute('aria-controls','train-pane-matrix');button.setAttribute('aria-selected','false');button.textContent='评估矩阵';
    el('train-detail-tabs').prepend(button);
    const pane=document.createElement('div');pane.id='train-pane-matrix';pane.role='tabpanel';pane.setAttribute('aria-labelledby',button.id);pane.hidden=true;
    pane.innerHTML='<section class="em-shell"><div class="em-top"><div><h3>评估能力矩阵</h3><p class="train-hint" id="em-status" role="status">读取评估记录…</p></div><button type="button" id="em-refresh">刷新</button></div><div class="em-controls"><div class="em-switch" role="group" aria-label="矩阵视图"><button type="button" id="em-checkpoints">本训练 · Checkpoint</button><button type="button" id="em-compare">跨训练对照</button></div><label>指标 <select id="em-metric"><option value="success">成功率</option><option value="drift">漂移回合</option><option value="limits">越限回合</option><option value="coverage">评估进度</option></select></label></div><div id="em-compare-tools" class="em-controls" hidden><label>对照训练 <select id="em-peer1"></select></label><label>第二对照（可选） <select id="em-peer2"></select></label><label>Checkpoint <select id="em-step"></select></label></div><div id="em-table" class="em-scroll"></div><div class="em-legend"><span>绿色：正式完成</span><span>蓝色：运行/排队</span><span>灰色：未评估/数据缺失</span><span>橙色：不足10回合、协议不同或待核查</span></div><div id="em-detail" class="em-detail" aria-live="polite"></div><p class="train-hint">独立阶段与完整任务分开统计；同一单元格有多次评估时保留每次记录，不混合分母。跨训练优先匹配当前训练的协议；橙色协议待对齐结果不可直接比较。漂移、越限缺少明确回合级记录时显示未统计。</p></section>';
    el('train-pane-curve').before(pane);
    const style=document.createElement('style');style.textContent='#train-pane-matrix .em-shell{padding:16px 18px;border:1px solid var(--train-a2-border,var(--wb-border));border-radius:8px;background:var(--wb-surface,transparent)}#train-pane-matrix .em-top,#train-pane-matrix .em-controls{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:12px}#train-pane-matrix h3{margin:0;font-size:16px}#train-pane-matrix .em-top p{margin:5px 0 0}#train-pane-matrix .em-controls label{display:flex;align-items:center;gap:7px;font-size:12px;min-width:0}#train-pane-matrix select{max-width:240px;min-width:90px}#train-pane-matrix .em-switch{display:flex;gap:4px}#train-pane-matrix button[aria-pressed="true"]{background:#e1edf9;color:#244c7e;border-color:#82a4cf}#train-pane-matrix .em-scroll{overflow:auto;max-height:65vh;border:1px solid var(--wb-border);border-radius:6px}#train-pane-matrix table{border-collapse:separate;border-spacing:0;width:100%;font-size:12px;table-layout:auto}#train-pane-matrix th,#train-pane-matrix td{padding:5px;border-bottom:1px solid var(--wb-border);text-align:center;min-width:104px}#train-pane-matrix thead th{position:sticky;top:0;background:var(--wb-surface,#fff);z-index:2;padding:10px 6px}#train-pane-matrix th:first-child{position:sticky;left:0;text-align:left;background:var(--wb-surface,#fff);z-index:3;min-width:118px}#train-pane-matrix .em-cell{width:100%;min-height:52px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:3px;border:1px solid transparent;border-radius:5px;background:#8393a412;color:inherit;white-space:nowrap}#train-pane-matrix .em-cell strong{font-size:15px;font-variant-numeric:tabular-nums}#train-pane-matrix .em-cell small{font-size:10px;opacity:.85}#train-pane-matrix .em-cell[data-state="done"]{background:#2d95631b;border-color:#2d956335}#train-pane-matrix .em-cell[data-state="active"]{background:#4f82bf20;border-color:#4f82bf45}#train-pane-matrix .em-cell[data-state="partial"]{background:#d9a44120;border-color:#d9a44145}#train-pane-matrix .em-cell[aria-pressed="true"]{outline:2px solid #6495cf;outline-offset:-2px}#train-pane-matrix .em-cell:focus-visible{outline:2px solid #6495cf}#train-pane-matrix .em-legend{display:flex;gap:14px;flex-wrap:wrap;margin:10px 0;color:var(--muted);font-size:11px}#train-pane-matrix .em-detail{border-top:1px solid var(--wb-border);padding:12px 0 0}#train-pane-matrix .em-record{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;padding:8px 0;border-bottom:1px solid var(--wb-border)}#train-pane-matrix .em-record div{min-width:0;overflow-wrap:anywhere}#train-pane-matrix .em-record p{margin:4px 0;font-size:11px;color:var(--muted)}#train-pane-matrix [hidden]{display:none!important}';
    pane.prepend(style);
    el('em-refresh').onclick=()=>void refreshEvaluationMatrix(true);
    el('em-checkpoints').onclick=()=>{matrixMode='checkpoints';matrixSelected=null;renderEvaluationMatrix();};
    el('em-compare').onclick=()=>{matrixMode='compare';matrixSelected=null;renderEvaluationMatrix();};
    el('em-metric').onchange=()=>{matrixMetric=el('em-metric').value;renderEvaluationMatrix();};
    for(const n of [0,1])el('em-peer'+(n+1)).onchange=()=>{matrixPeers[n]=el('em-peer'+(n+1)).value;matrixSelected=null;renderEvaluationMatrix();};
    el('em-step').onchange=()=>{matrixStep=el('em-step').value;matrixSelected=null;renderEvaluationMatrix();};
  }
  const emStep=n=>n%1000===0?(n/1000)+'k':String(n);
  const emGroupLabel=g=>display().version(jobVersion(g.parent))+' · '+shortTrainingTitle(g.parent);
  const emRunIds=g=>g.executions.map(j=>j.run);
  function matrixGroups(){
    return allTrainingRows().filter(g=>g.parent&&['formal_training','additive_training'].includes(g.parent.category)&&jobTasks(g.parent).includes('40'));
  }
  async function refreshEvaluationMatrix(force=false){
    if(!is2026()||view!=='detail'||!detail||el('train-pane-matrix')?.hidden)return;
    renderEvaluationMatrix();
    if(matrixRead||(!force&&Date.now()-matrixAt<15000))return;
    matrixRead=(async()=>{
      try{
        const r=await fetch('/api/launch/jobs?benchmark=b1k2026',{cache:'no-store',signal:AbortSignal.timeout(60000)});
        const d=await r.json();if(!r.ok||!Array.isArray(d.jobs))throw Error(d.error||'评估记录读取失败');
        matrixData=matrixRows(d);matrixAt=Date.now();matrixError='';
      }catch(e){matrixError=e.message;}
      finally{matrixRead=null;renderEvaluationMatrix();}
    })();
    await matrixRead;
  }
  function renderEvaluationMatrix(){
    if(!mounted||!is2026()||!detail||!chosen||el('train-pane-matrix')?.hidden)return;
    const group=currentTrainingGroup();
    if(!group)return;
    const owner=group.parent.run,ownIds=emRunIds(group),rows=matrixData||[];
    if(matrixOwner!==owner){matrixOwner=owner;matrixPeers=matrixPeers.map(v=>v===owner?'':v);matrixSelected=null;}
    const all=matrixGroups(),others=all.filter(g=>g.parent.run!==owner);
    matrixPeers=matrixPeers.map(v=>others.some(g=>g.parent.run===v)?v:'');
    if(matrixPeers[0]&&matrixPeers[0]===matrixPeers[1])matrixPeers[1]='';
    if(matrixMode==='compare'&&!matrixPeers[0]&&others.length)matrixPeers[0]=others.find(g=>jobVersion(g.parent)!==jobVersion(group.parent))?.parent.run||others[0].parent.run;
    for(const n of [0,1]){
      const select=el('em-peer'+(n+1));const choices=others.filter(g=>g.parent.run!==matrixPeers[1-n]);
      const html='<option value="">'+(n===0?'选择对照训练':'不添加')+'</option>'+choices.map(g=>'<option value="'+esc(g.parent.run)+'">'+esc(emGroupLabel(g))+'</option>').join('');
      if(select._html!==html){select.innerHTML=html;select._html=html;}select.value=matrixPeers[n];
    }
    const groups=[group,...matrixPeers.map(v=>others.find(g=>g.parent.run===v)).filter(Boolean)];
    const stepsFor=g=>[...new Set([...rows.filter(r=>emRunIds(g).includes(r.run)).map(r=>r.step),
      ...(g.parent.run===owner?(detail.checkpoints||[]).map(p=>Number(p.step)):[]),
      ...g.executions.flatMap(j=>(j.checkpoint_steps||[]).map(Number))].filter(n=>Number.isInteger(n)&&n>0))].sort((a,b)=>a-b);
    const ownSteps=stepsFor(group);
    const steps=[...new Set(groups.flatMap(stepsFor))].sort((a,b)=>a-b);
    if(!steps.includes(Number(matrixStep)))matrixStep=String(steps.includes(10000)?10000:steps.at(-1)||'');
    const stepSelect=el('em-step'),stepHTML=steps.map(n=>'<option value="'+n+'">'+emStep(n)+'</option>').join('');
    if(stepSelect._html!==stepHTML){stepSelect.innerHTML=stepHTML;stepSelect._html=stepHTML;}stepSelect.value=matrixStep;
    el('em-compare-tools').hidden=matrixMode!=='compare';
    el('em-checkpoints').setAttribute('aria-pressed',String(matrixMode==='checkpoints'));el('em-compare').setAttribute('aria-pressed',String(matrixMode==='compare'));
    el('em-metric').value=matrixMetric;
    const cols=matrixMode==='compare'?groups.map(g=>({g,step:Number(matrixStep),title:emGroupLabel(g)})):ownSteps.map(step=>({g:group,step,title:emStep(step)}));
    const allOwn=rows.filter(r=>ownIds.includes(r.run)),done=allOwn.filter(r=>r.valid>=10&&r.requested===10&&r.success!==null&&['complete','completed'].includes(r.state));
    el('em-status').textContent=(matrixError?'读取失败：'+matrixError+(matrixData?' · 保留上次数据':'') : !matrixData?'读取评估记录…':emGroupLabel(group)+' · '+done.length+' 项正式完成 · '+ownSteps.length+' 个保存/评估步数')+(matrixAt?' · '+new Date(matrixAt).toLocaleTimeString():'');
    const host=el('em-table');
    if(!cols.length){host.innerHTML='<p class="train-hint" style="padding:12px">尚无已保存或计划中的 checkpoint。</p>';el('em-detail').textContent='';return;}
    const cells=[];
    const html='<table><thead><tr><th>Task 40 · 独立阶段</th>'+cols.map(c=>'<th>'+esc(c.title)+'</th>').join('')+'</tr></thead><tbody>'+evaluationMatrixStages.map(([id,label])=>'<tr><th scope="row">'+esc(label)+'</th>'+cols.map(col=>{
      const matches=matrixCell(rows,emRunIds(col.g),col.step,id),key=col.g.parent.run+'|'+col.step+'|'+id;
      const baseline=matrixMode==='compare'?matrixCell(rows,ownIds,col.step,id)[0]:null;
      const protocolKey=matrixProtocolKey(baseline);
      const matched=protocolKey&&matches.find(candidate=>matrixProtocolKey(candidate)===protocolKey&&candidate.requested===baseline.requested&&candidate.valid===baseline.valid);
      const r=matrixMode==='compare'&&col.g.parent.run!==owner?(matched||matches[0]):matches[0];
      const incomparable=matrixMode==='compare'&&col.g.parent.run!==owner&&r&&r.success!==null&&(!baseline||!protocolKey||!matched);
      cells.push({key,col,id,label,matches});
      const complete=r&&['complete','completed','existing'].includes(r.state),formal=complete&&r.valid>=10&&r.requested===10&&r.success!==null;
      const active=r&&['running','evaluating','starting','queued','submitting','waiting_resources','waiting_checkpoint','waiting_previous_evaluation'].includes(r.state);
      const state=formal&&!incomparable?'done':active?'active':r?'partial':'empty';
      let value='—',sub=r?(matrixStates[r.state]||r.state||'未知'):'未评估';
      if(r){const v=r[matrixMetric];if(matrixMetric==='coverage')value=(r.valid??0)+'/'+(r.requested??'—');
        else if(matrixMetric==='success'&&id==='full')value=r.progress==null?'—':Math.round(r.progress)+'%';
        else if(matrixMetric==='success'&&r.success!==null&&r.valid>0)value=Math.round(100*r.success/r.valid)+'%';
        else if(matrixMetric!=='success'&&v!==null&&r.valid>0)value=v+'/'+r.valid;
        else if(active)value=(r.valid??0)+'/'+(r.requested??'—');
        else if(matrixMetric!=='success')value='未统计';
        sub=(r.valid!==null&&r.requested!==null?r.valid+'/'+r.requested+' · ':'')+sub+(r.condition?' · 门'+(r.condition==='open'?'开':'关'):'')+(matches.length>1?' · '+matches.length+'项':'');
        if(incomparable)sub+=' · 协议待对齐';
      }
      return '<td><button type="button" class="em-cell" data-em-key="'+esc(key)+'" data-state="'+state+'" aria-pressed="'+String(matrixSelected===key)+'" aria-label="'+esc(label+' '+col.title+' '+value+' '+sub)+'"><strong>'+esc(value)+'</strong><small>'+esc(sub)+'</small></button></td>';
    }).join('')+'</tr>').join('')+'</tbody></table>';
    if(host._html!==html){host.innerHTML=html;host._html=html;}
    const selected=cells.find(c=>c.key===matrixSelected);
    const detailHost=el('em-detail');
    function showCell(cell){
      if(!cell){detailHost._html=null;detailHost.innerHTML='<p class="train-hint">点击矩阵单元格查看所有相关评估、回合数、条件和视频入口。</p>';return;}
      const title=emGroupLabel(cell.col.g)+' · '+emStep(cell.col.step)+' · '+cell.label;
      const content='<strong>'+esc(title)+'</strong>'+(cell.matches.length?cell.matches.map((r,i)=>{
        const context=[r.protocol,r.language,r.seed!=null?'Seed '+r.seed:null,r.budget!=null?r.budget+'步':null,r.condition?'门状态 '+r.condition:null,r.capture?'快照 '+r.capture:null,r.instance!=null?'实例 '+r.instance:null].filter(Boolean).join(' · ');
        const values=[r.valid!=null?'有效 '+r.valid+'/'+(r.requested??'—'):null,r.success!=null?'成功 '+r.success+'/'+r.valid:null,r.drift!=null?'漂移 '+r.drift+'/'+r.valid:'漂移未统计',r.limits!=null?'越限 '+r.limits+'/'+r.valid:'越限未统计'].filter(Boolean).join(' · ');
        return '<div class="em-record"><div><strong>'+esc(r.name)+'</strong> · '+esc(matrixStates[r.state]||r.state||'未知')+'<p>'+esc(values)+'</p><p>'+esc(context||'协议细节未登记')+'</p></div>'+(r.id?'<button type="button" data-em-open="'+i+'">查看视频 / 详情</button>':'')+'</div>';
      }).join(''):'<p class="train-hint">该 checkpoint 与能力没有已登记的评估。</p>');
      if(detailHost._html!==content){detailHost.innerHTML=content;detailHost._html=content;}
      detailHost.querySelectorAll('[data-em-open]').forEach(b=>b.onclick=async()=>{const r=cell.matches[Number(b.dataset.emOpen)];if(!r?.id)return;try{selectPage('results');await window.benchmarkWorkbench.selectRun({run:r.id});}catch(e){message(e.message,true);}});
    }
    host.querySelectorAll('[data-em-key]').forEach(b=>b.onclick=()=>{matrixSelected=b.dataset.emKey;host.querySelectorAll('[data-em-key]').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.emKey===matrixSelected)));showCell(cells.find(c=>c.key===matrixSelected));});
    showCell(selected);
  }

  const deviceLabel = () => deviceName(trainingDevice);
  const versionOpen = new Map(), taskOpen = new Map(), historyLimit = new Map();
  const HISTORY_PAGE_SIZE=6;
  let logWrap=true;
  const jobVersion = job => job?.model_version || job?.version || (job?.name || job?.run || '').match(/^(V_\d+(?:_\d+)*)(?:_|$)/)?.[1] || '未标版本';
  const jobTask = job => job?.task ?? job?.task_id ?? (job?.run || '').match(/(?:^|_)task(\d+)(?:_|$)/)?.[1] ?? '未知';
  const jobTasks = job => (Array.isArray(job?.tasks) ? job.tasks : String(jobTask(job)).split('_')).map(String);
  const taskLabel = job => jobTasks(job).length > 1 ? '联合训练 · ' + jobTasks(job).length + ' 个任务' : 'Task ' + jobTask(job);
  const jobMethod = job => job.method || (job.arm === 'baseline' ? 'baseline' : 'memory');
  const methodLabel = method => ({baseline:'Baseline',memory:'Memory',official:'Official'}[method] || method);
  const methodOrder = method => ({baseline:0,memory:1,official:2}[method] ?? 3);
  function selectView(next) {
    view = next;
    const configuration=next==='new'||next==='additional';
    el('train-overview').hidden = next !== 'overview';
    el('train-config').hidden = !configuration;
    el('train-form').hidden=next==='additional';
    el('train-config-title').textContent=next==='additional'?'追加训练':'新建训练';
    if(next!=='additional'){el('train-additional-panel').hidden=true;additionalTrainingContext=null;}
    (configuration?el('train-wizard-message-slot'):el('train-global-message-slot')).append(el('train-message'));
    el('train-wizard-subtitle').textContent=(actMode()?'B1K-2026 · ACT 官方工程':is2026()?'B1K-2026 · GR00T N1.7':isLibero()?'LIBERO · GR00T N1.6':'B1K-2025 · GR00T N1.6');
    el('train-base-model-label').value=actMode()?'ACT · ImageNet ResNet18':is2026()?'GR00T N1.7':'GR00T N1.6';
    (configuration?el('train-config-device-slot'):el('train-history-device-slot')).append(el('train-device-tools'));
    el('train-monitor').hidden = next !== 'detail';
    el('train-new').setAttribute('aria-pressed', String(next === 'new'));
    renderJobs();renderOverview();
  }
  function selectDetailTab(tab) {
    if(tab==='matrix'&&!is2026())tab='curve';
    el('train-tab-matrix').hidden=!is2026();
    for (const name of detailTabs) {
      el('train-pane-' + name).hidden = name !== tab;
      const button = el('train-tab-' + name);
      button.setAttribute('aria-selected', String(name === tab));
      button.tabIndex = name === tab ? 0 : -1;
    }
    if (tab === 'logs') renderRunLog();
    if(tab==='matrix')void refreshEvaluationMatrix();
  }
  const trainingDetailReads=new Map();
  async function readTrainingDetail(url,{force=false}={}){
    const previous=trainingDetailReads.get(url);
    if(previous&&!force&&(previous.pending||Date.now()-previous.at<9000))return previous.promise;
    for(const [key,value] of trainingDetailReads)if(!value.pending&&Date.now()-value.at>=9000)trainingDetailReads.delete(key);
    const promise=(async()=>{const response=await fetch(url,{cache:'no-store',signal:AbortSignal.timeout(60000)}),data=await response.json();
      if(!response.ok||data.error)throw Error(data.error||'训练详情不可查');return data;})();
    const entry={at:Date.now(),promise,pending:true};
    trainingDetailReads.set(url,entry);
    try{const data=await promise;entry.pending=false;entry.at=Date.now();return data;}
    catch(error){if(trainingDetailReads.get(url)===entry)trainingDetailReads.delete(url);throw error;}
  }
  async function api(path, payload, {forceDetail=false}={}) {
    const device=trainingDevice;
    const generation=scopeGeneration;
    const scope=dashboardBenchmark, benchmark=is2026()?'b1k2026':null;
    const url=adapter().api(path,device);
    let result;
    if(payload===undefined&&path.startsWith('detail?'))result=await readTrainingDetail(url,{force:forceDetail});
    else{
    if(payload!==undefined){trainingDetailReads.clear();lastDetailPoll=null;detailReadGeneration++;}
    const response = await fetch(url, payload === undefined ? {cache:'no-store'} :
      {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(isLibero()?payload:{...payload,device,...(benchmark?{benchmark}:{})})});
    result = await response.json();
    if (!response.ok) throw Error(result.error || '训练请求失败');
    }
    if(device !== trainingDevice||scope!==dashboardBenchmark||generation!==scopeGeneration){
      const error=Error('设备已切换');error.name='DeviceChanged';throw error;
    }
    return result;
  }
  function message(text, error = false) {
    el('train-message').textContent = text;
    el('train-message').className = 'train-message' + (error ? ' train-error' : '');
  }
  function reportError(error) {
    if(error.name !== 'DeviceChanged') message(error.message,true);
  }
  function selectedGPUs() {
    return [...el('train-gpus').querySelectorAll('input:checked')].map(node => Number(node.value));
  }
  function selectedDatasets() {
    return [...el('train-dataset').selectedOptions].map(option => options?.datasets[Number(option.value)]).filter(Boolean);
  }

  function n17Mode() { return is2026() && el('train-version').value==='V_0_0'; }
  function actMode() { return is2026() && options?.model_versions?.[el('train-version').value]?.backend==='act'; }
  const n17Validation=()=>({no:'不启用训练内验证',steps:'按步数验证',epoch:'按 Epoch 验证'})[options?.request_template?.training?.eval_strategy]||'验证方式见配方';
  function nativeMode() { return n17Mode() || el('train-version').value === 'V_2_1'; }
  let wasNative = false;
  const nativeFields=['scheduler','warmup','accum','wd','clip','normalization','save','validation','phase','attempt','llm','top','vision','dit','projector','vlln'];
  function nativePoint() { return options?.checkpoints?.find(p=>p.path===el('train-checkpoint').value.trim()); }
  function nativeContext() { return nativePoint()?.native_context || options?.native_stage1_context; }
  function nativePreset(mode) {
    if (!nativeMode() || mode==='custom') return;
    const all=mode==='full';
    for(const k of ['llm','vision'])el('train-native-'+k).checked=all;
    for(const k of ['dit','projector','vlln'])el('train-native-'+k).checked=true;
    el('train-native-top').value='0';
  }
  function updateNativeMode() {
    const active=nativeMode(), panel=el('train-native-config');
    panel.hidden=!active;
    el('train-phase-fields').hidden=!active;
    for (const k of nativeFields) el('train-native-'+k).disabled=!active;
    const windows=el('train-windows');
    windows.disabled=active; windows.closest('label').hidden=active;
    el('train-arm').querySelector('option[value="memory_v1"]').disabled=active;
    el('train-fine-tuning').querySelector('option[value="lora"]').disabled=active;
    for (const id of ['train-tuning-details','train-advanced','train-memory-details','train-validation-details']) {
      const section=el(id);
      if(active)section.hidden=true;
      else if(id==='train-tuning-details'||id==='train-advanced')section.hidden=false;
      section.querySelectorAll('input,select').forEach(node=>{node.disabled=active;});
    }
    el('train-auto-recommend').disabled=active;
    el('train-restore-recommendation').disabled=active;
    el('train-validation-enabled').disabled=active || !!options?.single_gpu;
    if(active) {
      el('train-validation-enabled').checked=!n17Mode();
      el('train-arm').value='baseline';
      if(!wasNative) {
        el('train-auto-recommend').checked=false;
        el('train-steps').value='6000';el('train-lr').value='0.0001';el('train-microbatch').value='2';
        el('train-fine-tuning').value='action_full';nativePreset('action_full');
        const context=options?.native_stage1_context;
        if(!nativePoint()?.native_stage1 && context)el('train-checkpoint').value=context.base_checkpoint;
        renderCheckpointChoices();
      }
      el('train-validation-gpu-field').hidden=true;
      el('train-validation-percent-field').hidden=true;
      el('train-validation-gpu').disabled=true;
      el('train-validation-percent').disabled=true;
      el('train-recommendation-status').textContent=n17Mode()?(options?.accepted_preflight?'原生训练 · 已验收固定配方':'原生训练 · 固定配方待验收'):'原生训练 · 手动配置';
      el('train-recommendation-summary').textContent=n17Mode()?'工程预检可选择采样间隔、已登记学习率与硬件；正式训练须继承匹配的预检。':'保留当前输入；默认值来自已核对的原生配方。';
      el('train-recommendation-details').hidden=true;
    } else if(wasNative) {
      el('train-auto-recommend').checked=true;
      el('train-validation-enabled').checked=!options?.single_gpu;
      renderCheckpointChoices();
    }
    wasNative=active;
    for(const name of ['normalization','validation','top','vlln'])el('train-native-'+name).closest('label').hidden=n17Mode();
    if(n17Mode())for(const name of ['normalization','validation','top','vlln'])el('train-native-'+name).disabled=true;
    for(const id of ['train-steps','train-lr','train-microbatch','train-native-scheduler','train-native-warmup','train-native-accum','train-native-wd','train-native-clip','train-native-save','train-native-llm','train-native-vision','train-native-dit','train-native-projector'])
      el(id).disabled=n17Mode()||(id.startsWith('train-native-')&&!active);
    el('train-observation-stride-field').hidden=!n17Mode();
    el('train-observation-stride').disabled=!n17Mode();
    updateN17Controls();
    if(!active)el('train-native-phase').querySelector('option[value="formal"]').disabled=false;
    if(!n17Mode())el('train-gpus').querySelectorAll('input').forEach(input=>{input.disabled=false;});
  }
  function n17Reservation(){return options?.training_reservations?.find(r=>r.preflight_run_id===el('train-n17-reservation').value)||null;}
  function n17Template(){return n17Reservation()?.request||options?.request_template;}
  function n17FormalLocked(){return n17Mode()&&el('train-native-phase').value==='formal'&&!!n17Reservation();}
  function renderN17Reservations(){
    const select=el('train-n17-reservation'),previous=select.value,rows=options?.training_reservations||[];
    select.replaceChildren(new Option('新建独立训练',''),...rows.map(r=>new Option(r.preflight_run_id.replace('b1k2026__v0__v00__','')+' · '+r.state,r.preflight_run_id)));
    if(rows.some(r=>r.preflight_run_id===previous))select.value=previous;
    el('train-n17-reservation-field').hidden=!n17Mode()||!rows.length;
    const formal=el('train-native-phase').querySelector('option[value="formal"]');
    formal.disabled=!n17Reservation();
    if(formal.disabled&&el('train-native-phase').value==='formal')el('train-native-phase').value='preflight';
  }
  function updateN17Controls({applyReservation=false,adjustAccum=false}={}){
    const active=n17Mode(),locked=n17FormalLocked();
    el('train-observation-stride-field').hidden=!active;
    el('train-auto-evaluation-panel').hidden=!active;
    const autoEnabled=el('train-auto-evaluation-enable');
    autoEnabled.disabled=!active||el('train-native-phase').value==='preflight';
    el('train-batch-assist').hidden=!active;
    el('train-n17-lr-field').hidden=!active;
    el('train-lr').closest('label').hidden=active;
    el('train-n17-lr-choice').disabled=!active||locked;
    el('train-n17-gradient-checkpointing').disabled=!active||locked;
    const scheduler=el('train-native-scheduler');
    for(const option of scheduler.options){option.disabled=false;option.hidden=false;}
    if(!active)return;
    const reservation=n17Reservation()?.request;
    if(locked&&applyReservation&&reservation){
      const fields={'train-microbatch':reservation.microbatch,'train-native-accum':reservation.finetune.gradient_accumulation_steps,
        'train-observation-stride':reservation.observation_stride??1,'train-lr':reservation.finetune.learning_rate,
        'train-native-scheduler':reservation.training.lr_scheduler_type};
      for(const [id,v] of Object.entries(fields))el(id).value=v;
      el('train-n17-gradient-checkpointing').checked=reservation.gradient_checkpointing===true;
      el('train-sampling-order').value=reservation.sampling_mode==='global_random'?'global_random':'native';
      el('train-gpus').querySelectorAll('input').forEach(node=>node.checked=(reservation.gpus||[]).includes(Number(node.value)));
    }
    el('train-sampling-order').disabled=locked;
    const globalRandom=el('train-sampling-order').value==='global_random';
    el('train-steps').value=globalRandom?'20000':String(reservation?.finetune?.max_steps||6000);
    el('train-native-save').value=globalRandom?'5000':String(reservation?.finetune?.save_steps||2000);
    if(globalRandom)el('train-observation-stride').value='1';
    const lr=Number(el('train-lr').value);
    const lrChoice=el('train-n17-lr-choice');
    lrChoice.value=String([1e-4,3e-5,1e-5].includes(lr)?lr:1e-4);
    el('train-lr').value=lrChoice.value;
    const allowed=lrChoice.value==='0.00001'?['cosine','constant_with_warmup']:['cosine'];
    for(const option of scheduler.options){option.disabled=!allowed.includes(option.value);option.hidden=option.disabled;}
    if(!allowed.includes(scheduler.value))scheduler.value='cosine';
    scheduler.disabled=locked;
    for(const id of ['train-observation-stride','train-microbatch','train-native-accum','train-n17-gradient-checkpointing'])
      el(id).disabled=locked;
    el('train-gpus').querySelectorAll('input').forEach(node=>node.disabled=locked);
    const count=selectedGPUs().length,micro=Number(el('train-microbatch').value);
    if(adjustAccum&&!locked&&[1,2,4].includes(count)&&micro>0&&Number.isInteger(64/(count*micro)))
      el('train-native-accum').value=64/(count*micro);
    const accum=Number(el('train-native-accum').value),batch=count*micro*accum;
    const valid=[1,2,4].includes(count)&&Number.isInteger(micro)&&micro>0&&Number.isInteger(accum)&&accum>0&&batch===64;
    const check=el('train-batch-check');
    check.dataset.invalid=String(!valid);
    check.textContent=locked?'正式训练继承本批次预检的 GPU、采样和 Batch，不可改动。':
      ![1,2,4].includes(count)?'请选择一张、两张或四张 A100。':valid?'有效 Batch：'+count+' 卡 × '+micro+' 样本 × '+accum+' 次累积 = 64。显存与吞吐仍需实测。':'有效 Batch 必须为 64；请调整每卡样本数或累积次数。';
    const presets=el('train-batch-presets');
    const candidates=(count===1?[8,64]:[8,16,32]).filter(m=>[1,2,4].includes(count)&&Number.isInteger(64/(count*m)));
    presets.innerHTML=locked?'':candidates.map(m=>'<button type="button" data-micro="'+m+'" aria-pressed="'+(micro===m&&accum===64/(count*m))+'">每卡 '+m+' · 累积 '+64/(count*m)+'</button>').join('');
    presets.querySelectorAll('button').forEach(b=>b.onclick=()=>{
      el('train-microbatch').value=b.dataset.micro;el('train-native-accum').value=64/(count*Number(b.dataset.micro));
      invalidatePlan();updateBatch();
    });
    const stride=Number(el('train-observation-stride').value);
    el('train-sampling-strip').innerHTML=Array.from({length:24},(_,i)=>'<span data-selected="'+(i%stride===0)+'"></span>').join('');
    const selected=selectedDatasets();
    // Reference: Output/B1k2026/v0/v00/train005/cpu-sampling-audit.json.
    // These counts are not asserted to be fresh measurements of the selected manifest.
    const reference=selected.length===1&&selected[0].task===40&&selected[0].train_episodes===180?
      ({1:580495,2:290289,4:145191,8:72645})[stride]:null;
    el('train-anchor-preview').textContent=reference?reference.toLocaleString():'—';
    el('train-epoch-preview').textContent=reference&&valid?(Number(el('train-steps').value)*batch/reference).toFixed(3):'—';
    el('train-sampling-source').textContent=reference?'参考：Task40 原 180 条示范 CPU 审计；实际锚点及 Epoch 以本次训练记录为准。':'当前数据暂无对应审计，启动后记录实际锚点。';
  }
  function updateAdditionalBudget(){
    const parent=additionalTrainingJob()?.additional_training?.parent_step;
    const steps=Number(el('train-additional-steps').value);
    el('train-additional-budget-preview').textContent=parent!=null&&Number.isInteger(steps)&&steps>0?
      '已完成 '+parent.toLocaleString()+' 步 + 新增 '+steps.toLocaleString()+' 步 = 累计 '+(parent+steps).toLocaleString()+' 步':'填写新增训练步数';
    const constant=el('train-additional-scheduler').value==='constant';
    if(constant)el('train-additional-warmup').value='0';
    el('train-additional-warmup').readOnly=constant;
  }
  function updateAdditionalCheckpointFields(){
    const explicit=el('train-additional-save-mode').value==='steps';
    el('train-additional-save-interval-field').hidden=explicit;
    el('train-additional-save-steps-field').hidden=!explicit;
    el('train-additional-save-interval').disabled=explicit;
    el('train-additional-save-interval').required=!explicit&&!el('train-additional-checkpoint-fields').hidden;
    el('train-additional-save-steps').disabled=!explicit;
  }
  function updateAdditionalBatch(){
    const count=el('train-additional-gpus').querySelectorAll('select').length;
    const micro=Number(el('train-additional-microbatch').value),accum=Number(el('train-additional-accumulation').value);
    el('train-additional-batch-equation').textContent='有效 Batch = '+count+' 卡 × '+micro+' 每卡样本 × '+accum+' 次累积 = '+count*micro*accum;
  }
  function renderAdditionalGPUs(gpus){
    const choices=options?.gpus||[],count=Number(el('train-additional-card-count').value);
    const selected=gpus||[...el('train-additional-gpus').querySelectorAll('select')].map(node=>Number(node.value));
    const used=new Set();
    const ranks=Array.from({length:count},(_,rank)=>{
      const gpu=selected[rank]!=null&&!used.has(selected[rank])?selected[rank]:choices.find(row=>!used.has(row.index))?.index;
      used.add(gpu);return gpu;
    });
    el('train-additional-gpus').innerHTML=ranks.map((gpu,rank)=>'<label>Rank '+rank+' · GPU<select data-additional-rank="'+rank+'">'+choices.map(row=>'<option value="'+row.index+'"'+(row.index===gpu?' selected':'')+'>GPU '+row.index+' · 空闲 '+Math.max(0,((row.total_mb-row.used_mb)/1024)).toFixed(1)+' GiB</option>').join('')+'</select></label>').join('');
    updateAdditionalBatch();
  }
  function openAdditionalTraining(){
    const job=currentJob(),cap=job?.additional_training;
    if(!cap?.available||jobActionBusy)return;
    el('train-config').append(el('train-additional-panel'));
    selectView('additional');
    // List refreshes omit detail-only capabilities. Keep this form's source
    // checkpoint/configuration until it closes; preview checks current state.
    additionalTrainingContext={scope:additionalTrainingScope(),job,revision:0,checked:null};
    el('train-additional-start').disabled=true;
    el('train-additional-panel').hidden=false;
    el('train-additional-message').textContent='';
    el('train-additional-steps').value=cap.default_additional_steps??'';
    for(const id of ['lr','scheduler','warmup'])el('train-additional-'+id).value='';
    const gpus=cap.gpus||detail?.config?.request?.gpus||String(job.gpus??'').split(',').filter(Boolean).map(Number);
    const flexible=cap.gpu_selection==='phase-topology',selectable=flexible||cap.gpu_selection==='same-world-size';
    el('train-additional-gpu-fields').hidden=!selectable;
    el('train-additional-card-count-field').hidden=!flexible;
    el('train-additional-card-count').value=String(gpus.length);
    el('train-additional-gpu-note').textContent=flexible?'可选择单卡、双卡或四卡。保留模型和 Adam；原 Rank 的采样流按新卡数合并或拆分。换卡数会改变随机数分配和计算顺序。':'沿用 '+gpus.length+' 张卡，可更换 GPU 编号。';
    const batch=cap.batch||detail?.config?.batch||{},ft=detail?.config?.request?.finetune||{};
    el('train-additional-batch-fields').hidden=!cap.batch_editable;
    el('train-additional-microbatch').value=batch.microbatch??detail?.config?.request?.microbatch??'';
    el('train-additional-accumulation').value=batch.accumulation??ft.gradient_accumulation_steps??'';
    for(const id of ['train-additional-microbatch','train-additional-accumulation'])el(id).required=!!cap.batch_editable;
    if(selectable)renderAdditionalGPUs(gpus);
    const policies=cap.checkpoint_policies||[];
    el('train-additional-checkpoint-fields').hidden=!policies.length;
    el('train-additional-checkpoint-note').hidden=!policies.length;
    el('train-additional-save-mode').value='interval';
    el('train-additional-save-interval').value=cap.checkpoint_interval??detail?.config?.request?.finetune?.save_steps??'';
    el('train-additional-save-steps').value='';
    updateAdditionalCheckpointFields();updateAdditionalBudget();
    el('train-config').scrollIntoView({block:'start',behavior:'instant'});
  }
  function updateNativePreview() {
    if(!nativeMode())return;
    const p=nativePoint(), context=nativeContext();
    if(p?.native_context) {
      el('train-native-normalization').value=p.native_context.normalization;
      el('train-native-normalization').disabled=true;
    } else el('train-native-normalization').disabled=n17Mode();
    const sched=el('train-native-scheduler').value;
    if(sched==='constant')el('train-native-warmup').value='0';
    el('train-native-warmup').disabled=n17Mode()||sched==='constant';
    if(el('train-native-llm').checked)el('train-native-top').value='0';
    el('train-native-top').disabled=el('train-native-llm').checked;
    if(n17Mode())updateN17Controls();
    const count=selectedGPUs().length,batch=count*Number(el('train-microbatch').value)*Number(el('train-native-accum').value);
    const steps=Number(el('train-steps').value),lr=Number(el('train-lr').value),w=Math.max(0,Math.min(.5,Number(el('train-native-warmup').value)/100||0));
    const baseStep=p?.native_context?.parent_step;
    el('train-native-context').textContent=(context||(n17Mode()&&options?.request_template)?'':'缺少原生训练上下文 · ')+'Batch '+batch+' · '+count+'/4 卡'+(baseStep!=null?' · 父权重 '+baseStep+' 步 · 新优化器':' · 独立训练');
    const parts=[['llm','LLM'],['vision','视觉'],['dit','DiT'],['projector','投影'],['vlln','VLLN']].filter(([key])=>el('train-native-'+key).checked).map(([,label])=>label);
    if(Number(el('train-native-top').value)>0&&!el('train-native-llm').checked)parts.unshift('LLM 末 '+el('train-native-top').value+' 层');
    el('train-native-components-summary').textContent=parts.length?'训练 '+parts.join(' / '):'未选训练组件';
    const svg=el('train-native-lr-chart');
    const curve=Array.from({length:101},(_,i)=>{
      const t=i/100,f=sched==='constant'?1:(w&&t<w)?t/w:sched==='constant_with_warmup'?1:sched==='cosine'?(1+Math.cos(Math.PI*(t-w)/(1-w)))/2:1-(t-w)/(1-w);
      return (i?'L':'M')+(50+t*295).toFixed(2)+' '+(95-75*f).toFixed(2);
    }).join(' ');
    svg.innerHTML='<path d="M50 10 V95 H345" fill="none" stroke="currentColor" opacity=".3"/><path d="'+curve+'" fill="none" stroke="#5685a8" stroke-width="2"/>'+
      '<text x="45" y="22" text-anchor="end" font-size="10" fill="currentColor">'+esc(Number.isFinite(lr)?lr.toExponential(1):'—')+'</text><text x="45" y="97" text-anchor="end" font-size="10" fill="currentColor">0</text>'+
      '<text x="50" y="112" font-size="10" fill="currentColor">0</text><text x="345" y="112" font-size="10" text-anchor="end" fill="currentColor">'+esc(steps)+'</text>';
  }
  function nativeParameters(runId) {
    if(n17Mode()){
      if(trainingDevice!=='a100'||![1,2,4].includes(selectedGPUs().length))throw Error('N1.7 Task40需要一张、两张或四张A100');
      const p=structuredClone(n17Template()),preflight=el('train-native-phase').value==='preflight';
      if(!p?.finetune||!p?.training||!p.data_manifest||!p.base_sha256)throw Error('A100 未返回完整的 N1.7 原生训练模板');
      if(!options.datasets?.some(d=>d.task===40&&d.ready))throw Error('N1.7 Task40 数据清单尚未就绪');
      if(selectedDatasets().length!==1||selectedDatasets()[0].task!==40)throw Error('当前配方固定使用 Task40');
      const reservation=n17Reservation(),parent=p.run_id.split('__preflight')[0];
      const proof=reservation?.preflight_run_id;
      if(!preflight&&!proof)throw Error('正式训练需要本训练号自己的已提交预检');
      if(!preflight&&reservation.state!=='complete'&&!el('train-enqueue').checked)throw Error('预检尚未完成，请选择加入队列');
      const suffix='__preflight'+String(Number(el('train-native-attempt').value)).padStart(3,'0');
      Object.assign(p,{version:'V_0_0',benchmark:'b1k2026',run_id:parent+(preflight?suffix:''),
        initiator:'user',notes:el('train-notes').value.trim(),gpus:selectedGPUs(),microbatch:Number(el('train-microbatch').value),
        engineering_only:preflight,preflight_only:preflight,base_checkpoint:el('train-checkpoint').value,
        enqueue:el('train-enqueue').checked});
      p.observation_stride=Number(el('train-observation-stride').value);p.sampling_phase=0;
      if(el('train-sampling-order').value==='global_random'){
        if(!parent.endsWith('train009'))throw Error('全量锚点随机仅开放 Train009，请核对正式训练号');
        p.sampling_mode='global_random';p.observation_stride=1;p.finetune.max_steps=20000;p.finetune.save_steps=5000;
      }else delete p.sampling_mode;
      const stageSelection=trainingStages?.request();
      if(n17FormalLocked()&&JSON.stringify(stageSelection||null)!==JSON.stringify(reservation.request.stage_selection||null)){
        const expected=reservation.request.stage_selection;
        if(!expected||!stageSelection||expected.registry_sha256!==stageSelection.registry_sha256||expected.execution!==stageSelection.execution||expected.language!==stageSelection.language||JSON.stringify(expected.stage_ids)!==JSON.stringify(stageSelection.stage_ids))throw Error('当前训练数据范围与预检不一致');
      }
      if(stageSelection)p.stage_selection=stageSelection;else delete p.stage_selection;
      p.gradient_checkpointing=el('train-n17-gradient-checkpointing').checked;
      p.finetune.learning_rate=Number(el('train-n17-lr-choice').value);
      p.training.lr_scheduler_type=el('train-native-scheduler').value;
      p.training.use_ddp=p.gpus.length>1;
      if(p.gpus.length===1){
        if(p.sampling_mode==='global_random')throw Error('Train009 全量随机目前只支持双 A100');
        if(stageSelection){if(p.microbatch!==8||p.observation_stride!==1)throw Error('单卡专项配方要求 Stride1 / Microbatch8');}
        else{if(p.microbatch!==64||p.observation_stride!==8)throw Error('单卡完整任务仅开放已验收的 Stride8 / Microbatch64 配方');p.data_preparation_workers=2;p.data_prefetch_shards=2;p.video_decode_threads=1;p.minimum_free_mib=70000;}
      }
      p.finetune.global_batch_size=p.gpus.length*p.microbatch;
      p.finetune.gradient_accumulation_steps=Number(el('train-native-accum').value);
      p.effective_batch=p.finetune.global_batch_size*p.finetune.gradient_accumulation_steps;
      if(p.effective_batch!==64)throw Error('有效Batch必须为64，请核对GPU、Microbatch和梯度累积');
      if(preflight){p.stop_after_steps=stageSelection?4:100;p.pause_after_steps=stageSelection?2:50;p.auto_resume_preflight=p.enqueue;delete p.formal_training_number;delete p.accept_preflight;}
      else{p.formal_training_number=Number(parent.match(/train(\d+)$/)[1]);p.accept_preflight=proof;p.cleanup_preflight=!stageSelection;delete p.auto_resume_preflight;delete p.stop_after_steps;delete p.pause_after_steps;}
      if(!preflight&&!el('train-auto-evaluation-enable').checked)p.auto_evaluation=false;
      if(!preflight&&el('train-auto-evaluation-enable').checked){
        const scope=el('train-auto-evaluation-scope').value;
        if(stageSelection&&scope==='full')throw Error('专项训练只能评估训练阶段');
        const steps=el('train-auto-evaluation-steps').value.split(',').map(s=>Number(s.trim()));
        if(steps.some(s=>!Number.isInteger(s)||s<=0||s>p.finetune.max_steps||(s!==p.finetune.max_steps&&(Array.isArray(p.checkpoint_steps)?!p.checkpoint_steps.includes(s):s%p.finetune.save_steps))))throw Error('评估步数须为已保存的 Checkpoint');
        const config={steps,episodes:Number(el('train-auto-evaluation-episodes').value),scope,seed:42,diagnostic_mode:el('train-auto-diagnostic-mode').value,require_dual_environment:el('train-auto-dual').checked};
        if(config.require_dual_environment&&config.episodes%2)throw Error('双环境评估需要偶数回合');
        p.auto_evaluation=config;
        if(scope==='stage'){
          const selection=autoStages?.request();if(!selection)throw Error('请选择需要评估的具体阶段');
          if(stageSelection&&(!selection.stage_ids.every(id=>stageSelection.stage_ids.includes(id))||selection.registry_sha256!==stageSelection.registry_sha256))throw Error('评估阶段超出训练范围');
          const plans=selection.stage_ids.map(id=>({...config,stage_selection:{...selection,stage_ids:[id],execution:'independent'}}));
          if(el('train-auto-full-final').checked){
            if(stageSelection)throw Error('专项训练不能安排完整任务评估');
            plans.push({...config,scope:'full',steps:[p.finetune.max_steps]});
          }
          p.auto_evaluation=plans;
        }else if(el('train-auto-full-final').checked){throw Error('额外完整任务选项仅用于指定阶段模式');}
      }
      return p;
    }
    const data=selectedDatasets(), point=nativePoint(), context=nativeContext();
    if(data.length!==1||data[0].task!==40||!data[0].ready)throw Error('原生V2_1仅支持已登记Task40原180/20划分');
    if(!context||!point?.native_stage1)throw Error('请选择工作台登记的通用权重或已发布的原生Stage1父权重');
    if(selectedGPUs().length!==4)throw Error('原生V2_1需要四张A100');
    const preflight=el('train-native-phase').value==='preflight';
    const suffix='__preflight'+String(Number(el('train-native-attempt').value)).padStart(3,'0');
    const tuning={tune_llm:el('train-native-llm').checked,tune_top_llm_layers:Number(el('train-native-top').value),
      tune_visual:el('train-native-vision').checked,tune_projector:el('train-native-projector').checked,
      tune_diffusion_model:el('train-native-dit').checked,tune_vlln:el('train-native-vlln').checked};
    return {version:'V_2_1',recipe:'native_random_v2',stage:'stage1',task:40,arm:'baseline',custom_config:true,
      run_id:runId+(preflight?suffix:''),dataset:context.dataset,split:context.split,official_root:context.official_root,
      checkpoint:point.path,video_backend:context.video_backend,gpus:selectedGPUs(),seed:42,
      steps:Number(el('train-steps').value),learning_rate:Number(el('train-lr').value),microbatch:Number(el('train-microbatch').value),
      accumulation:Number(el('train-native-accum').value),scheduler:el('train-native-scheduler').value,
      warmup_ratio:Number(el('train-native-warmup').value)/100,weight_decay:Number(el('train-native-wd').value),
      max_grad_norm:Number(el('train-native-clip').value),normalization:el('train-native-normalization').value,
      checkpoint_interval:Number(el('train-native-save').value),validation_interval:Number(el('train-native-validation').value),
      native_tuning:tuning,preflight_only:preflight,...(preflight?{}:{accept_preflight:context.proof_directory+'/'+runId+suffix+'.json'}),
      enqueue:el('train-enqueue').checked,share_existing:el('train-share').checked,initiator:'user',notes:el('train-notes').value.trim()};
  }
  function recordedDiagnostic(key){
    return (key==='validation'?(detail?.validation||[]).map(r=>[r.step,r.validation_loss]):detail?.diagnostic_series?.[key]||[])
      .filter(p=>Array.isArray(p)&&Number.isFinite(p[0])&&Number.isFinite(p[1]));
  }
  function actualTrainingLR(){
    const v=recordedDiagnostic('learning_rate').at(-1)?.[1];
    return Number.isFinite(v)?v.toExponential(2):'—';
  }
  function renderDiagnostic(key,svgId,noteId,wide){
    const points=recordedDiagnostic(key),svg=el(svgId),note=el(noteId);
    const signature=JSON.stringify([key,wide,points]);
    if(svg._seriesSignature===signature)return;
    svg._seriesSignature=signature;
    if(!points.length){svg.innerHTML='';svg.onpointermove=svg.onpointerleave=null;note.textContent='未记录';return;}
    const maxX=points.reduce((m,p)=>Math.max(m,p[0]),1),minY=points.reduce((m,p)=>Math.min(m,p[1]),Infinity),maxY=points.reduce((m,p)=>Math.max(m,p[1]),-Infinity),W=wide?900:440,H=wide?220:158,left=62,right=W-18,top=14,bottom=H-25;
    const spread=maxY-minY,padding=Math.max(spread*.08,Math.abs(maxY)*.04,1e-12);
    // Preserve the zero baseline for LR and norms; constant curves remain visible away from the border.
    const low=Math.min(0,minY-padding),high=Math.max(low+1e-12,maxY+padding);
    const bucket=Math.max(1,Math.ceil(points.length/W)),plot=[];
    for(let i=0;i<points.length;i+=bucket){let lo=i,hi=i;for(let k=i+1;k<Math.min(points.length,i+bucket);k++){if(points[k][1]<points[lo][1])lo=k;if(points[k][1]>points[hi][1])hi=k;}for(const k of [...new Set([i,lo,hi,Math.min(points.length-1,i+bucket-1)])].sort((a,b)=>a-b))plot.push(points[k]);}
    const x=v=>left+(right-left)*v/maxX,y=v=>bottom-(bottom-top)*(v-low)/(high-low);
    const tick=v=>key==='learning_rate'||Math.abs(v)>0&&Math.abs(v)<.001?v.toExponential(1):Number(v.toPrecision(3)).toString();
    const color=key==='gradient_norm'?'#8a83a9':'#6486b1';
    svg.innerHTML=[0,.5,1].map(t=>{const v=low+(high-low)*t,yy=y(v);return '<path d="M'+left+' '+yy+' H'+right+'" stroke="#e4e9f0" stroke-dasharray="3 3"/><text x="'+(left-8)+'" y="'+(yy+4)+'" text-anchor="end" fill="#738195" font-size="10">'+esc(tick(v))+'</text>';}).join('')+
      '<path d="M'+left+' '+top+' V'+bottom+' H'+right+'" stroke="#c3cedd" fill="none"/>'+
      [0,.5,1].map(t=>'<text x="'+x(maxX*t)+'" y="'+(H-7)+'" text-anchor="'+(t===0?'start':t===1?'end':'middle')+'" fill="#738195" font-size="10">'+Math.round(maxX*t)+'</text>').join('')+
      '<path d="'+plot.map((p,i)=>(i?'L':'M')+x(p[0]).toFixed(2)+' '+y(p[1]).toFixed(2)).join(' ')+'" stroke="'+color+'" fill="none" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>'+
      (points.length===1?'<circle cx="'+x(points[0][0])+'" cy="'+y(points[0][1])+'" r="3" fill="'+color+'"/>':'');
    note.textContent='Step '+points.at(-1)[0]+' · '+points.length.toLocaleString()+' 个记录点';
    svg.onpointermove=event=>{
      const pos=svg.createSVGPoint();pos.x=event.clientX;pos.y=event.clientY;const matrix=svg.getScreenCTM();if(!matrix)return;
      const step=(pos.matrixTransform(matrix.inverse()).x-left)/(right-left)*maxX;
      let a=0,b=points.length-1;while(a<b){const m=(a+b)>>1;if(points[m][0]<step)a=m+1;else b=m;}
      if(a>0&&Math.abs(points[a-1][0]-step)<Math.abs(points[a][0]-step))a--;
      note.textContent='Step '+points[a][0]+' · '+(key==='learning_rate'?points[a][1].toExponential(2):fmt(points[a][1]));
    };
    svg.onpointerleave=()=>{note.textContent='Step '+points.at(-1)[0]+' · '+points.length.toLocaleString()+' 个记录点';};
  }
  const componentLabels={base:'底盘',torso:'升降 / 躯干',left_arm:'左臂',right_arm:'右臂',left_gripper:'左夹爪',right_gripper:'右夹爪'};
  function drawDiagnosticCurve(){
    const lr=recordedDiagnostic('learning_rate'),grad=recordedDiagnostic('gradient_norm');
    el('train-lr-card').hidden=!lr.length;el('train-grad-card').hidden=!grad.length;
    el('train-fixed-diagnostics').hidden=!lr.length&&!grad.length;
    el('train-lr-value').textContent=lr.length?lr.at(-1)[1].toExponential(2):'—';
    el('train-grad-value').textContent=grad.length?fmt(grad.at(-1)[1]):'—';
    if(lr.length)renderDiagnostic('learning_rate','train-lr-series','train-lr-series-note',false);
    if(grad.length)renderDiagnostic('gradient_norm','train-grad-series','train-grad-series-note',false);
    const select=el('train-diagnostic-metric'),available=Object.keys(componentLabels).filter(k=>recordedDiagnostic(k).length);
    el('train-other-diagnostics').hidden=!available.length;el('train-component-count').textContent=available.length+' / 6 部件';
    el('train-technical-diagnostics').hidden=!lr.length&&!grad.length&&!available.length;
    if(!available.includes(select.value))select.value=available[0]||'base';
    const renderComponents=()=>{
      const key=select.value,points=recordedDiagnostic(key);
      el('train-component-tabs').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.component===key)));
      el('train-component-title').textContent=(componentLabels[key]||'')+' Loss';
      el('train-component-value').textContent=points.length?fmt(points.at(-1)[1]):'—';
      renderDiagnostic(key,'train-diagnostic-chart','train-diagnostic-hint',true);
    };
    const tabs=el('train-component-tabs'),sig=available.join(',');
    if(tabs.dataset.signature!==sig){
      tabs.dataset.signature=sig;tabs.innerHTML=available.map(k=>'<button type="button" data-component="'+k+'">'+componentLabels[k]+'</button>').join('');
      tabs.querySelectorAll('button').forEach(b=>b.onclick=()=>{select.value=b.dataset.component;renderComponents();});
    }
    if(available.length)renderComponents();
  }

  const recommendedFields = {
    steps:'train-steps', learning_rate:'train-lr', global_windows_per_step:'train-windows', microbatch:'train-microbatch',
    memory_length:'train-memory-length', memory_conditioning:'train-memory-conditioning',
    memory_residual_readout:'train-memory-residual-readout', image_augmentation:'train-image-augmentation',
    memory_cognitive_residual_projection:'train-memory-cognitive-projection', memory_cognitive_residual_scope:'train-memory-cognitive-scope',
    seed:'train-seed', validation_interval:'train-validation-interval', disable_early_stopping:'train-early-stopping'
  };
  function updateRecommendation() {
    if(isLibero()){el('train-recommendation-summary').textContent='使用所选套件的完整示教；训练预算由本次输入决定。';updateBatch();return;}
    if(nativeMode()){updateNativePreview();updateBatch();return;}
    const automatic = el('train-auto-recommend').checked, selected = selectedGPUs();
    const result = recommendTraining({datasets:selectedDatasets(), gpus:(options?.gpus || []).filter(gpu => selected.includes(gpu.index)),
      checkpoint:options?.checkpoints.find(point => point.path === el('train-checkpoint').value.trim()),
      fine_tuning_mode:el('train-fine-tuning').value, arm:el('train-arm').value,
      validation_enabled:el('train-validation-enabled').checked, validation_percent:Number(el('train-validation-percent').value),
      seed:Number(el('train-seed').value)});
    const status = el('train-recommendation-status');
    recommendation = result;
    status.textContent = automatic ? result.supported ? '已应用推荐' : '等待推荐' : '手动配置';
    el('train-recommendation-summary').textContent = result.supported ?
      result.values.steps + ' 步 · 学习率 ' + result.values.learning_rate.toExponential() +
      ' · 全局 ' + result.values.global_windows_per_step + ' 窗口 · Microbatch ' + result.values.microbatch +
      (el('train-arm').value === 'memory_v1' ? ' · 记忆 ' + result.values.memory_length + ' / ' + result.values.memory_conditioning : '') : result.reason;
    el('train-recommendation-details').hidden = !result.supported;
    el('train-recommendation-notes').textContent = result.supported ? result.notes.join('\n') : '';
    if (automatic && !result.supported) el('train-steps').value = '';
    if (automatic && result.supported) {
      for (const [key,id] of Object.entries(recommendedFields)) {
        const input = el(id), value = result.values[key];
        if (input.type === 'checkbox') input.checked = key === 'disable_early_stopping' ? !value : value;
        else {
          if (input.tagName === 'SELECT' && ![...input.options].some(option => option.value === String(value)))
            input.add(new Option(String(value), String(value)));
          input.value = value;
        }
      }
    }
    updateBatch();
  }
  function updateBatch() {
    const windows = Number(el('train-windows').value), count = selectedGPUs().length;
    if(isLibero()){el('train-batch').textContent='每组 '+el('train-benchmark-group').value+' 帧 · seed '+el('train-benchmark-seed').value;updateSummary();return;}
    if(actMode()){el('train-batch').textContent='ACT 官方 batch='+el('train-microbatch').value+' · 单卡';updateSummary();return;}
    if(nativeMode()){
      el('train-batch').textContent='有效 Batch = '+count+' × '+el('train-microbatch').value+' × '+el('train-native-accum').value+' = '+count*Number(el('train-microbatch').value)*Number(el('train-native-accum').value);
      updateNativePreview();updateSummary();return;
    }
    el('train-batch').textContent = '最多 ' + windows * 32 + ' 决策 / 步 · 种子 ' + el('train-seed').value +
      (count && windows % count ? ' · 全局窗口数须能被训练卡数整除' : '');
    updateSummary();
  }
  function updateSummary() {
    const data = selectedDatasets(), gpus = selectedGPUs();
    const method = el('train-method').value.trim() || (el('train-arm').value === 'baseline' ? 'Baseline' : 'Memory');
    const budget=n17Mode()&&el('train-native-phase').value==='preflight'?'工程检测 · 50 步暂停 / 100 步停止':el('train-steps').value?el('train-steps').value+' 步':'待设置训练预算';
    el('train-submit-summary').innerHTML = '<strong>' + esc(isLibero()?'LIBERO':el('train-version').value || '未填版本') + ' · ' + esc(method) +
      ' · ' + esc(budget) + '</strong>' +
      esc(data.length ? data.length + ' 个任务 · ' + data.slice(0,3).map(d => 'Task' + d.task).join(' / ') + (data.length>3?' 等':'') : '未选任务') + ' · ' +
      esc(gpus.length ? 'GPU ' + gpus.join(', ') : '未选训练 GPU');
    el('train-submit').textContent = el('train-enqueue').checked ? '加入训练队列' : '启动训练';
    const identity = ['test-id','experiment-id','run-number'].map(id => el('train-'+id).value);
    el('train-step-summary-0').textContent = identity.every(Boolean) ?
      el('train-version').value + ' · test' + identity[0] + ' / exp' + identity[1] + ' / run' + identity[2] : '待填写实验身份';
    if(isLibero())el('train-step-summary-0').textContent='由后端分配';
    if(actMode())el('train-step-summary-0').textContent='ACT 独立工程 · 不计科研训练号';
    if(n17Mode()){const train=n17Template()?.run_id?.split('__preflight')[0]?.match(/train(\d+)$/)?.[1];el('train-step-summary-0').textContent=train?'训练'+train:'由配方分配';}
    el('train-step-summary-1').textContent = data.length ? '已选 ' + data.length + ' 个 · ' + data.filter(d=>d.ready).length + ' 个就绪' : '待选择任务';
    el('train-step-summary-2').textContent = gpus.length ? '训练 GPU ' + gpus.join('、') + ' · ' + (n17Mode()?n17Validation():el('train-validation-enabled').checked?'启用验证':'关闭验证') : '待选择训练 GPU';
    el('train-step-summary-3').textContent = budget + (n17Mode()?' · Stride '+el('train-observation-stride').value:'') + ' · ' + (el('train-enqueue').checked ? '排队启动' : '立即启动');
    const batch = actMode() ? Number(el('train-microbatch').value) : nativeMode() ? gpus.length * Number(el('train-microbatch').value) * Number(el('train-native-accum').value) : Number(el('train-windows').value) * 32;
    const point=options?.checkpoints?.find(p=>p.path===el('train-checkpoint').value),weight=point?.label||el('train-checkpoint').value.split('/').filter(Boolean).at(-1)||'待选择';
    const taskText=data.length?data.length<=3?data.map(d=>'Task '+d.task).join(' / '):data.length+' 个任务':'待选择';
    const groups=[
      ['模型',[['版本',display().version(el('train-version').value)],['方法',method],['训练批次',el('train-step-summary-0').textContent],['初始权重',weight,el('train-checkpoint').value]]],
      ['数据',[['任务',taskText],['就绪',data.length?data.filter(d=>d.ready).length+' / '+data.length:'—'],...(n17Mode()?[['读取顺序','随机分片'],['观测间隔','Stride '+el('train-observation-stride').value],['动作监督','连续 16 帧']]:[])]],
      ['资源',[['设备',deviceLabel()],['GPU',gpus.length?gpus.join('、'):'待选择'],['验证',n17Mode()?n17Validation():el('train-validation-enabled').checked?'启用':'关闭']]],
      ['参数',[['预算',budget],['学习率',el('train-lr').value||'待配置'],...(n17Mode()?[['调度',el('train-native-scheduler').value]]:[]),[isLibero()?'每组帧数':nativeMode()?'有效 Batch':'决策 / 步上限',isLibero()?(el('train-benchmark-group')?.value||'待配置'):gpus.length&&batch>0?String(batch):'待配置'],...(n17Mode()?[['每卡样本 / 累积',el('train-microbatch').value+' / '+el('train-native-accum').value],['梯度检查点',el('train-n17-gradient-checkpointing').checked?'开启':'关闭']]:[]),['启动',el('train-enqueue').checked?'排队':'立即']]]
    ];
    el('train-review').innerHTML=groups.map(([title,rows],i)=>'<section class="train-review-group" data-review-step="'+i+'" data-current="'+(i===setupStep)+'"><h4>'+esc(title)+'</h4><dl>'+rows.map(([label,value,full])=>'<div><dt>'+esc(label)+'</dt><dd'+(full?' title="'+esc(full)+'"':'')+'>'+esc(value)+'</dd></div>').join('')+'</dl></section>').join('');
    el('train-data-context').textContent=deviceLabel()+' · '+(n17Mode()?'配方已指定任务':'选择需要用于训练的任务');
    el('train-resource-context').textContent=deviceLabel()+' · '+(n17Mode()?(n17FormalLocked()?'继承已提交预检的 GPU':'选择一张、两张或四张 A100'):'选择训练 GPU');
    el('train-parameter-context').textContent=n17Mode()?(n17FormalLocked()?'正式训练继承预检配方。':'可选采样间隔、已登记学习率和硬件批量。'):'设置训练预算与优化策略。';
    el('train-task-shortcuts-slot').hidden=n17Mode();
    el('train-native-attempt').closest('label').hidden=el('train-native-phase').value!=='preflight';
    el('train-setup-3').querySelector('.train-recommendation .train-actions').hidden=n17Mode()||isLibero();
    el('train-memory-details').hidden = isLibero() || nativeMode() || el('train-arm').value !== 'memory_v1';
    el('train-validation-details').hidden = nativeMode() || !el('train-validation-enabled').checked;
    el('train-validation-interval').disabled = nativeMode() || !el('train-validation-enabled').checked;
    el('train-lora-fields').querySelectorAll('input').forEach(input => {
      input.disabled = el('train-fine-tuning').value !== 'lora';
    });
  }
  function showSetupStep(step, focus = false) {
    setupStep = Math.max(0, Math.min(3, step));
    el('train-form').querySelectorAll('[data-train-setup-panel]').forEach(panel => {
      panel.hidden = Number(panel.dataset.trainSetupPanel) !== setupStep;
    });
    el('train-form').querySelectorAll('[data-train-setup-step]').forEach(button => {
      const index=Number(button.dataset.trainSetupStep);
      button.dataset.visited=String(index<setupStep);
      if (index === setupStep) button.setAttribute('aria-current','step');
      else button.removeAttribute('aria-current');
    });
    el('train-previous').hidden = setupStep === 0;
    el('train-next').hidden = setupStep === 3;
    el('train-next').textContent = setupStep<3?'下一步：'+setupLabels[setupStep+1]+' →':'下一步';
    el('train-review').querySelectorAll('[data-review-step]').forEach(group=>group.dataset.current=String(Number(group.dataset.reviewStep)===setupStep));
    updateWizardGate();
    el('train-check').hidden = el('train-submit').hidden = setupStep !== 3;
    if (focus){el('train-setup-'+setupStep).querySelector('.train-step-intro').focus({preventScroll:true});el('train-config').scrollIntoView({block:'start',behavior:'instant'});}
  }
  function updateWizardGate(){
    el('train-submit').disabled=busy||switchingDevice||!checkedTrainingKey;
    el('train-next').disabled=busy||switchingDevice;
    el('train-summary-state').textContent=checkedTrainingKey?'已预检':'待预检';
    el('train-summary-state').dataset.checked=String(!!checkedTrainingKey);
    el('train-wizard-check-state').textContent=checkedTrainingKey?'配置已检查 · 尚未启动':'第 '+(setupStep+1)+' / 4 步 · '+setupLabels[setupStep];
  }
  function validateSetup(step = null) {
    const panels = [...el('train-form').querySelectorAll('[data-train-setup-panel]')];
    for (const panel of panels) {
      const index = Number(panel.dataset.trainSetupPanel);
      if (step != null && index !== step) continue;
      for (const input of panel.querySelectorAll('input,select,textarea')) {
        if (!input.willValidate || input.validity.valid) continue;
        showSetupStep(index);
        for (let parent = input.parentElement; parent && parent !== panel; parent = parent.parentElement)
          if (parent.tagName === 'DETAILS') parent.open = true;
        input.reportValidity();
        return false;
      }
      if (index === 1 && (!selectedDatasets().length || selectedDatasets().some(d=>!d.ready))) {
        showSetupStep(1);
        message(selectedDatasets().length ? '所选任务还有缺失数据，请先准备完成。' : '请至少选择一个训练任务。', true);
        el(selectedDatasets().length ? 'train-prepare-data' : 'train-task-list').focus();
        return false;
      }
      if(index===2&&n17Mode()&&![1,2,4].includes(selectedGPUs().length)){
        showSetupStep(2);message('N1.7 需要一张、两张或四张 A100。',true);return false;
      }
      if (index === 2 && !selectedGPUs().length) {
        showSetupStep(2); message('请至少选择一张训练 GPU。', true);
        el('train-gpus').querySelector('input')?.focus();
        return false;
      }
    }
    return true;
  }
  function renderTaskChoices() {
    const list = el('train-task-list'), scroll = list.scrollTop;
    const selected = new Set(selectedDatasets().map(d => d.task));
    const visible = (options?.datasets || []).map((data,index) => ({data,index}));
    list.innerHTML = visible.map(({data,index}) => '<label class="train-task-choice"><input type="checkbox" data-task-index="' + index + '"' +
      (selected.has(data.task) ? ' checked' : '') + (n17Mode()?' disabled':'') + '><span><strong>Task ' + esc(data.task) + '</strong><span class="train-task-name" title="' +
      esc(data.task_name || '') + '">' + esc((data.task_name || '').replaceAll('_',' ')) + '</span></span><small class="train-data-badge' +
      (data.ready ? ' ready' : '') + '">' + esc(data.ready ? deviceLabel()+' 就绪' : data.preparation?.status ? stateName(data.preparation.status) : data.can_prepare ? '待准备' : '数据未齐') + '</small></label>').join('') || '<div class="empty">没有符合条件的任务</div>';
    list.querySelectorAll('[data-task-index]').forEach(input => input.onchange = () => {
      el('train-dataset').options[Number(input.dataset.taskIndex)].selected = input.checked;
      invalidatePlan();datasetHint();
    });
    list.scrollTop = scroll;
  }
  function selectTasks(predicate) {
    if(n17Mode())return;
    for (const option of el('train-dataset').options) option.selected = predicate(options.datasets[Number(option.value)]);
    datasetHint();
    invalidatePlan();
  }
  function invalidatePlan() {
    checkedTrainingKey=null;
    previewActRunId=null;
    updateWizardGate();
    el('train-plan').hidden = true;
    el('train-plan-details').hidden = true;
    el('train-preview-result').hidden = true;
    el('train-preview-panel').hidden=true;el('train-plan-details').open=false;
    if (!busy) message('');
  }
  function showDetailLoading() {
    const job = currentJob();
    detail = null;
    logSource = 'training';
    el('train-log').textContent = '';
    el('train-log-feedback').textContent = '';
    el('train-pane-info').querySelectorAll('details[open]').forEach(panel => { panel.open = false; });
    el('train-detail-title').textContent = job?.name || chosen?.run || '训练详情';
    el('train-detail-subtitle').textContent = '';
    el('train-detail-tasks').hidden = true;
    el('train-detail-tasks').open = false;
    el('train-detail-gpu').textContent = '正在读取 '+deviceLabel()+' 记录…';
    el('train-detail-status').textContent = '';
    el('train-detail-loading').hidden = false;
    el('train-more-actions').open=false;
    el('train-monitor-body').hidden = true;
    el('train-header-actions').hidden = true;
  }
  function syncStatus(state) {
    el('train-sync-once').disabled=el('train-autosync').disabled=!state;
    el('train-sync-once').title=el('train-autosync').title=state?'':'当前设备未提供源码同步';
    if (!state) {el('train-autosync').checked=false;el('train-sync-state').textContent='当前设备未提供源码同步';return;}
    el('train-autosync').checked = state.enabled;
    el('train-sync-state').textContent = (state.enabled ? '自动同步已开启' : '自动同步已关闭') + ' · ' + state.state +
      (state.last_synced ? '\n最近同步：' + state.last_synced : '') +
      (state.digest ? '\n源码：' + state.digest.slice(0,12) + ' · ' + state.file_count + ' 个文件' : '') +
      (state.error ? '\n错误：' + state.error : '');
    el('train-sync-state').className = 'train-info' + (state.error ? ' train-error' : '');
  }
  function renderCheckpointChoices() {
    const points = (options?.checkpoints || []).filter(p=>!nativeMode()||p.native_stage1), selected = el('train-checkpoint').value;
    const official = point => ['GR00T-N1.6-3B','GR00T-N1.6-BEHAVIOR1k'].includes(point.path.split('/').at(-1));
    const group = (label, values) => values.length ? '<optgroup label="' + label + '">' + values.map(point =>
      '<option value="' + esc(point.path) + '">' + esc(point.label) + '</option>').join('') + '</optgroup>' : '';
    el('train-checkpoint-choice').innerHTML = group('官方初始权重', points.filter(official)) + group('本项目已训练权重', points.filter(p=>!official(p))) +
      (nativeMode()?'':'<option value="custom">自定义设备权重路径…</option>');
    el('train-checkpoint-choice').value = points.some(point=>point.path===selected) ? selected : nativeMode()?(options?.native_stage1_context?.base_checkpoint||''):'custom';
    updateCheckpointChoice();
  }
  function updateCheckpointChoice() {
    const choice = el('train-checkpoint-choice').value, custom = choice === 'custom';
    if (!custom) el('train-checkpoint').value = choice;
    el('train-checkpoint-custom').hidden = !custom;
    const label = choice.endsWith('/GR00T-N1.6-3B') ? '通用预训练起点' :
      choice.endsWith('/GR00T-N1.6-BEHAVIOR1k') ? '已在 BEHAVIOR1k 上微调的起点' : '从所选权重初始化';
    el('train-checkpoint-note').textContent = label + ' · 新建优化器';
    el('train-checkpoint-note').title = el('train-checkpoint').value;
  }
  let autoStages=null;
  function renderAutoCheckpointChoices(){
    const target=el('train-auto-checkpoint-choices');
    const total=Number(el('train-steps').value), interval=Number(el('train-native-save').value);
    target.replaceChildren();
    if(!n17Mode()||!el('train-auto-evaluation-enable').checked||!Number.isInteger(total)||!Number.isInteger(interval)||total<=0||interval<=0||total/interval>64)return;
    const points=[];
    for(let step=interval;step<total;step+=interval)points.push(step);
    points.push(total);
    const field=el('train-auto-evaluation-steps');
    const selected=new Set(field.value.split(',').map(v=>Number(v.trim())).filter(v=>v>0));
    const caption=document.createElement('p');caption.className='train-hint';caption.textContent='快速选择计划保存点（也可在上方输入确切步数）';target.append(caption);
    for(const step of points){
      const label=document.createElement('label');label.className='train-check';label.style.display='inline-flex';label.style.marginRight='12px';
      const input=document.createElement('input');input.type='checkbox';input.checked=selected.has(step);
      input.onchange=()=>{if(input.checked)selected.add(step);else selected.delete(step);field.value=[...selected].sort((a,b)=>a-b).join(',');invalidatePlan();};
      label.append(input,' '+step.toLocaleString()+' 步');target.append(label);
    }
  }
  function syncAutoStages(){
    renderAutoCheckpointChoices();
    if(!window.workbenchStageScope)return;
    if(!autoStages)autoStages=window.workbenchStageScope.create(el('train-auto-stage-selector'),'eval',invalidatePlan);
    if(!n17Mode()||!el('train-auto-evaluation-enable').checked||el('train-native-phase').value==='preflight'||el('train-auto-evaluation-scope').value!=='stage'){autoStages.dispose();return;}
    void autoStages.setScope({task:40,device:'local'});
  }
  function syncTrainingStages(){
    syncAutoStages();
    if(!window.workbenchStageScope)return;
    if(!trainingStages)trainingStages=window.workbenchStageScope.create(el('train-stage-selector'),'train',invalidatePlan);
    const data=selectedDatasets();
    if(!n17Mode()||data.length!==1){trainingStages.dispose();return;}
    const fixed=n17FormalLocked()?{fixedTrainingSelection:n17Reservation().request.stage_selection||null}:{};
    void trainingStages.setScope({task:Number(data[0].task),device:trainingDevice,stride:()=>Number(el('train-observation-stride').value)||1,...fixed});
    void trainingStages.preview();
  }
  function datasetHint() {
    syncTrainingStages();
    const selected=selectedDatasets(),enabled=el('train-validation-enabled').checked;
    const validation=enabled?2*Number(el('train-validation-percent').value):0;
    el('train-split').textContent=selected.length ? selected.length+' 个任务 · 共 '+selected.length*(200-validation)+' 集训练 / '+selected.length*validation+' 集验证'+
      (enabled?' · Episode 隔离':' · 无验证') : '请选择训练任务';
    el('train-split').title=selected.map(data=>data.dataset || '').join('\n');
    el('train-validation-gpu-field').hidden=el('train-validation-percent-field').hidden=nativeMode()||!enabled;
    el('train-validation-gpu').disabled=el('train-validation-percent').disabled=nativeMode()||!enabled;
    if(is2026())el('train-split').textContent=selected.map(d=>'Task'+d.task+' · '+(d.train_episodes??'未记录')+' 训练 / '+(d.validation_episodes??'未记录')+' 验证').join('；');
    if(isLibero())el('train-split').textContent=selected.length+' 个任务 · '+selected.reduce((n,d)=>n+(d.episodes||0),0)+' 条已登记示教 · 不启用验证';
    el('train-prepare-data').disabled=!selected.some(data=>!data.ready && data.can_prepare && !['queued','starting','converting','syncing'].includes(data.preparation?.status));
    el('train-prepare-data').hidden=!selected.some(data=>!data.ready);
    el('train-task-count').textContent = '已选 ' + selected.length + ' 个';
    el('train-task-selection-summary').textContent = '已选 ' + selected.length + ' 个任务';
    el('train-task-selection').innerHTML = selected.map(data => '<button type="button"'+(n17Mode()?' disabled':'')+' data-remove-task="' + esc(data.task) + '" aria-label="移除 Task ' + esc(data.task) + '">Task ' + esc(data.task) + ' ×</button>').join('') || '<span class="train-hint">尚未选择任务</span>';
    el('train-task-selection').querySelectorAll('[data-remove-task]').forEach(button => button.onclick = () =>
      selectTasks(data => selected.some(d => d.task === data.task) && String(data.task) !== button.dataset.removeTask));
    const selectedIds = new Set(selected.map(data => data.task));
    el('train-task-list').querySelectorAll('[data-task-index]').forEach(input => { input.checked = selectedIds.has(options.datasets[Number(input.dataset.taskIndex)].task); });
    const queue = options?.dataset_queue;
    el('train-data-status').textContent = selected.length + ' 个任务 · 已就绪 ' + selected.filter(data=>data.ready).length +
      (selected.some(data=>!data.ready)?' · 待准备 ' + selected.filter(data=>!data.ready).length:'') +
      (queue?.status === 'preparing' ? ' · 全部数据准备：' + queue.ready_tasks.length + '/50，当前 Task' + queue.current_task + '，视频 ' + (queue.current_videos || 0) + '/600' : '') +
      selected.filter(data=>data.preparation?.error).map(data=>' · Task'+data.task+' '+data.preparation.error).join('');
    updateRecommendation();
  }
  async function loadOptions() {
    const selected = selectedGPUs(), hadOptions = !!options, previous = new Set(selectedDatasets().map(d=>d.task)), validation = el('train-validation-gpu').value;
    options = adapter().options(await api('options'),{suite:el('train-benchmark-suite')?.value}); lastOptionsAt = Date.now();
    syncStatus(options.sync);
    if(is2026()){
      el('train-device-hint').hidden=false;el('train-device-hint').textContent=options.reason||'按真实能力查询';
      el('train-resource-capability').textContent=options.reason||'';
      const ready=trainingDevice==='a100'&&!!options.request_template;
      el('train-new').disabled=!ready&&trainingDevice==='a100';el('train-new').title=ready?'N1.7 · 已登记 GPU 配方':trainingDevice==='a100'?'当前无可启动的 N1.7 配方':'新训练将使用 A100；本设备只查看历史记录';
      if(trainingDevice==='a100'&&!ready){restoreTrainingDraft();return;}
      const p=options.request_template;
      if(p&&!el('train-n17-template')){
        const section=document.createElement('details');section.className='compact-fold';section.id='train-n17-parameters';
        section.innerHTML='<summary>N1.7 固定原生配方</summary><p class="train-hint">以下为后端基础模板，不是本次编辑后的最终参数。检查配置后显示实际提交配方。</p><pre id="train-n17-template" class="log" style="white-space:pre-wrap;overflow-wrap:anywhere"></pre>';
        el('train-native-config').append(section);
      }
      if(p)el('train-n17-template').textContent=JSON.stringify(p,null,2);
      if(!hadOptions&&p){
        for(const id of ['train-test-id','train-experiment-id','train-run-number'])el(id).value='';
        el('train-notes').value=p.notes;wasNative=false;
      }
    }
    if (options.model_versions && !isLibero()) {
      const previousVersion = el('train-version').value;
      el('train-version').innerHTML = Object.entries(options.model_versions)
        .filter(([,entry]) => entry.backend === 'v1' || (is2026()&&['b1k2026','act'].includes(entry.backend)) || (entry.backend==='v2_1' && options.native_stage1_context))
        .map(([version,entry]) => '<option value="' + esc(version) + '">' + esc(display().version(version) + ' · ' + entry.description) + '</option>').join('');
      if ([...el('train-version').options].some(option => option.value === previousVersion)) el('train-version').value = previousVersion;
    }
    if(restoreDraft){
      const draft=trainingDrafts.get(draftKey());
      applyFormValues(draft?.values.filter(([id])=>['train-version','train-arm','train-fine-tuning'].includes(id)),true);
    }
    el('train-device-label').textContent=deviceLabel();
    updateNativeMode();
    configureCapabilities(hadOptions);
    activeDraftVersion=el('train-version').value||activeDraftVersion;
    if(n17Mode()){
      renderN17Reservations();
      const p=n17Template(),phase=el('train-native-phase').querySelector('option[value="formal"]');
      el('train-fine-tuning').value='custom';el('train-fine-tuning').disabled=true;
      el('train-seed').value=p.seed??'';el('train-seed').disabled=true;
      el('train-native-vlln').checked=false;el('train-native-top').value='0';
      for(const [field,key] of [['llm','tune_llm'],['vision','tune_visual'],['dit','tune_diffusion_model'],['projector','tune_projector']])el('train-native-'+field).checked=p.finetune[key]===true;
      phase.disabled=!n17Reservation();
      if(phase.disabled&&el('train-native-phase').value==='formal')el('train-native-phase').value='preflight';
      {
        if(!hadOptions){
          el('train-microbatch').value=p.microbatch;
          el('train-native-accum').value=p.finetune.gradient_accumulation_steps;
          el('train-observation-stride').value=p.observation_stride??1;
          el('train-n17-gradient-checkpointing').checked=p.gradient_checkpointing===true;
        }
        el('train-native-save').value=p.finetune.save_steps;
        el('train-steps').value=p.finetune.max_steps;
        if(!hadOptions||n17FormalLocked()){el('train-lr').value=p.finetune.learning_rate;el('train-native-scheduler').value=p.training.lr_scheduler_type;}
        el('train-native-warmup').value=String(p.finetune.warmup_ratio*100);
        el('train-native-wd').value=p.finetune.weight_decay;el('train-native-clip').value=p.training.max_grad_norm;
        if(!hadOptions)el('train-native-phase').value=n17Reservation()?'formal':'preflight';
      }
      for(const id of ['train-steps','train-lr','train-microbatch','train-native-scheduler','train-native-warmup','train-native-accum','train-native-wd','train-native-clip','train-native-save','train-native-llm','train-native-vision','train-native-dit','train-native-projector'])el(id).disabled=true;
      for(const id of ['train-microbatch','train-native-accum'])el(id).disabled=false;

    }
    if(el('train-n17-parameters'))el('train-n17-parameters').hidden=!n17Mode();
    el('train-validation-enabled').disabled=nativeMode()||!!options.single_gpu;
    if(options.single_gpu) el('train-validation-enabled').checked=false;
    el('train-dataset').innerHTML = options.datasets.map((data,i) => '<option value="' + i + '">Task ' + data.task + ' · ' + esc(data.task_name) + ' · ' + (data.ready ? deviceLabel()+' 已就绪' : ['queued','starting','converting','syncing'].includes(data.preparation?.status) ? stateName(data.preparation.status) : data.can_prepare ? '待准备到当前设备' : '本机数据未齐') + '</option>').join('');
    for (const option of el('train-dataset').options) option.selected=n17Mode()?options.datasets[Number(option.value)].task===40:hadOptions?previous.has(options.datasets[Number(option.value)].task):Number(option.value)===0;
    el('train-dataset').disabled=n17Mode();
    for(const id of ['train-select-ready','train-clear-tasks'])el(id).disabled=n17Mode();
    el('train-checkpoints').innerHTML = options.checkpoints.map(point => '<option value="' + esc(point.path) + '">' + esc(point.label) + '</option>').join('');
    if (!el('train-checkpoint').value) el('train-checkpoint').value = options.checkpoints[0]?.path || '';
    renderCheckpointChoices();
    const gpuInputs = [...el('train-gpus').querySelectorAll('input')];
    if (gpuInputs.map(input=>Number(input.value)).join(',') !== options.gpus.map(gpu=>gpu.index).join(',')) {
      el('train-gpus').innerHTML = options.gpus.map(gpu => '<label class="train-gpu"><input type="checkbox" value="' + gpu.index + '"' +
        (selected.includes(gpu.index) ? ' checked' : '') + '><span title="' + esc(gpu.name) + '"><strong>GPU ' + gpu.index + '</strong>' +
        '<small data-gpu-reading="' + gpu.index + '"></small></span></label>').join('');
    }
    for (const gpu of options.gpus) el('train-gpus').querySelector('[data-gpu-reading="'+gpu.index+'"]').textContent =
      (gpu.used_mb/1024).toFixed(1) + ' / ' + (gpu.total_mb/1024).toFixed(0) + ' GiB' + (gpu.utilization==null?'':' · '+gpu.utilization+'%');
    if(n17Mode()){
      if(!hadOptions)el('train-gpus').querySelectorAll('input').forEach(input=>input.checked=(options.request_template.gpus||[]).includes(Number(input.value)));
      updateN17Controls({applyReservation:true});
    }
    if(options.single_gpu && !hadOptions && el('train-gpus').querySelector('input')) el('train-gpus').querySelector('input').checked=true;
    el('train-validation-gpu').innerHTML = options.gpus.map(gpu => '<option value="' + gpu.index + '">GPU ' + gpu.index + '</option>').join('');
    if (validation !== '') el('train-validation-gpu').value = validation;
    renderTaskChoices(); datasetHint(); updateBatch(); syncStatus(options.sync);restoreTrainingDraft();
  }
  function configureCapabilities(hadOptions){
    const libero=isLibero(),act=actMode();
    el('train-fine-tuning').disabled=n17Mode();
    if(!el('train-benchmark-suite')){
      const field=document.createElement('label');field.id='train-benchmark-suite-field';
      field.innerHTML='任务套件<select id="train-benchmark-suite"></select>';
      el('train-setup-1').prepend(field);
      el('train-benchmark-suite').onchange=async()=>{invalidatePlan();await loadOptions().catch(reportError);};
      const extra=document.createElement('div');extra.id='train-benchmark-parameters';extra.className='train-config-fields';
      extra.innerHTML='<label>每组有序帧数<input id="train-benchmark-group" type="number" min="1" max="32" value="16" required></label><label>保存间隔<input id="train-benchmark-save" type="number" min="1" max="10000" value="100" required></label><label>随机种子<input id="train-benchmark-seed" type="number" min="0" max="4294967295" value="42" required></label>';
      el('train-setup-3').append(extra);
    }
    el('train-benchmark-suite-field').hidden=!libero;el('train-benchmark-parameters').hidden=!libero;
    el('train-benchmark-suite').disabled=el('train-benchmark-group').disabled=el('train-benchmark-save').disabled=el('train-benchmark-seed').disabled=!libero;
    el('train-form').querySelector('.train-run-identity').hidden=libero||act;
    for(const id of ['train-test-id','train-experiment-id','train-run-number','train-version'])el(id).disabled=libero||act&&id!=='train-version'||(n17Mode()&&id!=='train-version');
    if(n17Mode()||act)el('train-form').querySelector('.train-run-identity').hidden=true;
    for(const id of ['train-tuning-details','train-advanced','train-memory-details','train-validation-details']){
      el(id).hidden=libero||act;
      el(id).querySelectorAll('input,select').forEach(input=>input.disabled=libero||act);
    }
    for(const id of ['train-windows','train-microbatch','train-enqueue','train-share','train-validation-enabled']){
      const unsupported=libero||act&&['train-windows','train-enqueue','train-share','train-validation-enabled'].includes(id)||(n17Mode()&&(id==='train-share'||(id==='train-enqueue'&&!options?.queue_capabilities?.enqueue)));
      el(id).closest('label').hidden=unsupported||(id==='train-windows'&&nativeMode())||(id==='train-validation-enabled'&&n17Mode());
      if(unsupported){el(id).disabled=true;if(el(id).type==='checkbox')el(id).checked=false;}
      else if(!nativeMode())el(id).disabled=false;
    }
    for(const value of ['full','custom'])el('train-fine-tuning').querySelector('option[value="'+value+'"]').disabled=libero;
    el('train-auto-recommend').disabled=el('train-restore-recommendation').disabled=libero||act||nativeMode();
    if(act){
      el('train-auto-recommend').checked=false;
      el('train-fine-tuning').disabled=true;
      el('train-checkpoint').value='from_scratch';
      for(const option of el('train-dataset').options)
        option.selected=options.datasets[Number(option.value)]?.backend==='act';
      if(!hadOptions||!trainingDrafts.has(draftKey())){
        el('train-microbatch').value='16';el('train-steps').value='100';el('train-lr').value='0.00001';el('train-seed').value='42';
        el('train-notes').value='ACT 工程链路验收，不计入正式科研训练';
      }
    }
    if(n17Mode()){
      for(const id of ['train-steps','train-lr','train-microbatch','train-native-scheduler','train-native-warmup','train-native-accum','train-native-wd','train-native-clip','train-native-save','train-native-llm','train-native-vision','train-native-dit','train-native-projector','train-seed'])el(id).disabled=true;
      for(const id of ['train-microbatch','train-native-accum'])el(id).disabled=false;
      el('train-fine-tuning').value='custom';el('train-fine-tuning').disabled=true;
    }
    if(libero){
      el('train-auto-recommend').checked=false;
      el('train-version').innerHTML='<option value="">由后端记录模型身份</option>';
      const prior=options.selected_suite;
      el('train-benchmark-suite').innerHTML=options.suites.map(s=>'<option value="'+esc(s.id)+'">'+esc(s.title)+'</option>').join('');
      el('train-benchmark-suite').value=prior;
      if(!hadOptions){el('train-steps').value='300';el('train-lr').value='0.00001';el('train-fine-tuning').value='action_full';}
    }
    el('train-steps').min=libero||act||nativeMode()?'1':'1000';el('train-steps').step=libero||act||nativeMode()?'1':'1000';
  }
  function parameters() {
    if(isLibero()){
      const data=selectedDatasets(),gpus=selectedGPUs();
      if(!data.length||data.some(d=>!d.ready))throw Error('请先准备所选任务示教');
      if(gpus.length!==1)throw Error('LIBERO 当前仅支持选择一张 GPU');
      return {kind:'libero_train',suite:el('train-benchmark-suite').value,tasks:data.map(d=>d.task),gpu:gpus[0],
        checkpoint:el('train-checkpoint').value,arm:el('train-arm').value==='baseline'?'baseline':'memory',
        fine_tuning_mode:el('train-fine-tuning').value,steps:Number(el('train-steps').value),
        learning_rate:Number(el('train-lr').value),seed:Number(el('train-benchmark-seed').value),group_size:Number(el('train-benchmark-group').value),
        save_interval:Number(el('train-benchmark-save').value),notes:el('train-notes').value.trim()};
    }
    if(actMode()){
      const data=selectedDatasets().find(d=>d.backend==='act')||options.datasets?.find(d=>d.backend==='act'),gpus=selectedGPUs();
      if(!data?.ready)throw Error('ACT Task40 非破坏性数据视图尚未就绪');
      if(gpus.length!==1)throw Error('ACT 当前仅支持一张 A100 GPU');
      const steps=Number(el('train-steps').value),notes=el('train-notes').value.trim();
      if(!Number.isSafeInteger(steps)||steps<1)throw Error('请填写 ACT 训练步数');
      if(!notes)throw Error('请填写 ACT 训练备注');
      return {method_family:'ACT',version:'ACT',benchmark:'b1k2026',task:40,dataset:data.path,checkpoint:'from_scratch',
        steps,batch_size:Number(el('train-microbatch').value),learning_rate:Number(el('train-lr').value),
        save_freq:Math.max(1,Math.min(1000,steps)),log_freq:1,seed:Number(el('train-seed').value),gpu_index:gpus[0],
        notes,initiator:'user',enqueue:false};
    }
    if(n17Mode())return nativeParameters();
    const version = el('train-version').value.trim();
    const test = Number(el('train-test-id').value), experiment = Number(el('train-experiment-id').value);
    const run = Number(el('train-run-number').value);
    if (![test, experiment, run].every(Number.isSafeInteger) || test < 1 || test > 99 || experiment < 1 || experiment > 99 || run < 1)
      throw Error('请分别填写测试编号、实验编号和独立训练次数；暂停续训请使用原作业');
    const prefix = options?.model_versions?.[version]?.prefix || version.replace(/^V_/, 'v');
    const runId = prefix + '__test' + String(test).padStart(2,'0') + '__exp' + String(experiment).padStart(2,'0') + '__run' + String(run).padStart(3,'0');
    if(nativeMode())return nativeParameters(runId);
    const data=selectedDatasets();
    if (!data.length) throw Error('请至少选择一个任务');
    if (data.some(d=>!d.ready)) throw Error('请先准备全部所选任务数据，完成后刷新再启动训练');
    if (!selectedGPUs().length) throw Error('请至少选择一张训练 GPU');
    if (el('train-auto-recommend').checked && !recommendation?.supported)
      throw Error(recommendation?.reason || '请等待推荐参数生成');
    const enabled=el('train-validation-enabled').checked;
    const tuning = {};
    for (const name of ['llm','vision','vision_projector','action_dit','action_projector','action_vlln','memory']) {
      const value = el('train-freeze-' + name.replaceAll('_','-'))?.value || 'auto';
      if (value !== 'auto') tuning['freeze_' + name] = value === 'true';
    }
    return {version, run_id:runId, initiator:'user', notes:el('train-notes').value.trim(), tasks:data.map(d=>d.task),
      checkpoint:el('train-checkpoint').value.trim(), gpus:selectedGPUs(), validation_enabled:enabled,
      ...(enabled?{validation_gpu:Number(el('train-validation-gpu').value),validation_percent:Number(el('train-validation-percent').value)}:{}),
      enqueue:el('train-enqueue').checked,
      arm:el('train-arm').value, steps:Number(el('train-steps').value), global_windows_per_step:Number(el('train-windows').value),
      microbatch:Number(el('train-microbatch').value), learning_rate:Number(el('train-lr').value), seed:Number(el('train-seed').value),
      memory_length:Number(el('train-memory-length').value), memory_conditioning:el('train-memory-conditioning').value,
      memory_residual_readout:el('train-memory-residual-readout').value,
      memory_cognitive_residual_projection:el('train-memory-cognitive-projection').checked,
      memory_cognitive_residual_scope:el('train-memory-cognitive-scope').value,
      optimizer_eps:Number(el('train-optimizer-eps').value),
      image_augmentation:el('train-image-augmentation').checked,
      fine_tuning_mode:el('train-fine-tuning').value,
      ...tuning, lora_targets:el('train-lora-targets')?.value || 'llm,action_dit',
      lora_rank:Number(el('train-lora-rank')?.value || 16), lora_alpha:Number(el('train-lora-alpha')?.value || 32),
      lora_dropout:Number(el('train-lora-dropout')?.value || 0),
      llm_last_n_layers:Number(el('train-llm-last-n-layers')?.value || 0),
      gradient_checkpointing:el('train-gradient-checkpointing')?.checked || false,
      weight_decay:Number(el('train-weight-decay')?.value ?? .01), max_grad_norm:Number(el('train-max-grad-norm')?.value ?? 1),
      validation_interval:Number(el('train-validation-interval').value),
      disable_early_stopping:!el('train-early-stopping').checked,
      share_existing:el('train-share').checked,
      method:el('train-method').value.trim() || (el('train-arm').value==='baseline'?'baseline':'memory'),
      method_description:el('train-method-description').value.trim()};
  }
  async function submit(start) {
    if(is2026()&&!n17Mode()&&!actMode()){message('当前设备只可查看2026历史工程记录。',true);return;}
    if (busy) return;
    if (setupStep !== 3) {
      if (validateSetup(setupStep)) showSetupStep(setupStep+1, true);
      return;
    }
    if (!validateSetup()) return;
    busy = true; el('train-submit').disabled = el('train-check').disabled = true;
    try {
      const params = parameters();
      const key=JSON.stringify({benchmark:dashboardBenchmark,device:trainingDevice,params});
      if(start&&checkedTrainingKey!==key)throw Error('请先检查当前配置；修改后需要重新检查。');
      checkedTrainingKey=null;
      message(start ? '提交训练…' : '检查配置…');
      const scheme=start&&researchScheme?.scope===dashboardBenchmark?{...researchScheme,device:trainingDevice}:null;
      const submittedParams=start&&actMode()&&previewActRunId?{...params,run_id:previewActRunId}:params;
      const result = await api(start ? 'start' : 'preview', submittedParams);
      if(!start&&result.ready===false)throw Error('当前设备资源不足，请调整设备或等待资源释放后重新检查。');
      el('train-plan').hidden = false; el('train-plan').textContent = JSON.stringify(result,null,2);
      el('train-plan-details').hidden = false;
      if (start) {
        const submitted=result.job?adapter().job(result.job,result):result;
        chosen = {run:submitted.run||result.run_id,arm:submitted.arm||'baseline'};
        message(result.auto_evaluation_error?'训练已提交，但自动评估绑定失败：'+result.auto_evaluation_error:((result.status||result.state)==='queued'?'已加入训练队列；GPU空闲后启动，源码快照已固定。':'训练已提交，源码快照已固定。')+(result.auto_evaluation?' 自动评估计划已保存。':''),!!result.auto_evaluation_error);
        showDetailLoading();
        selectView('detail');
        if(scheme){
          researchScheme=null;
          try{await bindResearchScheme(scheme,submitted.run||result.run_id,submitted.arm||'baseline');message('训练已提交，研究方案归属已保存并核对。');}
          catch(error){message('训练已提交，研究归属未完成：'+error.message+'；请使用实验管理的手动归属入口。',true);}
        }
        await refresh();
      } else {
        checkedTrainingKey=key;
        previewActRunId=result.method_family==='ACT'?result.run_id:null;
        el('train-preview-panel').hidden=false;el('train-preview-result').hidden = false;el('train-plan-details').open=false;
        const previewRows=[['运行名称',result.run_name||result.run_id||result.title||params.run_id||'由后端分配']];
        const effective=result.global_decisions??result.batch?.effective??params.effective_batch;
        if(isLibero())previewRows.push(['每组帧数',params.group_size],['训练预算',params.steps+' 步']);
        else if(effective!=null)previewRows.push(['有效 Batch',effective]);
        el('train-preview-result').innerHTML='<strong>配置检查通过 · 尚未启动</strong><dl>'+previewRows.map(([label,value])=>'<div><dt>'+esc(label)+'</dt><dd>'+esc(value)+'</dd></div>').join('')+'</dl>';
        el('train-preview-panel').scrollIntoView({block:'nearest',behavior:'smooth'});
        message('');
      }
    } catch (error) { reportError(error); }
    finally { busy = false; el('train-check').disabled = false; updateWizardGate(); }
  }
  function jobParameterTags(job){
    const p=job.parameter_summary||{};
    const mode=({action_full:'动作头全量',full:'全模型',lora:'LoRA',custom:'自定义冻结'})[p.fine_tuning_mode]||p.fine_tuning_mode;
    const tags=[job.training_scope?.label,mode,p.learning_rate!=null?'LR '+p.learning_rate:null,p.scheduler,p.global_decisions!=null?'Batch '+p.global_decisions:p.global_decisions_max!=null?'Batch ≤'+p.global_decisions_max:null,p.train_episodes!=null?'示教 '+p.train_episodes:null,p.checkpoint?'起点 '+String(p.checkpoint).split('/').filter(Boolean).pop():null].filter(Boolean);
    return tags.length?tags:['训练参数未索引'];
  }
  function jobParameterLine(job){return '<div class="subtle" style="overflow-wrap:anywhere">'+esc(jobParameterTags(job).join(' · '))+'</div>';}
  function groupedTrainingRows(rows){return is2026()?display().trainingGroups(rows):rows.map(r=>({...r,parent:r.job,executions:[r.job]}));}
  function allTrainingRows(){
    return groupedTrainingRows(jobDevices.flatMap(device=>(jobSnapshots.get(device)?.jobs||[]).filter(job=>is2026()||job.status!=='cancelled').map(job=>({device,job}))));
  }
  function currentTrainingGroup(){return groupedTrainingRows(jobs.map(job=>({device:trainingDevice,job}))).find(r=>r.executions.some(x=>x.run===chosen?.run&&x.arm===chosen?.arm));}
  function renderTrainingPhases(group){
    const host=el('train-phase-row'),items=group?.executions||[];host.hidden=items.length<2;
    if(items.length<2){host.replaceChildren();host._html=null;return;}
    const html='<span>训练阶段</span>'+items.map((job,i)=>'<button type="button" data-train-phase="'+esc(job.run)+'" aria-pressed="'+String(chosen?.run===job.run)+'">'+(i===0?'原始训练':'追加 '+i)+' · '+esc(job.step??'—')+'/'+esc(job.max_steps??'—')+' 步</button>').join('')+'<small>阶段参数、日志与操作分别保留</small>';
    if(host._html!==html){host.innerHTML=html;host._html=html;}
    host.querySelectorAll('[data-train-phase]').forEach(b=>b.onclick=async()=>{
      if(jobActionBusy||busy||switchingDevice||b.dataset.trainPhase===chosen?.run)return;
      const found=jobs.find(x=>x.run===b.dataset.trainPhase&&x.arm===chosen?.arm);if(!found)return;
      chosen={run:found.run,arm:found.arm};showDetailLoading();renderJobs();await loadDetail().catch(reportError);
    });
  }
  function selectedCheckpointOwner(){
    const point=detail?.checkpoints?.find(p=>p.path===el('train-saved-checkpoint').value);
    return !point?null:point.execution_run?jobs.find(j=>j.run===point.execution_run&&j.arm===point.execution_arm)||null:currentJob();
  }
  function canDeleteSelectedCheckpoint(){const owner=selectedCheckpointOwner();return !!owner&&(owner.can_delete_checkpoint??dashboardBenchmark==='b1k')&&!detail?.checkpoint_group_error;}
  function mergePhaseDetails(current,parts){
    const byPath=new Map();
    for(const {job,data} of parts)for(const p of data.checkpoints||[]){
      if(typeof p.path!=='string'||!p.path)continue;
      const old=byPath.get(p.path);if(old&&old.execution_run!==job.run)throw Error('权重归属待核验');
      byPath.set(p.path,{...p,execution_run:job.run,execution_arm:job.arm});
    }
    return {...current,checkpoints:[...byPath.values()].sort((a,b)=>a.step-b.step||a.path.localeCompare(b.path))};
  }
  function renderOverview(){
    const all=allTrainingRows();
    const errors=jobDevices.filter(d=>jobSnapshots.get(d)?.error).map(d=>deviceName(d)+' 不可查');
    el('train-sidebar-status').hidden=!errors.length;
    el('train-sidebar-status').textContent=errors.join(' · ');
    el('train-overview-list').innerHTML='<p class="empty">'+(errors.length?'部分设备不可查；请选择可用训练记录。':all.length?'请选择左侧训练记录。':'暂无训练记录，可点击「新建训练」。')+'</p>';
  }
  function shortTrainingTitle(job){
    const label=display().training(job);return label!=='训练记录'?label:(display().directory(job,'train').at(-1)?.label||job.run||label);
  }
  function renderJobs() {
    const target=el('train-jobs'),scroll=target.scrollTop;
    // Capture actual DOM state synchronously: details toggle events are asynchronous.
    if(target.dataset.benchmark===dashboardBenchmark)target.querySelectorAll('[data-train-version]').forEach(d=>versionOpen.set(d.dataset.trainVersion,d.open));
    target.dataset.benchmark=dashboardBenchmark;
    const rows=allTrainingRows(), all=rows.filter(({parent})=>trainingSource==='all'||parent.initiator===trainingSource), live=all.filter(({job})=>liveStates.has(job.status)&&!queueStates.has(job.status)),
      queued=all.filter(({job})=>queueStates.has(job.status)), history=all.filter(({job})=>!liveStates.has(job.status));
    el('train-count').textContent=trainingSource==='all'?rows.length+' 条':all.length+' / '+rows.length;
    el('train-source-scope').querySelectorAll('[data-train-source]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.trainSource===trainingSource)));
    const index=new Map(all.map((row,i)=>[row,i]));
    const row=(entry,active)=>{
      const {device,job,parent,executions}=entry,selected=view==='detail'&&device===trainingDevice&&executions.some(x=>chosen?.run===x.run&&chosen?.arm===x.arm);
      const progress=job.max_steps>0?Math.max(0,Math.min(100,Number(job.step||0)/job.max_steps*100)):0;
      const label=(active?display().version(jobVersion(job))+' · ':'')+shortTrainingTitle(parent)+' · '+methodLabel(jobMethod(parent));
      const p=job.parameter_summary||{},tags=[p.learning_rate!=null?'LR '+Number(p.learning_rate).toExponential(0):'',p.global_decisions!=null?'Batch '+p.global_decisions:''].filter(Boolean);
      const note=String(parent.experiment_note??(parent.notes||job.notes||'')).trim();
      const summary=executions.length>1?['累计 '+(job.step??'—')+'/'+(job.max_steps??'—')+' 步',note].filter(Boolean).join(' · '):note||tags.join(' · ');
      return '<button type="button" class="train-job run-card'+(selected?' selected':'')+'" aria-pressed="'+selected+'" data-job="'+index.get(entry)+'" title="'+esc(job.name||job.run)+'">'+
       '<div class="run-card-top"><strong>'+esc(label)+'</strong>'+stateBadge(job.status)+'</div>'+
       '<div class="subtle">'+esc(deviceName(device))+' · '+esc(({user:'用户',agent:'Agent'})[job.initiator]||'来源未记录')+' · '+esc(taskLabel(parent))+(executions.length>1?' · '+executions.length+' 阶段':'')+'</div>'+
       (!active&&summary?'<div class="train-batch-note" title="'+esc(note||summary)+'">'+esc(summary)+'</div>':'')+
       (active?'<div class="train-job-stats"><span>'+esc(job.step??'—')+' / '+esc(job.max_steps??'—')+' 步</span><span>'+Math.floor(progress)+'%</span></div><div class="progress-track"><span style="width:'+progress+'%"></span></div>':'')+'</button>';
    };
    const heading=(name,n)=>'<div class="train-list-section">'+name+'<small>'+n+'</small></div>';
    const groups=new Map();
    history.forEach(entry=>{const key=jobVersion(entry.job);if(!groups.has(key))groups.set(key,[]);groups.get(key).push(entry);});
    const sortedGroups=[...groups].sort(([a],[b])=>display().version(b).localeCompare(display().version(a),undefined,{numeric:true}));
    const chosenVersion=jobVersion(currentJob());
    const defaultOpen=groups.has(chosenVersion)?chosenVersion:sortedGroups[0]?.[0];
    const batchNumber=job=>Number(job.formal_training_number??job.train_number);
    const recentFirst=(a,b)=>{
      const na=batchNumber(a.parent),nb=batchNumber(b.parent);
      if(Number.isFinite(na)&&Number.isFinite(nb)&&na!==nb)return nb-na;
      const da=Date.parse(a.job.started_at||a.job.created_at||''),db=Date.parse(b.job.started_at||b.job.created_at||'');
      if(Number.isFinite(da)&&Number.isFinite(db)&&da!==db)return db-da;
      return String(b.job.run||'').localeCompare(String(a.job.run||''),undefined,{numeric:true});
    };
    const listHTML=heading('正在运行',live.length)+(live.map(r=>row(r,true)).join('')||'<div class="empty">暂无运行训练</div>')+
      (queued.length?heading('排队',queued.length)+queued.map(r=>row(r,true)).join(''):'')+
      '<div class="train-list-history">'+heading('历史记录',history.length)+(sortedGroups.map(([version,entries])=>{
        const sorted=entries.sort(recentFirst),selectedIndex=sorted.findIndex(({device,executions})=>device===trainingDevice&&executions.some(job=>job.run===chosen?.run&&job.arm===chosen?.arm));
        const open=versionOpen.get(version)??(version===defaultOpen);
        // Never hide the selected older batch when refreshing the list.
        const limit=Math.max(historyLimit.get(version)||HISTORY_PAGE_SIZE,selectedIndex+1);
        const shown=Math.min(limit,sorted.length),remaining=sorted.length-shown;
        const more=remaining?'<button type="button" class="train-history-more" data-train-more="'+esc(version)+'">显示更多（剩余 '+remaining+' 条）</button>':'';
        const less=shown>Math.max(HISTORY_PAGE_SIZE,selectedIndex+1)?'<button type="button" class="train-history-more" data-train-less="'+esc(version)+'">收起较早批次</button>':'';
        return '<details class="train-version-group" data-train-version="'+esc(version)+'"'+(open?' open':'')+'><summary><span>'+esc(display().version(version))+'</span><small>'+sorted.length+' 次训练</small></summary><div class="train-version-runs">'+sorted.slice(0,shown).map(r=>row(r,false)).join('')+more+less+'</div></details>';
      }).join('')||'<div class="empty">暂无历史记录</div>')+'</div>';
    if(target._trainingListHTML!==listHTML||!target.querySelector('.train-list-history')){
      target.innerHTML=listHTML;target._trainingListHTML=listHTML;
    }
    target.querySelectorAll('[data-train-version]').forEach(d=>d.ontoggle=()=>{if(d.isConnected)versionOpen.set(d.dataset.trainVersion,d.open);});
    target.querySelectorAll('[data-train-more]').forEach(b=>b.onclick=()=>{
      const v=b.dataset.trainMore,entries=groups.get(v)||[],selectedIndex=entries.findIndex(({device,executions})=>device===trainingDevice&&executions.some(job=>job.run===chosen?.run&&job.arm===chosen?.arm));
      historyLimit.set(v,Math.max(historyLimit.get(v)||HISTORY_PAGE_SIZE,selectedIndex+1)+HISTORY_PAGE_SIZE);b.closest('details').open=true;versionOpen.set(v,true);renderJobs();
    });
    target.querySelectorAll('[data-train-less]').forEach(b=>b.onclick=()=>{historyLimit.delete(b.dataset.trainLess);b.closest('details').open=true;versionOpen.set(b.dataset.trainLess,true);renderJobs();});
    target.scrollTop=scroll;
    target.querySelectorAll('[data-job]').forEach(button=>button.onclick=async()=>{
      if(busy||jobActionBusy||switchingDevice)return;
      const {device,job}=all[Number(button.dataset.job)];
      if(device!==trainingDevice){el('train-device').value=device;await el('train-device').onchange();}
      if(device!==trainingDevice)return;
      const found=jobs.find(j=>j.run===job.run&&j.arm===job.arm);
      if(!found){message('记录不可查，请刷新。',true);return;}
      if(view==='detail'&&detail&&chosen?.run===found.run&&chosen?.arm===found.arm)return;
      chosen={run:found.run,arm:found.arm};
      window.rememberWorkbenchTarget?.({type:'train',benchmark:dashboardBenchmark,device:trainingDevice,run:found.run,arm:found.arm});
      el('train-stop-message').textContent='';el('train-cancel-message').textContent='';
      showDetailLoading();selectView('detail');selectDetailTab(is2026()?'matrix':'curve');await loadDetail().catch(reportError);
    });
  }
  let queueStages=null, queueBusy=false, queueReadBusy=false, queueLastRead=0;
  function updateQueueAttachment(job){
    const panel=el('train-queue-attach');if(!panel)return;
    const eligible=is2026()&&job&&['formal_training','additive_training'].includes(job.category);
    panel.hidden=!eligible;
    if(panel.dataset.run!==(eligible?job.run:'')){
      panel.dataset.run=eligible?job.run:'';panel.open=false;queueLastRead=0;
      el('train-queue-steps').value='';el('train-queue-status').textContent='';
      el('train-queue-scope').value='stage';queueStages?.dispose();
    }
    el('train-queue-submit').disabled=queueBusy||!eligible;
    if(eligible&&panel.open&&!queueBusy&&Date.now()-queueLastRead>15000)void refreshAttachedQueue();
  }
  async function queueFetch(payload){
    const url='/api/training/auto-evaluation'+(payload?'/attach':'');
    const r=await fetch(url,payload?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}:{cache:'no-store'});
    const d=await r.json();if(!r.ok||d.error||d.available===false)throw Error(d.error||'队列服务未就绪');return d;
  }
  const queueLabels={waiting_checkpoint:'等待权重',waiting_resources:'等待资源',waiting_previous_evaluation:'等待前序评估',submitting:'提交中',evaluating:'评估中',review:'待核对',complete:'已完成',existing:'已有等价结果',cancelled:'已取消',failed:'失败'};
  async function refreshAttachedQueue(){
    const panel=el('train-queue-attach'),run=panel.dataset.run,status=el('train-queue-status');
    if(!run||queueReadBusy)return;
    queueReadBusy=true;queueLastRead=Date.now();
    try{
      const d=await queueFetch();if(panel.dataset.run!==run)return;
      status.replaceChildren();
      const plans=(d.plans||[]).filter(p=>p.run===run);
      if(!plans.length){status.textContent='暂无评估队列';return;}
      for(const p of plans)for(const i of Object.values(p.items)){
        const line=document.createElement('div');
        const scope=p.config.scope==='stage'?(p.config.stage_selection?.stage_ids||[]).join(' / '):p.config.scope==='full'?'完整任务':'训练范围';
        line.textContent='Step '+i.step+' · '+scope+' · '+p.config.episodes+' 回合 · '+(queueLabels[i.state]||i.state)+(i.message?' · '+i.message:'');
        if(!i.pipeline_id&&['waiting_checkpoint','waiting_resources','waiting_previous_evaluation','review'].includes(i.state)){
          const b=document.createElement('button');b.type='button';b.textContent='取消';
          b.onclick=async()=>{
            if(!await confirmTrainingAction('取消排队','仅取消该评估项，不影响训练和权重。'))return;
            if(panel.dataset.run!==run)return;
            b.disabled=true;
            try{
              const r=await fetch('/api/training/auto-evaluation/cancel',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({plan_id:p.id,step:i.step})});
              const result=await r.json();if(!r.ok||result.error)throw Error(result.error||'取消失败');await refreshAttachedQueue();
            }catch(e){if(panel.dataset.run===run)status.textContent=e.message;}
            finally{b.disabled=false;}
          };
          line.append(' ',b);
        }
        status.append(line);
      }
    }catch(e){if(panel.dataset.run===run)status.textContent=e.message;}
    finally{queueReadBusy=false;}
  }
  async function attachQueue(){
    const job=currentJob(),panel=el('train-queue-attach'),status=el('train-queue-status');
    if(queueBusy||!job||panel.hidden||panel.dataset.run!==job.run)return;
    queueBusy=true;updateQueueAttachment(job);
    try{
      const scope=el('train-queue-scope').value;
      const config={steps:el('train-queue-steps').value.split(',').map(s=>Number(s.trim())),episodes:Number(el('train-queue-episodes').value),seed:Number(el('train-queue-seed').value),scope,diagnostic_mode:el('train-queue-diagnostic-mode').value,require_dual_environment:el('train-queue-dual').checked};
      let configs=[config];
      if(scope==='stage'){const selection=queueStages?.request();if(!selection)throw Error('请选择具体阶段');configs=selection.stage_ids.map(id=>({...config,stage_selection:{...selection,stage_ids:[id],execution:'independent'}}));}
      const previews=[];
      for(const item of configs){const request={run:job.run,config:item,preview:true};previews.push({request,receipt:await queueFetch(request)});}
      if(panel.dataset.run!==job.run)return;
      const total=previews.reduce((sum,p)=>sum+p.receipt.config.steps.length*p.receipt.config.episodes,0);
      if(!await confirmTrainingAction('挂接评估队列',job.run+' · '+previews.length+' 个独立范围 · '+total+' 回合（含已有计划）；仅在完整权重和资源就绪后启动。','加入队列'))return;
      if(panel.dataset.run!==job.run)return;
      let submitted=0;
      try{for(const {request,receipt} of previews){if(panel.dataset.run!==job.run)throw Error('训练选择已改变');await queueFetch({...request,preview:false,expected_revision:receipt.expected_revision});submitted++;}}
      catch(e){throw Error('已保存 '+submitted+'/'+previews.length+' 个计划；'+e.message+'。请刷新核对后重试剩余项。');}
      await refreshAttachedQueue();
    }catch(e){if(panel.dataset.run===job.run)status.textContent=e.message;}
    finally{queueBusy=false;updateQueueAttachment(currentJob());}
  }
  function currentJob() { return jobs.find(job => job.run === chosen?.run && job.arm === chosen?.arm); }
  function updateJobActions() {
    const job = currentJob();
    updateQueueAttachment(job);
    const resume = job?.resume;
    if(!el('train-additional-open')){
      const button=document.createElement('button');button.id='train-additional-open';button.type='button';button.textContent='追加训练';
      el('train-resume-open').after(button);
      button.onclick=openAdditionalTraining;
    }
    const additional=additionalTrainingJob()||job;
    el('train-additional-open').hidden=!is2026()||!additional?.additional_training?.available;
    el('train-additional-open').disabled=jobActionBusy;
    const additionalScope=JSON.stringify([dashboardBenchmark,trainingDevice,chosen?.run,chosen?.arm]);
    if(el('train-additional-panel').dataset.scope!==additionalScope){
      el('train-additional-panel').hidden=true;el('train-additional-panel').dataset.scope=additionalScope;
      el('train-additional-message').textContent='';
    }
    if(!additional?.additional_training?.available)el('train-additional-panel').hidden=true;
    el('train-resume-open').hidden = !['complete','completed','stopped','paused','failed','cancelled','queued','waiting_for_gpus'].includes(job?.status);
    el('train-resume-open').disabled = jobActionBusy || !resume?.available;
    el('train-resume-open').title = resume?.reason || '恢复最新完整断点，继续当前训练记录';
    el('train-warm-start').hidden=jobVersion(job)!=='V_2_1'||detail?.config?.recipe!=='native_random_v2'||detail?.config?.preflight_only===true;
    el('train-warm-start').disabled=jobActionBusy||!el('train-saved-checkpoint').value||!['complete','completed','stopped','paused','failed'].includes(job?.status);
    el('train-copy-config').hidden=false;
    el('train-copy-config').disabled=detail?.config?.recipe!=='native_random_v2';
    el('train-copy-config').title=el('train-copy-config').disabled?'当前训练配方尚未提供安全的复制配置功能':'复制配置并新建训练';
    el('train-formal-from-preflight').hidden=!(detail?.config?.recipe==='native_random_v2'&&detail.config.custom_config&&detail.config.preflight_only&&detail.preflight?.passed&&job?.status==='completed');
    el('train-download-report').disabled=!detail?.analysis_report?.text;
    el('train-download-evidence').disabled=is2026()?!job:!detail?.analysis_report?.text;
    el('train-download-report').title=detail?.analysis_report?'已归档报告'+(detail.analysis_report.step==null?'':' · step '+detail.analysis_report.step)+' · '+detail.analysis_report.status:'尚未生成报告；终态归档服务完成后自动可用';
    const resumeKey = job?.run + '/' + job?.arm + '/' + resume?.step;
    if (el('train-resume-panel').dataset.key !== resumeKey) {
      el('train-resume-panel').dataset.key = resumeKey;
      el('train-resume-panel').hidden = true;
      el('train-resume-steps').value = resume?.default_steps || '';
      el('train-resume-steps').min = resume?.min_steps || 1000;
      el('train-resume-steps').step = resume?.step_interval || 1000;
      el('train-resume-checkpoint-interval').value = resume?.default_checkpoint_interval || resume?.checkpoint_interval || 1000;
      el('train-resume-share').checked = false;
      el('train-resume-enqueue').checked = resume?.default_enqueue === true;
      el('train-resume-message').textContent = '';
    }
    if (!resume?.available) el('train-resume-panel').hidden = true;
    el('train-resume-checkpoint-field').hidden = !resume?.checkpoint_interval_editable;
    el('train-resume-checkpoint-note').hidden = !resume?.checkpoint_interval_editable;
    el('train-resume-checkpoint-interval').disabled = jobActionBusy || !resume?.checkpoint_interval_editable;
    el('train-resume-submit').disabled = jobActionBusy || !resume?.available;
    el('train-resume-steps').readOnly = resume?.budget_editable === false;
    el('train-resume-share').disabled = resume?.share_editable === false;
    el('train-resume-share').closest('label').hidden=resume?.share_editable === false;
    el('train-resume-enqueue-field').hidden=!resume?.enqueue_editable;
    el('train-resume-enqueue').disabled=jobActionBusy||!resume?.enqueue_editable;
    el('train-stop-panel').hidden = !job?.can_stop || job?.stop_step_editable === false;
    el('train-resume-summary').textContent = resume?.available ?
      '第 ' + resume.step + ' 步断点 · GPU ' + resume.gpus.join(',') + ' · Seed ' + resume.seed +
      ' · ' + (resume.validation_enabled ? '保留独立验证' : '保留关闭验证') + '\n' + resume.checkpoint : '';
    updateResumeBudget();
    el('train-stop-next').hidden = !job?.can_stop;
    el('train-stop-next').disabled = jobActionBusy;
    el('train-cancel-top').hidden = !job?.can_cancel;
    el('train-cancel-top').disabled = jobActionBusy;
    el('train-delete').disabled = jobActionBusy || !job?.can_delete;el('train-delete').textContent=(currentTrainingGroup()?.executions.length||0)>1?'删除当前阶段记录':'删除记录';
    el('train-checkpoint-delete').disabled = !canDeleteSelectedCheckpoint() || jobActionBusy || !el('train-saved-checkpoint').value;
    el('train-delete').title = job?.can_delete ? '删除训练记录，可选择是否保留输出目录' : job?.delete_block_reason || '请先结束训练和验证';
    el('train-action-hint').textContent = job?.can_stop ?
      (job.stop_after_step ? '将在第 ' + job.stop_after_step + ' 步保存后停止' : '停止时保留权重和日志') :
      job?.can_cancel ? '当前等待 GPU' :
      resume?.available ? '可从 '+resume.step+' 步断点续训' :
      job?.can_delete ? (resume?.reason || '删除记录仅从列表移除，保留权重与日志。') : job?.delete_block_reason || '当前任务暂不支持停止，请查看日志与配置。';
    if (job?.can_stop && document.activeElement!==el('train-stop-step') && Number(el('train-stop-step').value) <= job.step) {
      const interval = job.checkpoint_interval ?? 1000;
      el('train-stop-step').value = Math.min((Math.floor(job.step / interval) + 1) * interval, job.max_steps);
    }
  }
  function updateResumeBudget() {
    const resume = currentJob()?.resume, total = Number(el('train-resume-steps').value);
    el('train-resume-budget').textContent = resume?.available ?
      '总步数包含已完成的 ' + resume.step + ' 步；还将训练 ' + Math.max(0,total-resume.step) +
      ' 步。总步数至少 ' + resume.min_steps + '，按 ' + (resume.step_interval || 1000) + ' 步递增。' : '';
  }
  async function resumeTraining(event) {
    event.preventDefault();
    const job = currentJob();
    if (!job?.resume?.available || jobActionBusy || !el('train-resume-panel').reportValidity()) return;
    const requested = {...chosen,steps:Number(el('train-resume-steps').value),...(job.resume.recovery_confirmation||{})};
    if(job.resume.share_editable!==false)requested.share_existing=el('train-resume-share').checked;
    if(job.resume.enqueue_editable)requested.enqueue=el('train-resume-enqueue').checked;
    if (job.resume.checkpoint_interval_editable)
      requested.checkpoint_interval = Number(el('train-resume-checkpoint-interval').value);
    if (!window.confirm('从第 ' + job.resume.step + ' 步续跑至总计 ' + requested.steps + ' 步？\n' +
      job.name + '\n每 ' + (requested.checkpoint_interval || job.checkpoint_interval) + ' 步保存完整检查点。\n'+
      (job.resume.queue_restart?'重新启动原队列，不新建训练或改变初始化。':'恢复优化器和采样状态。')+
      (job.resume.unsaved_steps?'\n将归档并舍弃断点后的 '+job.resume.unsaved_steps+' 个未保存更新，不能从这些更新继续。':''))) return;
    jobActionBusy = true; updateJobActions();
    el('train-resume-message').textContent = '正在校验断点和 GPU，完成后启动续跑…';
    try {
      await api('resume',{...requested,preview:true});
      const result = await api('resume',requested);
      message((result.state==='queued'?'续跑已入队：':'续跑已提交：')+'从第 ' + result.resume_step + ' 步恢复，总计 ' + result.steps + ' 步。');
      el('train-resume-panel').hidden = true;
      await refresh();
    } catch (error) {
      el('train-resume-message').textContent = error.message;
      message(error.message,true);
    } finally { jobActionBusy = false; updateJobActions(); }
  }
  function confirmTrainingAction(title,description,confirmLabel='确认'){
    const dialog=el('train-action-dialog');
    if(dialog.open)return Promise.resolve(false);
    el('train-action-title').textContent=title;el('train-action-text').textContent=description;el('train-action-confirm').textContent=confirmLabel;
    return new Promise(resolve=>{
      dialog.returnValue='cancel';
      const finish=()=>{dialog.removeEventListener('close',finish);resolve(dialog.returnValue==='confirm');};
      dialog.addEventListener('close',finish);
      el('train-action-cancel').onclick=()=>dialog.close('cancel');el('train-action-confirm').onclick=()=>dialog.close('confirm');
      dialog.showModal();
    });
  }
  async function requestTrainingStop(nextCheckpoint) {
    const job = currentJob();
    if (!job?.can_stop || jobActionBusy) return;
    const requested = {...chosen};
    const boundary=job.stop_boundary==='optimizer'?'下一次参数更新后保存完整断点并暂停':'下一个计划保存点停止，已排队验证继续完成';
    const scope=trainingDevice;
    if (nextCheckpoint && !await confirmTrainingAction('保存后停止',(job.name || job.run) + '\n'+deviceLabel()+' · 将于'+boundary+'。','确认停止')) return;
    if(scope!==trainingDevice||currentJob()?.run!==requested.run||currentJob()?.arm!==requested.arm||!currentJob()?.can_stop||jobActionBusy)return;
    jobActionBusy = true; updateJobActions();
    try {
      const result = await api('stop',{...requested,...(nextCheckpoint ? {next_checkpoint:true} : {step:Number(el('train-stop-step').value)})});
      message('已设定：第 ' + result.stop_after_step + ' 步保存权重后停止训练；已排队验证继续完成。');
      el('train-stop-message').textContent = '停止点：' + result.stop_after_step + ' 步';
      await refresh();
    } catch (error) { reportError(error); }
    finally { jobActionBusy = false; updateJobActions(); }
  }
  function updateDeleteDescription() {
    const files = el('train-delete-files');
    el('train-delete-confirm').textContent = files.checked ? '永久删除记录和目录' : '删除记录';
    el('train-delete-description').textContent = files.checked ?
      '永久删除该训练的输出目录，包括权重和日志，无法恢复。' :
      files.disabled ? '此记录只能从列表移除，输出目录会保留。' : '仅从列表移除记录，保留权重和日志。';
  }
  function openDeleteDialog() {
    const job = currentJob();
    if (!job?.can_delete || jobActionBusy) return;
    deleteTarget = {run:job.run, arm:job.arm, output:job.output, device:trainingDevice};
    el('train-delete-name').textContent = job.name || job.run;
    el('train-delete-device').textContent = deviceLabel() + ' · ' + methodLabel(jobMethod(job));
    el('train-delete-path').textContent = job.output || '未记录输出路径';
    el('train-delete-error').textContent = '';
    el('train-delete-files').checked = false;
    el('train-delete-files').disabled = job.can_delete_files !== true || !job.output;
    updateDeleteDescription();
    el('train-delete-dialog').showModal();
  }
  async function deleteTrainingRecord(event) {
    event.preventDefault();
    if (!deleteTarget || jobActionBusy || deleteTarget.device !== trainingDevice) return;
    const {run, arm, output} = deleteTarget;
    const files = el('train-delete-files');
    const canSelectFiles = !files.disabled;
    const requested = {run, arm};
    if (canSelectFiles && files.checked) Object.assign(requested, {delete_files:true, expected_output:output});
    jobActionBusy = true; updateJobActions();
    files.disabled = el('train-delete-confirm').disabled = el('train-delete-close').disabled = true;
    el('train-delete-error').textContent = '';
    try {
      const preview = currentJob()?.delete_requires_preview ? await api('delete',{...requested,preview:true}) : {};
      const result = await api('delete',{...requested,...preview,preview:false,confirm:true});
      el('train-delete-dialog').close();
      deleteTarget = null;
      jobs = jobs.filter(job => job.run !== run || job.arm !== arm);
      chosen = null;
      detail = null;
      selectView('new');
      el('train-new').focus();
      message(result.files_preserved ? '已删除训练记录，输出目录保留。' :
        '已永久删除训练记录及输出目录，包括权重和日志。');
      if (!result.files_preserved) {
        if (el('train-checkpoint').value.startsWith(output + '/')) el('train-checkpoint').value = '';
        lastOptionsAt = 0;
      }
      await refresh();
    } catch (error) {
      el('train-delete-error').textContent = error.message;
    } finally {
      files.disabled = !canSelectFiles;
      el('train-delete-confirm').disabled = el('train-delete-close').disabled = false;
      jobActionBusy = false;
      updateJobActions();
    }
  }
  function checkpointDeleteMode() {
    const permanent = el('train-checkpoint-delete-permanent').checked;
    el('train-checkpoint-delete-confirm').textContent = permanent ? '永久删除此 checkpoint' : '移入回收目录';
    el('train-checkpoint-delete-mode').textContent = permanent ?
      '仅永久删除上方所选的权重文件夹，无法撤销。' : '默认移入回收目录，可以撤销；回收目录仍占用磁盘空间。';
  }
  async function openCheckpointDelete() {
    const job = currentJob(), path = el('train-saved-checkpoint').value;
    const checkpoint = detail?.checkpoints?.find(p => p.path === path);
    if (!job || !checkpoint || jobActionBusy) return;
    const owner=selectedCheckpointOwner();if(!owner||!canDeleteSelectedCheckpoint())return;
    const target = {run:owner.run, arm:owner.arm, checkpoint:path, device:trainingDevice};
    checkpointDeleteTarget = target;
    el('train-checkpoint-delete-name').textContent = (currentTrainingGroup()?.parent?.run||owner.run) + ' · step ' + checkpoint.step;
    el('train-checkpoint-delete-device').textContent = deviceLabel();
    el('train-checkpoint-delete-path').textContent = path;
    el('train-checkpoint-delete-note').textContent = checkpointNotes.note(trainingDevice,path) || '暂无备注';
    el('train-checkpoint-delete-permanent').checked = false;
    el('train-checkpoint-delete-permanent').disabled = false;
    el('train-checkpoint-delete-confirm').disabled = true;
    el('train-checkpoint-delete-close').disabled = false;
    el('train-checkpoint-delete-warning').textContent = '正在核对 checkpoint 和占用情况…';
    el('train-checkpoint-delete-error').textContent = '';
    checkpointDeleteMode();
    el('train-checkpoint-delete-dialog').showModal();
    try {
      const preview = await api('checkpoint-delete',{...target,preview:true});
      if (checkpointDeleteTarget !== target || !el('train-checkpoint-delete-dialog').open) return;
      target.expected_checkpoint = preview.expected_checkpoint;
      el('train-checkpoint-delete-warning').textContent = preview.warning || '';
      el('train-checkpoint-delete-confirm').disabled = false;
    } catch (error) {
      if (checkpointDeleteTarget !== target) return;
      el('train-checkpoint-delete-warning').textContent = '';
      el('train-checkpoint-delete-error').textContent = error.message;
    }
  }
  async function deleteSelectedCheckpoint(event) {
    event.preventDefault();
    const target = checkpointDeleteTarget;
    if (!target?.expected_checkpoint || target.device !== trainingDevice || jobActionBusy) return;
    const permanent = el('train-checkpoint-delete-permanent').checked;
    jobActionBusy = true; updateJobActions();
    for (const name of ['confirm','close','permanent']) el('train-checkpoint-delete-'+name).disabled = true;
    el('train-checkpoint-delete-error').textContent = '';
    try {
      const result = await api('checkpoint-delete',{...target,permanent,confirm:true});
      el('train-checkpoint-delete-dialog').close();
      checkpointUndo = result.status === 'trashed' ? {...result,device:target.device} : null;
      el('train-checkpoint-undo').hidden = !checkpointUndo;
      el('train-checkpoint-delete-message').textContent = (permanent ? '已永久删除：' : '已移入回收目录（仍占磁盘）：') +
        target.checkpoint + '。训练记录、其他权重、备注和历史结果保留。';
      if (el('train-checkpoint').value === target.checkpoint) el('train-checkpoint').value = '';
      lastOptionsAt = 0;
      window.dispatchEvent(new CustomEvent('checkpoint-deleted',{detail:target}));
      await refresh();
    } catch (error) {
      el('train-checkpoint-delete-error').textContent = error.message;
    } finally {
      jobActionBusy = false; updateJobActions();
      for (const name of ['confirm','close','permanent']) el('train-checkpoint-delete-'+name).disabled = false;
    }
  }
  async function undoCheckpointDelete() {
    const target = checkpointUndo;
    if (!target || jobActionBusy) return;
    jobActionBusy = true; updateJobActions();
    el('train-checkpoint-undo').disabled = true;
    try {
      const response = await fetch('/api/registry/storage',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({action:'restore',host:target.device === 'a100' ? 'A100' : 'A6000',path:target.checkpoint,token:target.token})});
      const result = await response.json();
      if (!response.ok) throw Error(result.error || '恢复失败');
      trainingDetailReads.clear();lastDetailPoll=null;detailReadGeneration++;
      checkpointUndo = null;
      el('train-checkpoint-undo').hidden = true;
      el('train-checkpoint-delete-message').textContent = '已恢复 checkpoint：' + target.checkpoint;
      lastOptionsAt = 0;
      window.dispatchEvent(new CustomEvent('checkpoint-restored',{detail:target}));
      await refresh();
    } catch (error) { el('train-checkpoint-delete-message').textContent = error.message; }
    finally {
      jobActionBusy = false; updateJobActions();
      el('train-checkpoint-undo').disabled = false;
    }
  }
  // Keep extrema and endpoints in the rendered polyline. Statistics, EMA and
  // hover readouts continue to use the full recorded series.
  function plotTrainingCurve(points,limit=900){
    if(points.length<=limit)return points;
    const stride=Math.ceil(points.length/limit),out=[];
    for(let i=0;i<points.length;i+=stride){
      const end=Math.min(i+stride,points.length);let lo=i,hi=i;
      for(let j=i+1;j<end;j++){if(points[j][1]<points[lo][1])lo=j;if(points[j][1]>points[hi][1])hi=j;}
      for(const j of [...new Set([i,lo,hi,end-1])].sort((a,b)=>a-b))out.push(points[j]);
    }
    return out;
  }
  let curveViewportRange={kind:'all'},curveViewportScope=null,curveAxis='local',curveDrag=null;
  function setCurveRange(range){
    curveViewportRange=range;el('train-curve-range-error').textContent='';drawCurve();
  }
  function updateCurveRangeUI(first,last){
    const r=curveViewportRange,from=el('train-curve-from'),to=el('train-curve-to'),custom=el('train-curve-custom');
    const a=r.kind==='custom'?r.start:r.kind==='recent'?Math.max(first,last-r.steps):first,b=r.kind==='custom'?r.end:last;
    for(const btn of el('train-curve-ranges').querySelectorAll('[data-curve-range]')){
      const key=r.kind==='recent'?String(r.steps):r.kind;
      btn.setAttribute('aria-pressed',String(btn.dataset.curveRange===key));
    }
    custom.hidden=r.kind!=='custom';
    const signature=JSON.stringify([curveViewportScope,r.kind,a,b]);
    if(custom._signature!==signature){
      if(!custom.contains(document.activeElement)||r.kind!=='custom'){from.value=a??'';to.value=b??'';custom._signature=signature;}
    }
    el('train-curve-axis').setAttribute('aria-pressed',String(curveAxis==='local'));
    el('train-curve-axis').textContent=curveAxis==='local'?'纵轴自适应':'纵轴从 0 开始';
    el('train-curve-window').textContent=Number.isFinite(a)&&Number.isFinite(b)?'Step '+Math.round(a).toLocaleString()+'–'+Math.round(b).toLocaleString():'暂无步数记录';
  }
  function drawCurve() {
    if (!detail) return;
    const mode = el('train-curve-mode').value, chart = el('train-chart');
    const allPoints = (mode === 'epochs' ? (detail.epochs||[]).filter(e => e.complete||detail.curve_metadata?.include_partial_epochs).map(e => [e.last,e.loss,e.steps]) :
      mode === 'steps' ? (detail.loss_series || []) : (detail.curve||[])).filter(p => Number.isFinite(p[0]) && Number.isFinite(p[1])).sort((a,b)=>a[0]-b[0]);
    const scope=JSON.stringify([dashboardBenchmark,trainingDevice,chosen?.run,chosen?.arm]);
    if(curveDrag&&scope===curveViewportScope)return;
    if(scope!==curveViewportScope){curveViewportScope=scope;curveViewportRange={kind:'all'};el('train-curve-range-error').textContent='';el('train-curve-custom')._signature=null;}
    updateCurveRangeUI(allPoints[0]?.[0],allPoints.at(-1)?.[0]);
    const weight = Number(el('train-curve-smoothing').value), showRaw = el('train-curve-raw').checked;
    const sourceLabel = {steps:detail.curve_metadata?.steps_label || '逐步 Loss',
      blocks:detail.curve_metadata?.blocks_label || '50 步加权均值',epochs:detail.curve_metadata?.epochs_curve_label||'完整 Epoch 加权均值'}[mode];
    const signature=JSON.stringify([scope,mode,weight,showRaw,sourceLabel,curveViewportRange,curveAxis,allPoints]);
    if(chart._curveSignature===signature)return;
    chart._curveSignature=signature;
    el('train-curve-smoothing-value').textContent = weight.toFixed(2);
    el('train-curve-source-label').textContent = sourceLabel;
    el('train-curve-trend-label').textContent = weight ? 'EMA 平滑趋势' : sourceLabel + ' · 未平滑';
    el('train-curve-raw-key').hidden = !showRaw || weight === 0;
    el('train-curve-readout').textContent = '悬停查看具体数值；平滑仅影响显示。';
    chart.onpointermove=chart.onpointerleave=chart.onpointerdown=chart.onpointerup=chart.onpointercancel=null;
    curveDrag=null;
    const viewport=trainingCurveViewport(allPoints,weight,curveViewportRange,showRaw,curveAxis);
    if(!viewport?.raw.length){chart.innerHTML='<text x="450" y="135" text-anchor="middle" fill="#8492a5">当前区间暂无 Loss 记录</text>';el('train-curve-readout').textContent='请选择有记录的步数区间。';return;}
    const {raw:points,smooth:trend,low,high,x0,x1}=viewport;
    const x=value=>85+(value-x0)/(x1-x0)*780,y=value=>250-(value-low)/(high-low)*225;
    const tick=value=>{
      const spacing=(high-low)/4;
      const digits=Math.max(4,Math.min(12,Math.ceil(-Math.log10(spacing))+1));
      return Math.abs(value)>=1e5||Math.abs(value)>0&&Math.abs(value)<1e-7?value.toExponential(3):value.toFixed(digits);
    };
    let svg = '';
    for (let i=0;i<=4;i++) {
      const value=low+(high-low)*i/4,yy=y(value),step=x0+(x1-x0)*i/4,xx=x(step);
      svg += '<line x1="85" y1="' + yy + '" x2="865" y2="' + yy + '" stroke="#dbe2e8"/>' +
        '<text x="76" y="' + (yy+4) + '" text-anchor="end" font-size="12" fill="#667">'  + tick(value) + '</text>' +
        '<text x="' + xx + '" y="274" text-anchor="middle" font-size="12" fill="#667">'  + Math.round(step).toLocaleString() + '</text>';
    }
    const color = chosen?.arm === 'baseline' ? '#6386b5' : '#9674a6';
    el('train-curve-legend').style.setProperty('--curve-color', color);
    const line = (values, raw) => '<polyline data-loss-series="' + (raw ? 'raw' : 'trend') + '" fill="none" stroke="' + color +
      '" stroke-opacity="' + (raw ? '.22' : '1') + '" stroke-width="' + (raw ? '1' : '2') +
      '" stroke-linejoin="round" stroke-linecap="round" points="' + plotTrainingCurve(values).map(p => x(p[0]).toFixed(2)+','+y(p[1]).toFixed(2)).join(' ') + '"/>';
    if (showRaw && weight > 0) svg += line(points, true);
    svg += line(trend, false);
    if (points.length === 1) svg += '<circle cx="' + x(points[0][0]) + '" cy="' + y(trend[0][1]) + '" r="3" fill="' + color + '"/>';
    svg += '<g id="train-curve-cursor" visibility="hidden" pointer-events="none"><line y1="25" y2="250" stroke="#8190a2" stroke-dasharray="3 4"/><circle r="4" fill="' + color + '" stroke="white" stroke-width="2"/></g>';
    svg+='<rect id="train-curve-selection" x="85" y="25" width="0" height="225" fill="#7999c2" fill-opacity=".16" stroke="#7999c2" visibility="hidden" pointer-events="none"/>';
    chart.innerHTML = svg;
    const cursor = el('train-curve-cursor'),selection=el('train-curve-selection');
    const curveNumber=v=>Number(v).toPrecision(7);
    const readout = index => '优化步 ' + points[index][0] + ' · ' + sourceLabel + ' ' + curveNumber(points[index][1]) +
      (weight ? ' · EMA ' + curveNumber(trend[index][1]) : '') + (mode !== 'steps' && Number.isFinite(points[index][2]) ? ' · ' + points[index][2] + ' 步统计' : '');
    el('train-curve-readout').textContent = readout(points.length-1) + ' · 平滑仅影响显示';
    function curvePointer(event){
      const matrix=chart.getScreenCTM();if(!matrix)return null;
      const position=chart.createSVGPoint();position.x=event.clientX;position.y=event.clientY;
      return position.matrixTransform(matrix.inverse());
    }
    const stepAt=px=>x0+(Math.max(85,Math.min(865,px))-85)/780*(x1-x0);
    chart.onpointerdown=event=>{
      if(event.pointerType==='touch'||event.button!==0)return;
      const p=curvePointer(event);if(!p||p.x<85||p.x>865||p.y<25||p.y>250)return;
      curveDrag={id:event.pointerId,x:p.x};chart.setPointerCapture(event.pointerId);selection.setAttribute('x',p.x);selection.setAttribute('width',0);selection.setAttribute('visibility','visible');
    };
    chart.onpointerup=event=>{
      if(!curveDrag||curveDrag.id!==event.pointerId)return;
      const start=curveDrag.x,p=curvePointer(event);curveDrag=null;selection.setAttribute('visibility','hidden');
      if(chart.hasPointerCapture(event.pointerId))chart.releasePointerCapture(event.pointerId);
      if(!p||Math.abs(p.x-start)<10){drawCurve();return;}
      const a=Math.ceil(Math.min(stepAt(start),stepAt(p.x))),b=Math.floor(Math.max(stepAt(start),stepAt(p.x)));
      if(b>a)setCurveRange({kind:'custom',start:a,end:b});else drawCurve();
    };
    chart.onpointercancel=()=>{curveDrag=null;selection.setAttribute('visibility','hidden');drawCurve();};
    chart.onpointermove = event => {
      const p=curvePointer(event);if(!p)return;
      const px=Math.max(85,Math.min(865,p.x)),step=stepAt(px);
      if(curveDrag){selection.setAttribute('x',Math.min(curveDrag.x,px));selection.setAttribute('width',Math.abs(curveDrag.x-px));return;}
      let left = 0, right = points.length-1;
      while (left < right) { const middle = Math.floor((left+right)/2); if (points[middle][0] < step) left = middle+1; else right = middle; }
      const index = left > 0 && Math.abs(points[left-1][0]-step) < Math.abs(points[left][0]-step) ? left-1 : left;
      const xx = x(points[index][0]);
      cursor.setAttribute('visibility','visible');
      const marker = cursor.querySelector('circle'), guide = cursor.querySelector('line');
      guide.setAttribute('x1',xx); guide.setAttribute('x2',xx);
      marker.setAttribute('cx',xx); marker.setAttribute('cy',y(trend[index][1]));
      el('train-curve-readout').textContent = readout(index);
    };
    chart.onpointerleave = () => { cursor.setAttribute('visibility','hidden'); el('train-curve-readout').textContent = readout(points.length-1) + ' · 平滑仅影响显示'; };
  }
  function parameterList(rows) {
    return '<dl class="train-param-list">' + rows.map(([label,value,path]) => {
      const missing = value == null || value === '';
      const classes = [path ? 'train-parameter-path' : '', missing ? 'train-missing' : ''].filter(Boolean).join(' ');
      return '<div' + (path ? ' class="train-path-row"' : '') + '><dt>' + esc(label) +
        '</dt><dd class="' + classes + '">' + esc(missing ? '未记录' : value) + '</dd></div>';
    }).join('') + '</dl>';
  }
  function parameterGroups(groups) {
    return groups.map(([title,rows]) =>
      '<div class="train-param-group"><h3>' + esc(title) + '</h3>' + parameterList(rows) + '</div>').join('');
  }
  function renderRecordedParameters(job) {
    const p = detail.training_parameters?.values || {};
    const flag = value => value == null ? null : value ? '开启' : '关闭';
    const steps = value => value == null ? null : value + ' 步';
    const tuningModes = {action_full:'动作头 / 记忆全参数微调',full:'全模型微调',lora:'LoRA 微调',custom:'自定义组件冻结'};
    el('train-recorded-params').innerHTML = parameterGroups([
      ['训练设置', [
        [p.scheduler_steps!=null?'实际训练预算':'训练总步数',steps(p.steps)],...(p.scheduler_steps!=null?[['学习率调度周期',steps(p.scheduler_steps)]]:[]),['学习率',p.learning_rate],['调度器',p.scheduler],['Warmup比例',p.warmup_ratio],['训练 GPU',p.gpus],
        ['梯度累积',p.accumulation??p.gradient_accumulation_steps],['有效Batch',p.global_decisions],['父checkpoint',p.parent_checkpoint?.checkpoint,true],['父累计步数',p.parent_cumulative_step],
        ['全局 Batch',p.global_windows_per_step == null ? null : p.global_windows_per_step + ' 窗口 / 优化步' +
          (p.global_decisions_max == null ? '' : '（最多 '+p.global_decisions_max+' 决策）')],
        ['Microbatch / GPU',p.microbatch == null ? null : p.microbatch + ' 决策 / 次前向'],
        ['微调方式',tuningModes[p.fine_tuning_mode] || p.fine_tuning_mode],['随机种子',p.seed],
        ...(p.stop_after_step ? [['保存后停止点',steps(p.stop_after_step)]] : [])]],
      ['数据与验证', [
        ['训练任务',p.tasks?.map(task => 'Task ' + task).join(' / ')],
        ['训练 Episode',p.train_episodes],['验证 Episode',p.validation_episodes],['独立验证',flag(p.validation_enabled)],
        ['样本读取顺序',detail.config?.request?.sampling_mode==='global_random'?'全量锚点随机':p.observation_stride!=null?'原生随机分片':null],['观测间隔（Stride）',p.observation_stride],['采样起始相位',p.sampling_phase],
        ['原始训练帧数',p.raw_frames],['Stride1有效观测',p.stride1_anchors],['有效观测锚点',p.effective_anchors],
        ['累计决策样本',p.consumed_decisions],['采样等效Epoch',p.sampling_equivalent_epoch],
        ...(p.validation_enabled ? [['验证 GPU',p.validation_gpu],['验证间隔',steps(p.validation_interval)]] : []),
        ...(p.checkpoint_policy?.mode==='steps'?[['累计保存步数',p.checkpoint_policy.steps.join('、')]]:[['保存间隔',steps(p.checkpoint_interval)]]),['数据集路径',p.dataset,true]]]
    ]);
    const components = {llm:'LLM',vision:'视觉编码器',vision_projector:'视觉投影',action_dit:'动作 DiT',
      action_projector:'状态 / 动作投影',action_vlln:'动作输入 LayerNorm',memory:'记忆模块'};
    el('train-advanced-recorded-params').innerHTML = parameterGroups([
      ['优化器与训练策略', [
        ['Weight decay',p.weight_decay],['AdamW epsilon',p.optimizer_eps],['梯度裁剪',p.max_grad_norm],['归一化',p.normalization],
        ['梯度检查点',flag(p.gradient_checkpointing)],['图像增强',flag(p.image_augmentation)],
        ['自动早停',p.disable_early_stopping == null ? null : flag(!p.disable_early_stopping)],['训练协议',p.training_protocol]]],
      ['组件冻结', [
        ...Object.entries(components).filter(([key]) => key !== 'memory' || chosen.arm === 'memory_v1')
          .map(([key,label]) => {
            const actual=detail.runtime?.components?.[key];
            if(actual)return [label,actual.trainable+' / '+actual.total+' 可训练参数'];
            const map={llm:'tune_llm',vision:'tune_visual',vision_projector:'tune_visual',action_dit:'tune_diffusion_model',action_projector:'tune_projector',action_vlln:'tune_vlln'};
            if(p.native_tuning&&map[key])return [label,key==='llm'&&p.native_tuning.tune_top_llm_layers?'最后 '+p.native_tuning.tune_top_llm_layers+' 层':p.native_tuning[map[key]]?'训练':'冻结'];
            return [label,p['freeze_'+key] == null ? null : p['freeze_'+key] ? '冻结' : '训练'];
          }),
        ['冻结 Eagle',flag(p.frozen_eagle)],
        ['LLM 最后 N 层',p.llm_last_n_layers === 0 ? '全部所选层' : p.llm_last_n_layers]]],
      ...(p.fine_tuning_mode === 'lora' ? [['LoRA', [
        ['目标组件',p.lora_targets],['Rank',p.lora_rank],['Alpha',p.lora_alpha],['Dropout',p.lora_dropout]]]] : []),
      ...(chosen.arm === 'memory_v1' ? [['记忆模块', [
        ['记忆容量',p.memory_length],['记忆接入',p.memory_conditioning],['Residual readout',p.memory_residual_readout],
        ['认知检索归一化',p.memory_cognitive_qk_norm],['认知矩阵投影',flag(p.memory_cognitive_residual_projection)],
        ['认知残差范围',p.memory_cognitive_residual_scope]]]] : [])
    ]);
    const origin = detail.initial_weights || {};
    el('train-initial-weight-label').textContent = origin.label || '未记录';
    el('train-initial-weight-path').textContent = origin.checkpoint || '未记录';
    el('train-initial-weight-mode').textContent = origin.mode === 'resume' ?
      '从第 ' + origin.resume_step + ' 步续训 · ' + (origin.optimizer_restored ? '已恢复优化器状态' : '等待确认优化器恢复') :
      origin.mode === 'fresh' ? '从初始权重启动 · 新建优化器' : '未记录';
    el('train-resume-weight-row').hidden = !origin.resume_checkpoint;
    el('train-resume-weight-path').textContent = origin.resume_checkpoint || '';
    const sources = [...new Set([...(detail.training_parameters?.sources || []),origin.source_file,origin.resume_record].filter(Boolean))];
    el('train-params-source').textContent = sources.length ? '记录来源\n' + sources.join('\n') : '暂无配置来源记录';
    const config = detail.config || {};
    el('train-raw-config').textContent = Object.keys(config).length ? JSON.stringify(config,null,2) : '暂无原始训练配置';

    const q = job?.queue;
    el('train-detail-info').innerHTML = parameterList([
      ['运行名',chosen.run],['训练 ID',job?.training_id || chosen.run],
      ['每步耗时',job?.last?.seconds == null ? null : fmt(job.last.seconds) + ' 秒'],
      ['梯度范数',job?.last?.gradient_norm == null ? null : fmt(job.last.gradient_norm)],
      ['源码哈希',job?.source_digest],['输出目录',job?.output,true],['源码快照',job?.source,true],
      ...(q ? [
        ['队列',q.name + ' · ' + stateName(q.status)],
        ...(q.dependencies?.length ? [['前序作业',q.dependencies.map(d => 'Task ' + d.task + ' · ' + d.arm +
          ' · ' + d.step + ' 步 · ' + (d.complete ? '训练及验证完成' : '等待训练或最终验证')).join('\n')]] : []),
        ...(q.waiting_for_runs?.length ? [['等待前序训练',q.waiting_for_runs.join('\n')]] : []),
        ...(q.unexpected_pids?.length ? [['等待 GPU 进程退出',q.unexpected_pids.join('、')]] : []),
        ...(q.error ? [['队列错误',q.error]] : []),['队列状态文件',q.path,true]] : [])
    ]);
  }
  function runLogText() {
    return (logSource === 'validation' ? detail?.validation_log_tail : detail?.log_tail) || '';
  }
  function updateLogStatus(){
    const log=el('train-log'),content=runLogText();
    const following=log.scrollHeight-log.clientHeight-log.scrollTop<=24;
    const lines=content?content.trimEnd().split(/\r?\n/).length:0;
    el('train-log-status').textContent=content?lines.toLocaleString()+' 行 · '+(following?'跟随最新':'已暂停跟随'):'无日志记录';
    el('train-log-latest').disabled=!content;
  }
  function renderRunLog(jumpToEnd = false) {
    const validation=logSource==='validation',log=el('train-log'),content=runLogText(),scrollTop=log.scrollTop;
    const follow=jumpToEnd||!log.textContent||log.scrollHeight-log.clientHeight-scrollTop<=24;
    log.hidden=!content;el('train-log-empty').hidden=!!content;
    if(content){
      if(log.textContent!==content)log.textContent=content;
      log.scrollTop=follow?log.scrollHeight:scrollTop;
    }else{
      log.textContent='';
      const disabled=validation&&currentJob()?.validation_enabled===false;
      el('train-log-empty-title').textContent=disabled?'本次训练未启用独立验证':validation?'暂无验证日志':'暂无训练日志';
      el('train-log-empty-hint').textContent=disabled?'可在训练参数中查看验证配置':'有新的日志记录时会自动更新';
    }
    log.dataset.wrap=String(logWrap);
    log.setAttribute('aria-label',validation?'验证日志':'训练日志');
    for(const source of ['training','validation'])el('train-log-source-'+source).setAttribute('aria-pressed',String(source===logSource));
    el('train-log-wrap').setAttribute('aria-pressed',String(logWrap));
    el('train-log-wrap').disabled=!content;
    el('train-log-copy').disabled=!content;
    updateLogStatus();
  }
  function selectLogSource(source) {
    logSource = source;
    el('train-log-feedback').textContent = '';
    renderRunLog(true);
  }
  let lastDetailPoll=null, detailReadGeneration=0;
  async function loadDetail({automatic=false}={}) {
    if (!chosen) return;
    const requested = chosen;
    const snapshot=currentJob(),group=currentTrainingGroup(),key=JSON.stringify([dashboardBenchmark,trainingDevice,requested.run,requested.arm,group?.executions||[snapshot]]);
    const index=()=>jobs.findIndex(j=>j.run===requested.run&&j.arm===requested.arm);
    // Restore detail-only capabilities when a lightweight list snapshot replaces
    // the selected row. Never reuse them for a changed or active job.
    if(automatic&&snapshot&&!(group?.executions||[]).some(j=>liveStates.has(j.status))&&['complete','completed','failed','paused','cancelled','stopped','interrupted'].includes(snapshot.status)&&lastDetailPoll?.key===key&&Date.now()-lastDetailPoll.at<60000&&detail&&el('train-detail-loading').hidden&&!el('train-header-actions').hidden){
      const i=index();if(i>=0)jobs[i]=lastDetailPoll.job;return;
    }
    const generation=++detailReadGeneration;
    let result;
    try{result=await api('detail?run='+encodeURIComponent(requested.run)+'&arm='+encodeURIComponent(requested.arm),undefined,{forceDetail:!automatic});}
    catch(error){
      if(chosen===requested&&generation===detailReadGeneration){lastDetailPoll=null;el('train-header-actions').hidden=true;el('train-use-checkpoint').disabled=true;el('train-checkpoint-table').querySelectorAll('[data-ck-eval]').forEach(b=>b.disabled=true);}
      throw error;
    }
    if(chosen!==requested||generation!==detailReadGeneration)return;
    const own=adapter().detail(result),i=index();if(i>=0)jobs[i]=adapter().job(result.job,result);
    let combined=own;
    if(is2026()&&group?.executions.length>1){
      const others=group.executions.filter(x=>x.run!==requested.run||x.arm!==requested.arm);
      const settled=await Promise.allSettled(others.map(async job=>({job,data:adapter().detail(await api('detail?run='+encodeURIComponent(job.run)+'&arm='+encodeURIComponent(job.arm)))})));
      if(chosen!==requested||generation!==detailReadGeneration)return;
      try{combined=mergePhaseDetails(own,[{job:snapshot,data:own},...settled.filter(x=>x.status==='fulfilled').map(x=>x.value)]);}
      catch(error){combined={...own,checkpoint_group_error:error.message};}
      if(settled.some(x=>x.status==='rejected'))combined={...combined,checkpoint_group_error:'部分阶段权重不可查；仅显示已读取权重。'};
    }
    detail=combined;renderTrainingPhases(currentTrainingGroup());
    drawDiagnosticCurve();
    const job = currentJob();
    const formal=currentTrainingGroup()?.parent||job;
    const notes = formal?.experiment_note ?? (formal?.notes || detail.notes || job?.notes || '');
    el('train-detail-notes').textContent = notes ? '实验备注：' + notes : '';
    el('train-detail-notes').hidden = !notes;
    renderRecordedParameters(job);
    el('train-detail-title').textContent = display().version(jobVersion(formal))+' · '+shortTrainingTitle(formal);
    el('train-detail-title').title = job?.name || chosen.run;
    el('train-detail-subtitle').textContent = (is2026()?'GR00T N1.7':'GR00T N1.6')+' '+methodLabel(jobMethod(job))+' · '+taskLabel(job);
    const tasks = jobTasks(job);
    el('train-detail-tasks').hidden = tasks.length < 2;
    el('train-detail-task-list').textContent = tasks.map(task=>'Task '+task).join(' / ');
    el('train-detail-gpu').textContent = deviceLabel()+' · GPU '+(job?.gpus??'—')+' · '+(({user:'用户',agent:'Agent'})[job?.initiator]||'来源未记录');
    el('train-detail-status').innerHTML = stateBadge(job?.status);
    el('train-runtime-note').hidden = !job || (!job.can_cancel&&job.status!=='failed'&&job.stop_after_step==null);
    el('train-runtime-text').textContent = job?.can_cancel ?
      (job.status === 'waiting_for_gpus' ? '等待所选设备 GPU 释放；可在任务控制中取消排队。' : '已加入训练队列，可在任务控制中查看或取消。') :
      job?.can_stop ? '训练中，可设置保存后停止点；已保存权重可直接用于推理评估。' :
      job?.status === 'failed' ? '训练异常退出，可查看运行日志排查。' : '可选择已保存的权重，继续进行推理评估。';
    el('train-runtime-controls').textContent = job?.can_cancel ? '管理排队 →' : job?.can_stop ? '权重 / 停止设置 →' :
      job?.status === 'failed' ? '查看运行日志 →' : '查看权重 →';
    const latestValidation=[...(detail.validation||[])].filter(v=>Number.isFinite(v.validation_loss)).sort((a,b)=>a.step-b.step).at(-1);
    const epoch=detail.epoch_progress;
    const epochValue=epoch?.current!=null?'第 '+epoch.current+' 轮':detail.epochs?.length?'第 '+detail.epochs.at(-1).epoch+' 轮':'未记录';
    const epochHint=epoch?.completed!=null?'已完成 '+epoch.completed+' 个完整 Epoch':'按实际数据遍历统计';
    const timing = detail.timing || {}, lastSeconds = timing.last_step_seconds ?? job?.last?.seconds;
    const trainingEnded = ['completed','complete'].includes(job?.status);
    const trainingPaused = job?.status==='paused';
    const trainingActive = ['training','running'].includes(job?.status);
    const etaValue = trainingEnded ? '已结束' : trainingPaused ? '已暂停' : trainingActive && Number.isFinite(timing.eta_seconds) && timing.eta_seconds > 0 ? timeSpan(timing.eta_seconds) : '—';
    const etaHint = trainingEnded ? '独立验证另计' : trainingPaused ? '恢复后按剩余预算估算' : trainingActive ? (etaValue==='—'?'等待计时记录':'按近期步耗时估算') : job?.status==='validating'?'验证中，暂不估算':'非训练中';
    const metrics = [['训练步数', (job?.step ?? '—') + ' / ' + (job?.max_steps ?? '—'), job?.scheduler_max_steps!=null&&job.scheduler_max_steps!==job.max_steps?'实际停止目标 · 调度 '+job.scheduler_max_steps+' 步':'优化器更新次数'],
      ['Epoch',epochValue,epochHint],
      ['训练 Loss', fmt(job?.last?.loss), job?.last?.loss_step!=null?'step '+job.last.loss_step+' · 日志记录值':'最近已记录的训练损失'],
      ['验证 Loss',latestValidation?fmt(latestValidation.validation_loss):'未验证',latestValidation?'checkpoint step '+latestValidation.step:'尚无有效验证结果'],
      ['累计训练耗时',timeSpan(timing.elapsed_seconds),timing.scope==='recorded_training_intervals'?'日志区间计时':'优化循环计时'],
      ['预计剩余时间',etaValue,etaHint],
      ['近期平均步耗时',Number.isFinite(timing.recent_mean_step_seconds)?timing.recent_mean_step_seconds.toFixed(2)+' s/步':'—','按近期训练记录统计']];
    const runtimeValues=[['训练吞吐',job?.last?.decisions_per_second_end_to_end,job?.last?.throughput_unit||'决策 / 秒'],['峰值显存',job?.last?.peak_allocated_gib,'GiB']].filter(([,v])=>Number.isFinite(v));
    el('train-extra-runtime-metrics').innerHTML=runtimeValues.map(([label,v,unit])=>'<div><label>'+esc(label)+'</label><strong>'+esc(fmt(v))+' '+esc(unit)+'</strong></div>').join('');
    el('train-extra-runtime-metrics').hidden=!runtimeValues.length;
    el('train-metrics').innerHTML = metrics.map(([label,value,hint]) => '<div class="metric"><label>' + label + '</label><strong>' + esc(value) + '</strong><small>' + esc(hint) + '</small></div>').join('');
    el('train-runtime-details').hidden=!runtimeValues.length&&![timing.elapsed_seconds,timing.recent_mean_step_seconds].some(Number.isFinite);
    el('train-runtime-summary').textContent=[Number.isFinite(timing.elapsed_seconds)?'已用 '+timeSpan(timing.elapsed_seconds):'',Number.isFinite(timing.recent_mean_step_seconds)?timing.recent_mean_step_seconds.toFixed(2)+' s/步':''].filter(Boolean).join(' · ');
    el('train-elapsed-note').textContent=timing.scope==='recorded_training_intervals'?'日志区间计时':'优化循环计时';
    el('train-elapsed').textContent = timeSpan(timing.elapsed_seconds);
    el('train-eta').textContent = etaValue;
    el('train-eta-note').textContent = trainingEnded ? '训练优化已结束；独立验证状态另计' : !trainingActive ? '非训练中，不估算剩余时间' :
      timing.eta_seconds == null ? '等待运行中的计时记录；不含排队时间' :
      '剩余 ' + timing.remaining_steps + ' 步 × 最近 ' + timing.recent_samples + ' 步均值；' +
        (timing.scope === 'recorded_training_intervals' ? '按日志区间估算，包含区间内保存和验证耗时' : '不含保存和验证');
    el('train-step-time').textContent = timing.recent_mean_step_seconds == null ? '—' : timing.recent_mean_step_seconds.toFixed(2) + ' s / 步';
    el('train-step-time-note').textContent = lastSeconds == null ? '等待计时记录' :
      (timing.scope === 'recorded_training_intervals' ? '最近记录区间平均每步 ' : '最近一步 ') +
      Number(lastSeconds).toFixed(2) + ' s' + (timing.mean_step_seconds == null ? '' : ' · 全程平均 ' + timing.mean_step_seconds.toFixed(2) + ' s');
    const metadata=detail.curve_metadata||{},epochs=Array.isArray(detail.epochs)?detail.epochs:[],validationRows=Array.isArray(detail.validation)?detail.validation:[];
    const hasEpoch=metadata.has_epochs!==false&&epochs.length>0,hasValidation=validationRows.length>0;
    const mode=el('train-curve-mode'),epochOption=mode.querySelector('option[value="epochs"]'),blockOption=mode.querySelector('option[value="blocks"]');
    epochOption.disabled=!epochs.some(e=>e.complete||metadata.include_partial_epochs);epochOption.hidden=epochOption.disabled;
    epochOption.textContent=metadata.epochs_label||'完整 Epoch 平均';
    blockOption.disabled=metadata.blocks_label===metadata.steps_label&&!!metadata.steps_label;blockOption.hidden=blockOption.disabled;
    blockOption.textContent=metadata.blocks_label||'每 50 步平均';
    if(mode.selectedOptions[0]?.disabled)mode.value='steps';
    mode.querySelector('option[value="steps"]').textContent=metadata.steps_label||'逐步 Loss';
    el('train-epoch-details').hidden=!hasEpoch&&!hasValidation&&!detail.validation_capabilities?.available;
    el('train-epoch-count').textContent=[epoch?.completed!=null?'已完成 '+epoch.completed+' 轮':hasEpoch?'已记录 '+epochs.length+' 轮':'Epoch 未记录',hasValidation?validationRows.length+' 次验证':''].filter(Boolean).join(' · ');
    el('train-validation-info').hidden=!hasValidation;
    el('train-validation-info').textContent=hasValidation?(detail.validation_scope==='internal'?'独立验证集上的损失，越低越好。':detail.validation_scope==='fixed_heldout'?'固定预留集上的 Flow Matching MSE，越低越好；不是任务成功率。':'独立验证损失，越低越好。'):'';
    el('train-validation-value').textContent=latestValidation?fmt(latestValidation.validation_loss):'未验证';
    el('train-validation-summary').textContent=latestValidation?'对应 checkpoint step '+latestValidation.step+'；横轴为保存权重的训练步数，未验证步数不补值。':'尚无有效验证结果。验证在保存的权重上独立执行，不是每一步训练都会产生。';
    el('train-validation-table').innerHTML=hasValidation?'<table><thead><tr><th>权重训练步数</th><th>验证 Loss</th></tr></thead><tbody>'+validationRows.map(v=>'<tr><td>'+esc(v.step)+'</td><td>'+fmt(v.validation_loss)+'</td></tr>').join('')+'</tbody></table>':'';
    el('train-sampling-progress').hidden=!epoch&&!detail.sampling?.effective_anchors;
    if(el('train-epoch-method'))el('train-epoch-method').hidden=!epoch&&!detail.validation_capabilities?.available;
    if(el('train-fixed-validation-method'))el('train-fixed-validation-method').hidden=!detail.validation_capabilities?.available;
    el('train-sampling-progress').textContent=(epoch?epoch.definition+(epoch.reason?' '+epoch.reason:'')+(epoch.valid_samples!=null?' 有效训练样本 '+epoch.valid_samples+'，共 '+epoch.shards+' 个分片。':''):'')+
      (detail.sampling?.effective_anchors!=null?' Observation Stride '+(detail.config?.request?.observation_stride??1)+'；有效观测锚点 '+detail.sampling.effective_anchors+'；累计决策样本 '+(detail.sampling.consumed_decisions??'未记录')+'；采样等效Epoch '+(detail.sampling.sampling_equivalent_epoch==null?'未记录':detail.sampling.sampling_equivalent_epoch.toFixed(3))+'。':'');
    renderFixedValidation();
    const epochTable=el('train-epoch-table'),epochScope=JSON.stringify([dashboardBenchmark,trainingDevice,chosen.run,chosen.arm]);
    const sameEpochScope=epochTable._scope===epochScope;
    const expanded=new Map(sameEpochScope?[...epochTable.querySelectorAll('[data-validation-step]')].map(d=>[d.dataset.validationStep,d.open]):[]);
    let epochHTML=hasEpoch?'<h4>'+esc(metadata.epochs_label||'Epoch 统计')+'</h4><table><thead><tr><th>Epoch</th><th>记录覆盖步数</th><th>训练 Loss 均值</th></tr></thead><tbody>'+epochs.map(e=>'<tr><td>'+esc(e.epoch)+(e.complete?'':'（本轮未完成）')+'</td><td>'+esc(e.first)+'–'+esc(e.last)+'</td><td>'+fmt(e.loss)+'</td></tr>').join('')+'</tbody></table>':'';
    for(const v of validationRows.filter(v=>v.physical_action_error)){
      epochHTML+='<details data-validation-step="'+esc(v.step)+'"><summary>step '+esc(v.step)+' · '+esc(v.samples)+' 样本 / '+esc(v.episodes)+' Episode · 分组误差</summary><table><thead><tr><th>机构</th><th>Flow MSE</th><th>归一化动作 MAE</th><th>实际动作 MAE（各维原单位）</th></tr></thead><tbody>'+Object.entries(v.physical_action_error).map(([k,p])=>'<tr><td>'+esc(k)+'</td><td>'+fmt(v.flow_loss?.[k])+'</td><td>'+fmt(v.normalized_action_error?.[k]?.mae)+'</td><td>'+fmt(p.mae)+'</td></tr>').join('')+'</tbody></table></details>';
    }
    if(!sameEpochScope||epochTable._html!==epochHTML){
      epochTable.innerHTML=epochHTML;
      epochTable.querySelectorAll('[data-validation-step]').forEach(d=>{d.open=expanded.get(d.dataset.validationStep)===true;});
      epochTable._scope=epochScope;epochTable._html=epochHTML;
    }
    const valPoints=recordedDiagnostic('validation');el('train-val-series').hidden=el('train-val-series-note').hidden=!valPoints.length;
    if(valPoints.length)renderDiagnostic('validation','train-val-series','train-val-series-note',true);
    el('train-checkpoint-group-warning').textContent=detail.checkpoint_group_error||'';
    const previous = el('train-saved-checkpoint').value;
    const savedSelect=el('train-saved-checkpoint');
    const savedHTML=(detail.checkpoints || []).map(p => '<option value="' + esc(p.path) + '">step ' + p.step + esc(p.execution_run&&display().continuationIdentity(jobs.find(x=>x.run===p.execution_run))?' · 追加阶段':'') + esc(checkpointNotes.brief(trainingDevice,p.path)) + '</option>').join('') || '<option value="">暂无已保存权重</option>';
    if(savedSelect._optionHTML!==savedHTML){savedSelect.innerHTML=savedHTML;savedSelect._optionHTML=savedHTML;if([...savedSelect.options].some(o => o.value === previous))savedSelect.value=previous;}
    updateCheckpointPath();
    updateCheckpointCapability();
    el('train-use-checkpoint').title = is2026()?'使用 N1.7 原生协议评估此精确 checkpoint':'在该训练设备上加载权重，进入推理评估';
    el('train-stop').disabled = !job?.can_stop;
    el('train-stop-panel').hidden = !job?.can_stop || job?.stop_step_editable === false;
    el('train-cancel-panel').hidden = !job?.can_cancel;
    const cancelLabel = job?.status === 'waiting_for_gpus' ? '取消 GPU 等待及本组排队' : '取消本组排队';
    el('train-cancel-title').textContent = cancelLabel;
    el('train-cancel').textContent = cancelLabel;
    el('train-cancel').disabled = !job?.can_cancel;
    el('train-cancel-scope').textContent = '将一并撤销以下尚未开始的训练：\n' + (job?.queue?.affected_runs || []).join('\n');
    updateJobActions();
    drawCurve();
    el('train-detail-loading').hidden = true;
    el('train-monitor-body').hidden = false;
    el('train-header-actions').hidden = false;
    if (!el('train-pane-logs').hidden) renderRunLog();
    lastDetailPoll={key,job:currentJob(),at:Date.now()};
    void refreshEvaluationMatrix();
  }
  function updateCheckpointPath() {
    el('train-checkpoint-path').textContent = el('train-saved-checkpoint').value;
    const noteHost=el('train-saved-checkpoint-note'),noteKey=JSON.stringify([dashboardBenchmark,trainingDevice,el('train-saved-checkpoint').value]);
    if(noteHost._checkpointKey!==noteKey||!noteHost.hasChildNodes()){
      checkpointNotes.bind('train-saved-checkpoint-note',trainingDevice,el('train-saved-checkpoint').value);noteHost._checkpointKey=noteKey;
    }
    el('train-checkpoint-delete').disabled = !canDeleteSelectedCheckpoint() || jobActionBusy || !el('train-saved-checkpoint').value;
    updateCheckpointCapability();renderCheckpointTable();
  }
  function checkpointEvaluable(point){
    return !!point?.path&&(!is2026()||(!!point.sha&&Array.isArray(point.tasks)&&point.tasks.every(Number.isInteger)));
  }
  function updateCheckpointCapability(){
    const point=detail?.checkpoints?.find(p=>p.path===el('train-saved-checkpoint').value);
    el('train-use-checkpoint').disabled=!!jobSnapshots.get(trainingDevice)?.error||!checkpointEvaluable(point);
  }
  function renderCheckpointTable(){
    const points=[...(detail?.checkpoints||[])].sort((a,b)=>Number(b.step)-Number(a.step));
    const selected=el('train-saved-checkpoint').value;
    el('train-checkpoint-count').textContent=points.length+' 个';
    el('train-checkpoint-table').innerHTML=points.length?'<table><thead><tr><th>Checkpoint</th><th>训练步数</th><th>状态</th><th>操作</th></tr></thead><tbody>'+
      points.map((p,i)=>'<tr'+(p.path===selected?' class="selected"':'')+'><td>'+esc(p.step!=null?'checkpoint-'+p.step:String(p.path).split('/').filter(Boolean).pop()||p.path)+'</td><td>'+esc(p.step??'—')+'</td><td>'+(i===0?'最新':'已保存')+'</td><td><div class="train-ck-actions"><button type="button" data-ck-eval="'+i+'"'+(checkpointEvaluable(p)?'':' disabled title="缺少评估所需的完整 checkpoint 身份或任务映射"')+'>启动评估 →</button><button type="button" data-ck-detail="'+i+'">详情</button></div></td></tr>').join('')+'</tbody></table>':'<p class="empty">暂无已保存权重</p>';
    const select=i=>{el('train-saved-checkpoint').value=points[i].path;updateCheckpointPath();updateJobActions();};
    el('train-checkpoint-table').querySelectorAll('[data-ck-detail]').forEach(b=>b.onclick=()=>{
      const i=Number(b.dataset.ckDetail),p=points[i];select(i);
      el('train-checkpoint-detail-meta').textContent=['训练步数：'+(p.step??'未记录'),'执行阶段：'+(p.execution_run||chosen?.run||'未记录'),'权重路径：'+p.path,'SHA256：'+(p.sha||'未记录'),'任务：'+(Array.isArray(p.tasks)?p.tasks.join(', '):'未记录'),'语言模式：'+(p.language_mode||'未记录')].join('\n');
      el('train-checkpoint-detail-dialog').showModal();
    });
    el('train-checkpoint-table').querySelectorAll('[data-ck-eval]').forEach(b=>b.onclick=async()=>{
      const i=Number(b.dataset.ckEval),point=points[i],target=chosen,device=trainingDevice;select(i);
      if(await confirmTrainingAction('交接推理评估',currentJob()?.run+' · checkpoint-'+point.step+'\n'+deviceLabel()+'\n进入推理评估配置，不直接启动评估。','进入评估配置')&&chosen===target&&device===trainingDevice&&detail?.checkpoints?.some(p=>p.path===point.path&&checkpointEvaluable(p))){el('train-saved-checkpoint').value=point.path;updateCheckpointPath();el('train-use-checkpoint').click();}
    });
  }
  window.addEventListener('checkpoint-notes-updated',()=>{
    if (!mounted) return;
    for(const option of el('train-saved-checkpoint').options){
      option.dataset.baseLabel ||= option.textContent.split(' · 备注：')[0];
      option.textContent=option.dataset.baseLabel+checkpointNotes.brief(trainingDevice,option.value);
    }
  });
  let refreshIsAutomatic=false,explicitRefreshPending=null;
  function refresh({automatic=false}={}){
    if(refreshPromise){
      if(automatic||!refreshIsAutomatic)return refreshPromise;
      if(!explicitRefreshPending)explicitRefreshPending=refreshPromise.then(()=>refresh({automatic:false})).finally(()=>{explicitRefreshPending=null;});
      return explicitRefreshPending;
    }
    refreshIsAutomatic=automatic;
    refreshPromise=refreshImpl(automatic).finally(()=>{refreshPromise=null;});
    return refreshPromise;
  }
  async function refreshImpl(automatic=false) {
    refreshing = true;
    try {
      const devices=[...jobDevices],scope=dashboardBenchmark;
      const source=adapter();
      const settled=await Promise.allSettled(devices.map(async device=>{
        const response=await fetch(source.api('jobs',device),{cache:'no-store',signal:AbortSignal.timeout(30000)}),data=await response.json();
        if(!response.ok||!Array.isArray(data.jobs))throw Error(data.error||'记录不可查');
        const rows=source.jobs(data.jobs),summaries=await Promise.allSettled(rows.map(async raw=>{
          // Native job snapshots already include step, state, GPU and parameter summary.
          // Load full metrics/checkpoints only for the selected detail panel.
          if(scope==='b1k2026'||!source.summaryDetails?.(raw))return source.job(raw);
          const job=source.job(raw),url=source.api('detail?'+new URLSearchParams({run:job.run,arm:job.arm||'baseline'}),device);
          const detail=await readTrainingDetail(url);
          return source.job(raw,detail);
        }));
        return {...data,jobs:summaries.map((r,i)=>r.status==='fulfilled'?r.value:{...source.job(rows[i]),summary_error:String(r.reason)})};
      }));
      if(scope!==dashboardBenchmark)return;
      settled.forEach((r,i)=>jobSnapshots.set(devices[i],r.status==='fulfilled'?r.value:{jobs:[],error:String(r.reason)}));
      renderOverview();
      let result=jobSnapshots.get(trainingDevice);
      if(!result?.error){
        jobs=(result?.jobs||[]).filter(job=>is2026()||job.status!=='cancelled');
        syncStatus(result?.sync??options?.sync);
        if(chosen&&!currentJob()){chosen=null;detail=null;if(view==='detail')selectView('overview');}
      }
      if(view==='overview'&&!switchingDevice){
        const all=allTrainingRows();
        const entry=all.find(({job})=>liveStates.has(job.status)&&!queueStates.has(job.status))||all.find(({job})=>queueStates.has(job.status))||all[0];
        if(entry){
          if(trainingDevice!==entry.device){trainingDevice=entry.device;el('train-device').value=entry.device;el('train-device-label').textContent=deviceLabel();options=null;lastOptionsAt=0;}
          result=jobSnapshots.get(trainingDevice);jobs=(result?.jobs||[]).filter(job=>is2026()||job.status!=='cancelled');
          chosen={run:entry.job.run,arm:entry.job.arm};showDetailLoading();selectView('detail');selectDetailTab(is2026()?'matrix':'curve');
        }
      }
      if (view === 'new' && !busy && !(el('train-form').contains(document.activeElement)&&document.activeElement.matches('input,select,textarea')) && Date.now() - lastOptionsAt > 30000 && !result?.error) await loadOptions();
      renderJobs();
      if (view === 'detail' && !result?.error) await loadDetail({automatic});
      else if(result?.error&&view==='detail'){el('train-header-actions').hidden=true;el('train-use-checkpoint').disabled=true;el('train-checkpoint-table').querySelectorAll('[data-ck-eval]').forEach(b=>b.disabled=true);message(deviceLabel()+' 不可查；当前详情为上次记录。',true);}
    } catch (error) { reportError(error); }
    finally { refreshing = false; }
  }
  async function synchronize(payload) {
    el('train-sync-once').disabled = el('train-autosync').disabled = true;
    try { options.sync=await api('sync',payload);syncStatus(options.sync); }
    catch(error) { reportError(error); }
    finally { syncStatus(options?.sync); }
  }
  function bind() {
    // Keep the existing HTML and local workbench layout compatible.
    const autoPanel=el('train-auto-evaluation-panel');
    const autoScope=el('train-auto-evaluation-scope');
    autoScope.value='stage';
    autoScope.querySelector('option[value="stage"]').textContent='指定阶段（推荐：控制与视觉对照）';
    autoScope.querySelector('option[value="training"]').textContent='匹配训练数据范围';
    el('train-auto-evaluation-enable').checked=false;
    const choices=document.createElement('div');choices.id='train-auto-checkpoint-choices';choices.className='train-wide';
    el('train-auto-stage-selector').before(choices);
    function autoCheckbox(id, labelText, checked){
      const label=document.createElement('label');label.className='train-check';
      const input=document.createElement('input');input.type='checkbox';input.id=id;input.checked=checked;
      label.append(input,' '+labelText);autoPanel.insertBefore(label,el('train-auto-evaluation-refresh'));return input;
    }
    autoCheckbox('train-auto-full-final','阶段评估之外，另评最终 Checkpoint 的完整任务（仅完整训练）',false);
    const oldDual=el('train-auto-evaluation-dual');
    if(oldDual){oldDual.id='train-auto-dual';oldDual.checked=true;}
    else autoCheckbox('train-auto-dual','仅双环境（显存不足时等待）',true);
    const autoHint=autoPanel.querySelector('.train-hint');
    if(autoHint)autoHint.textContent='多个阶段独立恢复，每个阶段各跑所填回合数。专项权重仅评对应阶段；完整任务独立归档。关闭开关不创建评估计划。';
    function addDiagnosticMode(id, anchor){
      const label=document.createElement('label');label.append('视觉诊断（独立于回合数） ');
      const select=document.createElement('select');select.id=id;
      select.add(new Option('仅视频（默认）','video'));
      select.add(new Option('视频 + L2/L3 视觉诊断','vision'));
      label.append(select);anchor.closest('label').after(label);
    }
    addDiagnosticMode('train-auto-diagnostic-mode',autoScope);
    const queueScope=el('train-queue-scope');
    addDiagnosticMode('train-queue-diagnostic-mode',queueScope);
    queueScope.value='stage';
    queueScope.querySelector('option[value="stage"]').textContent='指定阶段（推荐）';
    el('train-queue-dual').checked=true;
    for(const id of ['train-auto-evaluation-episodes','train-queue-episodes']){
      const input=el(id);const label=input.closest('label');
      input.value='4';input.defaultValue='4';
      const preset=document.createElement('label');preset.append('回合规格 ');
      const count=document.createElement('select');count.add(new Option('快速 · 4 回合','4'));count.add(new Option('正式对照 · 10 回合','10'));count.add(new Option('自定义','custom'));
      count.onchange=()=>{if(count.value!=='custom'){input.value=count.value;input.dispatchEvent(new Event('input',{bubbles:true}));}};
      input.addEventListener('input',()=>{count.value=['4','10'].includes(input.value)?input.value:'custom';});
      preset.append(count);label.before(preset);
      for(const node of label.childNodes)if(node.nodeType===3&&node.textContent.includes('回合数'))node.textContent='每个评估范围回合数';
    }
    const queuePanel=el('train-queue-attach');
    queuePanel.querySelector('summary').textContent='自动评估计划（追加 / 取消）';
    queuePanel.querySelector('.train-hint').textContent='仅评估指定保存点，不修改训练。修改未启动计划时先取消，再加入新范围；不会覆盖历史成绩。';
    el('train-source-scope').querySelectorAll('[data-train-source]').forEach(button=>button.onclick=()=>{trainingSource=button.dataset.trainSource;renderJobs();});
    el('train-form').querySelectorAll('[data-train-setup-step]').forEach(button => {
      button.onclick = () => {if(busy||switchingDevice)return;const next=Number(button.dataset.trainSetupStep);if(next>setupStep){for(let i=0;i<next;i++)if(!validateSetup(i))return;}showSetupStep(next,true);};
    });
    el('train-previous').onclick = () => showSetupStep(setupStep-1, true);
    el('train-next').onclick = () => { if (validateSetup(setupStep)) { message(''); showSetupStep(setupStep+1, true); } };
    showSetupStep(0);
    el('train-device').onchange = async () => {
      if(busy || jobActionBusy || switchingDevice){el('train-device').value=trainingDevice;return;}
      switchingDevice=true;el('train-device').disabled=true;
      saveTrainingDraft();resetTrainingScope();
      trainingDevice=el('train-device').value;
      options=null;jobs=[];chosen=null;detail=null;lastOptionsAt=0;
      el('train-dataset').innerHTML='';el('train-task-list').innerHTML='';el('train-task-selection').innerHTML='';
      el('train-checkpoint').value='';el('train-gpus').innerHTML='';
      el('train-jobs').innerHTML='<div class="empty">正在读取 '+esc(deviceLabel())+' 记录…</div>';
      el('train-checkpoint-choice').innerHTML='<option value="">正在读取设备权重…</option>';
      el('train-validation-enabled').disabled=trainingDevice!=='a100';
      el('train-validation-enabled').checked=trainingDevice==='a100';
      el('train-device-label').textContent=deviceLabel();
      el('train-device-hint').hidden=trainingDevice==='a100';
      el('train-device-hint').textContent='单卡训练 · 独立评估';
      selectView(view==='new'?'new':'overview');invalidatePlan();
      try{await refresh();const result=jobSnapshots.get(trainingDevice);if(result&&!result.error){jobs=result.jobs.filter(j=>is2026()||j.status!=='cancelled');renderJobs();}await loadOptions();}catch(error){
        if(error.name!=='DeviceChanged') message(deviceLabel()+' 不可查：'+error.message,true);
      }finally{switchingDevice=false;el('train-device').disabled=false;updateWizardGate();}
    };
    el('train-prepare-data').onclick = async () => {
      try {
        if(isLibero()){
          const payload={kind:'libero_dataset',suite:el('train-benchmark-suite').value,tasks:selectedDatasets().filter(d=>!d.ready).map(d=>d.task),gpu:selectedGPUs()[0]??0,notes:'准备所选 LIBERO 示教'};
          await api('preview',payload);await api('start',payload);
        }else for (const data of selectedDatasets().filter(d=>!d.ready && d.can_prepare)) data.preparation=await api('dataset',{task:data.task});
        renderTaskChoices();datasetHint();message('所选缺失数据已提交后台准备，完成后自动更新。');
      } catch(error) { reportError(error); }
    };
    el('train-new').onclick = async () => {
      if(busy||jobActionBusy||switchingDevice)return;
      researchScheme=null;
      const actSelected=options?.model_versions?.[el('train-version').value]?.backend==='act';
      if(view==='new'){showSetupStep(setupStep,true);return;}
      if(view==='detail'&&chosen)returnTrainingTarget={device:trainingDevice,run:chosen.run,arm:chosen.arm};
      if(is2026()&&!actSelected&&trainingDevice!=='a100'){el('train-device').value='a100';await el('train-device').onchange();}
      if(!options)try{await loadOptions();}catch(error){reportError(error);return;}
      if(is2026()&&!actSelected&&!options?.request_template){message('当前设备未登记可启动的训练配方。',true);return;}
      window.rememberWorkbenchTarget?.(null);invalidatePlan();selectView('new');showSetupStep(0,true);updateSummary();
    };
    el('train-return-detail').onclick=async()=>{
      const target=returnTrainingTarget;returnTrainingTarget=null;
      if(target){try{await window.trainingDashboard.selectRun(target);return;}catch(error){reportError(error);}}
      if(chosen&&currentJob()){showDetailLoading();selectView('detail');selectDetailTab(is2026()?'matrix':'curve');void loadDetail().catch(reportError);}else{selectView('overview');void refresh();}
    };
    el('train-checkpoint-detail-close').onclick=()=>el('train-checkpoint-detail-dialog').close();
    el('train-more-checkpoints').onclick=()=>{el('train-more-actions').open=false;selectDetailTab('controls');};
    el('train-more-identity').onclick=()=>{el('train-more-actions').open=false;const job=currentJob();if(job)void confirmTrainingAction('运行身份',[job.run,dashboardBenchmark,deviceLabel(),job.arm,job.output||'未记录输出路径'].join('\n'),'关闭');};
    el('train-checkpoint-choice').onchange = () => { updateCheckpointChoice(); invalidatePlan(); updateRecommendation(); };
    el('train-auto-recommend').onchange = () => { invalidatePlan(); updateRecommendation(); };
    el('train-version').onchange=()=>{
      const next=el('train-version').value,previous=activeDraftVersion;
      if(previous&&previous!==next)saveTrainingDraft(draftKey(previous),previous);
      activeDraftVersion=next;updateNativeMode();configureCapabilities(true);restoreDraft=true;restoreTrainingDraft();datasetHint();invalidatePlan();
    };
    el('train-diagnostic-metric').onchange=drawDiagnosticCurve;
    el('train-download-report').onclick=()=>{
      const report=detail?.analysis_report;
      if(!report?.text)return;
      const url=URL.createObjectURL(new Blob([report.text],{type:'text/markdown;charset=utf-8'}));
      const anchor=document.createElement('a');anchor.href=url;anchor.download=chosen.run+'__training_report.md';anchor.click();
      setTimeout(()=>URL.revokeObjectURL(url),1000);
    };
    el('train-download-evidence').onclick=async()=>{
      if(!chosen||(!is2026()&&!detail?.analysis_report))return;
      const id=chosen;
      const url='/api/training/evidence?device='+encodeURIComponent(trainingDevice)+'&run='+encodeURIComponent(id.run)+'&arm='+encodeURIComponent(id.arm)+(is2026()?'&benchmark=b1k2026':'');
      try{
        const response=await fetch(url,{cache:'no-store'});
        if(!response.ok)throw Error((await response.json()).error||'证据包生成失败');
        const blob=URL.createObjectURL(await response.blob()),a=document.createElement('a');
        a.href=blob;a.download=id.run+'__training_evidence.zip';a.click();setTimeout(()=>URL.revokeObjectURL(blob),1000);
      }catch(error){reportError(error);}
    };
    function fillNativeConfig(p) {
      const fields={'train-steps':p.steps,'train-lr':p.learning_rate,'train-microbatch':p.microbatch,
        'train-native-accum':p.accumulation,'train-native-scheduler':p.scheduler,'train-native-warmup':100*(p.warmup_ratio??.05),
        'train-native-wd':p.weight_decay,'train-native-clip':p.max_grad_norm??1,'train-native-normalization':p.normalization,
        'train-native-save':p.checkpoint_interval,'train-native-validation':p.validation_interval??1000};
      for(const [id,v] of Object.entries(fields))if(v!=null)el(id).value=v;
      const tuning=p.native_tuning||{tune_llm:false,tune_top_llm_layers:0,tune_visual:false,tune_projector:true,tune_diffusion_model:true,tune_vlln:true};
      for(const [k,v] of Object.entries({llm:tuning.tune_llm,vision:tuning.tune_visual,dit:tuning.tune_diffusion_model,projector:tuning.tune_projector,vlln:tuning.tune_vlln}))el('train-native-'+k).checked=!!v;
      el('train-native-top').value=tuning.tune_top_llm_layers||0;
      el('train-fine-tuning').value='custom';
    }
    async function copyNative(formal) {
      const p=detail?.config,job=currentJob();
      if(!p||!job)return;
      try{
        await loadOptions();
        if(!options.checkpoints.some(c=>c.path===p.checkpoint&&c.native_stage1))throw Error('原始初始化权重已不可用');
        el('train-version').value='V_2_1';updateNativeMode();
        el('train-checkpoint').value=p.checkpoint;renderCheckpointChoices();
        selectTasks(d=>d.task===40);fillNativeConfig(p);
        const id=job.run.match(/__test(\d+)__exp(\d+)__run(\d+)(?:__preflight(\d+))?/);
        if(id){el('train-test-id').value=Number(id[1]);el('train-experiment-id').value=Number(id[2]);}
        el('train-run-number').value=formal&&id?Number(id[3]):'';
        el('train-native-attempt').value=formal&&id?Number(id[4]):1;
        el('train-native-phase').value=formal?'formal':'preflight';
        el('train-notes').value=p.notes||'';
        for(const input of el('train-gpus').querySelectorAll('input'))input.checked=(p.gpus||[]).includes(Number(input.value));
        selectView('new');showSetupStep(formal?3:0,true);invalidatePlan();updateBatch();
        message(formal?'已复制预检配方；检查配置后提交正式训练，不能修改已通过的预检条件。':'已复制配方，请填写未使用的新run编号。');
      }catch(error){reportError(error);}
    }
    el('train-copy-config').onclick=()=>void copyNative(false);
    el('train-formal-from-preflight').onclick=()=>void copyNative(true);
    el('train-warm-start').onclick=async()=>{
      const parent=el('train-saved-checkpoint').value,job=currentJob(),p=detail?.config;
      if(!parent||!job)return;
      try {
        await loadOptions();
        if(!options.checkpoints.some(p=>p.path===parent&&p.native_stage1))throw Error('该权重未通过原生Stage1目录核查');
        el('train-version').value='V_2_1';updateNativeMode();
        el('train-checkpoint').value=parent;renderCheckpointChoices();
        selectTasks(d=>d.task===40);
        if(p)fillNativeConfig(p);
        const id=job.run.match(/__test(\d+)__exp(\d+)__run(\d+)/);
        if(id){el('train-test-id').value=Number(id[1]);el('train-experiment-id').value=Number(id[2]);}
        el('train-run-number').value='';
        el('train-native-phase').value='preflight';el('train-native-attempt').value='1';
        el('train-steps').value='6000';el('train-lr').value='0.00001';el('train-native-scheduler').value='constant';el('train-native-warmup').value='0';
        for(const input of el('train-gpus').querySelectorAll('input'))input.checked=(p?.gpus||[]).includes(Number(input.value));
        el('train-notes').value='从 '+job.run+' checkpoint 继续训练（新优化器）';
        selectView('new');showSetupStep(0,true);invalidatePlan();updateBatch();
        message('已继承选定权重；请填写未使用的新run编号，核对资源和参数后预检。');
      }catch(error){reportError(error);}
    };
    el('train-restore-recommendation').onclick = () => {
      el('train-auto-recommend').checked = true; invalidatePlan(); updateRecommendation();
    };
    for (const id of ['train-arm','train-fine-tuning','train-checkpoint']) el(id).onchange = () => {
      if (el('train-lora-fields')) el('train-lora-fields').hidden = el('train-fine-tuning').value !== 'lora';
      if (id === 'train-fine-tuning') {
        if(nativeMode())nativePreset(el(id).value);
        else el('train-tuning-details').open = ['lora','custom'].includes(el(id).value);
      }
      updateRecommendation();
    };
    el('train-select-ready').onclick = () => selectTasks(data=>data.ready);
    el('train-clear-tasks').onclick = () => selectTasks(()=>false);
    el('train-runtime-controls').onclick = () => {
      const tab = currentJob()?.status === 'failed' ? 'logs' : 'controls';
      selectDetailTab(tab);
      if (tab === 'logs') selectLogSource('training');
      el('train-tab-' + tab).focus();
    };
    for (const name of detailTabs) el('train-tab-' + name).onclick = () => selectDetailTab(name);
    el('train-detail-tabs').onkeydown = event => {
      const visibleTabs=detailTabs.filter(name=>!el('train-tab-'+name).hidden);
      const current = visibleTabs.findIndex(name => event.target === el('train-tab-' + name));
      if (current < 0) return;
      const last = visibleTabs.length - 1;
      const next = {Home:0,End:last,ArrowLeft:current === 0 ? last : current - 1,
        ArrowRight:current === last ? 0 : current + 1}[event.key];
      if (next == null) return;
      event.preventDefault();
      selectDetailTab(visibleTabs[next]);
      el('train-tab-' + visibleTabs[next]).focus();
    };
    for (const source of ['training','validation'])
      el('train-log-source-' + source).onclick = () => selectLogSource(source);
    el('train-log-latest').onclick = () => renderRunLog(true);
    el('train-log').onscroll=updateLogStatus;
    el('train-log-wrap').onclick=()=>{logWrap=!logWrap;renderRunLog(false);};
    el('train-log-copy').onclick = async () => {
      const feedback = el('train-log-feedback');
      try {
        await navigator.clipboard.writeText(runLogText());
        feedback.textContent = '已复制当前日志片段';
      } catch {
        feedback.textContent = '无法访问剪贴板，可选中文字手动复制';
      }
    };
    el('train-form').onsubmit = async event => {
      event.preventDefault();if(busy||!checkedTrainingKey||setupStep!==3)return;
      const key=checkedTrainingKey;
      if(await confirmTrainingAction('启动训练','确认提交当前已检查配置？')&&key===checkedTrainingKey)void submit(true);
    };
    el('train-check').onclick = () => void submit(false);
    el('train-queue-submit').onclick=()=>void attachQueue();
    el('train-queue-refresh').onclick=()=>void refreshAttachedQueue();
    el('train-queue-attach').ontoggle=()=>{if(el('train-queue-attach').open){el('train-queue-scope').onchange();void refreshAttachedQueue();}};
    el('train-queue-scope').onchange=()=>{
      if(!window.workbenchStageScope)return;
      if(!queueStages)queueStages=window.workbenchStageScope.create(el('train-queue-stages'),'eval',()=>{});
      if(el('train-queue-scope').value==='stage')void queueStages.setScope({task:40,device:'local'});else queueStages.dispose();
    };
    el('train-auto-evaluation-refresh').onclick=async()=>{
      const status=el('train-auto-evaluation-status');status.hidden=false;
      try{const r=await fetch('/api/training/auto-evaluation',{cache:'no-store'});const d=await r.json();if(!r.ok||!d.available)throw Error(d.error||'自动评估未初始化');
        status.textContent=(d.plans||[]).map(p=>p.run+' · '+(p.config.scope==='stage'?(p.config.stage_selection?.stage_ids||[]).join(' / '):p.config.scope==='full'?'完整任务':'训练范围')+' · '+p.config.episodes+' 回合\n'+Object.values(p.items).map(i=>'Step '+i.step+' · '+i.state+(i.message?' · '+i.message:'')).join('\n')).join('\n\n')||'暂无计划';
      }catch(e){status.textContent=e.message;}
    };
    el('train-form').oninput = event => {
      invalidatePlan();
      if(event.target.id==='train-observation-stride')void trainingStages?.preview();
      if(nativeMode()&&['train-native-llm','train-native-top','train-native-vision','train-native-dit','train-native-projector','train-native-vlln'].includes(event.target.id))el('train-fine-tuning').value='custom';
      if(n17Mode()&&event.target.id==='train-n17-lr-choice')el('train-lr').value=el('train-n17-lr-choice').value;
      if(n17Mode()&&event.target.id==='train-n17-reservation'){
        const reservation=n17Reservation();el('train-native-phase').querySelector('option[value="formal"]').disabled=!reservation;
        el('train-native-phase').value=reservation?'formal':'preflight';
        if(reservation){el('train-notes').value=reservation.request.notes||'';}
        else{el('train-sampling-order').value='native';el('train-notes').value=options.request_template.notes||'';}
        updateN17Controls({applyReservation:true});syncTrainingStages();
      }
      if(n17Mode()&&event.target.id==='train-native-phase'){updateN17Controls({applyReservation:true});syncTrainingStages();}
      if(n17Mode()&&event.target.id==='train-sampling-order')updateN17Controls();
      if(['train-auto-evaluation-enable','train-auto-evaluation-scope','train-native-phase'].includes(event.target.id))syncAutoStages();
      if(['train-steps','train-native-save','train-auto-evaluation-steps'].includes(event.target.id))renderAutoCheckpointChoices();
      if(n17Mode()&&event.target.id==='train-microbatch')updateN17Controls({adjustAccum:true});
      if (Object.values(recommendedFields).includes(event.target.id)) {
        el('train-auto-recommend').checked = false;
        updateRecommendation();
      }
      updateBatch();
    };
    el('train-form').addEventListener('invalid', event => {
      const section = event.target.closest('details');
      if (section) section.open = true;
    }, true);
    el('train-dataset').onchange = datasetHint;
    el('train-validation-enabled').onchange=datasetHint;
    el('train-validation-percent').oninput=datasetHint;
    el('train-gpus').onchange = ()=>{invalidatePlan();if(n17Mode())updateN17Controls({adjustAccum:true});updateRecommendation();};
    el('train-curve-mode').onchange = drawCurve;
    el('train-curve-smoothing').oninput = drawCurve;
    el('train-curve-raw').onchange = drawCurve;
    el('train-curve-ranges').onclick=e=>{
      const b=e.target.closest('[data-curve-range]');if(!b||!detail)return;
      const key=b.dataset.curveRange;
      if(key==='all')setCurveRange({kind:'all'});
      else if(key==='custom'){
        const from=Number(el('train-curve-from').value),to=Number(el('train-curve-to').value);
        if(Number.isFinite(from)&&Number.isFinite(to)&&to>=from)setCurveRange({kind:'custom',start:from,end:to});
        el('train-curve-custom').hidden=false;el('train-curve-from').focus();
      }else setCurveRange({kind:'recent',steps:Number(key)});
    };
    const applyCurveRange=()=>{
      const from=el('train-curve-from'),to=el('train-curve-to'),a=Number(from.value),b=Number(to.value);
      if(!from.value||!to.value||!Number.isSafeInteger(a)||!Number.isSafeInteger(b)||a<0||b<=a){el('train-curve-range-error').textContent='请输入有效的起止步数，结束步数必须大于起始步数。';return;}
      setCurveRange({kind:'custom',start:a,end:b});
    };
    el('train-curve-apply').onclick=applyCurveRange;
    for(const id of ['train-curve-from','train-curve-to'])el(id).onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();applyCurveRange();}};
    el('train-curve-axis').onclick=()=>{curveAxis=curveAxis==='local'?'zero':'local';drawCurve();};
    el('train-saved-checkpoint').onchange = updateCheckpointPath;
    el('train-fixed-validation-checkpoint').onchange=invalidateValidation;
    el('train-fixed-validation-gpu').oninput=invalidateValidation;
    el('train-fixed-validation-check').onclick=()=>void runFixedValidation(false);
    el('train-fixed-validation-start').onclick=()=>void runFixedValidation(true);
    el('train-refresh').onclick = async () => { try { await loadOptions(); await refresh(); } catch(error) { reportError(error); } };
    el('train-autosync').onchange = () => void synchronize({enabled:el('train-autosync').checked});
    el('train-sync-once').onclick = () => void synchronize({once:true});
    el('train-stop').onclick = () => void requestTrainingStop(false);
    el('train-stop-next').onclick = () => void requestTrainingStop(true);
    el('train-resume-open').onclick = () => {
      if (!currentJob()?.resume?.available) return;
      el('train-resume-panel').hidden = false;
      el('train-resume-steps').focus();
    };
    el('train-resume-close').onclick = () => { el('train-resume-panel').hidden = true; };
    el('train-resume-steps').oninput = updateResumeBudget;
    el('train-resume-panel').onsubmit = event => void resumeTraining(event);
    el('train-additional-close').onclick=()=>{el('train-additional-panel').hidden=true;selectView('detail');};
    el('train-additional-steps').oninput=updateAdditionalBudget;
    el('train-additional-scheduler').onchange=updateAdditionalBudget;
    el('train-additional-save-mode').onchange=updateAdditionalCheckpointFields;
    el('train-additional-card-count').onchange=()=>renderAdditionalGPUs();
    el('train-additional-microbatch').oninput=updateAdditionalBatch;
    el('train-additional-accumulation').oninput=updateAdditionalBatch;
    const invalidateAdditionalCheck=()=>{
      if(additionalTrainingContext){additionalTrainingContext.revision++;additionalTrainingContext.checked=null;}
      el('train-additional-start').disabled=true;
      el('train-additional-message').textContent='配置已修改，请重新检查配置。';
    };
    el('train-additional-panel').addEventListener('input',invalidateAdditionalCheck);
    el('train-additional-panel').addEventListener('change',invalidateAdditionalCheck);
    el('train-additional-panel').onsubmit=async event=>{
      event.preventDefault();const form=event.target,job=additionalTrainingJob(),status=el('train-additional-message');
      if(jobActionBusy)return;
      if(!job?.additional_training?.available){status.textContent='当前续训配置已失效，请返回训练详情重新打开。';return;}
      if(!form.reportValidity()){status.textContent='请检查配置：'+(form.querySelector(':invalid')?.validationMessage||'请填写必填参数。');return;}
      const request={...chosen,mode:'additional',expected_checkpoint:job.additional_training.checkpoint,
        additional_steps:Number(el('train-additional-steps').value),learning_rate:Number(el('train-additional-lr').value),
        scheduler:el('train-additional-scheduler').value,warmup_ratio:Number(el('train-additional-warmup').value)};
      const cap=job.additional_training,context=additionalTrainingContext;
      const sameScope=()=>context===additionalTrainingContext&&context.scope===additionalTrainingScope();
      const start=event.submitter?.id==='train-additional-start',revision=context.revision;
      if(cap.gpu_selection==='same-world-size'||cap.gpu_selection==='phase-topology'){
        request.gpus=[...el('train-additional-gpus').querySelectorAll('select')].map(node=>Number(node.value));
        if(!request.gpus.length||new Set(request.gpus).size!==request.gpus.length){el('train-additional-message').textContent='请为每个 Rank 选择不同的 GPU。';return;}
      }
      if(cap.batch_editable){
        request.microbatch=Number(el('train-additional-microbatch').value);
        request.gradient_accumulation_steps=Number(el('train-additional-accumulation').value);
        request.effective_batch=request.gpus.length*request.microbatch*request.gradient_accumulation_steps;
      }
      if(cap.checkpoint_policies?.length){
        if(el('train-additional-save-mode').value==='steps'){
          const tokens=el('train-additional-save-steps').value.trim().split(/[\s,，;；]+/).filter(Boolean);
          const steps=tokens.map(Number),parent=cap.parent_step,target=parent+request.additional_steps;
          if(tokens.some(t=>!/^\d+$/.test(t))||steps.some(s=>!Number.isSafeInteger(s)||s<=parent||s>target)||new Set(steps).size!==steps.length){
            el('train-additional-message').textContent='保存步数须为 '+parent+' 之后且不超过 '+target+' 的不重复累计整数步。';return;
          }
          request.checkpoint_steps=steps;
        }else request.checkpoint_interval=Number(el('train-additional-save-interval').value);
      }
      const key=JSON.stringify(request);
      if(start&&context.checked!==key){context.checked=null;el('train-additional-start').disabled=true;status.textContent='请先检查当前配置，通过后再启动追加训练。';return;}
      context.checked=null;
      const controls=[...event.target.elements].map(node=>[node,node.disabled]);
      controls.forEach(([node])=>node.disabled=true);
      const submit=el(start?'train-additional-start':'train-additional-check'),submitLabel=submit.textContent;
      form.setAttribute('aria-busy','true');submit.textContent=start?'正在提交训练…':'正在检查配置…';
      status.textContent=start?'正在提交追加训练…':'正在检查配置、完整断点和 GPU…';
      jobActionBusy=true;updateJobActions();
      try{
        const result=await api('resume',start?request:{...request,preview:true});
        if(!sameScope())return;
        if(!start){
          if(revision!==context.revision){status.textContent='配置已修改，请重新检查配置。';return;}
          context.checked=key;status.textContent='检查通过，尚未启动。点击“启动追加训练”提交。';return;
        }
        message('追加训练已提交，沿用原训练编号与目录');el('train-additional-panel').hidden=true;if(result.job_id&&result.job_id!==chosen.run)chosen={run:result.job_id,arm:chosen.arm};selectView('detail');await refresh();
      }catch(error){if(sameScope())el('train-additional-message').textContent=error.message;}
      finally{controls.forEach(([node,disabled])=>node.disabled=disabled);el('train-additional-start').disabled=!additionalTrainingJob()||!additionalTrainingContext.checked;form.removeAttribute('aria-busy');submit.textContent=submitLabel;jobActionBusy=false;updateJobActions();}
    };
    el('train-delete').onclick = openDeleteDialog;
    el('train-delete-files').onchange = updateDeleteDescription;
    el('train-delete-form').onsubmit = event => void deleteTrainingRecord(event);
    el('train-delete-close').onclick = () => el('train-delete-dialog').close();
    el('train-delete-dialog').oncancel = event => { if (jobActionBusy) event.preventDefault(); };
    el('train-checkpoint-delete').onclick = () => void openCheckpointDelete();
    el('train-checkpoint-delete-permanent').onchange = checkpointDeleteMode;
    el('train-checkpoint-delete-form').onsubmit = event => void deleteSelectedCheckpoint(event);
    el('train-checkpoint-delete-close').onclick = () => el('train-checkpoint-delete-dialog').close();
    el('train-checkpoint-delete-dialog').onclose = () => { checkpointDeleteTarget = null; };
    el('train-checkpoint-delete-dialog').oncancel = event => { if (jobActionBusy) event.preventDefault(); };
    el('train-checkpoint-undo').onclick = () => void undoCheckpointDelete();
    el('train-cancel-top').onclick = async () => {
      const target=chosen,device=trainingDevice,job=currentJob();if(!job?.can_cancel)return;
      if(await confirmTrainingAction('取消排队',job.run+'\n'+deviceLabel()+'\n'+(job.queue?.affected_runs||[]).join('\n'),'确认取消排队')&&chosen===target&&device===trainingDevice&&currentJob()?.can_cancel)el('train-cancel').click();
    };
    el('train-cancel').onclick = async () => {
      if (!chosen || !currentJob()?.can_cancel) return;
      el('train-cancel').disabled = true;
      try {
        const result = await api('cancel',chosen);
        message('已取消排队：' + result.affected_runs.join('、') + '。');
        await refresh();
      } catch(error) {
        el('train-cancel-message').textContent = error.message;
        await refresh();
      }
    };
    el('train-use-checkpoint').onclick = async () => {
      if(jobSnapshots.get(trainingDevice)?.error)return message('当前设备不可查，不能发起评估。',true);
      const path = el('train-saved-checkpoint').value, source = currentJob()?.source;
      if (!path) return;
      if(isLibero()){await window.liberoWorkflow.useCheckpoint(path);return;}
      if(is2026()){
        const point=detail?.checkpoints?.find(p=>p.path===path);
        if(!point?.sha||!Array.isArray(point.tasks)||point.tasks.some(task=>!Number.isInteger(task)))
          return message('所选 checkpoint 缺少已登记的完整身份、SHA256 或任务映射，不能直接评估。',true);
        const target={type:'checkpoint',benchmark:'b1k2026',device:trainingDevice,run:point.execution_run||chosen?.run,
          path,checkpoint_sha256:point.sha,tasks:point.tasks,language_mode:point.language_mode};
        try{
          if(!window.workbenchNavigation?.select)throw Error('评估页面尚未就绪');
          await window.workbenchNavigation.select(target);
        }catch(error){message(error.message,true);}
        return;
      }
      const handoff={type:'memoryvla-checkpoint-form',path,device:trainingDevice,run:chosen?.run,arm:chosen?.arm};
      selectPage('inference');
      await selectInferenceDevice(trainingDevice);
      el('launch-device').value=trainingDevice==='a6000'?'a6000':'local';
      el('launch-device').dispatchEvent(new Event('change'));
      await loadInferenceOptions();
      el('inference-checkpoint').value = path;
      if (source) el('inference-source').value = source;
      el('inference-checkpoint').dispatchEvent(new Event('input',{bubbles:true}));
      if(currentJob()?.version) el('launch-version').value=currentJob().version;
      el('launch-group').value=currentJob()?.method || (chosen.arm==='baseline'?'baseline':'memory');
      if(currentJob()?.task!=null) el('launch-task').value=String(currentJob().task);
      if(document.body.classList.contains('workbench-embedded')&&window.parent!==window)window.parent.postMessage(handoff,location.origin);
    };
  }
  window.trainingDashboard = {refresh:()=>mounted?refresh():undefined,newTraining:async target=>{
    await openTrainingDashboard();await el('train-new').onclick();
    if(view==='new'&&target?.research_scheme){researchScheme={id:target.research_scheme,scope:dashboardBenchmark};message('已从研究方案打开；提交成功后保存精确训练归属。');}
  },openMatrixForRun:async run=>{
    selectPage('training');await openTrainingDashboard();
    const group=allTrainingRows().find(g=>g.executions.some(j=>j.run===run));
    if(!group)throw Error('找不到关联训练记录：'+run);
    const job=group.executions.find(j=>j.run===run)||group.parent;
    await window.trainingDashboard.selectRun({device:group.device,run:job.run,arm:job.arm});
    selectDetailTab('matrix');await refreshEvaluationMatrix(true);
  },selectRun:async target=>{
    await window.trainingDashboard.open();
    if(!mounted)throw Error('训练面板未就绪');
    if(target.device!==trainingDevice){el('train-device').value=target.device;await el('train-device').onchange();}
    if(target.device!==trainingDevice)throw Error('训练设备无法切换');
    const found=jobs.find(j=>j.run===target.run&&j.arm===target.arm);
    if(!found)throw Error('找不到所选训练记录');
    chosen={run:found.run,arm:found.arm};showDetailLoading();selectView('detail');selectDetailTab(is2026()?'matrix':'curve');await loadDetail();
  },open: () => openTrainingDashboard()};
  let trainingOpenRead=null;
  function openTrainingDashboard(){
    const scope=window.benchmarkWorkbench?.current()||'b1k';
    if(trainingOpenRead)return trainingOpenRead.scope===scope?trainingOpenRead.promise:trainingOpenRead.promise.then(()=>openTrainingDashboard());
    const entry={scope,promise:null};trainingOpenRead=entry;
    entry.promise=readTrainingDashboard().finally(()=>{if(trainingOpenRead===entry)trainingOpenRead=null;});return entry.promise;
  }
  async function readTrainingDashboard(){
    try {
      if (!mounted) {
        if (typeof pageHTML !== 'string') throw Error('训练页面版本不匹配，请按 Ctrl+F5 重新加载工作台');
        el('page-training').innerHTML = pageHTML; mountEvaluationMatrix(); mounted = true; bind();formDefaults=formValues();
        window.benchmarkWorkbench?.trainingReady();selectView('overview');
      }
      const next=window.benchmarkWorkbench?.current()||'b1k';
      if(next!==dashboardBenchmark){if(refreshPromise)await refreshPromise;configureBenchmark(next);}
      await refresh(); await loadOptions();
    } catch(error) {
      if (mounted) reportError(error);
      else el('page-training').textContent = error.message;
    }
  }
  function pollTraining(){if(mounted&&!document.hidden&&!el('page-training').hidden){void refresh({automatic:true});void refreshEvaluationMatrix();}}
  setInterval(pollTraining,10000);
  document.addEventListener('visibilitychange',pollTraining);
})();
