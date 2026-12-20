(function (root, create) {
  const shared = create();
  if (typeof module === 'object' && module.exports) module.exports = shared;
  else root.__memoryvlaTrainingShared = shared;
})(globalThis, function () {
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
function createTrainingReadViews({el, esc, getOptions, selectedDatasets, n17Mode, nativeMode,
    deviceLabel, stateName, invalidatePlan, currentJob, getState, resetDetail, setLogSource,
    selectTasks, is2026, isLibero, updateRecommendation, beforeDatasetHint, renderRunLog,
    allTrainingRows, deviceName, display, jobParameterTags, fmt, showSampling = false}) {
  function renderTaskChoices() {
    const list = el('train-task-list'), scroll = list.scrollTop;
    const selected = new Set(selectedDatasets().map(d => d.task));
    const visible = (getOptions()?.datasets || []).map((data,index) => ({data,index}));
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
  function renderCheckpointChoices() {
    const points = (getOptions()?.checkpoints || []).filter(p=>!nativeMode()||p.native_stage1), selected = el('train-checkpoint').value;
    const official = point => ['GR00T-N1.6-3B','GR00T-N1.6-BEHAVIOR1k'].includes(point.path.split('/').at(-1));
    const group = (label, values) => values.length ? '<optgroup label="' + label + '">' + values.map(point =>
      '<option value="' + esc(point.path) + '">' + esc(point.label) + '</option>').join('') + '</optgroup>' : '';
    el('train-checkpoint-choice').innerHTML = group('官方初始权重', points.filter(official)) + group('本项目已训练权重', points.filter(p=>!official(p))) +
      (nativeMode()?'':'<option value="custom">自定义设备权重路径…</option>');
    el('train-checkpoint-choice').value = points.some(point=>point.path===selected) ? selected : nativeMode()?(getOptions()?.native_stage1_context?.base_checkpoint||''):'custom';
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
  function updateResumeBudget() {
    const resume = currentJob()?.resume, total = Number(el('train-resume-steps').value);
    el('train-resume-budget').textContent = resume?.available ?
      '总步数包含已完成的 ' + resume.step + ' 步；还将训练 ' + Math.max(0,total-resume.step) +
      ' 步。总步数至少 ' + resume.min_steps + '，按 ' + (resume.step_interval || 1000) + ' 步递增。' : '';
  }
  function parameterList(rows) {
    return '<dl class="train-param-list">' + rows.map(([label,value,path]) => {
      const missing = value == null || value === '';
      const classes = [path ? 'train-parameter-path' : '', missing ? 'train-missing' : ''].filter(Boolean).join(' ');
      return '<div' + (path ? ' class="train-path-row"' : '') + '><dt>' + esc(label) +
        '</dt><dd class="' + classes + '">' + esc(missing ? '未记录' : value) + '</dd></div>';
    }).join('') + '</dl>';
  }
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
  function message(text, error = false) {
    el('train-message').textContent = text;
    el('train-message').className = 'train-message' + (error ? ' train-error' : '');
  }
  function reportError(error) {
    if(error.name !== 'DeviceChanged') message(error.message,true);
  }
  function recordedDiagnostic(key){
    const {detail}=getState();
    return (key==='validation'?(detail?.validation||[]).map(r=>[r.step,r.validation_loss]):detail?.diagnostic_series?.[key]||[])
      .filter(p=>Array.isArray(p)&&Number.isFinite(p[0])&&Number.isFinite(p[1]));
  }
  function actualTrainingLR(){
    const v=recordedDiagnostic('learning_rate').at(-1)?.[1];
    return Number.isFinite(v)?v.toExponential(2):'—';
  }
  function showDetailLoading() {
    const job = currentJob();
    resetDetail();
    el('train-log').textContent = '';
    el('train-log-feedback').textContent = '';
    el('train-pane-info').querySelectorAll('details[open]').forEach(panel => { panel.open = false; });
    el('train-detail-title').textContent = job?.name || getState().chosen?.run || '训练详情';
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
  function datasetHint() {
    beforeDatasetHint?.();
    const options=getOptions();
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
  function renderOverview(){
    const all=allTrainingRows(), {jobDevices,jobSnapshots}=getState();
    const errors=jobDevices.filter(d=>jobSnapshots.get(d)?.error).map(d=>deviceName(d)+' 不可查');
    el('train-sidebar-status').hidden=!errors.length;
    el('train-sidebar-status').textContent=errors.join(' · ');
    el('train-overview-list').innerHTML='<p class="empty">'+(errors.length?'部分设备不可查；请选择可用训练记录。':all.length?'请选择左侧训练记录。':'暂无训练记录，可点击「新建训练」。')+'</p>';
  }
  function shortTrainingTitle(job){
    const label=display().training(job);return label!=='训练记录'?label:(display().directory(job,'train').at(-1)?.label||job.run||label);
  }
  function jobParameterLine(job){return '<div class="subtle" style="overflow-wrap:anywhere">'+esc(jobParameterTags(job).join(' · '))+'</div>';}
  function parameterGroups(groups) {
    return groups.map(([title,rows]) =>
      '<div class="train-param-group"><h3>' + esc(title) + '</h3>' + parameterList(rows) + '</div>').join('');
  }
  function renderRecordedParameters(job) {
    const {detail,chosen}=getState();
    const p = detail.training_parameters?.values || {};
    const flag = value => value == null ? null : value ? '开启' : '关闭';
    const steps = value => value == null ? null : value + ' 步';
    const tuningModes = {action_full:'动作头 / 记忆全参数微调',full:'全模型微调',lora:'LoRA 微调',custom:'自定义组件冻结'};
    el('train-recorded-params').innerHTML = parameterGroups([
      ['训练设置', [
        [showSampling&&p.scheduler_steps!=null?'实际训练预算':'训练总步数',steps(p.steps)],...(showSampling&&p.scheduler_steps!=null?[['学习率调度周期',steps(p.scheduler_steps)]]:[]),['学习率',p.learning_rate],['调度器',p.scheduler],['Warmup比例',p.warmup_ratio],['训练 GPU',p.gpus],
        ['梯度累积',p.accumulation??p.gradient_accumulation_steps],['有效Batch',p.global_decisions],['父checkpoint',p.parent_checkpoint?.checkpoint,true],['父累计步数',p.parent_cumulative_step],
        ['全局 Batch',p.global_windows_per_step == null ? null : p.global_windows_per_step + ' 窗口 / 优化步' +
          (p.global_decisions_max == null ? '' : '（最多 '+p.global_decisions_max+' 决策）')],
        ['Microbatch / GPU',p.microbatch == null ? null : p.microbatch + ' 决策 / 次前向'],
        ['微调方式',tuningModes[p.fine_tuning_mode] || p.fine_tuning_mode],['随机种子',p.seed],
        ...(p.stop_after_step ? [['保存后停止点',steps(p.stop_after_step)]] : [])]],
      ['数据与验证', [
        ['训练任务',p.tasks?.map(task => 'Task ' + task).join(' / ')],
        ['训练 Episode',p.train_episodes],['验证 Episode',p.validation_episodes],['独立验证',flag(p.validation_enabled)],
        ...(showSampling?[['样本读取顺序',detail.config?.request?.sampling_mode==='global_random'?'全量锚点随机':p.observation_stride!=null?'原生随机分片':null],['观测间隔（Stride）',p.observation_stride],['采样起始相位',p.sampling_phase],
        ['原始训练帧数',p.raw_frames],['Stride1有效观测',p.stride1_anchors],['有效观测锚点',p.effective_anchors],
        ['累计决策样本',p.consumed_decisions],['采样等效Epoch',p.sampling_equivalent_epoch]]:[]),
        ...(p.validation_enabled ? [['验证 GPU',p.validation_gpu],['验证间隔',steps(p.validation_interval)]] : []),
        ...(showSampling&&p.checkpoint_policy?.mode==='steps'?[['累计保存步数',p.checkpoint_policy.steps.join('、')]]:[['保存间隔',steps(p.checkpoint_interval)]]),['数据集路径',p.dataset,true]]]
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
    const {detail,logSource}=getState();
    return (logSource === 'validation' ? detail?.validation_log_tail : detail?.log_tail) || '';
  }
  function selectLogSource(source) {
    setLogSource(source);
    el('train-log-feedback').textContent = '';
    renderRunLog(true);
  }
  return {renderTaskChoices, renderCheckpointChoices, updateCheckpointChoice, syncStatus, updateResumeBudget, parameterList,
    formValues, applyFormValues, message, reportError, recordedDiagnostic, actualTrainingLR, showDetailLoading, datasetHint,
    renderOverview, shortTrainingTitle, jobParameterLine, renderRecordedParameters, runLogText, selectLogSource};
}
return {recommendTraining, smoothTrainingCurve, createTrainingReadViews};
});
