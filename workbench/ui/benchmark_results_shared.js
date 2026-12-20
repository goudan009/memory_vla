/* Shared read-only rendering for canonical and compatibility Benchmark pages. */
(function (root, create) {
  const shared = create();
  if (typeof module === 'object' && module.exports) module.exports = shared;
  else root.__memoryvlaBenchmarkResults = shared;
})(globalThis, function () {
/* One benchmark selector, the existing training / inference / results pages. */
const benchmarkEscape = value => String(value ?? '').replace(/[&<>"']/g,
  c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const benchmarkNumber = value => value == null ? '—' : Number(value).toPrecision(4);
function benchmarkTable(headers, rows) {
  return '<div class="bench-table-scroll"><table class="bench-table"><thead><tr>' +
    headers.map(v=>'<th>'+benchmarkEscape(v)+'</th>').join('')+'</tr></thead><tbody>'+
    rows.map(row=>'<tr>'+row.map(v=>'<td>'+benchmarkEscape(v)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
}
function benchmarkMetrics(reports) {
  let html = '';
  const actions = reports.filter(r=>r.data?.after_mae_first8);
  if(actions.length) {
    html += '<div class="bench-note">这里的通过表示前后向与数值检查通过。固定小样本上的动作误差不等于闭环成功率；正常、空、错误历史需要配合对照解读。</div>';
    const labels = {baseline:'Baseline',direct_empty:'Direct · 关闭历史',memory:'Memory'};
    const rows = actions.flatMap(({data:d})=>Object.entries(d.after_mae_first8).map(([condition,value])=>[
      labels[d.arm] || d.arm, {normal:'正常历史',empty:'空历史',wrong:'错误历史',baseline:'原始条件'}[condition] || condition,
      benchmarkNumber(d.before_mae_first8?.[condition]),benchmarkNumber(value)]));
    html += '<h3>前 8 个动作 MAE · 越低越好</h3>'+benchmarkTable(['训练分支','诊断条件','训练前','训练后'],rows);
    const gradients=actions.filter(r=>r.data.arm==='memory').flatMap(r=>r.data.training || []).map(r=>r.cognitive_q_gradient).filter(v=>v!=null);
    if(gradients.length) html += '<p class="bench-subtle">认知 Q 最小梯度 '+benchmarkNumber(Math.min(...gradients))+' · '+gradients.length+' 个优化步有记录。</p>';
    const series=actions.map((r,i)=>({name:labels[r.data.arm]||r.data.arm, points:r.data.training||[],color:['#285fc6','#c57626','#4866b5'][i]}));
    if(series.some(s=>s.points.length)) {
      const all=series.flatMap(s=>s.points), maxStep=Math.max(1,...all.map(p=>p.step)), maxLoss=Math.max(.001,...all.map(p=>p.loss));
      html += '<h3>短训练 Loss</h3><svg class="bench-chart" viewBox="0 0 660 180" role="img" aria-label="各分支短训练 Loss 曲线">'+
        '<line x1="45" y1="150" x2="640" y2="150" stroke="#dbe3ed"/><text x="7" y="20" font-size="11" fill="#63748b">'+maxLoss.toPrecision(3)+'</text><text x="12" y="153" font-size="11" fill="#63748b">0</text>'+series.map(s=>'<polyline fill="none" stroke="'+s.color+'" stroke-width="1.6" points="'+s.points.map(p=>(45+595*p.step/maxStep).toFixed(1)+','+(150-135*p.loss/maxLoss).toFixed(1)).join(' ')+'"/>').join('')+
        '<text x="570" y="172" font-size="11" fill="#63748b">'+maxStep+' steps</text></svg><div class="bench-legend">'+series.map(s=>'<span style="color:'+s.color+'">● '+benchmarkEscape(s.name)+'</span>').join('')+'</div>';
    }
  }
  for(const {data:d} of reports) {
    if(d.category==='exploratory_validation') {
      html += '<div class="bench-note">V2 真实物理标签单轮验证训练；Loss 与权重重载只验收训练链路，不等于闭环效果。</div>';
      html += benchmarkTable(['优化步数','显存峰值 GiB','冻结参数','完整重载最大差异'],
        [[d.steps,benchmarkNumber(d.peak_cuda_gib),d.frozen_parameters_unchanged?'保持原值':'待核对',
          benchmarkNumber(Math.max(...Object.values(d.full_reload_max_abs||{})))]]);
    }
    if(d.label_names?.includes('started') && d.episodes) {
      html += '<div class="bench-note">官方ToggledOn记录：'+(d.labels_certified?'started字段已认证':'解析完成，字段认证待执行')+'；本阶段不更新模型。</div>';
      html += benchmarkTable(['已导出示教','有效正帧','有效负帧','unknown帧'],
        [[d.episodes.length,...['positive_valid','negative_valid','unknown'].map(k=>d.episodes.reduce((s,e)=>s+(e[k]||0),0))]]);
    }
    if(d.episodes?.some(e=>e.label_names)) {
      html += '<div class="bench-note">官方示教物理状态回放审计；标签尚未认证用于训练，模型更新步数为 0。</div>';
      html += benchmarkTable(['示教','观测数','状态一致性','Open / Inside / On 正帧'],
        d.episodes.map(e=>[e.episode,e.observation_count,e.passed?'通过':'未通过',(e.positive_counts||[]).join(' / ')]));
    }
    if(d.category==='engineering_smoke' && d.labels) {
      html += '<div class="bench-note">V2 训练链路自检：状态标签为人工测试值，仅验证梯度、更新与重载，不代表任务状态学习或闭环效果。</div>';
      html += benchmarkTable(['优化步数','显存峰值 GiB','冻结动作专家','重载最大差异'],
        [[d.steps,benchmarkNumber(d.peak_cuda_gib),d.frozen_action_head_unchanged?'保持原值':'待核对',
          benchmarkNumber(Math.max(...Object.values(d.reload_max_abs||{})))]]);
    }
    if(d.type==='unit') html += '<h3>代码回归</h3>'+benchmarkTable(['测试数','失败','错误','跳过'],[[d.tests,d.failures,d.errors,d.skipped]]);
    if(d.results?.layernorm) {
      html += '<h3>真实 EOS 认知检索</h3>'+benchmarkTable(['检索实现','查询次数','饱和比例','最早一帧权重','Q 梯度中位数'],
        Object.entries(d.results).map(([k,v])=>[k==='none'?'旧实现':'Q/K 归一化',v.queries,
          (v.saturated_fraction*100).toFixed(1)+'%',(v.oldest_probability_mean*100).toFixed(2)+'%',benchmarkNumber(v.q_gradient_median)]));
      html += '<p class="bench-subtle">检查多条真实序列是否持续锁定同一帧。通过不能代替任务效果验证。</p>';
    }
    if(d.suite && d.tasks && !d.type) {
      html += '<div class="bench-note">零动作环境检查：只验证 reset、相机与仿真 step。没有运行模型策略，不统计策略成功率。</div>';
      html += '<h3>'+benchmarkEscape(d.suite)+'</h3>'+benchmarkTable(['任务','执行步数','相机','初态 / seed'],
        d.tasks.map(t=>['Task'+t.task+' · '+t.language,t.steps,Object.entries(t.image_shapes).map(([k,v])=>k+' '+v.join('×')).join(' / '),String(d.initial_state_index)+' / '+d.seed]));
    }
  }
  return html || '<div class="bench-empty">等待检查完成后生成指标。运行进度和日志会自动更新。</div>';
}
function renderBenchmarkDetail(detail, selectedId, {el, jobStatus, running, message, escape}) {
    if(!detail || detail.job.id!==selectedId){
      el('bench-export').disabled=true;
      el('bench-detail-title').textContent='选择一次运行';el('bench-detail-subtitle').textContent='';el('bench-detail-status').textContent='';
      el('bench-pane-metrics').innerHTML='<div class="bench-empty">从左侧选择记录查看指标、截图与日志。</div>';
      delete el('bench-pane-metrics').dataset.signature;
      el('bench-pane-cameras').innerHTML='';el('bench-log').textContent='';el('bench-config').textContent='';el('bench-raw').textContent='';el('bench-stop').hidden=true;el('bench-progress').hidden=true;el('bench-progress-label').textContent='';return;
    }
    const j=detail.job;
    el('bench-detail-title').textContent=j.title;el('bench-detail-subtitle').textContent=j.created_at+' · '+(j.legacy?'已有验收报告':j.id)+(j.config.notes?' · '+j.config.notes:'');
    el('bench-detail-status').textContent=jobStatus(j);el('bench-detail-status').className='bench-status '+j.status;
    el('bench-stop').hidden=j.legacy||!running(j.status);el('bench-stop').disabled=j.status==='stopping';
    const fraction=j.steps&&j.step?j.step/j.steps:0;
    el('bench-progress').hidden=false;el('bench-progress').max=j.total||1;el('bench-progress').value=(j.completed||0)+fraction;
    el('bench-progress-label').textContent=(j.stage||'已完成阶段')+' · '+(j.completed||0)+' / '+(j.total||1)+(j.step?' · '+j.step+'/'+j.steps+' 步':'')+(j.elapsed_seconds!=null?' · '+Math.round(j.elapsed_seconds)+' 秒':'');
    message('bench-detail-message',j.error||'');
    const signature=j.id+JSON.stringify(detail.reports);
    if(el('bench-pane-metrics').dataset.signature!==signature){
      el('bench-pane-metrics').innerHTML=benchmarkMetrics(detail.reports);el('bench-pane-metrics').dataset.signature=signature;
      const frames=detail.reports.flatMap(r=>(r.data.tasks||[]).flatMap(t=>Object.entries(t.frames||{}).flatMap(([when,cameras])=>Object.entries(cameras).map(([camera,file])=>({task:t.task,when,camera,file})))));

      el('bench-pane-cameras').querySelector('video')?.pause();
      el('bench-pane-cameras').innerHTML=frames.length?'<div class="bench-camera-grid">'+frames.map(f=>'<figure><img loading="lazy" alt="Task'+f.task+' '+escape(f.camera)+' '+escape(f.when)+'" src="/api/benchmarks/image?run='+encodeURIComponent(j.id)+'&file='+encodeURIComponent(f.file)+'"><figcaption>Task'+f.task+' · '+(f.when==='start'?'初始':'结束')+' · '+(f.camera==='agentview'?'外部相机':'腕部相机')+'</figcaption></figure>').join('')+'</div>':'<div class="bench-empty">本记录没有相机截图。网页新启动的 LIBERO 检查会保存起止画面。</div>';
      el('bench-raw').textContent=JSON.stringify(detail.reports,null,2);
    }
    el('bench-export').disabled=false;
    const log=el('bench-log'), atBottom=log.scrollHeight-log.scrollTop-log.clientHeight<35;
    if(log.textContent!==detail.log){log.textContent=detail.log;if(atBottom)log.scrollTop=log.scrollHeight;}
    el('bench-config').textContent=JSON.stringify(detail.plan||j.config,null,2);
  }
return {benchmarkEscape, benchmarkNumber, benchmarkMetrics, benchmarkTable, renderBenchmarkDetail};
});
