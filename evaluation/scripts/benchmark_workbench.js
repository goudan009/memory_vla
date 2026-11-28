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
  if(typeof window!=='undefined' && window.liberoWorkflow) html += window.liberoWorkflow.metrics(reports);
  return html || '<div class="bench-empty">等待检查完成后生成指标。运行进度和日志会自动更新。</div>';
}
if(typeof module!=='undefined' && module.exports) module.exports={benchmarkMetrics,benchmarkTable};

(() => {
  if(typeof window==='undefined') return;
  const holder=document.createElement('div');
  holder.innerHTML=window.__benchmarkHTML;
  delete window.__benchmarkHTML;
  const style=holder.querySelector('style');document.head.appendChild(style);
  document.querySelector('.page-nav').append(holder.querySelector('#benchmark-selector'));
  const workspace=holder.querySelector('#bench-workspace'), resultSwitch=holder.querySelector('#bench-result-switch'), checks=holder.querySelector('#bench-code-checks');
  document.getElementById('page-results').before(resultSwitch,workspace);
  document.getElementById('page-training').before(checks);
  document.getElementById('page-results').before(holder.querySelector('#n17-workspace'));
  const el=id=>document.getElementById(id), escape=benchmarkEscape;
  const titles={b1k2026:'BEHAVIOR-1K 2026',b1k:'BEHAVIOR-1K 2025',libero:'LIBERO',mikasa:'MIKASA-Robo',simpler:'SimplerEnv'};
  const status={starting:'启动中',running:'运行中',stopping:'停止中',stopped:'已停止',complete:'检查通过',failed:'检查失败',interrupted:'运行中断'};
  const requestedBenchmark=new URL(location.href).searchParams.get('benchmark');
  let benchmark=Object.hasOwn(titles,requestedBenchmark)?requestedBenchmark:'b1k2026';
  let page=new URL(location.href).searchParams.get('page')||'results', resultMode='policy', selectedId=null, detail=null;
  let nativeJobs=[], nativeSelected=null, nativeRefresh=null, nativeVideo='', nativeEpisode=0, nativeTab='episodes';
  const nativeGroupOpen=new Map();
  const annotations=new Map();
  let annotationTarget=null, annotationRequest=0, annotationSaving=false;
  const annotationPanel=document.createElement('section');
  annotationPanel.id='workbench-annotation';annotationPanel.className='review-box';annotationPanel.hidden=true;
  annotationPanel.innerHTML='<div class="review-head"><h2>回合备注与失败标注</h2><span id="wb-annotation-identity" class="review-identity"></span></div><label class="bench-subtle" for="wb-annotation-notes">回合备注</label><textarea id="wb-annotation-notes" rows="3" maxlength="2000"></textarea><div class="bench-form"><label>失败阶段<input id="wb-annotation-stage" maxlength="120" placeholder="例如：接近目标"></label><label>主要根因<select id="wb-annotation-cause"><option value="">未标注</option><option>任务理解</option><option>阶段决策</option><option>导航定位</option><option>抓取与操作</option><option>控制执行</option><option>环境或接口异常</option><option>其他</option></select></label><label class="bench-wide">根因说明<input id="wb-annotation-reason" maxlength="500"></label></div><div class="review-actions"><button type="button" id="wb-annotation-save">保存</button><button type="button" id="wb-annotation-clear">清除</button><span id="wb-annotation-message" class="subtle" role="status"></span></div>';
  const annotationFields=['notes','stage','cause','reason'];
  function annotationValue(){return Object.fromEntries(annotationFields.map(k=>[k,el('wb-annotation-'+k).value]));}
  function writeAnnotation(value){for(const k of annotationFields)el('wb-annotation-'+k).value=value?.[k]||'';}
  function annotationEnabled(enabled){for(const k of annotationFields)el('wb-annotation-'+k).disabled=!enabled;el('wb-annotation-save').disabled=el('wb-annotation-clear').disabled=!enabled;}
  function hideAnnotation(){annotationPanel.hidden=true;annotationTarget=null;annotationRequest++;}
  async function annotationAPI(target,value){
    const query=new URLSearchParams({benchmark:target.benchmark,run:target.run});
    const response=await fetch('/api/workbench/annotations'+(value?'':'?'+query),value?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({benchmark:target.benchmark,run:target.run,episode:target.episode,value})}:{cache:'no-store'});
    const data=await response.json();if(!response.ok||data.error)throw Error(data.error||'标注接口不可用');return data;
  }
  function showAnnotation(kind,job,episode,parent){
    if(!job||!episode){hideAnnotation();return;}
    const key=JSON.stringify([kind,job.id,episode]), target={key,benchmark:kind,run:job.id,episode};
    if(annotationPanel.parentElement!==parent)parent.append(annotationPanel);
    annotationPanel.hidden=false;
    if(annotationTarget?.key===key)return;
    annotationTarget=target;const request=++annotationRequest;
    el('wb-annotation-identity').textContent=episode;
    writeAnnotation(annotations.get(key));annotationEnabled(false);
    el('wb-annotation-message').textContent='读取中…';
    annotationAPI(target).then(data=>{
      if(request!==annotationRequest||annotationTarget?.key!==key)return;
      const value=data.annotations?.[episode]||{};annotations.set(key,value);writeAnnotation(value);
      annotationEnabled(true);el('wb-annotation-message').textContent=value.updated_at?'已载入标注':'';
    }).catch(error=>{if(request===annotationRequest)el('wb-annotation-message').textContent='读取失败：'+error.message;});
  }
  async function saveAnnotation(clear=false){
    if(!annotationTarget||annotationSaving)return;
    const target=annotationTarget,value=clear?Object.fromEntries(annotationFields.map(k=>[k,''])):annotationValue();
    annotationSaving=true;annotationEnabled(false);
    try{const result=await annotationAPI(target,value);annotations.set(target.key,result);
      if(annotationTarget?.key===target.key){writeAnnotation(result);el('wb-annotation-message').textContent=clear?'已清除':'已保存';}
    }catch(error){if(annotationTarget?.key===target.key)el('wb-annotation-message').textContent='保存失败：'+error.message;}
    finally{annotationSaving=false;if(annotationTarget?.key===target.key)annotationEnabled(true);}
  }
  annotationPanel.querySelector('#wb-annotation-save').onclick=()=>void saveAnnotation();
  annotationPanel.querySelector('#wb-annotation-clear').onclick=()=>void saveAnnotation(true);
  function liberoAnnotation(job,row,parent){
    if(benchmark!=='libero'||page!=='results'||!row)return;
    showAnnotation('libero',job,'task:'+row.task+':trial:'+row.trial+':initial:'+row.initial_state_index,parent);
  }
  const comparison=document.createElement('details');comparison.id='workbench-comparison';comparison.className='foldout';comparison.hidden=true;
  const comparisonSummary=document.createElement('summary');comparisonSummary.textContent='同任务结果对比';comparison.append(comparisonSummary);
  const comparisonBody=document.createElement('div');comparison.append(comparisonBody);
  function showComparison(job){
    if(!job){comparison.hidden=true;return;}
    const task=job.task_id, matches=nativeJobs.filter(j=>j.task_id===task&&nativeMetrics(j).length);
    if(comparison.parentElement!==el('pane-episodes'))el('pane-episodes').append(comparison);
    comparison.hidden=false;
    comparisonBody.innerHTML=benchmarkTable(['运行','已判定回合','成功率','平均 Q'],matches.map(j=>{
      const ms=nativeMetrics(j),known=ms.filter(m=>typeof m.success==='boolean'),qs=ms.filter(m=>typeof m.q_score==='number'&&Number.isFinite(m.q_score));
      return [nativeTitle(j)+' · '+nativeRTC(j)+(j.attempt!=null?' · 尝试 '+j.attempt:''),known.length,known.length?(100*known.filter(m=>m.success).length/known.length).toFixed(1)+'%':'—',qs.length?(qs.reduce((sum,m)=>sum+m.q_score,0)/qs.length).toFixed(3):'—'];
    }))+'<p class="subtle">仅显示同任务记录；跨权重结论需核对实例、指令及评估协议一致性。</p>';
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
    if(page!==nextPage)hideAnnotation();
    page=nextPage;
    el('n17-workspace').hidden=benchmark!=='b1k2026'||page!=='training';
    el('n17-training').hidden=benchmark!=='b1k2026'||page!=='training';
    if(benchmark==='b1k2026'&&page==='training')void window.n17Training?.refresh();
    if(benchmark==='b1k2026'&&page!=='results')el('video-player').pause();
    if(page==='registry'){
      workspace.hidden=true;checks.hidden=true;resultSwitch.hidden=true;return false;
    }
    if(benchmark==='b1k2026'){
      workspace.hidden=true;checks.hidden=true;resultSwitch.hidden=true;
      for(const name of ['training','launch','results'])el('page-'+name).hidden=!(name===page && ['launch','results'].includes(page));
      el('service-overview').hidden=false;el('gpu-overview').hidden=false;
      stopPreview();
      if(page==='launch'){
        el('launch-kind').value='n17';
        if(el('launch-device').value!=='local'){
          el('launch-device').value='local';
          if(typeof launchOptions!=='undefined')launchOptions=null;
        }
        for(const option of el('launch-kind').options)option.hidden=option.disabled=option.value!=='n17';
        updateLaunchForm();
      }
      if(page==='results'){el('result-compare-panel').open=false;renderNativeResults();void refreshNative();}
      return page!=='launch';
    }
    for(const option of el('launch-kind').options)option.hidden=option.disabled=option.value==='n17';
    if(el('launch-kind').value==='n17')el('launch-kind').value='new';
    if(page!=='results')el('bench-pane-cameras').querySelector('video')?.pause();
    const native=isNative();
    for(const name of ['training','launch','results']) el('page-'+name).hidden=!(native && name===page);
    workspace.hidden=native;
    for(const name of ['training','launch','results']) el('bench-'+name).hidden=native || name!==page;
    checks.hidden=!(benchmark==='b1k' && page==='training');
    resultSwitch.hidden=!(benchmark==='b1k' && page==='results');
    el('bench-policy-results').setAttribute('aria-pressed',String(resultMode==='policy'));
    el('bench-code-results').setAttribute('aria-pressed',String(resultMode==='code'));
    el('service-overview').hidden=false;
    el('gpu-overview').hidden=false;
    if(!native){stopPreview();el('video-player').pause();}
    if(benchmark==='b1k' && !native){
      el('bench-results-title').textContent='BEHAVIOR-1K · 开发快测';
      el('bench-results-subtitle').textContent='开发快测与正式策略评估分开记录。';
    }
    if(!native || !checks.hidden)void refresh();
    window.liberoWorkflow?.route(benchmark,page);
    return !native;
  }
  function changeBenchmark(initial=false){
    selection[currentKind()]=selectedId;
    const previousBenchmark=benchmark;
    benchmark=el('benchmark-choice').value;
    if(initial || previousBenchmark!==benchmark){
      hideAnnotation();comparison.hidden=true;
      el('run-search').value='';el('status-filter').value='';el('evaluation-action-message').textContent='';
      if(previousBenchmark==='b1k2026'||benchmark==='b1k2026'){
        if(typeof launchOptions!=='undefined')launchOptions=null;
        const player=el('video-player');stopPreview();player.pause();player.removeAttribute('src');player.load();
        nativeVideo='';videoRun=null;videoFile=null;nativeTab='episodes';
      }
    }
    document.body.dataset.benchmark=benchmark;
    const url=new URL(location.href);url.searchParams.set('benchmark',benchmark);history.replaceState(null,'',url);
    if(benchmark==='b1k2026'){
      el('benchmark-capability').textContent='GR00T N1.7 · 原生评估 / 工程训练 · 正式训练按能力开放';
      el('benchmark-choice').title=el('benchmark-capability').textContent;
      el('benchmark-description').textContent='';
      document.querySelector('.page-foot').textContent='GR00T N1.7 · B1K-2026';
      if(initial)route(page);else selectPage(page);return;
    }
    selectedId=selection[currentKind()]||null;detail=null;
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
    if(initial)route(page);else selectPage(page);
    renderList();renderDetail();
    if(isNative())void window.refresh();
  }
  const nativeLanguage=job=>({official_default:'官方默认指令',task_description:'任务原文指令'})[job?.language?.mode]||'指令模式未记录';
  const nativeWeight=job=>job?.official===true||job?.policy_identity?.method==='official'?'官方权重':job?.policy_identity?.training_id?'自训练权重':'权重来源未核对';
  const nativeRTC=job=>job?.rtc===false?'RTC 关闭':job?.rtc===true?'RTC 开启':'RTC 未记录';
  const nativeTitle=job=>[nativeWeight(job),job.task_id==='turning_on_radio'?'打开收音机':job.task_id||'任务未记录',nativeLanguage(job)].join(' · ');
  function nativeTags(job){
    return [nativeWeight(job),nativeLanguage(job),nativeRTC(job),job?.attempt!=null?'尝试 '+job.attempt:null,job?.instance!=null?'测试实例 '+job.instance:null].filter(Boolean);
  }
  function nativeStatus(job){
    return ({complete:'回合完成',failed:'运行失败',running:'运行中',starting:'启动中',stopped:'已停止',interrupted:'运行中断'})[job.state]||job.state||'未知';
  }
  function nativeArtifact(artifact){
    try{
      const url=new URL(artifact.url,location.origin);
      return url.origin===location.origin&&url.pathname==='/api/launch/artifact'?url.href:null;
    }catch{return null;}
  }
  // Native 2026 data adapter: reuse the B1K results shell, without calling
  // legacy review, preview, comparison or destructive endpoints.
  const nativeOutcome=m=>m?.success===true?'成功':m?.success===false?'失败':'未判定';
  const nativeMetrics=job=>Array.isArray(job?.native_metrics)?job.native_metrics:[];
  const nativeResultJob=()=>nativeJobs.find(j=>j.id===nativeSelected)||null;
  function nativeSetTab(name){
    if(!['episodes','media','info'].includes(name))return;
    nativeTab=name;
    if(name!=='media')el('video-player').pause();
    for(const key of ['episodes','media','info']){
      el('pane-'+key).hidden=key!==name;
      el('tab-'+key).setAttribute('aria-selected',String(key===name));
    }
  }
  function renderNativeResults(){
    if(benchmark!=='b1k2026'||page!=='results')return;
    const search=el('run-search').value.trim().toLowerCase(), filter=el('status-filter').value;
    const visible=nativeJobs.filter(j=>(!filter||j.state===filter)&&(!search||[j.id,j.folder,j.task_id,j.notes,j.state,j.policy_identity?.training_id,j.checkpoint_sha256,...nativeTags(j),'V1.2 N1.7 V_1_2'].join(' ').toLowerCase().includes(search)));
    if(!visible.some(j=>j.id===nativeSelected)){nativeSelected=visible[0]?.id||null;nativeEpisode=0;nativeTab='episodes';}
    el('run-count').textContent=visible.length+' / '+nativeJobs.length+' 条';
    el('empty').hidden=visible.length>0;
    el('empty').textContent=nativeJobs.length?'没有匹配的评估记录。':'暂无 2026 评估记录。';
    const list=el('runs'), scroll=list.scrollTop;
    const groups=new Map();
    for(const job of visible){const task=job.task_id||'未记录任务';if(!groups.has(task))groups.set(task,[]);groups.get(task).push(job);}
    const card=job=>{
      const ms=nativeMetrics(job), known=ms.filter(m=>typeof m.success==='boolean'), qs=ms.filter(m=>typeof m.q_score==='number'&&Number.isFinite(m.q_score));
      return '<button type="button" class="run-card'+(job.id===nativeSelected?' selected':'')+'" data-native-job="'+escape(job.id)+'" aria-pressed="'+String(job.id===nativeSelected)+'"><div class="run-card-top"><div class="run-group">'+escape(job.task_id||'原生评估')+'</div>'+statusBadge(job.state)+'</div><div class="run-name">'+escape(nativeTitle(job))+'</div><div class="subtle">'+escape([nativeRTC(job),job.attempt!=null?'尝试 '+job.attempt:null].filter(Boolean).join(' · '))+'</div><div class="run-numbers"><div><span>平均 Q</span>'+escape(qs.length?(qs.reduce((s,m)=>s+m.q_score,0)/qs.length).toFixed(3):'—')+'</div><div><span>成功率</span>'+escape(known.length?(100*known.filter(m=>m.success).length/known.length).toFixed(0)+'%':'—')+'</div><div><span>有效回合</span>'+ms.length+'</div></div><div class="run-card-bottom"><span>'+escape(job.started_at||'')+'</span></div></button>';
    };
    const filtering=Boolean(search||filter);
    list.innerHTML=visible.length?'<details class="version-group" data-native-group="version"'+(filtering||nativeGroupOpen.get('version')!==false?' open':'')+'><summary>V1.2 · N1.7 <small>'+visible.length+' 次</small></summary><div class="version-runs">'+[...groups].map(([task,entries])=>'<details class="result-task-group" data-native-group="'+escape('task:'+task)+'"'+(filtering||nativeGroupOpen.get('task:'+task)!==false?' open':'')+'><summary>'+escape(task)+'<small>'+entries.length+' 次</small></summary><div class="result-task-runs">'+entries.map(card).join('')+'</div></details>').join('')+'</div></details>':'';
    list.querySelectorAll('[data-native-group]').forEach(group=>group.ontoggle=()=>{if(!filtering&&group.isConnected)nativeGroupOpen.set(group.dataset.nativeGroup,group.open);});
    list.scrollTop=scroll;
    list.querySelectorAll('[data-native-job]').forEach(button=>button.onclick=()=>{nativeSelected=button.dataset.nativeJob;nativeEpisode=0;nativeTab='episodes';renderNativeResults();});
    const job=nativeResultJob(), ms=nativeMetrics(job), known=ms.filter(m=>typeof m.success==='boolean'), qs=ms.filter(m=>typeof m.q_score==='number'&&Number.isFinite(m.q_score)), successes=known.filter(m=>m.success).length;
    if(nativeEpisode>=ms.length)nativeEpisode=0;
    el('detail-path').textContent=job?'V1.2 / N1.7 · B1K-2026':'选择一次评估';
    el('detail-title').textContent=job?nativeTitle(job):'运行详情';
    el('detail-subtitle').textContent=job?[job.started_at,nativeRTC(job),job.attempt!=null?'尝试 '+job.attempt:null,job.notes].filter(Boolean).join(' · '):'';
    el('detail-status').innerHTML=job?statusBadge(job.state):'';
    el('detail-mode').textContent=job?'原生评估 · '+nativeStatus(job):'';
    el('result-export-analysis').disabled=!job;
    el('evaluation-actions').innerHTML='';
    const vals=[['任务成功率',known.length?(100*successes/known.length).toFixed(1)+'%':'—',known.length?successes+' / '+known.length+' 已判定':'尚无已判定结果'],['有效回合',job?String(ms.length):'—','原生回合记录'],['平均 Q',qs.length?(qs.reduce((s,m)=>s+m.q_score,0)/qs.length).toFixed(3):'—',qs.length+' / '+ms.length+' 已记录'],['动作步',ms.length?String(ms.reduce((s,m)=>s+(Number.isFinite(m.steps)?m.steps:0),0)):'—','不代表任务完成度']];
    el('summary').innerHTML=vals.map(([label,value,hint],i)=>'<div class="metric '+(i===0?'primary':'')+'"><label>'+escape(label)+'</label><strong>'+escape(value)+'</strong><small>'+escape(hint)+'</small></div>').join('');
    el('details').innerHTML=job?'<h2 class="block-title">回合记录 <small>'+ms.length+' 集 · 点击编号查看录像</small></h2><div class="table-wrap episode-table"><table class="table-small"><thead><tr><th>回合 / 实例</th><th>结果</th><th>终态 Q</th><th>动作步</th></tr></thead><tbody>'+(ms.map((m,i)=>'<tr><td><button type="button" class="episode-button" data-native-episode="'+i+'">第 '+(i+1)+' 集</button><div class="subtle">实例 '+escape(m.instance_id??'—')+'</div></td><td>'+nativeOutcome(m)+'</td><td>'+escape(m.q_score??'—')+'</td><td>'+escape(m.steps??'—')+'</td></tr>').join('')||'<tr><td colspan="4" class="empty">尚无原生回合指标</td></tr>')+'</tbody></table></div><p class="subtle">回合完成不代表任务成功；Q 为终态目标条件得分。</p>':'<div class="empty">选择一条评估记录</div>';
    el('details').querySelectorAll('[data-native-episode]').forEach(b=>b.onclick=()=>{nativeEpisode=Number(b.dataset.nativeEpisode);nativeTab='media';renderNativeResults();});
    const artifacts=(job?.artifacts||[]).filter(a=>nativeArtifact(a));
    const videos=artifacts.filter(a=>a.path?.endsWith('.mp4')), m=ms[nativeEpisode];
    const video=m?videos.find(a=>String(a.path).includes('_'+m.instance_id+'_'))||(ms.length===1&&videos.length===1?videos[0]:null):null;
    const source=video?nativeArtifact(video):'';
    const picker=el('episode-select');picker.innerHTML=ms.map((item,i)=>'<option value="'+i+'">第 '+(i+1)+' 集 · 实例 '+escape(item.instance_id??'—')+' · '+nativeOutcome(item)+'</option>').join('');
    picker.disabled=!ms.length;picker.value=String(nativeEpisode);
    picker.onchange=()=>{nativeEpisode=Number(picker.value);renderNativeResults();};
    el('episode-summary').innerHTML=[['本集结果',m?nativeOutcome(m):'—'],['Q 分数',m?.q_score??'—'],['动作步',m?.steps??'—']].map(([k,v])=>'<span>'+escape(k)+' <strong>'+escape(v)+'</strong></span>').join('');
    const player=el('video-player');el('video-select').hidden=true;
    if(source!==nativeVideo||player.getAttribute('src')!==(source||null)){
      player.pause();if(source)player.src=source;else player.removeAttribute('src');player.load();nativeVideo=source;
    }
    player.hidden=!source;
    el('video-empty').textContent=source?'原生完整录像':'暂无对应回合录像';
    el('video-location').textContent=video?.path||'';
    const facts=[['权重来源',job?nativeWeight(job):null],['Checkpoint',job?.policy_identity?.checkpoint],['权重 SHA256',job?.checkpoint_sha256||job?.policy_identity?.checkpoint_sha256],['源码版本',job?.source_revision||job?.policy_identity?.source?.revision],['所属训练',job?.policy_identity?.training_id],['指令模式',job?nativeLanguage(job):null],['任务指令',job?.language?.text_prompt],['RTC',job?nativeRTC(job):null],['公共测试实例序号',job?.instance],['尝试编号',job?.attempt],['评估协议',job?.protocol],['运行备注',job?.notes],['归档目录',job?.folder],['作业 ID',job?.id],['状态',job?nativeStatus(job):null]];
    el('configuration-details').innerHTML=job?'<div class="facts">'+facts.map(([k,v])=>'<div class="fact"><label>'+escape(k)+'</label><strong>'+escape(v??'—')+'</strong></div>').join('')+'</div><div class="launch-job-artifacts">'+artifacts.filter(a=>!a.path?.endsWith('.mp4')).map(a=>'<a target="_blank" rel="noopener" href="'+escape(nativeArtifact(a))+'">'+escape(a.label||a.path)+'</a>').join(' · ')+'</div>':'';
    el('log').textContent=job?.log_tail||'暂无内联日志；可在配置中打开原生记录与日志。';
    const episodeKey=job?.native_episode_keys?.[nativeEpisode];
    if(episodeKey)showAnnotation('b1k2026',job,episodeKey,el('pane-media'));else hideAnnotation();
    showComparison(job);
    nativeSetTab(nativeTab);
  }
  async function refreshNative(){
    if(nativeRefresh)return nativeRefresh;
    nativeRefresh=(async()=>{
      try{
        const response=await fetch('/api/launch/jobs?benchmark=b1k2026',{cache:'no-store'}),data=await response.json();
        if(!response.ok||!Array.isArray(data.jobs))throw Error(data.error||'2026 评估记录不可查');
        nativeJobs=data.jobs.filter(job=>job.kind==='b1k2026_websocket').sort((a,b)=>(b.started_at||'').localeCompare(a.started_at||''));
        if(benchmark!=='b1k2026')return;
        renderNativeResults();el('evaluation-action-message').textContent='';
        el('caption').textContent='B1K-2026 · '+nativeJobs.filter(job=>job.native_metrics?.length).length+' 条有效回合';
      }catch(error){if(benchmark==='b1k2026'&&page==='results')el('evaluation-action-message').textContent='读取失败：'+error.message;}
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
    for(const [id,kind] of [['bench-libero-start','libero'],['bench-code-start',el('bench-code-kind').value]]){
      const item=options?.catalog.find(c=>c.id===kind);
      el(id).disabled=busy||anyRunning||!item?.available||!options?.gpus.length;
      el(id).title=anyRunning?'已有快速检查运行中':!item?.available?'缺少依赖：'+(item?.missing||[]).join('、'):'';
    }
    el('bench-libero-preview').disabled=busy;
    window.liberoWorkflow?.buttons({busy,anyRunning,options});
  }
  async function refresh(){
    if(benchmark==='b1k2026')return refreshNative();
    if(refreshing)return;refreshing=true;
    try{
      if(!options)await loadOptions();
      const previous=jobs; jobs=(await api('jobs')).jobs;
      if(Date.now()-optionsAt>20000 || previous.some(j=>running(j.status)&&jobs.some(n=>n.id===j.id&&!running(n.status))))await loadOptions();
      renderList();setButtons();
      if(selectedId){const requested=selectedId;const result=await api('detail?run='+encodeURIComponent(requested));if(requested===selectedId){detail=result;renderDetail();}}
    }catch(error){message(page==='training'?(benchmark==='libero'?'libero-training-message':'bench-code-message'):page==='launch'?'bench-libero-message':'bench-detail-message',error.message,true);}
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
  function renderDetail(){
    if(!detail || detail.job.id!==selectedId){
      hideAnnotation();el('bench-export').disabled=true;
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
      hideAnnotation();
      el('bench-pane-cameras').querySelector('video')?.pause();
      el('bench-pane-cameras').innerHTML=frames.length?'<div class="bench-camera-grid">'+frames.map(f=>'<figure><img loading="lazy" alt="Task'+f.task+' '+escape(f.camera)+' '+escape(f.when)+'" src="/api/benchmarks/image?run='+encodeURIComponent(j.id)+'&file='+encodeURIComponent(f.file)+'"><figcaption>Task'+f.task+' · '+(f.when==='start'?'初始':'结束')+' · '+(f.camera==='agentview'?'外部相机':'腕部相机')+'</figcaption></figure>').join('')+'</div>':'<div class="bench-empty">本记录没有相机截图。网页新启动的 LIBERO 检查会保存起止画面。</div>';
      el('bench-raw').textContent=JSON.stringify(detail.reports,null,2);
      window.liberoWorkflow?.detail(j,detail.reports);
    }
    el('bench-export').disabled=false;
    const log=el('bench-log'), atBottom=log.scrollHeight-log.scrollTop-log.clientHeight<35;
    if(log.textContent!==detail.log){log.textContent=detail.log;if(atBottom)log.scrollTop=log.scrollHeight;}
    el('bench-config').textContent=JSON.stringify(detail.plan||j.config,null,2);
  }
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
  el('n17-to-results').onclick=()=>selectPage('results');
  el('bench-to-launch').onclick=()=>selectPage('launch');el('bench-to-results').onclick=()=>selectPage('results');
  el('bench-run-new').onclick=()=>{selectPage(benchmark==='b1k'?'training':'launch');if(benchmark==='b1k')checks.open=true;};
  el('bench-switch-libero').onclick=()=>{el('benchmark-choice').value='libero';changeBenchmark();};
  el('bench-policy-results').onclick=()=>{resultMode='policy';selectPage('results');};
  el('bench-code-results').onclick=showCodeResults;el('bench-code-history').onclick=showCodeResults;
  el('bench-suite').onchange=updateTasks;
  el('bench-gpu-refresh').onclick=()=>loadOptions().catch(e=>message('bench-libero-message',e.message,true));
  el('bench-code-kind').onchange=()=>{const action=el('bench-code-kind').value==='action';el('bench-arm-field').hidden=!action;el('bench-code-steps-field').hidden=!action;setButtons();};
  el('bench-libero-form').onsubmit=e=>{e.preventDefault();void launch('libero');};
  el('bench-libero-preview').onclick=()=>void launch('libero',true);
  el('bench-code-form').onsubmit=e=>{e.preventDefault();void launch(el('bench-code-kind').value);};
  el('bench-search').oninput=()=>{renderList();void refresh();};
  el('bench-job-list').onclick=e=>{const button=e.target.closest('[data-run]');if(button){selectedId=button.dataset.run;detail=null;renderList();renderDetail();void refresh();}};
  document.querySelectorAll('[data-bench-tab]').forEach(button=>button.onclick=()=>{tab=button.dataset.benchTab;if(tab!=='cameras')el('bench-pane-cameras').querySelector('video')?.pause();document.querySelectorAll('[data-bench-tab]').forEach(b=>b.setAttribute('aria-selected',String(b.dataset.benchTab===tab)));for(const name of ['metrics','cameras','logs'])el('bench-pane-'+name).hidden=name!==tab;});
  el('bench-export').onclick=()=>{if(detail&&detail.job.id===selectedId)exportRecord(detail,benchmark);};
  el('bench-stop').onclick=async()=>{if(!detail)return;el('bench-stop').disabled=true;try{await api('stop',{run:detail.job.id});await refresh();}catch(e){message('bench-detail-message',e.message,true);el('bench-stop').disabled=false;}};
  window.benchmarkWorkbench={selectRun:async target=>{
    if(benchmark==='b1k2026'){await refreshNative();if(!nativeJobs.some(j=>j.id===target.run))throw Error('找不到原生评估记录');el('run-search').value='';el('status-filter').value='';nativeSelected=target.run;nativeEpisode=0;nativeTab='episodes';renderNativeResults();}
    else if(benchmark==='libero'){const catalog=await api('jobs');jobs=catalog.jobs;const value=await api('detail?run='+encodeURIComponent(target.run));if(!jobs.some(j=>j.id===target.run&&j.kind?.startsWith('libero')))throw Error('找不到 LIBERO 记录');selectedId=target.run;detail=value;renderList();renderDetail();}
    else throw Error('当前 Benchmark 尚未支持该记录');
  },route,isNative,refresh,current:()=>benchmark,renderNativeResults,nativeSetTab,nativeResultJob,liberoAnnotation,run,loadOptions,options:()=>options,updateButtons:setButtons,trainingReady:()=>{const sidebar=el('page-training').querySelector('.run-browser');if(sidebar)sidebar.append(checks);return route(page);}};
  el('benchmark-choice').value=benchmark;
  if(typeof agentBoardPage==='undefined'||!agentBoardPage)changeBenchmark(true);
  setInterval(()=>{if(!workspace.hidden||(!checks.hidden&&checks.open))void refresh();},4000);
})();
