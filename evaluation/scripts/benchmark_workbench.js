(() => {
function startBenchmarkWorkbench(shared) {
const {benchmarkEscape, benchmarkNumber, benchmarkMetrics, benchmarkTable}=shared;
if(typeof module!=='undefined' && module.exports) module.exports={benchmarkMetrics,benchmarkTable};
else Object.assign(globalThis,{benchmarkEscape,benchmarkNumber,benchmarkMetrics,benchmarkTable});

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
  const nativeGroupOpen=new Map();
  const runAnnotations=new Map();
  const reviewReads=new Map();
  async function humanReview(run){
    const old=reviewReads.get(run);
    if(old&&Date.now()-old.at<30000)return old.promise;
    const promise=(async()=>{const response=await fetch('/api/human-review?'+new URLSearchParams({run}),{cache:'no-store'});
      const data=await response.json();if(!response.ok||data.error)throw Error(data.error||'回合标注读取失败');return data;})();
    reviewReads.set(run,{at:Date.now(),promise});
    try{return await promise;}catch(error){reviewReads.delete(run);throw error;}
  }
  const annotationRunKey=(kind,run)=>JSON.stringify([kind,run]);
  async function annotationAPI(target){
    const response=await fetch('/api/workbench/annotations?'+new URLSearchParams(target),{cache:'no-store'});
    const data=await response.json();if(!response.ok||data.error)throw Error(data.error||'历史标注读取失败');return data;
  }
  async function hydrateAnnotations(records){
    return Promise.all(records.map(async record=>{
      const key=annotationRunKey(record._benchmark,record._raw.id);
      if(!runAnnotations.has(key))runAnnotations.set(key,annotationAPI({benchmark:record._benchmark,run:record._raw.id}).then(d=>d.annotations||{}).catch(error=>{runAnnotations.delete(key);throw error;}));
      try{
        window.workbenchBenchmarks.annotate(record,await runAnnotations.get(key));
        const data=await humanReview(record._folder);
        for(const e of record._episodes||[]){
          const value=data.episodes?.[(record._benchmark==='b1k2026'?'native:':'')+e._annotation_key];
          if(value){e.notes=value.notes?.notes??e.notes??'';e.human_reviewed=Boolean(value.reviewed)&&!value.needs_update;e.human_review_needs_update=Boolean(value.needs_update);}
        }
        return record;
      }
      catch(error){record._annotation_error=error.message;return record;}
    }));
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
      el('service-overview').hidden=false;el('gpu-overview').hidden=false;
      stopPreview();
      if(page==='launch'){
        if(!['new','resume'].includes(el('launch-kind').value))el('launch-kind').value='new';
        for(const option of el('inference-device').options)option.hidden=option.disabled=!['local','a100'].includes(option.value);
        if(!['local','a100'].includes(el('inference-device').value)){
          void selectInferenceDevice('a100');
        }
        if(Number(el('inference-port').value)<8000)el('inference-port').value='8033';
        updateInferenceDiagnostics();
        if(el('launch-device').value!=='local'){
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
    el('service-overview').hidden=false;
    el('gpu-overview').hidden=false;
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
      inferenceTargetSecond=false;el('launch-second-service').value='';el('inference-target-hint').textContent='就绪后自动关联评估';
      for(const id of ['inference-checkpoint','inference-source','inference-python'])el(id).value='';
      selectLaunchView('overview');
      window.workbenchResults?.set([]);renderLaunchOverview();
    }
    if(updateURL){const url=new URL(location.href);url.searchParams.set('benchmark',benchmark);history.replaceState(null,'',url);}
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
  // Native records feed the same review, preview and comparison components.
  const nativeOutcome=m=>m?.success===true?'成功':m?.success===false?'失败':'未判定';
  const nativeMetrics=job=>Array.isArray(job?.native_metrics)?job.native_metrics:[];
  const nativeResultJob=()=>window.workbenchResults?.current()?._raw||null;
  function nativeSetTab(name){window.workbenchResults?.tab(name);}
  function renderNativeResults(){
    if(benchmark!=='b1k2026')return;
    const adapter=window.workbenchBenchmarks.get(benchmark).results;
    window.workbenchResults?.set(nativeRecords,nativeSelected?benchmark+'/'+nativeSelected:undefined);
    renderLaunchTemplates();
    nativeSelected=null;
  }
  async function refreshNative(){
    if(nativeRefresh)return nativeRefresh;
    nativeRefresh=(async()=>{
      try{
        const response=await fetch('/api/launch/jobs?benchmark=b1k2026',{cache:'no-store'}),data=await response.json();
        if(!response.ok||!Array.isArray(data.jobs))throw Error(data.error||'2026 评估记录不可查');
        nativeJobs=data.jobs.filter(job=>job.kind==='b1k2026_websocket'&&job.version!=='V_1_2').sort((a,b)=>(b.started_at||'').localeCompare(a.started_at||''));
        const adapter=window.workbenchBenchmarks.get('b1k2026').results;
        nativeJobs=await Promise.all(nativeJobs.map(job=>adapter.enrich(job)));
        if(benchmark!=='b1k2026'||page!=='results')return;
        nativeRecords=nativeJobs.map(adapter.normalize);
        renderNativeResults();el('evaluation-action-message').textContent='';
        el('caption').textContent='B1K-2026 · '+nativeJobs.filter(job=>job.native_metrics?.length).length+' 条有效回合';
        const records=nativeRecords;
        void hydrateAnnotations(records).then(()=>{if(benchmark==='b1k2026'&&page==='results'&&nativeRecords===records)renderNativeResults();});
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
        sharedLiberoResults=await hydrateAnnotations(records.map(window.workbenchBenchmarks.get('libero').results.normalize).filter(Boolean));
        if(scope!==benchmark||page!=='results')return;
        window.workbenchResults?.set(sharedLiberoResults);setButtons();return;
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
  window.benchmarkWorkbench={selectRun:async target=>{
    if(benchmark==='b1k2026'){await refreshNative();if(!nativeJobs.some(j=>j.id===target.run))throw Error('找不到原生评估记录');el('run-search').value='';el('status-filter').value='';nativeSelected=target.run;nativeEpisode=0;nativeTab='episodes';renderNativeResults();}
    else if(benchmark==='libero'){await refresh();window.workbenchResults.select('libero/'+target.run);}
    else throw Error('当前 Benchmark 尚未支持该记录');
  },restoreFromURL:()=>{
    const requested=new URLSearchParams(location.search).get('benchmark');
    const target=Array.from(el('benchmark-choice').options).some(option=>option.value===requested)?requested:'b1k2026';
    el('benchmark-choice').value=target;
    if(target!==benchmark)changeBenchmark(false,false,workbenchPageFromURL());
    else selectPage(workbenchPageFromURL(),false);
  },invalidateReview:run=>reviewReads.delete(run),route,isNative,refresh,current:()=>benchmark,renderNativeResults,nativeSetTab,nativeResultJob,run,loadOptions,options:()=>options,updateButtons:setButtons,trainingReady:()=>{const slot=el('train-development-slot');if(slot){slot.append(checks);checks.open=false;}return route(page);}};
  el('benchmark-choice').value=benchmark;
  if(typeof agentBoardPage==='undefined'||!agentBoardPage)changeBenchmark(true);
  setInterval(()=>{if(!document.hidden&&(!workspace.hidden||(benchmark==='b1k'&&!checks.hidden&&checks.open)))void refresh();},4000);
})();
}
if (typeof module !== 'undefined' && module.exports) {
  const located=typeof __filename==='string' && __filename.endsWith('/benchmark_workbench.js');
  startBenchmarkWorkbench(require(located?'../../workbench/ui/benchmark_results_shared.js':process.cwd()+'/workbench/ui/benchmark_results_shared.js'));
} else if (globalThis.__memoryvlaBenchmarkResults) {
  startBenchmarkWorkbench(globalThis.__memoryvlaBenchmarkResults);
} else if (typeof document !== 'undefined' && document.currentScript?.src) {
  const helper=document.createElement('script');
  helper.src=new URL('../../workbench/ui/benchmark_results_shared.js',document.currentScript.src).href;
  helper.onload=()=>startBenchmarkWorkbench(globalThis.__memoryvlaBenchmarkResults);
  document.head.appendChild(helper);
}
})();
