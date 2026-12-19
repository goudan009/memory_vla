/* Shared header for the experiment directory and every operational page. */
(() => {
  'use strict';
  const header = document.querySelector('header[data-workbench-shell]');
  const experiment = header.dataset.workbenchShell === 'experiment';
  const pages = [
    {id:'experiment', label:'实验管理', short:'实验'},
    {id:'training', label:'模型训练', short:'训练'},
    {id:'launch', label:'推理评估', short:'评估'},
    {id:'results', label:'结果分析', short:'结果'},
    {id:'registry', label:'资源管理', short:'资源'}
  ];
  const paperPage = {id:'paper', label:'论文稿件', short:'论文'};
  const initialWorkspace = experiment && new URLSearchParams(location.search).get('section')==='paper' ? 'paper' : 'experiment';
  if (experiment) document.body.dataset.workbenchSection=initialWorkspace;
  const benchmarks = [
    ['b1k2026','BEHAVIOR-1K 2026'], ['b1k','BEHAVIOR-1K 2025 · 历史'],
    ['libero','LIBERO'], ['mikasa','MIKASA-Robo · 待接入'], ['simpler','SimplerEnv · 待接入']
  ];
  const label = page => '<span class="nav-label-full">'+page.label+'</span><span class="nav-label-short">'+page.short+'</span>';
  const options = (experiment ? [['all','全部 Benchmark'], ...benchmarks] : benchmarks)
    .map(([id,title])=>'<option value="'+id+'">'+title+'</option>').join('');
  header.innerHTML = '<a class="brand wb-brand" href="/workbench"><span class="brand-mark" aria-hidden="true">W</span><div><h1>4090 工作台</h1><div id="caption" class="sr-only" role="status"></div></div></a>'+
    '<nav id="nav" class="page-nav" aria-label="工作台页面"><div class="wb-primary-nav" role="group" aria-label="科研工作区"><a class="page-nav-link wb-nav-item" id="page-tab-ai" href="/workbench" aria-label="实验管理" title="实验管理">'+label(pages[0])+'</a>'+
    '<a class="page-nav-link wb-nav-item" id="page-tab-paper" href="/workbench?section=paper" aria-label="论文稿件" title="论文稿件">'+label(paperPage)+'</a></div>'+
    '<div class="page-tabs" role="'+(experiment?'group':'tablist')+'" aria-label="运行与资源">'+pages.slice(1).map(page=>'<button type="button" class="wb-nav-item" id="page-tab-'+page.id+'" data-page="'+page.id+'" aria-label="'+page.label+'" title="'+page.label+'"'+(experiment?'':' role="tab" aria-controls="page-'+page.id+'" aria-selected="false" tabindex="-1"')+'>'+label(page)+'</button>').join('')+'</div></nav>'+
    '<div class="wb-benchmark-slot"><div id="benchmark-selector" class="benchmark-switch"><label for="benchmark-choice"><span class="wb-benchmark-label">Benchmark</span><select id="benchmark-choice" aria-label="Benchmark">'+options+'</select></label><div hidden><strong id="benchmark-capability"></strong><p id="benchmark-description"></p></div></div></div>'+
    '<div class="header-actions"><button id="open-device-dialog" type="button" aria-haspopup="dialog" aria-controls="device-dialog" title="设备与运行进程">设备<span id="wb-device-count"></span><span class="wb-device-status"><span id="device-alert-dot" hidden aria-label="部分设备不可查"></span></span></button><button id="open-engineering-status" type="button" aria-haspopup="dialog" aria-controls="engineering-status-dialog" title="工程状态"><span class="wb-eng-label-full">工程状态</span><span class="wb-eng-label-short">工程</span></button><button id="open-notifications" type="button" aria-haspopup="dialog" aria-controls="notifications-dialog">通知</button><button id="install-workbench" type="button" hidden>安装应用</button><button id="refresh" type="button" aria-label="手动刷新" title="手动刷新">↻</button></div>';
  const notificationScript=document.createElement('script');
  notificationScript.src='/notifications.js?ui=2';
  notificationScript.onerror=()=>{const button=document.getElementById('open-notifications');button.disabled=true;button.title='通知模块暂不可用';};
  document.head.append(notificationScript);
  function setPage(id) {
    for (const [linkId, section] of [['page-tab-ai','experiment'],['page-tab-paper','paper']]) {
      const link=document.getElementById(linkId);
      if (id===section) link.setAttribute('aria-current','page');
      else link.removeAttribute('aria-current');
    }
    for (const button of header.querySelectorAll('[role="tab"][data-page]')) button.setAttribute('aria-selected', String(button.dataset.page===id));
  }
  if (!experiment) {
    const list=header.querySelector('.page-tabs');
    const tabs=Array.from(list.querySelectorAll('[role="tab"][data-page]'));
    const tabStop=target=>{for(const tab of tabs)tab.tabIndex=tab===target?0:-1;};
    const resetTabStop=()=>tabStop(tabs.find(tab=>tab.getAttribute('aria-selected')==='true')||tabs[0]);
    resetTabStop();
    new MutationObserver(resetTabStop).observe(list,{subtree:true,attributes:true,attributeFilter:['aria-selected']});
    list.addEventListener('focusout',event=>{if(!list.contains(event.relatedTarget))resetTabStop();});
    list.addEventListener('click', event => {
      const button = event.target.closest('[data-page]');
      if (button) window.selectPage(button.dataset.page);
    });
    list.addEventListener('keydown', event => {
      const index=tabs.indexOf(event.target.closest('[role="tab"][data-page]'));
      if(index===-1||event.altKey||event.ctrlKey||event.metaKey||event.shiftKey)return;
      const next=({ArrowLeft:(index+tabs.length-1)%tabs.length,ArrowRight:(index+1)%tabs.length,Home:0,End:tabs.length-1})[event.key];
      if(next===undefined)return;
      event.preventDefault();
      tabStop(tabs[next]);
      tabs[next].focus();
    });
  }
  for (const link of header.querySelectorAll('.wb-brand,#page-tab-ai')) link.addEventListener('click', event => {
    if (experiment) return; // The workspace controller preserves in-page state.
    const params = new URLSearchParams(location.search);
    const query = new URLSearchParams({benchmark:window.benchmarkWorkbench?.current()||document.getElementById('benchmark-choice').value});
    const node = params.get(experiment?'node':'lineage_node');
    if (node) query.set('node', node);
    event.currentTarget.href = '/workbench?'+query;
  });
  // The same read-only device window on the experiment and operational pages.
  const escape = v => String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const machines=[['remote','a100','A100'],['local','local','4090'],['a6000','a6000','RTX 6000 Ada']];
  const deviceStates={ready:'已就绪',running:'运行中',training:'训练中',starting:'启动中',loading:'加载中',stopping:'停止中',pausing:'暂停中',queued:'排队中',pending:'等待中',started:'已提交',submitted:'已提交',launching:'启动中',waiting:'等待资源',initializing:'初始化中',resuming:'正在恢复',waiting_for_gpus:'等待GPU',waiting_for_four_runs:'等待前置训练',saving_checkpoint:'保存权重中',validating:'验证中',paired_validation_barrier:'等待联合验证',converting:'转换中',syncing:'传输中'};
  const waiting=new Set(['queued','pending','submitted','waiting','waiting_for_gpus','waiting_for_four_runs','paired_validation_barrier']);
  const active=new Set(Object.keys(deviceStates));
  const terminal=new Set(['complete','completed','failed','stopped','cancelled','interrupted','exited','paused','timeout']);
  Object.assign(deviceStates,{complete:'已完成',completed:'已完成',failed:'失败',stopped:'已停止',cancelled:'已取消',interrupted:'已中断',exited:'已退出',paused:'已暂停',timeout:'超时'});
  const isConsumer=j=>j._kind==='evaluation'||j._kind==='benchmark'||j._kind==='pipeline';
  // Pipeline submission receipts are not live jobs. Only a pending launch is.
  const livePipelineStates=new Set(['queued','starting','loading','initializing']);
  const isActive=j=>j._kind==='pipeline'?livePipelineStates.has(stateOf(j)):!terminal.has(stateOf(j))&&(active.has(stateOf(j))||j.worker_alive===true||j.progress?.worker_alive===true);
  const isPipeline=j=>j._kind==='pipeline';
  const dateValue=v=>typeof v==='string'?Date.parse(v.replace(' ','T')):NaN;
  const endpointList=j=>{const c=j.config||{},q=j.request?.evaluation||j.request||{},p=[j.policy_identities,c.policy_identities,q.policy_identities,j.policy_endpoints,c.policy_endpoints,q.policy_endpoints,j.policy_identity,c.policy_identity].find(x=>Array.isArray(x)?x.length:x&&Object.keys(x).length);return (Array.isArray(p)?p:p?[p]:[{host:j.policy_host||c.policy_host||q.policy_host,port:j.policy_port??c.policy_port??q.policy_port??(j._kind==='benchmark'?c.port:null)}]).filter(Boolean).map(e=>({...e,...Object.fromEntries(['host','port','pid','start_ticks'].filter(k=>e[k]==null&&e.external_process?.[k]!=null).map(k=>[k,e.external_process[k]]))})).filter(e=>e.port!=null);};
  function consumerMatch(service,consumer,services){
    if(!isConsumer(consumer))return false;
    const started=dateValue(service.started_at),created=dateValue(consumer.started_at||consumer.created_at||consumer.config?.created_at);
    return endpointList(consumer).some(e=>{
      if(Number(e.port)!==Number(service.port??service.policy_port))return false;
      if(e.host&&e.host!==service.host)return false;
      if(e.pid!=null&&String(e.pid)!==String(service.pid))return false;
      if(e.start_ticks!=null&&String(e.start_ticks)!==String(service.start_ticks))return false;
      const sha=e.checkpoint_sha256||consumer.checkpoint_sha256||consumer.config?.checkpoint_sha256;
      if(sha&&service.checkpoint_sha256&&sha!==service.checkpoint_sha256)return false;
      const exact=e.pid!=null&&e.start_ticks!=null;
      // Port-only diagnostics are candidates, not proven process identities.
      // Exclude previous lifetimes and ambiguous same-port services.
      if(!exact&&(!Number.isFinite(started)||!Number.isFinite(created)||created<started))return false;
      if(!e.host&&services.filter(s=>Number(s.port??s.policy_port)===Number(e.port)).length!==1)return false;
      return true;
    });
  }
  function consumerStatus(service,consumers,services,unknown){
    const matches=consumers.filter(j=>consumerMatch(service,j,services));
    // Device panel is live-only. Terminal receipts remain in experiment history.
    const current=matches.filter(isActive);
    return {rows:current,unknown:unknown||(!current.length&&consumers.some(j=>isActive(j)&&!endpointList(j).length))};
  }
  const machineLabel=d=>machines.find(m=>m[1]===d)?.[2]||String(d||'设备未知');
  const kinds={training:'训练',inference:'推理',evaluation:'评估',benchmark:'仿真诊断',pipeline:'评估启动',plan:'待评估'};
  const stateOf=j=>j.state||j.status||'unknown';
  const isWaiting=j=>waiting.has(stateOf(j))&&j.worker_alive!==true&&j.progress?.worker_alive!==true;
  const number=v=>v!==null&&v!==undefined&&v!==''&&Number.isFinite(Number(v))?Number(v):null;
  const gpuIds=j=>{const v=j.gpus??j.gpu_index??j.gpu??j.config?.gpu??j.request?.evaluation?.gpus;return (Array.isArray(v)?v:v==null?[]:String(v).split(',')).map(number).filter(v=>v!==null&&Number.isInteger(v)&&v>=0);};
  let snapshot={}, jobs=[], evaluationPlans=[], failures=[], pending=null, timer=null, mounted=false, paintFrame=0, sampled=false, sampledAt=null;
  const jobSnapshots=new Map(), sourceTimes=new Map(), sourceFailures=new Map(), painted=new Map();
  let gpuReadAt=0, lastReadAt=0;
  const byId=id=>document.getElementById(id);
  function paintHtml(id,html){const el=byId(id);if(el&&painted.get(id)!==html){el.innerHTML=html;painted.set(id,html);}}
  function paintText(id,text){const el=byId(id);if(el&&el.textContent!==String(text))el.textContent=text;}
  function mountDevices(){
    if(mounted)return;
    const dialog=document.getElementById('device-dialog');if(!dialog)return;
    mounted=true;dialog.classList.add('wb-device-dialog','wb-status-dialog');dialog.setAttribute('aria-labelledby','device-dialog-title');
    const refreshIcon='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 7v5h-5M4 17v-5h5M5 8a8 8 0 0 1 13-3l2 3M4 16l2 3a8 8 0 0 0 13-3"/></svg>';
    const closeIcon='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" aria-hidden="true"><path d="m6 6 12 12M18 6 6 18"/></svg>';
    dialog.innerHTML='<div class="wb-status-head"><h2 id="device-dialog-title">设备与作业</h2><div class="wb-status-tools"><small id="gpu-summary-status" role="status">读取中</small><button id="wb-device-refresh" type="button" title="刷新" aria-label="刷新">'+refreshIcon+'</button><button id="close-device-dialog" type="button" title="关闭" aria-label="关闭">'+closeIcon+'</button></div></div><div class="wb-status-layout"><div class="wb-status-main"><div id="wb-job-totals" class="wb-job-totals"></div><section class="wb-status-section"><h3>当前评估</h3><div id="wb-evaluation-jobs"></div><div id="wb-episode-legend" class="wb-episode-legend" hidden><span><i class="success"></i>成功</span><span><i class="failure"></i>失败</span><span><i class="running"></i>执行</span><span><i class="waiting"></i>等待</span><span><i class="invalid"></i>无效</span></div><h3 class="wb-section-gap">当前训练</h3><div id="wb-running-jobs"></div><details id="wb-queued-section" class="wb-status-fold wb-section-gap" hidden><summary id="wb-queued-heading">等待作业</summary><div id="wb-queue-status" role="status"></div><div id="wb-queued-jobs"></div></details><details class="wb-status-fold wb-section-gap"><summary id="wb-inference-heading">推理服务</summary><div id="wb-inference-jobs"></div></details></section></div><aside class="wb-status-aside"><div class="wb-status-aside-head"><h3>计算资源</h3><small>显存 / 利用率</small></div><div class="wb-status-hosts">'+machines.slice(0,2).map(([side,,label])=>'<section class="wb-status-host"><h4>'+label+'<small id="'+side+'-gpu-time"></small></h4><div id="'+side+'-gpus" class="wb-device-gpus"></div></section>').join('')+'</div><details id="wb-optional-device" class="wb-status-fold"><summary>A6000</summary><div id="a6000-gpus" class="wb-device-gpus"></div></details><details id="wb-process-details" class="wb-status-fold" hidden><summary id="wb-process-summary">其他进程</summary><div id="wb-other-processes"></div></details></aside></div>';
    document.getElementById('open-device-dialog').onclick=()=>{if(!dialog.open)dialog.showModal();paintDevices();void refreshDevices();clearInterval(timer);timer=setInterval(()=>{if(!document.hidden&&dialog.open)void refreshDevices();},15000);};
    document.getElementById('close-device-dialog').onclick=()=>dialog.close();
    document.getElementById('wb-device-refresh').onclick=()=>void refreshDevices(true);
    dialog.addEventListener('close',()=>clearInterval(timer));
    dialog.addEventListener('click',async event=>{
      const b=event.target.closest('button[data-queue-action]');if(!b||b.disabled)return;
      const action=b.dataset.queueAction;
      if(action==='cancel'&&!window.confirm('取消该排队项？已有权重和评估结果不受影响。'))return;
      if(action==='pause'&&!window.confirm('暂停当前评估？已完成回合保留，当前未完成回合可能需要重跑。'))return;
      const body={plan_id:b.dataset.plan,step:Number(b.dataset.step)};
      if(action!=='cancel')body.action=action;
      b.disabled=true;
      const status=byId('wb-queue-status');
      try{
        const res=await fetch('/api/training/auto-evaluation/'+(action==='cancel'?'cancel':'control'),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
        const data=await res.json();if(!res.ok||data.error)throw Error(data.error||'队列操作失败');
        if(status)status.textContent='';
        await refreshDevices(true);
      }catch(error){if(status)status.textContent=error.message||'队列操作失败';}
      finally{b.disabled=false;}
    });
    paintDevices();
  }
  const stateLabel=s=>deviceStates[s]||'状态未知';
  // Use confirmed progress samples, not a guessed service lifetime.
  const etaSamples=new Map();
  const stageNames={task040_a0a78df61be3:'接近微波炉',task040_8f4e844fcf43:'开门',task040_ab4451098817:'接近袋子',task040_1967bff4ce71:'抓袋',task040_614082a26265:'运送袋子',task040_188a33b94c78:'放入微波炉',task040_ffd654eaff30:'关门',task040_b57d225aa65a:'开机'};
  function jobIdentity(j){
    const p=j.policy_identity||{},ti=p.training_identity||{},q=j.request?.evaluation||j.request||{},c=j.config||{};
    const values=[j.run,j.id,j.name,ti.run_id,p.training_id,p.checkpoint,j.checkpoint?.path,j.checkpoint,j.output,j.folder,c.checkpoint,q.checkpoint].filter(v=>typeof v==='string');
    const act=values.map(v=>v.match(/__act__task\d+__engineering(\d+)(?:$|\b)/i)).find(Boolean);
    if(act)return 'ACT · Train'+act[1].padStart(3,'0')+(j._kind!=='training'&&number(j.checkpoint_step??ti.optimizer_step??p.checkpoint_step)>0?' · '+(number(j.checkpoint_step??ti.optimizer_step??p.checkpoint_step)/1000)+'K':'');
    const path=values.find(v=>/\/v0[0-9]+\/train\d+/i.test(v)),run=values.find(v=>/__v0[0-9]+__train\d+/i.test(v));
    const m=path?.match(/\/v(\d)(\d+)\/train(\d+)(?:\/step(\d+))?/i)||run?.match(/__v(\d)(\d+)__train(\d+)/i);
    const step=number(j.checkpoint_step??ti.optimizer_step??p.checkpoint_step??m?.[4]??j.step);
    if(m)return 'V'+Number(m[1])+'.'+Number(m[2])+' Train'+m[3].padStart(3,'0')+(j._kind!=='training'&&step>0?' · '+(step%1000===0?step/1000+'K':step+'步'):'');
    return j.title||j.name||kinds[j._kind]||'作业';
  }
  function evalPurpose(j){
    const q=j.request?.evaluation||j.request||{},stage=j.stage_plan||{},ids=j.evaluation_stage_ids||stage.selection?.stage_ids||q.stage_selection?.stage_ids||j.stage_ids||[];
    const condition=j.evaluation_condition||stage.door_condition||q.door_condition||j.door_condition;
    const scope=j.scope==='training'?'匹配训练范围':ids.length?ids.map(id=>stageNames[id]||id).join(' / '):j.scope==='stage'||j.stage_protocol==='diagnostic-stage-v1'?'阶段评估':'完整任务';
    return j.evaluation_purpose||scope+(condition==='open'?' · 门打开':condition==='closed'?' · 门关闭':'');
  }
  function evaluationStats(j){
    const stage=j.stage_summary,units=Array.isArray(stage?.units)?stage.units:null;
    const isStage=j.stage_protocol==='diagnostic-stage-v1'||!!stage;
    const metrics=Array.isArray(j.native_metrics)?j.native_metrics.filter(m=>m.valid===true&&typeof m.success==='boolean'):null;
    const hasEpisodeEvidence=Array.isArray(j.native_metrics)&&j.native_metrics.length>0;
    const episodeValid=hasEpisodeEvidence?j.native_metrics.filter(m=>m.valid===true).length:null;
    const episodeSuccess=hasEpisodeEvidence&&episodeValid>0&&j.native_metrics.every(m=>m.valid!==true||typeof m.success==='boolean')?
      j.native_metrics.filter(m=>m.valid===true&&m.success===true).length:null;
    const valid=number((!isStage&&hasEpisodeEvidence?episodeValid:null)??j.valid_episodes??j.metrics?.episodes_valid??(units?units.reduce((n,u)=>n+(number(u.valid)||0),0):null)??(!isStage&&metrics?metrics.length:null));
    const success=number(!isStage&&hasEpisodeEvidence?episodeSuccess:(j.metrics?.episodes_successful??(units&&units.every(u=>number(u.success)!==null)?units.reduce((n,u)=>n+number(u.success),0):null)??(!isStage&&metrics?metrics.filter(m=>m.success).length:null)));
    const planned=number(j.planned_episodes??stage?.planned_units??j.requested_episodes??j.progress?.requested_episodes??j.rollouts??j.requested);
    return {valid,success,planned};
  }
  function pendingPlans(coverage,actualIds){
    return (coverage||[]).filter(q=>!actualIds.has(String(q.job_id))&&['waiting_resources','waiting_checkpoint','waiting_previous_evaluation','queued','pending','submitting','evaluating','held','paused','pause_requested','resume_queued','resume_submitting'].includes(q.queue_state)).map(q=>({...q,_kind:'plan',_benchmark:'b1k2026',id:q.plan_id+'-'+q.step,checkpoint_step:q.step,device:'local',state:q.queue_state,requested_episodes:q.requested}));
  }
  Object.assign(deviceStates,{waiting_resources:'等资源',waiting_checkpoint:'等权重',waiting_previous_evaluation:'排队',submitting:'提交中',evaluating:'启动中',held:'暂挂',pause_requested:'暂停中',resume_queued:'等续跑',resume_submitting:'续跑中'});
  function queueRow(j){
    const isPlan=j._kind==='plan',state=stateOf(j),held=state==='held',name=jobIdentity(j);
    const purpose=isPlan?evalPurpose(j):kinds[j._kind]||'作业';
    const count=isPlan&&number(j.requested_episodes)>0?(['paused','resume_queued'].includes(state)&&j.valid!=null?j.valid+'/'+j.requested_episodes:String(j.requested_episodes)+'回合'):'';
    const canControl=isPlan&&!j.pipeline_id&&!j.job_id&&['waiting_resources','waiting_checkpoint','waiting_previous_evaluation','queued','pending','held'].includes(state);
    const icons={promote:'<path d="M12 19V7m-5 5 5-5 5 5M5 4h14"/>',hold:'<path d="M9 5v14M15 5v14"/>',release:'<path d="m8 5 12 7-12 7z"/>',cancel:'<path d="m6 6 12 12M18 6 6 18"/>'};
    const actions=canControl?['promote',held?'release':'hold','cancel']:state==='paused'&&j.user_paused&&j.stage_protocol==='diagnostic-stage-v1'?['resume']:state==='resume_queued'&&j.user_paused?['promote','hold']:[];
    icons.resume=icons.release;
    const controls=actions.map(a=>{
      const title=({promote:'置顶',hold:'暂挂',release:'恢复排队',cancel:'取消',resume:'继续原评估'})[a];
      return '<button type="button" class="wb-queue-button" data-queue-action="'+a+'" data-plan="'+escape(j.plan_id)+'" data-step="'+escape(j.step)+'" aria-label="'+title+'" title="'+title+'"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+icons[a]+'</svg></button>';
    }).join('');
    const detail=[name,purpose,count,stateLabel(state),j.message].filter(Boolean).join(' · ');
    return '<div class="wb-queue-row'+(held?' held':'')+'" title="'+escape(detail)+'"><span class="wb-queue-name">'+escape(name)+'</span><span class="wb-queue-purpose">'+escape(purpose)+'</span><small class="wb-queue-count">'+escape(count)+'</small><span class="wb-queue-state">'+escape(stateLabel(state))+'</span><span class="wb-queue-actions">'+controls+'</span></div>';
  }
  function jobFraction(j){
    if(j._kind==='evaluation'){
      const s=evaluationStats(j);
      if(s.valid!==null&&s.planned>0)return [s.valid,s.planned,'回合'];
    }
    const step=number(j.step??j.progress?.step),max=number(j.max_steps??j.optimizer_steps??j.progress?.max_steps),stop=number(j.stop_after_step);
    if(j._kind==='training'&&step!==null&&max>0)return [step,stop>0?Math.min(max,stop):max,'步'];
    const done=number(j.recorded_episodes??j.completed_episodes??j.progress?.recorded_episodes??j.progress?.completed_episodes??j.metrics?.episodes_total??j.completed??j.progress?.completed);
    const budget=number(j.requested_episodes??j.progress?.requested_episodes??j.rollouts??j.episodes??j.total??j.progress?.total);
    return (j._kind==='evaluation'||j._kind==='benchmark')&&done!==null&&budget>0?[done,budget,'回合']:null;
  }
  const etaKey=j=>JSON.stringify([j._source,j.device,j._kind,j._benchmark,j.run||j.id||j.output||j.folder||null]);
  const etaRunning=j=>['running','training'].includes(stateOf(j))&&!isWaiting(j)&&j.worker_alive!==false&&j.progress?.worker_alive!==false;
  function observeEta(j,now){
    const f=jobFraction(j),key=etaKey(j);
    if(!f||!etaRunning(j)||f[0]<0||f[0]>=f[1]||!(j.run||j.id||j.output||j.folder)){etaSamples.delete(key);return;}
    const [done,total]=f,lifetime=String(j.worker_pid??j.pid??j.process?.pid??'')+'|'+String(j.start_ticks??j.started_at??'');
    let p=etaSamples.get(key);
    if(!p||p.total!==total||p.lifetime!==lifetime||done<p.done||now<=p.lastAt||now-p.lastAt>120000){
      p={done,total,lifetime,at:now,lastAt:now,seconds:null};
    }else{
      if(done>p.done&&now-p.at>=5000){
        const rate=(now-p.at)/1000/(done-p.done);
        p={...p,done,at:now,seconds:p.seconds==null?rate:0.65*p.seconds+0.35*rate};
      }
      p.lastAt=now;
    }
    etaSamples.set(key,p);
    if(now-p.at>Math.max(90000,3000*(p.seconds??0)))return;
    const measured=number(j.timing?.recent_mean_step_seconds??j.progress?.recent_mean_step_seconds);
    const seconds=j._kind==='training'&&measured>0?measured:p.seconds;
    if(seconds>0&&Number.isFinite(seconds))j._etaSeconds=(total-done)*seconds;
  }
  function pruneEta(source,rows){
    const keys=new Set(rows.map(etaKey));
    for(const key of etaSamples.keys())if(JSON.parse(key)[0]===source&&!keys.has(key))etaSamples.delete(key);
  }
  function etaLabel(j){
    if(j._kind==='inference')return j.lifecycle==='persistent'?'常驻服务':j.lifecycle==='temporary'||j.evaluation_owned===true?'临时服务':'推理服务';
    if(!['training','evaluation','benchmark'].includes(j._kind)||!etaRunning(j))return '';
    const f=jobFraction(j);
    if(f&&f[0]>=f[1])return '收尾中';
    const s=number(j._etaSeconds);
    if(!(s>0))return f?'估算中':'暂不可估';
    const mins=Math.max(1,Math.round(s/60));
    return '约剩 '+(mins>=60?Math.floor(mins/60)+'h'+(mins%60?' '+mins%60+'m':''):mins+'m');
  }
  const etaHtml=j=>{const label=etaLabel(j);return label?'<small class="wb-job-eta" title="'+escape(j._kind==='inference'?'推理服务无固定结束时间':'按近期实际进度估算，保存、验证、长回合可能影响结果')+'">'+escape(label)+'</small>':'';};
  function evalBindings(j,services){
    const endpoints=endpointList(j),seen=new Set();
    return endpoints.filter(e=>{const k=JSON.stringify([e.host,e.port,e.pid,e.start_ticks]);if(seen.has(k))return false;seen.add(k);return true;}).map(e=>{
      const matches=services.filter(s=>consumerMatch(s,{...j,policy_identities:[e]},services));
      return {endpoint:e,service:matches.length===1?matches[0]:null};
    });
  }
  function episodeSegments(j){
    const stats=evaluationStats(j),total=stats.planned;
    if(!Number.isInteger(total)||total<1||total>200)return [];
    if(Array.isArray(j.episode_segments)&&j.episode_segments.length===total)return j.episode_segments;
    // When an older backend omits per-unit telemetry, keep the segmented
    // layout using verified counts only. The order/seed and live state of
    // unreported units are unknown, not guessed from the completion count.
    const valid=stats.valid,success=stats.success;
    const countsKnown=Number.isInteger(valid)&&valid>=0&&valid<=total&&Number.isInteger(success)&&success>=0&&success<=valid;
    if(countsKnown)return Array.from({length:total},(_,i)=>({aggregate:true,state:i<success?'success':i<valid?'failure':'unknown'}));
    return Array.from({length:total},()=>({aggregate:true,state:'unknown'}));
  }
  function compactEvaluation(j,services,url){
    const stats=evaluationStats(j),segments=episodeSegments(j),envs=Array.isArray(j.live_stage_progress)?j.live_stage_progress:[],gpu=gpuIds(j);
    const bindings=evalBindings(j,services);
    const source=bindings.length?[...new Set(bindings.map(({endpoint:e,service:s})=>s?machineLabel(s.device)+' GPU'+(gpuIds(s).join(',')||'?')+(stateOf(s)==='ready'?'':stateOf(s)==='loading'&&stats.valid>0?' · 就绪探测待确认':' '+stateLabel(stateOf(s))):'推理待核验'+(e.gpu_index!=null?' GPU'+e.gpu_index:'')+' :'+e.port))].join(' / '):'推理待确认';
    const linkTitle=bindings.map(({endpoint:e,service:s})=>[e.host||s?.host,e.port?'端口 '+e.port:null,s?.pid?'PID '+s.pid:null].filter(Boolean).join(' · ')).join(' / ');
    const target=machineLabel(j.device)+' GPU'+(gpu.join(',')||'?');
    const progress=segments.length?'<div class="wb-episode-track" role="group" aria-label="回合进度">'+segments.map((seg,i)=>{
      const state=['success','failure','running','waiting','invalid','unknown'].includes(seg.state)?seg.state:'unknown';
      const tick=number(seg.tick),budget=number(seg.budget),pct=state==='running'&&tick!==null&&budget>0?Math.max(0,Math.min(100,tick/budget*100)):null;
      const stale=state==='running'&&number(seg.sample_age_s)>45;
      const label=[seg.aggregate?'汇总计数（不代表回合顺序）':'第'+(i+1)+'回合',seg.environment,seg.seed!=null?'seed '+seg.seed:null,({success:'成功',failure:'失败',running:'执行中',waiting:'等待',invalid:'无效',unknown:'未知'})[state],tick!==null&&budget>0?tick+'/'+budget+'步':null,stale?'日志未更新':null].filter(Boolean).join(' · ');
      return '<span class="wb-episode-segment '+state+(stale?' stale':'')+'" title="'+escape(label)+'" aria-label="'+escape(label)+'">'+(pct!==null?'<i style="width:'+pct.toFixed(2)+'%"></i>':'')+'</span>';
    }).join('')+'</div>':stats.planned>0&&stats.valid!==null?'<progress class="wb-compact-fallback" max="'+stats.planned+'" value="'+Math.min(stats.valid,stats.planned)+'"></progress>':'<small>进度待确认</small>';
    const env=envs.map(e=>{const phase=e.phase,terminal=['complete','failed','paused'].includes(phase),stale=!terminal&&number(e.sample_age_s)>45;const label=({complete:'✓',failed:'异常',paused:'暂停',executing:'执行',restoring:'初始化',initializing:'加载',between_units:'切换',error:'异常'})[phase]||'未知';return '<span class="wb-compact-env '+(phase==='complete'?'complete':phase==='failed'||phase==='error'||stale?'warning':'')+'" title="'+escape([phase,e.tick!=null?'控制步 '+e.tick:null,e.returncode!=null?'退出码 '+e.returncode:null,stale?'日志未更新':null].filter(Boolean).join(' · '))+'">'+escape(e.environment.replace(/^env0*/i,'Env')+' '+(e.valid!=null&&e.planned!=null?e.valid+'/'+e.planned+' ':'')+(stale?'未更新':label))+'</span>';}).join('');
    const current=segments.filter(s=>s.state==='running'&&number(s.tick)!==null&&number(s.budget)>0).map(s=>Math.min(100,Math.round(100*s.tick/s.budget))+'%').join(' / ');
    const purpose=evalPurpose(j),id=j.display_evaluation_name||'';
    return '<a class="wb-device-job wb-compact-eval" href="'+escape(url)+'"><div class="wb-job-main"><div class="wb-job-title"><strong>'+escape(jobIdentity(j))+'</strong><span class="wb-job-state active">'+escape(stateLabel(stateOf(j)))+'</span></div><div class="wb-compact-route" title="'+escape(linkTitle)+'"><span>'+escape(source)+'</span><span aria-hidden="true">→</span><span>'+escape(target)+'</span><small title="'+escape(purpose)+'">'+escape(purpose)+'</small></div><div class="wb-compact-progress">'+progress+'<strong>'+escape(stats.valid??'—')+'/'+escape(stats.planned??'—')+'</strong></div><div class="wb-compact-footer"><span class="wb-compact-envs">'+(env||escape(j.environment_count?j.environment_count+'环境':'环境待确认'))+'</span><small>'+escape([stats.success!=null&&stats.valid!=null?'成功 '+stats.success+'/'+stats.valid:null,current?'当前 '+current:segments.some(s=>s.aggregate)?'实时回合待同步':null].filter(Boolean).join(' · '))+'</small></div></div><span class="wb-job-arrow" title="'+escape(id+' · 点击评估详情')+'" aria-hidden="true">›</span></a>';
  }
  function jobRow(j,binding=null,services=[]){
    const kind=kinds[j._kind]||'作业', state=stateOf(j), gpu=gpuIds(j), port=j.port??j.policy_port??j.config?.port??j.request?.evaluation?.policy_port;
    const identity=jobIdentity(j),name=identity;
    const isEval=j._kind==='evaluation'||j._kind==='plan';
    const title=isEval?evalPurpose(j):String(j.notes||j.config?.notes||j.task_name||j.task_id||'').trim();
    const fraction=jobFraction(j), eta=etaHtml(j);
    const environmentCount=number(j.environment_count??j.parallel_environments?.length??j.config?.num_envs??j.config?.environment_count);
    const environmentLabel=j._kind==='evaluation'&&environmentCount>0?environmentCount+' 环境':null;
    const target=j._kind==='training'?{type:'train',benchmark:j._benchmark,device:j.device,run:j.run||j.id,arm:j.arm||'baseline'}:j._kind==='evaluation'?{type:'launch-job',benchmark:j._benchmark,device:j.device,run:j.id,folder:j.folder}:j._kind==='inference'?{type:'launch-service',benchmark:j._benchmark,device:j.device,host:j.host,port,pid:j.pid,start_ticks:j.start_ticks,started_at:j.started_at}:null;
    const url='/?'+new URLSearchParams({benchmark:j._benchmark,page:j._kind==='training'?'training':'launch',...(target?{lineage_target:JSON.stringify(target)}:{})});
    if(j._kind==='evaluation'){
      const plan=evaluationPlans.find(p=>String(p.job_id)===String(j.id)&&p.queue_state==='evaluating');
      const card=compactEvaluation(j,services,url);
      const pause=plan&&j.management?.pause&&j.device==='local'&&['running','starting'].includes(state)?'<button class="wb-queue-button wb-running-pause" type="button" title="暂停评估（保留已完成回合）" aria-label="暂停评估" data-queue-action="pause" data-plan="'+escape(plan.plan_id)+'" data-step="'+escape(plan.step)+'"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"><path d="M9 5v14M15 5v14"/></svg></button>':'';
      return pause?'<div class="wb-running-eval-wrap">'+card+pause+'</div>':card;
    }
    const symbols={training:'<path d="M3 17 9 11l4 4 8-10M15 5h6v6"/>',inference:'<path d="m13 2-9 12h7l-1 8 10-12h-7z"/>',evaluation:'<path d="M9 3h6v4H9zM7 5H5v16h14V5h-2M8 14l3 3 5-6"/>',benchmark:'<rect x="4" y="4" width="16" height="16" rx="2"/><path d="M8 12h8M12 8v8"/>'};
    const icon='<span class="wb-job-kind" title="'+escape(kind)+'"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+(symbols[j._kind]||symbols.benchmark)+'</svg></span>';
    const stats=isEval?evaluationStats(j):null;
    const budget=j.evaluation_budget_steps??j.stage_plan?.stage_budget_steps??j.budget;
    const diagnostics=j.native_diagnostics||j.evaluation_request?.native_diagnostics;
    const diagnosticText=j.diagnostic_mode==='video'||j.evaluation_request?.native_diagnostics===false?'仅视频':j.diagnostic_mode==='vision'||diagnostics&&typeof diagnostics==='object'?'视觉诊断':'诊断未记录';
    const evalMeta=isEval?'<small class="wb-eval-meta">'+escape([j.display_evaluation_name||(j._kind!=='plan'?String(j.id||'').slice(0,8):null),budget?budget+'步/回合':null,diagnosticText,stats.planned!=null?'计划 '+stats.planned+'回合':null,stats.valid>0&&stats.success!==null?'成功 '+stats.success+'/'+stats.valid:null,j._kind==='plan'?j.message:null].filter(Boolean).join(' · '))+'</small>':'';
    const phases={initializing:'场景加载',restoring:'恢复场景 / 重置策略',executing:'执行中',between_units:'回合切换',error:'异常',complete:'已完成',failed:'异常退出',paused:'已暂停'};
    const inferenceLink=j._kind==='evaluation'?'<div class="wb-eval-binding"><small>对应推理服务</small>'+ (evalBindings(j,services).map(({endpoint:e,service:s})=>'<div class="wb-eval-binding-row"><strong>'+escape(s?machineLabel(s.device)+' · GPU '+(gpuIds(s).join(', ')||'未知')+' · '+jobIdentity(s):'推理设备待核验'+(e.gpu_index!=null?' · GPU '+e.gpu_index:''))+'</strong><small>'+escape([e.host||s?.host,'端口 '+e.port,s?stateLabel(stateOf(s)):'服务状态待核验',s?.pid?'PID '+s.pid:null].filter(Boolean).join(' · '))+'</small></div>').join('')||'<small>尚未取得推理端点</small>')+'</div>':'';
    const tickRows=(j.live_stage_progress||[]).map(p=>{
      const terminalEnv=['complete','failed','paused'].includes(p.phase),stale=!terminalEnv&&number(p.sample_age_s)>45,tick=number(p.tick),phase=phases[p.phase]||'状态未知';
      const timing=p.mean_seconds||{},infer=number(timing.infer),sim=number(timing.step);
      return '<div class="wb-eval-unit"><small>'+escape(p.environment+' · '+phase+(p.valid!=null&&p.planned!=null?' · '+p.valid+'/'+p.planned+'回合':'')+(p.success!=null?' · 成功 '+p.success:'')+(p.returncode!=null?' · 退出码 '+p.returncode:'')+(stale?' · 日志 '+Math.round(p.sample_age_s)+'秒未更新':''))+'</small>'+(p.phase==='executing'&&tick!==null&&budget>0?'<div class="wb-job-progress-row"><progress class="wb-job-progress" max="'+Number(budget)+'" value="'+Math.min(Number(budget),tick)+'"></progress><small>'+tick+'/'+Number(budget)+'步</small></div>':'') +(!terminalEnv&&infer!==null&&sim!==null?'<small>'+escape('推理 '+infer.toFixed(2)+'s / 仿真 '+sim.toFixed(2)+'s 每步')+'</small>':'')+'</div>';
    }).join('');
    const bound=binding?'<div class="wb-bound-consumers">'+(binding.rows.length?binding.rows.map(e=>{const exact=endpointList(e).some(x=>x.pid!=null&&x.start_ticks!=null&&String(x.pid)===String(j.pid)&&String(x.start_ticks)===String(j.start_ticks)&&Number(x.port)===Number(j.port??j.policy_port));const name=jobIdentity(e)+' · '+evalPurpose(e);const meta=[machineLabel(e.device),gpuIds(e).length?'GPU '+gpuIds(e).join(', '):null,exact?null:'端口关联'].filter(Boolean).join(' · ');return '<div class="wb-bound-row"><div class="wb-bound-label"><span title="'+escape(name)+'">'+escape((kinds[e._kind]||'评估')+' · '+name)+'</span><small>'+escape(meta)+'</small></div><strong class="'+(['failed','interrupted','timeout'].includes(stateOf(e))?'wb-bound-error':isActive(e)?'wb-bound-active':'')+'">'+escape(stateLabel(stateOf(e)))+'</strong>'+etaHtml(e)+'</div>';}).join('')+(binding.unknown?'<small class="wb-bound-note">部分状态待确认</small>':''):('<div class="wb-bound-row"><span>关联评估</span><strong>'+ (binding.unknown?'待确认':'尚无已登记评估')+'</strong></div>'))+'</div>':'';
    const inner=icon+'<div class="wb-job-main"><div class="wb-job-title"><strong>'+escape(name)+'</strong><span class="wb-job-state '+(isWaiting(j)||j._kind==='plan'?'queued':'active')+'">'+escape(stateLabel(state))+'</span></div><small class="wb-job-meta">'+escape([kind,machineLabel(j.device),gpu.length?'GPU '+gpu.join(', '):null,environmentLabel,port?'端口 '+port:null].filter(Boolean).join(' · '))+'</small>'+(title&&title!==identity&&title!==kind?'<p title="'+escape(title)+'">'+escape(title)+'</p>':'')+(fraction?'<div class="wb-job-progress-row"><progress class="wb-job-progress" max="'+fraction[1]+'" value="'+Math.max(0,Math.min(fraction[0],fraction[1]))+'"></progress><small>'+escape(fraction[0]+'/'+fraction[1])+'</small>'+eta+'</div>':(eta?'<div class="wb-job-progress-row wb-job-eta-only">'+eta+'</div>':''))+evalMeta+inferenceLink+tickRows+bound+'</div>';
    return target?'<a class="wb-device-job" href="'+escape(url)+'">'+inner+'<span class="wb-job-arrow" aria-hidden="true">›</span></a>':'<div class="wb-device-job">'+inner+'</div>';
  }
  function paintDevices(){
    if(!mounted)return;
    const unavailable=machines.slice(0,2).some(([side])=>snapshot[side]?.ok!==true||snapshot[side]?.gpus_error||!snapshot[side]?.gpus?.length);
    const failedSources=[...sourceFailures.entries()].filter(([,errors])=>errors.some(v=>v!=='a6000'));
    const historicalSource=url=>new URL(url,location.origin).searchParams.get('benchmark')==='b1k';
    const requiredFailures=[...failures,...failedSources.filter(([url])=>!historicalSource(url)).flatMap(([,errors])=>errors)].filter(v=>v!=='a6000');
    const historicalUnavailable=failedSources.some(([url])=>historicalSource(url));
    document.getElementById('device-alert-dot').hidden=!(sampled&&(unavailable||requiredFailures.length));
    const live=jobs.filter(isActive), running=live.filter(j=>!isWaiting(j)), queued=live.filter(isWaiting).concat(pendingPlans(evaluationPlans,new Set(live.filter(j=>j._kind==='evaluation').map(j=>String(j.id)))));
    const services=running.filter(j=>j._kind==='inference');
    const consumers=jobs.filter(isConsumer);
    const consumerUnknown=!sampled||!!pending||requiredFailures.length>0||historicalUnavailable;
    const headerButton=document.getElementById('open-device-dialog');
    paintText('wb-device-count',sampled?(requiredFailures.length?' · —':running.length||queued.length?' · '+running.length+(queued.length?' / '+queued.length+'待':''):' · 0'):'');
    headerButton.title=sampledAt?'作业采样 '+sampledAt+'；点击查看实时详情':'查看设备与当前作业';
    if(!document.getElementById('device-dialog')?.open)return;
    document.getElementById('wb-device-refresh').disabled=!!pending;
    document.getElementById('gpu-summary-status').textContent=pending?'更新中…':requiredFailures.length?'当前来源不可查':historicalUnavailable?'历史来源暂不可查 · '+(sampledAt||''):sampledAt?sampledAt:'读取中…';
    const count=k=>running.filter(j=>j._kind===k).length;
    paintHtml('wb-job-totals',[['训练',count('training')],['推理',count('inference')],['评估',count('evaluation')+count('benchmark')+count('pipeline')],['排队',queued.length]].map(([label,n])=>'<div><small>'+label+'</small><strong>'+(!sampled||requiredFailures.length&&!n?'—':n)+'</strong></div>').join(''));
    const empty='<p class="wb-device-help">'+(pending?'读取中…':requiredFailures.length?'状态未确认':'暂无作业')+'</p>';
    paintHtml('wb-evaluation-jobs',running.filter(j=>j._kind!=='training'&&j._kind!=='inference').map(j=>jobRow(j,null,services)).join('')||empty);
    paintHtml('wb-running-jobs',running.filter(j=>j._kind==='training').map(j=>jobRow(j)).join('')||empty);
    const boundServices=new Set(running.filter(j=>j._kind==='evaluation').flatMap(j=>evalBindings(j,services).map(b=>b.service).filter(Boolean)));
    const standalone=services.filter(s=>!boundServices.has(s));
    paintText('wb-inference-heading','独立推理服务 · '+standalone.length);
    paintHtml('wb-inference-jobs',standalone.map(j=>jobRow(j,consumerStatus(j,consumers,services,consumerUnknown))).join('')||'<p class="wb-device-help">所有已确认关联服务均在评估卡中显示。</p>');
    document.getElementById('wb-queued-section').hidden=!queued.length;
    document.getElementById('wb-episode-legend').hidden=!running.some(j=>j._kind==='evaluation');
    const orderedQueue=queued.slice().sort((a,b)=>Number(['held','paused'].includes(stateOf(a)))-Number(['held','paused'].includes(stateOf(b)))||(Number(b.priority)||0)-(Number(a.priority)||0)||(Number(a.created_at)||0)-(Number(b.created_at)||0)||(Number(a.step)||0)-(Number(b.step)||0));
    const heldCount=orderedQueue.filter(j=>['held','paused'].includes(stateOf(j))).length;
    paintText('wb-queued-heading','等待作业 · '+(queued.length-heldCount)+(heldCount?' / 暂挂 '+heldCount:''));
    paintHtml('wb-queued-jobs',orderedQueue.map(queueRow).join(''));
    const other=[];
    for(const [side,device,label] of machines){
      const host=snapshot[side]||{}, gpus=Array.isArray(host.gpus)?host.gpus:[];
      const stamp=document.getElementById(side+'-gpu-time');if(stamp)stamp.textContent=host.ok===true&&!host.gpus_error&&gpus.length?'':'未知';
      const registered=running.filter(j=>j.device===device);
      const seen=new Set(registered.flatMap(j=>[j.pid,j.worker_pid,j.process?.pid]).map(number).filter(Boolean));
      const processes=(Array.isArray(host.processes)?host.processes:[]).filter(p=>!seen.has(number(p.pid)));
      other.push(...processes.map(p=>({device,label,...p})));
      paintHtml(side+'-gpus',host.ok===true&&!host.gpus_error&&gpus.length?gpus.map(g=>{
        const total=number(g.total_mb??g.memory_total_mb),used=number(g.used_mb??g.memory_used_mb),util=number(g.utilization??g.utilization_percent),idx=number(g.index),valid=total>0&&used!==null;
        const owners=registered.filter(j=>gpuIds(j).includes(idx));
        const busy=valid&&used>=2048||util!==null&&util>5;
        const hint=owners.length?owners.map(j=>(kinds[j._kind]||'作业')+' · '+jobIdentity(j)).join(' / '):busy?'未关联':valid?'低占用':'状态未知';
        return '<div class="wb-device-gpu"><strong>GPU '+escape(g.index)+'</strong><small class="'+(busy&&!owners.length?'wb-unattributed':'')+'">'+escape(hint)+'</small><span class="wb-gpu-memory">'+(valid?(used/1024).toFixed(1)+' / '+(total/1024).toFixed(0)+' GiB':'显存未知')+'</span><span class="wb-gpu-util">'+(util===null?'—':escape(util)+'%')+'</span>'+(valid?'<progress max="'+total+'" value="'+Math.min(total,Math.max(0,used))+'"></progress>':'')+'</div>';
      }).join(''):'<p class="wb-device-help">'+(device==='a6000'?'可选设备 · 暂不可查':escape('状态未知'))+'</p>');
    }
    document.getElementById('wb-process-details').hidden=!other.length;
    document.getElementById('wb-process-summary').textContent='其他已识别进程 · '+other.length;
    paintHtml('wb-other-processes',other.map(p=>'<div class="wb-extra-process"><span>'+escape(p.label+' · GPU '+(p.gpu??'未知'))+'</span><small>'+escape('PID '+p.pid)+'</small></div>').join(''));
  }
  function scheduleDevicePaint(){if(paintFrame)return;paintFrame=requestAnimationFrame(()=>{paintFrame=0;paintDevices();});}
  function updateDevices(data){snapshot=data||{};gpuReadAt=Date.now();mountDevices();scheduleDevicePaint();}
  async function refreshDevices(force=false){
    if(pending)return pending;
    if(!force&&sampled&&Date.now()-lastReadAt<8000){paintDevices();return;}
    const read=async(url,timeout=12000)=>{const r=await fetch(url,{cache:'no-store',signal:AbortSignal.timeout(timeout)});const d=await r.json();if(!r.ok||d.error)throw Error(d.error||'HTTP '+r.status);return d;};
    const sources=[
      ...[['b1k2026','local'],['b1k2026','a100'],['b1k','a100'],['b1k','a6000']].map(([b,d])=>({url:'/api/inference/jobs?'+new URLSearchParams({benchmark:b,device:d}),kind:'inference',benchmark:b,device:d})),
      ...['b1k2026','b1k'].map(b=>({url:'/api/launch/jobs?benchmark='+b+(b==='b1k2026'?'&view=catalog':''),kind:'evaluation',benchmark:b,device:'local'})),
      ...['b1k2026','b1k'].map(b=>({url:'/api/launch/pipeline?benchmark='+b,kind:'pipeline',benchmark:b,device:'local'})),
      ...[['b1k2026','a100'],['b1k2026','local'],['b1k','a100'],['b1k','a6000']].map(([b,d])=>({url:'/api/training/jobs?'+new URLSearchParams({benchmark:b,device:d}),kind:'training',benchmark:b,device:d})),
      {url:'/api/benchmarks/jobs',kind:'benchmark',benchmark:'b1k2026',device:'local'}
    ];
    pending=(async()=>{
      failures=[];
      const publish=()=>{const seen=new Set();const all=[...jobSnapshots.values()].flat().filter(isActive), evaluationIds=new Set(all.filter(j=>j._kind==='evaluation').map(j=>String(j.id)));jobs=all.filter(j=>!isPipeline(j)||!j.evaluation_id||!evaluationIds.has(String(j.evaluation_id))).filter(j=>{const identity=j._kind==='inference'?(j.pid||j.id||j.port):(j.run||j.id||j.output);const key=JSON.stringify([j.device,j._kind,j._benchmark,identity||j._source]);if(seen.has(key))return false;seen.add(key);return true;}).sort((a,b)=>Number(isWaiting(a))-Number(isWaiting(b))||['training','inference','evaluation','benchmark','pipeline'].indexOf(a._kind)-['training','inference','evaluation','benchmark','pipeline'].indexOf(b._kind));scheduleDevicePaint();};
      await Promise.all([(!force&&Date.now()-gpuReadAt<8000)?Promise.resolve():read('/api/services').then(d=>{snapshot=d;gpuReadAt=Date.now();scheduleDevicePaint();}).catch(()=>{snapshot={};failures.push('all');}),...sources.map(async s=>{
        // Historical benchmarks and the optional host change less often.
        const ttl=s.device==='a6000'?60000:s.benchmark==='b1k'?30000:0;
        if(!force&&ttl&&Date.now()-(sourceTimes.get(s.url)||0)<ttl&&jobSnapshots.has(s.url))return;
        try{const data=await read(s.url,s.device==='a6000'?5000:12000);if(!Array.isArray(data.jobs))throw Error('作业列表格式错误');if(s.kind==='evaluation'&&s.benchmark==='b1k2026')evaluationPlans=Array.isArray(data.evaluation_coverage)?data.evaluation_coverage:[];sourceFailures.set(s.url,data.device_errors?Object.keys(data.device_errors).map(k=>k==='remote'?'a100':k):[]);const next=[];for(const j of data.jobs){const kind=s.kind||'benchmark';
          if(!isActive({...j,_kind:kind}))continue;const device=({remote:'a100','4090':'local',A100:'a100',A6000:'a6000'})[j.device]||j.device||s.device;next.push({...j,device,_source:s.url,_benchmark:j.benchmark||s.benchmark,_kind:kind});}const now=Date.now();for(const j of next)observeEta(j,now);pruneEta(s.url,next);jobSnapshots.set(s.url,next);sourceTimes.set(s.url,now);}
        catch{if(s.kind==='evaluation'&&s.benchmark==='b1k2026')evaluationPlans=[];jobSnapshots.delete(s.url);pruneEta(s.url,[]);sourceFailures.set(s.url,[s.device]);}finally{publish();}
      })]);
    })().finally(()=>{sampled=true;lastReadAt=Date.now();sampledAt=new Date().toLocaleTimeString();pending=null;paintDevices();});
    paintDevices();return pending;
  }

  // Shared engineering status, available from every main page.
// Engineering status is independent of the experiment catalog and only
// fetched when opened/refreshed. No new timer, no mutation or GPU precheck.
let engineeringLoading=false;
const engineeringSections=['agents','git','health','receipts','engineering_jobs'];
const engineeringData={agents:null,git:null,health:null,receipts:null,engineering_jobs:null};
const engineeringReads=new Map();
const engineeringState={};
const shortSha=v=>typeof v==='string'?v.slice(0,8):'—';
const engTime=v=>{if(!v)return '—';const d=new Date(v);return Number.isNaN(+d)?'—':d.toLocaleString(undefined,{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit'});};
const engRow=(label,value,tone='')=>'<div class="eng-row"><span>'+escape(label)+'</span><strong class="'+escape(tone)+'">'+escape(value)+'</strong></div>';
const engSection=(label,body)=>'<section class="eng-section"><h3>'+escape(label)+'</h3>'+body+'</section>';
const engUnknown=(section)=>'<div class="eng-muted">'+(engineeringState[section]==='loading'?'读取中…':'暂不可查')+'</div>';
function paintEngineering(d){
 const g=d.git,h=d.health,a=d.agents,r=d.receipts;
 const synced=g&&g.refs_stable&&g.head&&g.origin_main_cached&&g.head===g.origin_main_cached;
 const gitStatus=!g||!g.refs_stable||!g.origin_main_cached?'未知':g.conflicts?.length?'有冲突':!synced?'存在版本差异':g.clean?'一致 · 干净':'一致 · 有本地修改';
 const gitBody=g?engRow('版本',shortSha(g.head)+' / '+shortSha(g.origin_main_cached))+
  engRow('本地 / origin 缓存',gitStatus,g.conflicts?.length?'eng-warn':!synced?'eng-muted':'')+
  engRow('领先 / 落后',String(g.ahead??'—')+' / '+String(g.behind??'—'))+
  engRow('未提交 / 冲突',String(g.change_count??'—')+' / '+String(g.conflicts?.length??'—'))+
  (h?.receipt?.status?engRow('最近同步',({up_to_date:'已是最新',fast_forwarded:'已更新',merged:'已合并',deferred:'暂缓',failed:'失败'})[h.receipt.status]||h.receipt.status,h.receipt.status==='failed'?'eng-warn':''):'')+
  (h?.receipt?.reason?'<small class="eng-muted">'+escape(h.receipt.reason)+'</small>':'')+
  '<small class="eng-muted">origin 为本地缓存，非实时 GitHub 查询。</small>':engUnknown();
 const serviceBody=h?(h.units||[]).map(u=>engRow(u.label,!u.available?'未知':u.state==='active'?'正常':u.state==='inactive'?'未运行':u.state||'未知',u.available&&u.state==='active'?'':'eng-muted')).join('')+
  engRow('MCP 加载版本',shortSha(h.loaded_head))+
  engRow('MCP 源码',h.source_changed===true?'需要重新加载':h.source_changed===false?'一致':'未知',h.source_changed===true?'eng-warn':''):engUnknown('health');
 const uncertain=!!(a&&(a.partial||(a.active||[]).length<a.running));
 const agentBody=a?'<div class="wb-status-task-summary"><strong>'+escape(a.running)+'</strong><span>运行中</span>'+(uncertain?'<small>部分未知</small>':'')+'</div>'+
  ((a.active||[]).map(v=>'<article class="wb-agent-row"><span class="wb-job-kind" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="6" width="14" height="13" rx="3"/><path d="M12 3v3M2 11v4M22 11v4M9 11h.01M15 11h.01M9 15h6"/></svg></span><div class="wb-job-main"><div class="wb-job-title"><strong>'+escape(v.task||'任务未读取')+'</strong><span class="wb-job-state active">运行中</span></div><small class="wb-job-meta">'+escape(v.name)+' · '+escape(v.dispatched_at?engTime(v.dispatched_at):'时间未知')+'</small>'+(v.purpose?'<p>'+escape(v.purpose)+'</p>':'')+(v.progress?'<small class="wb-agent-progress">'+escape(v.progress)+'</small>':'')+'</div></article>').join('')||'<div class="wb-status-empty"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true"><path d="M5 5h14v14H5zM8 9h8M8 13h5"/></svg><span>'+ (uncertain?'部分任务未确认':'暂无本地任务')+'</span></div>') :'<div class="wb-status-empty">'+(engineeringState.agents==='loading'?'读取任务…':'任务暂不可查')+'</div>';
 const testsBody=r?(r.tests?.length?r.tests.map(t=>'<div class="eng-test">'+engRow(({mcp:'MCP 回归',git:'Git 同步',archive:'归档'})[t.suite]||t.suite,t.passed+'/'+t.total+(t.ok?' 通过':' 未通过'),t.ok?'':'eng-warn')+'<small>'+escape(shortSha(t.source_head)+' · '+engTime(t.updated_at)+(g?.head&&t.source_head!==g.head?' · 历史版本':''))+'</small></div>').join(''):'<small>尚无测试回执</small>'):engUnknown('receipts');
 const ej=d.engineering_jobs;
 const recipeBody=ej?((ej.recipes||[]).map(r=>'<div class="eng-row"><span>'+escape(r.title)+'</span><small>'+escape(r.id)+'</small></div>').join('')||'<div class="eng-muted">暂无已登记诊断</div>'):engUnknown('engineering_jobs');
 const labels={scheduled:'已提交',running:'运行中',passed:'通过',failed:'失败',cancelled:'已取消',timeout:'超时',execution_error:'执行异常',interrupted:'中断',busy:'资源忙'};
 const jobBody=ej?'<div class="wb-status-task-summary"><strong>'+escape(ej.active)+'</strong><span>运行中 · 共 '+escape(ej.total)+' 条 · 最近 '+escape(ej.shown)+' 条</span></div>'+
 ((ej.jobs||[]).map(j=>'<article class="eng-test"><div class="wb-job-title"><strong>'+escape((j.files||[]).join(' · ')||j.request_id)+'</strong><span class="wb-job-state '+(j.status==='running'||j.status==='scheduled'?'active':'')+'">'+escape(labels[j.status]||j.status||'未知')+'</span></div><small class="wb-job-meta">'+escape(j.request_id)+' · '+escape(j.runtime||'CPU')+(j.gpu_index!=null?' · GPU '+escape(j.gpu_index):'')+' · '+escape(shortSha(j.source_head))+'</small><div class="eng-row"><span>'+escape(j.background?'独立作业':'同步测试')+(j.data_id?' · '+escape(j.data_id):'')+'</span><strong>'+escape(j.elapsed_seconds!=null?Number(j.elapsed_seconds).toFixed(1)+' s':j.phase||'—')+'</strong></div>'+
 (j.counts?.tests!=null?engRow('测试',String(j.counts.passed??0)+' / '+String(j.counts.tests)):'')+
 ((j.artifacts||[]).length?'<small>'+escape(j.artifacts.map(v=>v.name+' · '+v.status).join(' / '))+'</small>':'')+'</article>').join('')||'<div class="eng-muted">暂无工程作业</div>') :engUnknown('engineering_jobs');
 const receipts=r?.recent||[];
 const receiptBody=r?(receipts.length?receipts.map(v=>'<div class="eng-receipt"><div title="'+escape(v.request_id)+'">'+escape(v.request_id)+'</div><small>'+escape(({completed:'回执完成',failed:'请求失败',in_progress:'处理中'})[v.state]||v.state)+' · '+escape(engTime(v.updated_at))+'</small></div>').join(''):'<small>暂无回执</small>'):engUnknown('receipts');
 const host=byId('engineering-status-content'), opened=[...host.querySelectorAll('details')].map(v=>v.open);
 const systemSummary=g?(synced&&g.clean?'已同步':gitStatus):engineeringState.git==='loading'?'读取中':'未知';
 const units=(h?.units||[]), confirmed=units.length&&units.every(u=>u.available&&u.state==='active');
 const serviceSummary=confirmed?'正常':h?'待检查':engineeringState.health==='loading'?'读取中':'未知';
 const testsSummary=r?.tests?.length?r.tests.every(t=>t.ok)?'已通过':'待检查':engineeringState.receipts==='loading'?'读取中':r?'无记录':'未知';
 const fold=(name,summary,body)=>'<details class="wb-status-fold wb-eng-fold"><summary><span>'+escape(name)+'</span><small>'+escape(summary)+'</small></summary>'+body+'</details>';
 const html='<div class="wb-status-layout"><div class="wb-status-main"><section class="wb-status-section"><h3>通用工程作业</h3>'+jobBody+'</section><section class="wb-status-section"><h3>公共诊断工具</h3>'+recipeBody+'</section><section class="wb-status-section"><h3>本地 Agent 任务</h3>'+agentBody+'</section></div><aside class="wb-status-aside"><div class="wb-status-aside-head"><h3>工程状态</h3></div>'+fold('Git',systemSummary,gitBody)+fold('服务',serviceSummary,serviceBody)+fold('工程测试',testsSummary,testsBody)+fold('请求回执',r?String(receipts.length):engineeringState.receipts==='loading'?'读取中':'未知',receiptBody)+'</aside></div>';
 if(host._rendered!==html){host.innerHTML=html;host._rendered=html;host.querySelectorAll('details').forEach((v,i)=>{v.open=!!opened[i]});}const stamp=byId('engineering-status-time');if(stamp)stamp.textContent=engineeringLoading?'更新中':d.sampled_at?engTime(d.sampled_at):'—';
}
async function refreshEngineering(force=false){
 if(engineeringLoading)return;
 const dialog=byId('engineering-status-dialog'),button=byId('refresh-engineering-status');
 const todo=engineeringSections.filter(k=>force||!engineeringReads.has(k)||Date.now()-engineeringReads.get(k)>15000);
 if(!todo.length){paintEngineering(engineeringData);return;}
 engineeringLoading=true;button.disabled=true;
 for(const k of todo)engineeringState[k]='loading';
 paintEngineering(engineeringData);
 try{
  await Promise.allSettled(todo.map(async k=>{
   try{
    const response=await fetch('/api/engineering-status?section='+encodeURIComponent(k),{cache:'no-store',signal:AbortSignal.timeout(25000)});
    if(!response.ok)throw Error('HTTP '+response.status);
    const d=await response.json();
    if(d.section!==k)throw Error('接口版本不一致');
    if(d.error||d.value==null)throw Error(d.error||'暂不可查');
    engineeringData[k]=d.value;engineeringState[k]='ok';engineeringReads.set(k,Date.now());
    if(d.sampled_at&&(!engineeringData.sampled_at||d.sampled_at>engineeringData.sampled_at))engineeringData.sampled_at=d.sampled_at;
   }catch(e){
    // Do not clear the whole window or present stale running sessions as current.
    engineeringData[k]=null;engineeringState[k]='error';engineeringReads.delete(k);
   }
   if(dialog.open)paintEngineering(engineeringData);
  }));
 }finally{engineeringLoading=false;button.disabled=false;if(dialog.open)paintEngineering(engineeringData);}
}

  function mountEngineering(){
    if(byId('engineering-status-dialog'))return;
    const template=document.createElement('template');template.innerHTML="<dialog id=\"engineering-status-dialog\" class=\"wb-status-dialog\" aria-labelledby=\"engineering-status-title\"><div class=\"wb-status-head\"><h2 id=\"engineering-status-title\">工程状态</h2><div class=\"wb-status-tools\"><small id=\"engineering-status-time\"></small><button type=\"button\" id=\"refresh-engineering-status\" title=\"刷新\" aria-label=\"刷新\"><svg viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.7\" stroke-linecap=\"round\" stroke-linejoin=\"round\" aria-hidden=\"true\"><path d=\"M20 7v5h-5M4 17v-5h5M5 8a8 8 0 0 1 13-3l2 3M4 16l2 3a8 8 0 0 0 13-3\"/></svg></button><button type=\"button\" id=\"close-engineering-status\" title=\"关闭\" aria-label=\"关闭\"><svg viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.7\" stroke-linecap=\"round\" aria-hidden=\"true\"><path d=\"m6 6 12 12M18 6 6 18\"/></svg></button></div></div><div class=\"eng-body\" id=\"engineering-status-content\" role=\"status\" aria-live=\"polite\">读取状态…</div></dialog>";
    document.body.appendChild(template.content);
byId('open-engineering-status').onclick=()=>{if(!byId('engineering-status-dialog').open)byId('engineering-status-dialog').showModal();void refreshEngineering();};
byId('close-engineering-status').onclick=()=>byId('engineering-status-dialog').close();
byId('refresh-engineering-status').onclick=()=>void refreshEngineering(true);
  }
  document.addEventListener('DOMContentLoaded',mountEngineering);
  document.addEventListener('DOMContentLoaded',mountDevices);
  window.workbenchShell = {pages, benchmarks, setPage, devices:{update:updateDevices,refresh:refreshDevices}};
  setPage(experiment?initialWorkspace:new URLSearchParams(location.search).get('page')||'results');
})();
