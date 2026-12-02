/* Shared header for the experiment directory and every operational page. */
(() => {
  'use strict';
  const header = document.querySelector('header[data-workbench-shell]');
  const experiment = header.dataset.workbenchShell === 'experiment';
  const pages = [
    {id:'experiment', label:'实验管理', short:'实验'},
    {id:'training', label:'模型训练', short:'训练'},
    {id:'launch', label:'推理评估', short:'推理'},
    {id:'results', label:'结果分析', short:'结果'},
    {id:'registry', label:'资源管理', short:'资源'}
  ];
  const benchmarks = [
    ['b1k2026','BEHAVIOR-1K 2026'], ['b1k','BEHAVIOR-1K 2025 · 历史'],
    ['libero','LIBERO'], ['mikasa','MIKASA-Robo · 待接入'], ['simpler','SimplerEnv · 待接入']
  ];
  const label = page => '<span class="nav-label-full">'+page.label+'</span><span class="nav-label-short">'+page.short+'</span>';
  const options = (experiment ? [['all','全部 Benchmark'], ...benchmarks] : benchmarks)
    .map(([id,title])=>'<option value="'+id+'">'+title+'</option>').join('');
  header.innerHTML = '<a class="brand wb-brand" href="/workbench"><span class="brand-mark" aria-hidden="true">W</span><div><h1>4090 工作台</h1><div id="caption" class="sr-only" role="status"></div></div></a>'+
    '<nav id="nav" class="page-nav" aria-label="工作台页面"><a class="page-nav-link wb-nav-item" id="page-tab-ai" href="/workbench" aria-label="实验管理" title="实验管理">'+label(pages[0])+'</a>'+
    '<div class="page-tabs" role="tablist" aria-label="工作台">'+pages.slice(1).map(page=>'<button type="button" class="wb-nav-item" id="page-tab-'+page.id+'" data-page="'+page.id+'" role="tab" aria-label="'+page.label+'"'+(experiment?'':' aria-controls="page-'+page.id+'"')+' aria-selected="false">'+label(page)+'</button>').join('')+'</div></nav>'+
    '<div class="wb-benchmark-slot"><div id="benchmark-selector" class="benchmark-switch"><label for="benchmark-choice"><span class="wb-benchmark-label">Benchmark</span><select id="benchmark-choice" aria-label="Benchmark">'+options+'</select></label><div hidden><strong id="benchmark-capability"></strong><p id="benchmark-description"></p></div></div></div>'+
    '<div class="header-actions"><button id="open-device-dialog" type="button" aria-haspopup="dialog" aria-controls="device-dialog" title="设备与运行进程">设备<span class="wb-device-status"><span id="device-alert-dot" hidden aria-label="部分设备不可查"></span></span></button><button id="install-workbench" type="button" hidden>安装应用</button><button id="refresh" type="button" aria-label="手动刷新" title="手动刷新">↻</button></div>';
  function setPage(id) {
    document.getElementById('page-tab-ai').setAttribute('aria-current', id==='experiment'?'page':'false');
    for (const button of header.querySelectorAll('[data-page]')) button.setAttribute('aria-selected', String(button.dataset.page===id));
  }
  if (!experiment) header.querySelector('#nav').addEventListener('click', event => {
    const button = event.target.closest('[data-page]');
    if (button) window.selectPage(button.dataset.page);
  });
  for (const link of header.querySelectorAll('.wb-brand,#page-tab-ai')) link.addEventListener('click', event => {
    const params = new URLSearchParams(location.search);
    const query = new URLSearchParams({benchmark:window.benchmarkWorkbench?.current()||document.getElementById('benchmark-choice').value});
    const node = params.get(experiment?'node':'lineage_node');
    if (node) query.set('node', node);
    event.currentTarget.href = '/workbench?'+query;
  });
  // The same read-only device window on the experiment and operational pages.
  const escape = v => String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const machines=[['remote','a100','A100'],['local','local','4090'],['a6000','a6000','RTX 6000 Ada']];
  const deviceStates={ready:'已就绪',running:'运行中',training:'训练中',starting:'启动中',loading:'加载中',stopping:'停止中',queued:'排队中',pending:'等待中',started:'已提交',submitted:'已提交',waiting:'等待资源',initializing:'初始化中',resuming:'正在恢复',waiting_for_gpus:'等待GPU释放',waiting_for_four_runs:'等待前置训练',saving_checkpoint:'保存权重中',validating:'验证中',paired_validation_barrier:'等待联合验证',converting:'转换中',syncing:'传输中'};
  const active=new Set(Object.keys(deviceStates));
  let snapshot={}, jobs=[], failures=[], pending=null, timer=null, mounted=false, paintFrame=0;
  const jobSnapshots=new Map();
  function mountDevices(){
    if(mounted)return;
    const dialog=document.getElementById('device-dialog');if(!dialog)return;
    mounted=true;dialog.classList.add('wb-device-dialog');dialog.setAttribute('aria-labelledby','device-dialog-title');
    dialog.innerHTML='<div class="wb-device-head"><div><h2 id="device-dialog-title">设备与运行服务</h2><small id="gpu-summary-status" role="status">正在读取…</small></div><button id="close-device-dialog" type="button" aria-label="关闭设备窗口">×</button></div><div class="wb-device-body"><div id="gpu-overview">'+machines.map(([side,,label])=>'<section class="wb-device-machine"><h3>'+label+'<small id="'+side+'-gpu-time"></small></h3><div id="'+side+'-gpus" class="wb-device-gpus"></div></section>').join('')+'</div><section id="service-overview"><h3>运行中的作业与服务</h3><p class="wb-device-help">关联工作台作业记录与系统进程；点击作业查看详情。</p>'+machines.map(([side,,label])=>'<section class="wb-device-services"><h4>'+label+'<small id="'+side+'-service-count"></small></h4><div id="'+side+'-services"></div><span id="'+side+'-service-summary" hidden></span></section>').join('')+'</section></div>';
    document.getElementById('open-device-dialog').onclick=()=>{if(!dialog.open)dialog.showModal();void refreshDevices();clearInterval(timer);timer=setInterval(()=>{if(!document.hidden&&dialog.open)void refreshDevices();},10000);};
    document.getElementById('close-device-dialog').onclick=()=>dialog.close();
    dialog.addEventListener('close',()=>clearInterval(timer));
    paintDevices();
  }
  const stateLabel=s=>deviceStates[s]||'状态未知';
  function paintDevices(){
    if(!mounted)return;
    const unavailable=machines.some(([side])=>snapshot[side]?.ok!==true||snapshot[side]?.gpus_error);
    document.getElementById('device-alert-dot').hidden=!unavailable;
    // The header alert is visible, the GPU cards and service lists are not.
    if(!document.getElementById('device-dialog')?.open)return;
    document.getElementById('gpu-summary-status').textContent=pending?'正在同步设备与作业…':failures.length?'部分作业来源读取失败，未读到的状态未知':'只读状态 · 每 10 秒更新';
    for(const [side,device,label] of machines){
      const host=snapshot[side]||{}, gpus=Array.isArray(host.gpus)?host.gpus:[];
      document.getElementById(side+'-gpu-time').textContent=host.checked_at?'更新 '+host.checked_at:'';
      document.getElementById(side+'-gpus').innerHTML=host.ok===true&&!host.gpus_error&&gpus.length?gpus.map(g=>{
        const total=Number(g.total_mb),used=Number(g.used_mb),valid=total>0&&Number.isFinite(used);
        return '<div class="wb-device-gpu"><strong>GPU '+escape(g.index)+'</strong><span>'+(valid?(used/1024).toFixed(1)+' / '+(total/1024).toFixed(0)+' GiB':'显存未知')+'</span>'+(valid?'<progress max="'+total+'" value="'+Math.min(total,Math.max(0,used))+'"></progress>':'')+'<small>利用率 '+escape(g.utilization??'—')+'%</small></div>';
      }).join(''):'<p class="wb-device-help">'+escape(host.error||host.gpus_error||'设备状态未知')+'</p>';
      const registered=jobs.filter(j=>j.device===device), seen=new Set(registered.map(j=>Number(j.pid)).filter(Boolean));
      const processes=(host.processes||[]).filter(p=>!seen.has(Number(p.pid)));
      document.getElementById(side+'-service-count').textContent=registered.length+' 个工作台作业'+(processes.length?' · '+processes.length+' 个系统进程':'');
      document.getElementById(side+'-services').innerHTML=registered.map(j=>{
        const kind=({inference:'推理服务',evaluation:'评估',training:'训练'})[j._kind];
        const gpu=j.gpus??j.gpu_index??j.gpu,port=j.port??j.policy_port;
        const path=typeof j.checkpoint==='string'?j.checkpoint:j.checkpoint?.path;
        const identity=path?.match(/train\d+\/step\d+/)?.[0]||j.run?.match(/train\d+/)?.[0]||'';
        const title=j.notes||j.config?.notes||identity||kind;
        const target=j._kind==='training'?{type:'train',benchmark:j._benchmark,device,run:j.run||j.id,arm:j.arm||'baseline'}:j._kind==='evaluation'?{type:'launch-job',benchmark:j._benchmark,device,run:j.id,folder:j.folder}:j._kind==='inference'?{type:'launch-service',benchmark:j._benchmark,device,host:j.host,port:j.port??j.policy_port,pid:j.pid,start_ticks:j.start_ticks,started_at:j.started_at}:null;
        const url='/?'+new URLSearchParams({benchmark:j._benchmark,page:j._kind==='training'?'training':'launch',...(target?{lineage_target:JSON.stringify(target)}:{})});
        return '<a class="wb-device-job" href="'+escape(url)+'"><div><strong>'+kind+(identity?' · '+escape(identity):'')+'</strong><span>'+stateLabel(j.state||j.status)+'</span></div><p title="'+escape(title)+'">'+escape(title)+'</p><small>'+escape([gpu!=null?'GPU '+gpu:null,port?'端口 '+port:null,j.pid?'进程 '+j.pid:null].filter(Boolean).join(' · '))+'</small></a>';
      }).join('')+processes.map(p=>'<div class="wb-device-job wb-system-process"><strong>'+escape(({inference:'推理',training:'训练',evaluation:'评估'})[p.kind]||'系统进程')+' · 进程 '+escape(p.pid)+'</strong><small>GPU '+escape(p.gpu??'未知')+(p.listening_ports?.length?' · 端口 '+escape(p.listening_ports.join('、')):'')+'</small></div>').join('')||'<p class="wb-device-help">'+(pending?'正在读取工作台作业…':failures.some(x=>x===device||x==='all')||host.ok!==true?'部分状态不可查，不能确认是否有运行服务。':'本次查询未发现活动工作台作业或已识别进程。')+'</p>';
    }
  }
  function scheduleDevicePaint(){if(paintFrame)return;paintFrame=requestAnimationFrame(()=>{paintFrame=0;paintDevices();});}
  function updateDevices(data){snapshot=data||{};mountDevices();scheduleDevicePaint();}
  async function refreshDevices(){
    if(pending)return pending;
    const read=async url=>{const r=await fetch(url,{cache:'no-store',signal:AbortSignal.timeout(12000)});const d=await r.json();if(!r.ok||d.error)throw Error(d.error||'HTTP '+r.status);return d;};
    const sources=[
      ...[['b1k2026','local'],['b1k2026','a100'],['b1k','a100'],['b1k','a6000']].map(([b,d])=>({url:'/api/inference/jobs?'+new URLSearchParams({benchmark:b,device:d}),kind:'inference',benchmark:b,device:d})),
      ...['b1k2026','b1k'].map(b=>({url:'/api/launch/jobs?benchmark='+b,kind:'evaluation',benchmark:b,device:'local'})),
      ...[['b1k2026','a100'],['b1k2026','local'],['b1k','a100'],['b1k','a6000']].map(([b,d])=>({url:'/api/training/jobs?'+new URLSearchParams({benchmark:b,device:d}),kind:'training',benchmark:b,device:d})),
      {url:'/api/benchmarks/jobs',benchmark:'libero',device:'local'}
    ];
    pending=(async()=>{
      failures=[];
      const publish=()=>{const seen=new Set();jobs=[...jobSnapshots.values()].flat().filter(j=>{const key=JSON.stringify([j.device,j._kind,j.pid||j.id||j.run]);if(seen.has(key))return false;seen.add(key);return true;});scheduleDevicePaint();};
      await Promise.all([read('/api/services').then(d=>{snapshot=d;scheduleDevicePaint();}).catch(()=>{snapshot={};failures.push('all');}),...sources.map(async s=>{
        try{const data=await read(s.url);if(!Array.isArray(data.jobs))throw Error('作业列表格式错误');const next=[];for(const j of data.jobs){if(!active.has(j.state||j.status))continue;const device=({remote:'a100','4090':'local',A100:'a100',A6000:'a6000'})[j.device]||j.device||s.device;next.push({...j,device,_benchmark:j.benchmark||s.benchmark,_kind:s.kind||(String(j.kind).includes('train')?'training':'evaluation')});}jobSnapshots.set(s.url,next);}
        catch{jobSnapshots.delete(s.url);failures.push(s.device);}finally{publish();}
      })]);
    })().finally(()=>{pending=null;paintDevices();});
    paintDevices();return pending;
  }
  document.addEventListener('DOMContentLoaded',mountDevices);
  window.workbenchShell = {pages, benchmarks, setPage, devices:{update:updateDevices,refresh:refreshDevices}};
  setPage(experiment?'experiment':new URLSearchParams(location.search).get('page')||'results');
})();
