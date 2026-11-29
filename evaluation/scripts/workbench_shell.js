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
  window.workbenchShell = {pages, benchmarks, setPage};
  setPage(experiment?'experiment':new URLSearchParams(location.search).get('page')||'results');
})();
