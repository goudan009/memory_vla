/* Recent durable receipts. Native experiment nodes remain the result entry. */
(() => {
  'use strict';
  const instances = new WeakMap();
  const kindName = {training:'训练', training_resume:'续训', evaluation:'评估', benchmark:'基准评估'};
  const stateName = {
    dispatching:'已登记，等待启动回执',
    rejected:'启动前校验未通过',
    submitted:'已收到启动回执',
    submission_unknown:'启动回执待核对'
  };
  const make = (tag, text) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  };
  function render(host, state) {
    if (host.hidden) return;
    const {rows, pending} = state;
    state.summary.textContent = pending ? '最近提交 · ' + pending + ' 条待核对' : '最近提交';
    if (!state.initialized && pending) state.details.open = true;
    if (!state.error) state.initialized = true;
    const entries = rows.slice(0, 12).map(row => {
      const context = row.context || {}, native = row.native || {};
      const title = [kindName[row.kind] || '实验', context.version, context.run || context.run_id || native.run || native.run_id,
        (context.task ?? context.task_id) != null ? '任务 ' + (context.task ?? context.task_id) : null].filter(Boolean).join(' · ');
      const receipt = native.evaluation_id || native.job_id || native.pipeline_id || native.id ||
        native.plan_id || context.expected_evaluation_id;
      const pipelineState = native.pipeline_id ? (row.pipeline_state === 'failed' ? '未完成启动'
        : native.evaluation_id ? '已收到评估回执' : '已登记统一启动') : null;
      const li = make('li');
      li.append(make('strong', title), document.createTextNode(' · ' +
        (row.needs_verification ? '启动回执待核对' : pipelineState || stateName[row.state] || '已登记')));
      if (receipt) li.append(make('small', ' · ' + receipt));
      return li;
    });
    state.body.replaceChildren();
    if (state.error) state.body.append(make('p', '暂时无法读取提交记录。'));
    else if (!rows.length) state.body.append(make('p', '暂无通过新流程提交的实验。历史实验仍在关系图中。'));
    else {
      const list = make('ul');
      list.append(...entries);
      state.body.append(list);
    }
  }
  function show({host, benchmark}) {
    if (!host) return;
    host.hidden = false;
    let state = instances.get(host);
    if (!state) {
      const details = make('details'), summary = make('summary', '实验提交记录'), body = make('div');
      const refresh = make('button', '刷新');
      refresh.type = 'button';
      details.append(summary, body, refresh);
      host.replaceChildren(details);
      state = {details, summary, body, rows:[], pending:0, loaded:0, reading:false, initialized:false};
      instances.set(host, state);
      refresh.addEventListener('click', () => read(host, state, true));
    }
    const changed = state.benchmark !== benchmark;
    state.benchmark = benchmark;
    if (changed) {
      state.loaded = 0; state.rows = []; state.pending = 0;
      state.body.replaceChildren(make('p', '读取提交记录…'));
    }
    read(host, state);
  }
  async function read(host, state, force=false) {
    if (state.reading || (!force && Date.now() - state.loaded < 30000)) return;
    state.reading = true;
    const benchmark = state.benchmark;
    try {
      const query = new URLSearchParams({benchmark: benchmark || 'all'});
      const response = await fetch('/api/research-graph/submissions?' + query, {cache:'no-store'});
      const payload = await response.json();
      if (!response.ok || !Array.isArray(payload.records)) throw new Error('unavailable');
      if (benchmark !== state.benchmark) return;
      state.rows = payload.records;
      state.pending = Number(payload.pending_count) || 0;
      state.error = false;
    } catch (_) {
      state.error = true;
    } finally {
      state.reading = false;
      if (benchmark !== state.benchmark) { read(host, state, true); return; }
      state.loaded = Date.now();
      render(host, state);
    }
  }
  window.WorkbenchExperimentSubmissions = {show};
})();
