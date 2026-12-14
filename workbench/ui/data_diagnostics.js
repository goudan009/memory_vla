(() => {
  const $ = id => document.getElementById(id);
  const panel = $('resource-data-diagnostics');
  if (!panel) return;

  const task = $('data-diagnostics-task');
  const dataset = $('data-diagnostics-dataset');
  const stage = $('data-diagnostics-stage');
  const report = $('data-diagnostics-report');
  const refresh = $('data-diagnostics-refresh');
  const scan = $('data-diagnostics-scan');
  const status = $('data-diagnostics-status');
  const summary = $('data-diagnostics-summary');
  const results = $('data-diagnostics-results');
  let current = null;
  let requestSequence = 0;

  const LABELS = {
    complete: '已完成',
    complete_with_gaps: '完成 · 有数据缺口',
    partial: '部分完成',
    failed: '失败',
    verified: '已验证',
    available: '可用',
    missing: '缺失',
    default: '未记录'
  };
  const STATE_GROUPS = {
    base: '底盘',
    base_qvel: '底盘速度',
    torso: '躯干',
    left_arm: '左臂',
    left_gripper: '左夹爪',
    right_arm: '右臂',
    right_gripper: '右夹爪'
  };
  const TASKS = {
    0: '打开收音机',
    40: '制作爆米花'
  };
  const MODEL_GROUPS = {
    base: '底盘',
    torso: '躯干',
    left_arm: '左臂',
    left_gripper: '左夹爪',
    right_arm: '右臂',
    right_gripper: '右夹爪'
  };
  const THRESHOLD_FIELDS = {
    base_qvel_rms: '底盘速度',
    torso_rms_rad: '躯干 rad',
    arm_rms_rad: '机械臂 rad',
    gripper_max_abs: '夹爪'
  };
  const PAIR_ROLES = {nearest: '最近配对', farthest: '最远对照'};
  const SPLITS = {train: '训练', validation: '验证'};

  function node(tag, text = '', className = '') {
    const value = document.createElement(tag);
    if (text !== '') value.textContent = String(text);
    if (className) value.className = className;
    return value;
  }

  function asObject(value) {
    return value && typeof value === 'object' && !Array.isArray(value) ? value : {};
  }

  function asArray(value) {
    return Array.isArray(value) ? value : [];
  }

  function label(value) {
    return LABELS[value] || (value == null || value === '' ? LABELS.default : String(value));
  }

  function finite(value) {
    return typeof value === 'number' && Number.isFinite(value);
  }

  function number(value, digits = 4) {
    if (!finite(value)) return '未提供';
    const text = value.toFixed(digits);
    return text.includes('.') ? text.replace(/0+$/, '').replace(/\.$/, '') : text;
  }

  function metric(value) {
    return finite(value) ? value.toLocaleString('zh-CN', {maximumFractionDigits: 4}) : '未提供';
  }

  function brief(value, maxLength = 72) {
    const text = value == null || value === '' ? '未记录' : String(value);
    return text.length > maxLength ? `${text.slice(0, maxLength)}…` : text;
  }

  function taskLabel(data) {
    return data.task_name === 'make_microwave_popcorn'
      ? TASKS[data.task_id] || '制作爆米花'
      : brief(data.task_name || '未记录');
  }

  function selectedStage() {
    const stages = asArray(current?.stages).map(asObject);
    const selected = stages.find(row => row.stage_id === stage.value) || stages[0];
    const stageId = selected?.stage_id || '';
    return {
      meta: selected ? asObject(selected) : {},
      data: asObject(asObject(current?.stage_analysis)[stageId])
    };
  }

  function thresholdText(value) {
    const parts = Object.entries(asObject(value))
      .filter(([, numberValue]) => finite(numberValue))
      .map(([key, numberValue]) => `${THRESHOLD_FIELDS[key] || key} ${number(numberValue, 3)}`);
    return parts.length ? parts.join(' · ') : '报告未提供';
  }

  function time(value) {
    if (!value) return '未记录';
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString('zh-CN', {hour12: false});
  }

  function block(title, hint = '') {
    const section = node('section', '', 'data-diag-section');
    const head = node('div', '', 'data-diag-section-head');
    head.append(node('h3', title));
    if (hint) head.append(node('p', hint, 'hint'));
    section.append(head);
    return section;
  }

  function cards(rows) {
    const grid = node('div', '', 'data-diag-metrics');
    for (const [name, value] of rows) {
      const card = node('div');
      card.append(node('small', name), node('strong', value));
      grid.append(card);
    }
    return grid;
  }

  function table(headers, rows) {
    const wrap = node('div', '', 'data-diag-table-wrap');
    const element = node('table', '', 'ledger-table data-diag-table');
    const head = document.createElement('thead');
    const headRow = document.createElement('tr');
    headers.forEach(value => headRow.append(node('th', value)));
    head.append(headRow);
    const body = document.createElement('tbody');
    rows.forEach(values => {
      const row = document.createElement('tr');
      values.forEach(value => row.append(node('td', value)));
      body.append(row);
    });
    if (!rows.length) {
      const row = document.createElement('tr');
      const cell = node('td', '报告未提供可用记录');
      cell.colSpan = headers.length;
      row.append(cell);
      body.append(row);
    }
    element.append(head, body);
    wrap.append(element);
    return wrap;
  }

  function note(value) {
    let text = value;
    if (text && typeof text === 'object') {
      text = text.message || text.code || '报告未提供说明';
    }
    return node('p', text || '报告未提供说明', 'hint data-diag-note');
  }

  function renderTarget(target) {
    const value = asObject(target);
    const section = block('目标位置', '只展示报告中的真实真值；缺失不会被补成 0。');
    section.append(cards([
      ['真值状态', label(value.availability)],
      ['坐标系', value.coordinate_frame || '未记录'],
      ['覆盖回合', metric(value.episode_count)],
      ['来源', brief(value.source)]
    ]));
    const coverage = asObject(value.coverage);
    section.append(cards([
      ['有目标位姿回合', metric(coverage.episodes_with_pose)],
      ['独立回合', metric(coverage.independent_episodes)]
    ]));
    const positions = asObject(value.position_distribution);
    section.append(table(
      ['轴', '最小', '中位数', '最大'],
      ['x', 'y', 'z'].map(axis => {
        const row = asObject(positions[axis]);
        return [axis.toUpperCase(), number(row.min), number(row.median), number(row.max)];
      })
    ));
    asArray(value.gaps).forEach(row => section.append(note(row)));
    return section;
  }

  function flattenedRange(group) {
    const values = ['min', 'max']
      .flatMap(key => asArray(group[key]).filter(finite));
    if (!values.length) return '未提供';
    return `${number(Math.min(...values), 3)} ～ ${number(Math.max(...values), 3)}`;
  }

  function renderState(state, pairing) {
    const value = asObject(state);
    const section = block('本体状态与跨回合覆盖', '用真实 state 统计判断配对是否只来自少数轨迹。');
    section.append(cards([
      ['状态维度', metric(value.dimension)],
      ['样本数', metric(value.sample_count)],
      ['独立回合', metric(asObject(pairing).independent_episode_count)]
    ]));
    const groups = asArray(value.groups).map(asObject);
    section.append(table(
      ['状态组', '维度', '数值范围'],
      groups.map(group => [
        STATE_GROUPS[group.name] || group.name || '未命名',
        metric(group.dimension),
        flattenedRange(group)
      ])
    ));
    const knn = asObject(value.cross_episode_knn);
    if (Object.keys(knn).length) {
      const detail = node('details', '', 'data-diag-fold');
      detail.append(node('summary', `跨回合近邻：${label(knn.status)}`));
      detail.append(note(knn.summary || '报告未提供近邻摘要'));
      section.append(detail);
    }
    return section;
  }

  function renderPairing(pairing) {
    const value = asObject(pairing);
    const section = block('配对与阈值敏感性', '不同物理阈值分别展示，不用单一候选数代替可训练样本。');
    section.append(note(value.definition || '报告未提供配对定义'));
    const thresholds = asArray(value.thresholds).map(asObject);
    section.append(table(
      ['策略', '通过配对', '有配对回合', '覆盖率'],
      thresholds.map(row => [
        row.label || (finite(row.threshold_m) ? `${number(row.threshold_m, 3)} ${value.unit || 'm'}` : '未提供'),
        metric(row.pair_count),
        metric(row.episode_pair_count),
        finite(row.coverage) ? `${(row.coverage * 100).toFixed(1)}%` : '未提供'
      ])
    ));
    if (thresholds.some(row => Object.keys(asObject(row.threshold_details)).length)) {
      const detail = node('details', '', 'data-diag-fold');
      detail.append(node('summary', '物理阈值明细'));
      detail.append(table(
        ['策略', '真实阈值'],
        thresholds.map(row => [
          row.label || '未命名',
          thresholdText(row.threshold_details)
        ])
      ));
      section.append(detail);
    }
    const sensitivity = asArray(value.sensitivity).map(asObject);
    if (sensitivity.length) {
      const detail = node('details', '', 'data-diag-fold');
      detail.append(node('summary', '阈值敏感性明细'));
      detail.append(table(
        ['策略', '候选帧', '通过配对', '说明'],
        sensitivity.map(row => [
          row.label || (finite(row.threshold_m) ? number(row.threshold_m, 3) : '未提供'),
          metric(row.candidate_frames),
          metric(row.paired_frames),
          row.note || '未提供'
        ])
      ));
      section.append(detail);
    }
    return section;
  }

  function renderSearch(summaryData) {
    const stageValue = selectedStage().data;
    const value = Object.keys(stageValue).length ? stageValue : asObject(summaryData);
    const section = block('专家动作与 state-only 对照', '这两类结果决定视觉配对是否具备独立增益，而不只是可枚举。');
    const expert = asObject(value.expert_action);
    section.append(cards([
      ['专家动作', label(expert.availability)],
      ['未来视野', expert.horizon == null ? '未提供' : `${metric(expert.horizon)} 步`],
      ['真实未来动作', asArray(expert.future_motion).length || '未提供']
    ]));
    const futureMotion = asArray(expert.future_motion).map(asObject);
    if (futureMotion.length) {
      section.append(table(
        ['末端', '视野', '位移中位数', '位移 P95', '姿态变化中位数'],
        futureMotion.map(row => [
          row.arm || '未记录',
          `${metric(row.horizon)} 步`,
          `${number(row.displacement_median_m, 4)} m`,
          `${number(row.displacement_q95_m, 4)} m`,
          `${number(row.orientation_median_deg, 2)}°`
        ])
      ));
    }

    const state = asObject(value.state_only);
    section.append(cards([
      ['state-only 对照', label(state.availability)],
      ['训练回合', metric(state.train_episodes)],
      ['验证回合', metric(state.validation_episodes)]
    ]));
    const models = asArray(state.models).map(asObject);
    if (models.length) {
      const groupNames = [...new Set(models.flatMap(model => (
        asArray(model.groups).map(group => asObject(group).name)
      )))];
      section.append(table(
        ['模型', ...groupNames.map(name => MODEL_GROUPS[name] || name)],
        models.map(model => {
          const groups = new Map(asArray(model.groups).map(group => {
            group = asObject(group);
            return [group.name, group.mae];
          }));
          return [
            model.label || model.id || '未记录',
            ...groupNames.map(name => number(groups.get(name)))
          ];
        })
      ));
      section.append(note('表内为物理动作 MAE；不同单位分组不合并成单一总分。'));
    }
    const limitations = asArray(state.limitations).filter(item => typeof item === 'string');
    if (limitations.length) {
      const detail = node('details', '', 'data-diag-fold');
      detail.append(node('summary', '对照限制'));
      limitations.forEach(item => detail.append(note(item)));
      section.append(detail);
    }
    return section;
  }

  function renderCandidates(pairing) {
    const value = asObject(pairing);
    const rows = asArray(value.candidate_frame_index).map(asObject);
    const section = block('候选帧索引', '用于人工核对目标与相机画面；候选本身不等于有效训练样本。');
    section.dataset.section = 'candidates';
    const selected = stage.value;
    const filtered = selected ? rows.filter(row => row.stage_id === selected) : rows;
    section.append(note(`当前显示 ${filtered.length} / ${rows.length} 个候选帧`));
    section.append(table(
      ['回合', '帧', '用途', '划分', '距离', '相机'],
      filtered.slice(0, 200).map(row => [
        metric(row.episode_id),
        metric(row.frame_index),
        PAIR_ROLES[row.pair_role] || row.pair_role || '未记录',
        SPLITS[row.split] || row.split || '未记录',
        number(row.distance_m),
        row.camera || '未记录'
      ])
    ));
    if (filtered.length > 200) section.append(note('仅显示前 200 条，完整索引保留在真实报告中。'));
    return section;
  }

  function renderEvidence(data) {
    const section = block('输入证据与训练判断', '报告版本、输入哈希和阻塞原因用于复核，不作为训练放行。');
    const dataset = asObject(data.dataset);
    const training = asObject(data.training);
    section.append(cards([
      ['数据集', dataset.name || '未记录'],
      ['数据版本', dataset.version || '未记录'],
      ['报告状态', label(data.status)],
      ['报告就绪', training.reported_ready === true ? '是' : training.reported_ready === false ? '否' : '未提供'],
      ['允许训练', '否 · 报告只读'],
      ['阻塞项', asArray(training.blockers).length]
    ]));
    const blockers = asArray(training.blockers).filter(item => typeof item === 'string');
    blockers.forEach(item => section.append(note(item)));
    const inputs = asArray(data.inputs).map(asObject);
    if (inputs.length) {
      const detail = node('details', '', 'data-diag-fold');
      detail.append(node('summary', `输入证据 · ${inputs.length} 项`));
      detail.append(table(
        ['输入', '版本', 'SHA256'],
        inputs.map(row => [
          row.path || row.label || '未记录',
          row.version || '未记录',
          row.sha256 ? `${String(row.sha256).slice(0, 16)}…` : '未提供'
        ])
      ));
      section.append(detail);
    }
    const raw = node('details', '', 'data-diag-fold');
    raw.append(node('summary', '审计说明与原始报告摘要'));
    raw.append(node('pre', JSON.stringify(data, null, 2), 'data-diag-raw'));
    section.append(raw);
    return section;
  }

  function renderGaps(data) {
    const section = block('数据缺口', '阻塞项会直接说明当前数据为何不能进入训练。');
    const gaps = asArray(data.gaps).map(asObject);
    if (!gaps.length) {
      section.append(note('报告未列出额外数据缺口'));
      return section;
    }
    section.append(table(
      ['类型', '说明'],
      gaps.map(row => [
        row.blocking === true ? '阻塞训练' : '使用限制',
        row.message || row.code || '报告未提供说明'
      ])
    ));
    return section;
  }

  function render(resetStage = true) {
    results.replaceChildren();
    summary.replaceChildren();
    if (resetStage) {
      const previous = stage.value;
      stage.replaceChildren();
      for (const row of asArray(current?.stages).map(asObject)) {
        if (!row.stage_id) continue;
        const option = document.createElement('option');
        option.value = row.stage_id;
        option.textContent = row.label || row.stage_id;
        stage.append(option);
      }
      if (!stage.options.length) {
        const option = document.createElement('option');
        option.value = '';
        option.textContent = '无阶段';
        stage.append(option);
      } else if ([...stage.options].some(option => option.value === previous)) {
        stage.value = previous;
      }
    }
    if (!current || !current.available) {
      summary.hidden = true;
      const empty = node('div', '', 'data-diag-empty');
      empty.append(node('strong', '暂无已发布的数据诊断报告'), node('p', current?.reason || '展开后读取真实报告'));
      results.append(empty);
      return;
    }
    summary.hidden = false;
    const dataset = asObject(current.dataset);
    summary.append(cards([
      ['任务', `Task ${current.task_id} · ${taskLabel(current)}`],
      ['数据集', `${dataset.name || 'B1K-2026'} · ${dataset.version || '版本未记录'}`],
      ['状态', label(current.status)],
      ['生成时间', time(current.generated_at)],
      ['报告摘要', current.report_sha256 ? `${String(current.report_sha256).slice(0, 16)}…` : '未提供']
    ]));
    const currentStage = selectedStage();
    if (Object.keys(currentStage.meta).length) {
      results.append(cards([
        ['当前阶段', currentStage.meta.label || currentStage.meta.stage_id || '未记录'],
        ['阶段回合', metric(currentStage.meta.episode_count)],
        ['阶段样本', metric(currentStage.meta.sample_count)]
      ]));
    }
    results.append(renderTarget(current.target_spatial));
    results.append(renderState(
      currentStage.data.robot_state || current.robot_state,
      currentStage.data.pairing || current.pairing
    ));
    results.append(renderPairing(currentStage.data.pairing || current.pairing));
    results.append(renderSearch(current));
    results.append(renderCandidates(currentStage.data.pairing || current.pairing));
    results.append(renderEvidence(current));
    results.append(renderGaps(current));

    const execution = asObject(current.execution);
    scan.disabled = true;
    scan.title = execution.reason || '安全扫描入口尚未注册';
  }

  async function load(selectedReport = '') {
    const sequence = ++requestSequence;
    panel.setAttribute('aria-busy', 'true');
    status.textContent = '正在读取真实数据诊断报告…';
    try {
      const query = new URLSearchParams({task: task.value});
      if (selectedReport) query.set('report', selectedReport);
      const response = await fetch('/api/resources/data-diagnostics?' + query, {cache: 'no-store'});
      const data = await response.json();
      if (!response.ok || data.error) throw new Error(data.error || `HTTP ${response.status}`);
      if (sequence !== requestSequence) return;
      current = data;
      const previous = selectedReport || report.value;
      dataset.replaceChildren();
      for (const row of asArray(data.datasets)) {
        const option = document.createElement('option');
        option.value = row.id;
        option.textContent = row.label || row.id;
        dataset.append(option);
      }
      if (!dataset.options.length) {
        const option = document.createElement('option');
        option.value = 'b1k2026';
        option.textContent = 'B1K-2026';
        dataset.append(option);
      }
      report.replaceChildren();
      for (const row of asArray(data.reports)) {
        const option = document.createElement('option');
        option.value = row.id;
        option.textContent = `${row.id} · ${label(row.status)}`;
        report.append(option);
      }
      if (data.reports?.some(row => row.id === previous)) report.value = previous;
      else if (data.report_id) report.value = data.report_id;
      report.disabled = !data.reports?.length;
      status.textContent = data.available
        ? `真实报告 · ${data.report_id} · ${label(data.status)}`
        : data.reason;
      render();
      if (!data.available) {
        scan.disabled = true;
        scan.title = data.execution?.reason || '安全扫描入口尚未启用';
      }
    } catch (error) {
      if (sequence !== requestSequence) return;
      current = null;
      report.disabled = true;
      scan.disabled = true;
      status.textContent = `报告读取失败：${error.message}`;
      render();
    } finally {
      if (sequence === requestSequence) panel.removeAttribute('aria-busy');
    }
  }

  panel.addEventListener('toggle', () => {
    if (panel.open && !current) void load();
  });
  refresh.addEventListener('click', () => void load());
  task.addEventListener('change', () => {
    current = null;
    report.replaceChildren();
    void load();
  });
  report.addEventListener('change', () => {
    if (report.value) void load(report.value);
  });
  stage.addEventListener('change', () => {
    if (current?.available) render(false);
  });
  scan.addEventListener('click', () => {
    status.textContent = '安全扫描入口尚未注册，未启动任何作业。';
  });
  scan.disabled = true;
})();
