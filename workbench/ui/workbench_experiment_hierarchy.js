/* Presentation-only experiment hierarchy. Never rewrites a job, path or scope. */
(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.WBExperimentHierarchy = api;
})(typeof globalThis === 'object' ? globalThis : this, function () {
  'use strict';

  // Keep these Task40 ids in the audited order in
  // benchmarks/b1k2026/evaluation/task40_predicates.py (STAGE_IDS), rather
  // than sorting by user-facing captions, evaluation dates or file names.
  const task40 = Object.freeze([
    ['task040_a0a78df61be3', '接近微波炉'],
    ['task040_8f4e844fcf43', '开门'],
    ['task040_ab4451098817', '接近袋子'],
    ['task040_1967bff4ce71', '抓袋'],
    ['task040_614082a26265', '运送袋子'],
    ['task040_188a33b94c78', '放入微波炉'],
    ['task040_ffd654eaff30', '关门'],
    ['task040_b57d225aa65a', '开机']
  ].map(Object.freeze));
  const knownStages = new Map(task40.map(([id, label], index) => [id, {label, order: index + 10}]));
  const taskAliases = new Map([['make_microwave_popcorn', 40], ['turning_on_radio', 0]]);
  const noOrder = Number.MAX_SAFE_INTEGER;
  const idPattern = /^[a-zA-Z][a-zA-Z0-9_-]{0,127}$/;
  const text = (v) => typeof v === 'string' ? v.trim() : '';
  const int = (v) => Number.isSafeInteger(v) && v >= 0 ? v : null;
  const firstInt = (...v) => v.map(int).find((x) => x !== null) ?? null;
  const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
  const humanSort = new Intl.Collator('zh-CN', {numeric:true, sensitivity:'base'});
  const compareString = (a, b) => a === b ? 0 : a < b ? -1 : 1;
  const activeStates = new Set(['running','starting','queued','stopping','initializing','loading','submitted','waiting_for_gpus']);
  const completeStates = new Set(['complete','completed','done']);
  const failedStates = new Set(['failed','stopped','paused','cancelled','canceled','interrupted','startup_failed','error']);

  function taskAtom(value) {
    if (int(value) !== null) return {number:value, key:String(value)};
    const s = text(value);
    if (taskAliases.has(s)) return {number:taskAliases.get(s), key:String(taskAliases.get(s))};
    const m = /^(?:task[\s_-]*)?(\d+)$/i.exec(s);
    if (m && int(Number(m[1])) !== null) return {number:Number(m[1]), key:String(Number(m[1]))};
    return idPattern.test(s) ? {number:null, key:s} : null;
  }
  function canonicalTask(a) {
    return a.number !== null
      ? {key:'task:'+a.key, label:'task_'+String(a.number).padStart(3,'0'), order:a.number, number:a.number}
      : {key:'task-name:'+a.key, label:'任务 · '+a.key, order:noOrder-1, number:null};
  }
  function unknownTask(conflict=false) {
    return {key:conflict?'task-conflict':'task-unverified', label:conflict?'任务身份冲突':'任务待核验', order:noOrder, number:null};
  }

  function taskIdentity(job = {}) {
    const r = job?._raw ?? job ?? {};
    const p = r.policy_identity ?? r.configuration?.policy_identity ?? {};
    // Training recipe tasks are _not_ the task(s) actually evaluated.
    const direct = [
      r.task_id, r.language?.task_index, p.language?.task_index,
      r.configuration?.task_id, r.config?.task_id, r.task_index, r.task,
      ...(taskAliases.has(r.task_name) ? [r.task_name] : [])
    ].filter(v => v !== undefined && v !== null && v !== '');
    const source = direct.length ? direct : [r.task_ids ?? r.config?.tasks ?? r.configuration?.tasks];
    const singles = [];
    const groups = [];
    for (const value of source) {
      const itemList = Array.isArray(value) ? value :
        typeof value === 'string' && value.includes(',') ? value.split(',') : [value];
      const atoms = itemList.map(taskAtom);
      // An incomplete aggregate is ambiguous, not a trustworthy single task.
      if (itemList.length > 1) {
        if (atoms.some(x => !x)) return unknownTask();
        const unique = [...new Map(atoms.map(x => [x.key, x])).values()]
          .sort((a,b) => (a.number ?? noOrder)-(b.number ?? noOrder) || compareString(a.key,b.key));
        if (unique.length > 1) groups.push(unique);
        else singles.push(...unique);
      } else if (atoms[0]) singles.push(atoms[0]);
    }
    if (groups.length) {
      const list = groups[0];
      if (groups.some(g => !same(g.map(a=>a.key),list.map(a=>a.key))) ||
          singles.some(a => !list.some(b => a.key===b.key))) return unknownTask(true);
      return {key:'tasks:'+JSON.stringify(list.map(a=>a.key)),
        label:'多任务 · '+list.map(a=>canonicalTask(a).label).join(' / '), order:noOrder-2, number:null};
    }
    const numbered = [...new Set(singles.filter(x=>x.number!==null).map(x=>x.number))];
    if (numbered.length > 1) return unknownTask(true);
    if (numbered.length === 1) return canonicalTask({number:numbered[0], key:String(numbered[0])});
    const names = [...new Set(singles.map(x=>x.key))];
    return names.length === 1 ? canonicalTask({number:null,key:names[0]}) : unknownTask(names.length > 1);
  }

  function assessment(job, presentation) {
    const m = job.metrics ?? {};
    const category = text(job.evaluation_category).toLowerCase();
    const state = text(job.state ?? job.status).toLowerCase();
    const stageUnits = job.stage_summary?.units;
    const stageCounts = Array.isArray(stageUnits) && stageUnits.length > 0 &&
      stageUnits.every(u => int(u?.valid) !== null);
    const metricRows = Array.isArray(job.native_metrics) ? job.native_metrics : [];
    // A partially decoded list does not prove a denominator. In particular,
    // "recorded" and "completed" are not synonyms for scientifically valid.
    const resolvedRows = metricRows.length>0 &&
      metricRows.every(m=>typeof m?.valid==='boolean');
    const validRows = resolvedRows ? metricRows.filter(m=>m.valid===true) : null;
    const derivedValid = stageCounts ? stageUnits.reduce((n,u)=>n+u.valid,0) :
      validRows ? validRows.length : null;
    const counts = [...new Set([int(job.valid_episodes), int(m.episodes_valid), int(derivedValid)]
      .filter(x=>x!==null))];
    const planned = firstInt(job.planned_episodes, job.stage_summary?.planned_units,
      job.requested_episodes, job.rollouts, presentation?.total);
    const claim = counts[0] ?? null;
    const countConflict = counts.length>1 || planned===0 ||
      claim!==null && planned!==null && claim>planned;
    const valid = countConflict ? null : claim;
    const derivedSuccess = stageCounts
      ? stageUnits.every(u=>int(u.success)!==null&&u.success<=u.valid)
        ? stageUnits.reduce((n,u)=>n+u.success,0) : null
      : validRows && validRows.every(m=>typeof m.success==='boolean')
        ? validRows.filter(m=>m.success).length : null;
    const outcomeClaims = [...new Set([
      // Never attach a numerator from a different or denominator-free account.
      int(m.episodes_valid) === valid ? int(m.episodes_successful) : null,
      derivedValid === valid ? int(derivedSuccess) : null
    ].filter(x=>x!==null))];
    const outcomeConflict = valid>0 && (outcomeClaims.length>1 || outcomeClaims.some(x=>x>valid));
    const compatibleFallback = valid>0 && int(presentation?.count)===valid &&
      int(presentation?.success)!==null && presentation.success<=valid ? presentation.success : null;
    const successful = valid>0 && !outcomeConflict ? outcomeClaims[0] ?? compatibleFallback : null;
    let resultState;
    if (category==='engineering'||job.engineering_smoke===true||job.research_denominator_eligible===false||
        job.evaluation_mode==='fast-debug') resultState='engineering';
    else if (category==='archived') resultState='archived';
    else if (category==='running'||activeStates.has(state)) resultState='active';
    else if (countConflict||outcomeConflict) resultState='unverified';
    else if (category==='no_valid_result'||valid===0) resultState='no_valid_result';
    else if (category==='unverified'||valid===null) resultState='unverified';
    else if (category==='partial'||failedStates.has(state)||planned!==null&&planned>0&&valid<planned) resultState='partial';
    else if (category==='complete'||completeStates.has(state)) resultState='complete';
    else resultState='unverified';
    return {resultState, valid, planned, successful, countConflict, outcomeConflict};
  }

  function evaluationLane(input = {}, {presentation} = {}) {
    const job = input?._raw ?? input ?? {};
    const stats = assessment(job, presentation);
    const lane = (kind,key,label,order,stageIds=[])=>({kind,key,label,order,stageIds,...stats});
    if (stats.resultState==='engineering'||stats.resultState==='no_valid_result')
      return lane('engineering','engineering','工程 / 无效尝试',900);
    if (stats.resultState==='archived') return lane('unknown','archive','历史评估',800);

    const stageLists = [job.evaluation_stage_ids,job.stage_plan?.selection?.stage_ids,
      job.stage_selection?.stage_ids,job.evaluation_request?.stage_selection?.stage_ids]
      .filter(Array.isArray).filter(a=>a.length>0);
    if (stageLists.some(list=>list.some(x=>!idPattern.test(text(x))||x!==text(x)) ||
        new Set(list).size!==list.length||!same(list,stageLists[0])))
      return lane('unknown','unverified','评估范围待核验',850);
    // Ignore display-purpose qualifiers (doors, conditions and test budgets);
    // a stage bucket is navigation only, never a scientifically pooled result.
    const ids = stageLists[0] ?? [];
    const scopeClaims = [job.evaluation_request?.scope,job.evaluation_scope_kind,job.scope].map(text);
    const fullScope = scopeClaims.some(s=>s==='full'||s==='full_task');
    const stageScope = scopeClaims.some(s=>s==='stage');
    const annotatedFull = Array.isArray(job.evaluation_stage_ids) && job.evaluation_stage_ids.length===0 &&
      job.evaluation_purpose==='完整任务评估';
    if (ids.length) {
      const task = taskIdentity(job);
      const task40IDs = ids.some(id=>knownStages.has(id));
      if (fullScope||annotatedFull||task.key==='task-conflict'||task40IDs&&task.number!==null&&task.number!==40)
        return lane('unknown','unverified','评估范围待核验',850);
      const stages=ids.map(id=>knownStages.get(id) ?? {label:'阶段 · '+id,order:110});
      if (ids.length===1) return lane('stage','stage:'+ids[0],stages[0].label,stages[0].order,[...ids]);
      return lane('stage','stages:'+JSON.stringify(ids),'多阶段 · '+stages.map(v=>v.label).join(' / '),140,
        [...ids]);
    }
    const isStage = Boolean(text(job.stage_protocol)||text(job.stage_summary?.protocol))||
      presentation?.stage===true||stageScope;
    if (isStage) return lane('unknown','unverified','评估范围待核验',850);
    // The adapter sets presentation.stage false when stage markers are absent.
    // That absence is not proof of an executed full-task scope.
    if (fullScope||annotatedFull) return lane('full','full','完整任务',0);
    return lane('unknown','unverified','评估范围待核验',850);
  }

  // A legacy evaluation may lack training_identity. The current published
  // checkpoint catalog, not a guessed Train label, can still prove its owner.
  function checkpointLineage(row, index) {
    const p = row?.policy_identity ?? row?.configuration?.policy_identity ?? {};
    const endpoints = Array.isArray(row?.policy_identities) ? row.policy_identities : [];
    const claims = [p,...endpoints].filter(x=>x && typeof x==='object');
    const ti = claims.map(x=>x.training_identity).filter(x=>x && typeof x==='object');
    const pathValue = x=>typeof x==='string'?x:x?.path??x?.checkpoint??x?.directory;
    const paths = [row?.checkpoint,...claims.map(x=>x.checkpoint),...ti.map(x=>x.checkpoint)]
      .filter(x=>x!=null).map(pathValue);
    const hashes = [row?.checkpoint_sha256,...claims.map(x=>x.checkpoint_sha256),...ti.map(x=>x.checkpoint_sha256)].filter(x=>x!=null);
    const steps = ti.map(x=>x.optimizer_step).filter(x=>x!=null);
    const runs = ti.map(x=>x.run_id).filter(x=>x!=null);
    const agrees = (values, test) => values.every(x=>test(x)&&x===values[0]);
    const path = paths[0], sha = hashes[0];
    if (!agrees(paths,x=>typeof x==='string'&&x.startsWith('/')) ||
        !agrees(hashes,x=>/^[a-f0-9]{64}$/.test(x)) ||
        !agrees(steps,x=>int(x)>0) || !agrees(runs,x=>typeof x==='string'&&!!x)) {
      return {state:'conflict',path,sha,run:runs[0]};
    }
    if (!path || !sha) return {state:'missing',path,sha,run:runs[0]};
    const records = index.get(path) ?? [];
    const exact = records.filter(x=>x.sha===sha && int(x.step)>0 && x.owner);
    // Multiple published matches are ambiguous even if a report names one.
    if (exact.length>1) return {state:'conflict',path,sha,run:runs[0]};
    const match=exact[0];
    if (!match) return {state:records.length?'conflict':'unverified',path,sha,run:runs[0]};
    if ((steps.length&&steps[0]!==match.step) || (runs.length&&!match.runs.includes(runs[0]))) {
      return {state:'conflict',path,sha,run:runs[0]};
    }
    return {state:'verified',path,sha,run:runs[0],step:match.step,owner:match.owner,execution:match.execution??null,
      ...(match.recordedOnly===true?{recordedOnly:true}:{})};
  }

  function terminalForDisplay(r) {
    const states=[r.state,r.status,r.process_state].filter(x=>x!=null);
    const terminal=['complete','completed','failed','paused','stopped','interrupted','cancelled','canceled','exited'];
    return states.length && states.every(s=>terminal.includes(s)) && !r.identity_ambiguous &&
      !r.detail_error && !r.archive_state_conflict && r.evaluation_category!=='running' && r.active!==true &&
      r.worker_alive!==true && r.progress?.worker_alive!==true && r.queue?.supervisor_alive!==true;
  }
  function manualArchiveAction(node) {
    const r=node?.raw;
    if (node?.kind!=='eval' || node.benchmark!=='b1k2026' || !/^[a-zA-Z0-9_-]{1,128}$/.test(r?.id||'')) return null;
    if (r.display_archived===true) return 'unarchive';
    return terminalForDisplay(r) ? 'archive' : null;
  }

  // Display-only archival. Do not publish production identifiers or change
  // native status, score, lineage, checkpoint data, or lookup URLs.
  function displayArchiveReason(node) {
    const r = node?.raw;
    if (!r || node.benchmark!=='b1k2026' || r.detail_error || r.active===true ||
        r.worker_alive===true || r.progress?.worker_alive===true || r.queue?.supervisor_alive===true) return null;
    if (node.kind==='eval') {
      if (r.display_archived===true && terminalForDisplay(r)) return r.display_archive_reason || '手动展示归档';
      const identities = [r.checkpoint_sha256,r.policy_identity?.checkpoint_sha256,
        r.policy_identity?.training_identity?.checkpoint_sha256,
        ...(Array.isArray(r.policy_identities) ? r.policy_identities.map(p=>p?.checkpoint_sha256) : [])]
        .filter(x=>x!=null);
      if (r.device!=='local' || !/^[a-f0-9]{12}$/.test(r.id||'') ||
          !identities.length || identities.some(x=>x!==identities[0]||!/^[a-f0-9]{64}$/.test(x)) ||
          r.state!=='failed' || (r.status && r.status!=='failed') ||
          r.evaluation_category!=='no_valid_result' || r.valid_episodes!==0 ||
          int(r.metrics?.episodes_valid)>0 || int(r.metrics?.episodes_successful)>0 ||
          int(r.metrics?.episodes_validity_unknown)>0 || int(r.metrics?.episodes_outcome_unknown)>0 ||
          r.metrics?.success_rate!=null || (r.returncode!=null && r.returncode===0) ||
          (r.result_ready===true && !r.stage_summary?.units?.length) ||
          (Array.isArray(r.native_metrics) && r.native_metrics.some(m=>m?.valid!==false)) ||
          (Array.isArray(r.stage_metric_records) && r.stage_metric_records.some(m=>m?.valid!==false))) return null;
      const stats = assessment(r);
      return stats.valid===0 && !stats.countConflict && !stats.outcomeConflict
        ? '启动或运行异常，未产出有效回合。' : null;
    }
    if (node.kind==='train' && node.device==='a100' && r.benchmark==='b1k2026' &&
        typeof r.run==='string' && r.run===node.run && completeStates.has(r.state ?? r.status) &&
        (!r.state || completeStates.has(r.state)) && (!r.status || completeStates.has(r.status)) &&
        (r.worker_alive===false || (r.worker_alive==null && r.progress?.worker_alive===false)) &&
        r.progress?.worker_alive!==true && r.queue?.supervisor_alive!==true &&
        r.formal_training!==true && !(int(r.formal_training_number)>0)) {
      const preflight = /__preflight[0-9]+$/.test(r.run) && ['engineering_test','engineering_preflight'].includes(r.category);
      const cap = r.max_steps ?? r.progress?.max_steps;
      const nonResearch = r.engineering_smoke===true || r.research_denominator_eligible===false ||
        /不计科研(?:训练|成绩)/.test(r.notes||'');
      const actSmoke = r.category==='act_engineering' && r.method_family==='ACT' && nonResearch &&
        int(cap)!==null && cap>0 && cap<=400;
      if (preflight || actSmoke) return '已完成的工程验证，不是正式科研训练。';
    }
    return null;
  }

  const nodeRanks = new Map(['research','version','family','train','checkpoint','task','eval',
    'engineering','engineering_run','group','document'].map((kind,i)=>[kind,i]));
  function nodeOrdinal(n) {
    const r=n.raw ?? {};
    if (n.kind==='checkpoint') return firstInt(r.optimizer_step,r.step,n.step);
    if (n.kind==='train') return firstInt(n.continuation?.experiment_training_number,
      r.formal_training_number,r.train_number,n.trainNumber);
    if (n.kind==='task') return int(n.taskIdentity?.number ?? n.taskNumber ?? taskAtom(n.title)?.number);
    if (n.kind==='eval') return firstInt(r.evaluation_number,r.eval_number,n.evaluationNumber);
    return null;
  }
  function orderChildren(_parent, children) {
    return [...children].sort((a,b)=>{
      const la=a.evaluationLane ?? a.lane, lb=b.evaluationLane ?? b.lane;
      const lr=(l,n)=>Number.isFinite(l?.order)?l.order:Number.isFinite(n?.laneOrder)?n.laneOrder:null;
      const ao=lr(la,a),bo=lr(lb,b);
      // Existing legacy groups should not displace full/stage lanes.
      if (ao!==null||bo!==null) if ((ao??noOrder)!==(bo??noOrder)) return (ao??noOrder)-(bo??noOrder);
      const rank=(nodeRanks.get(a.kind)??noOrder)-(nodeRanks.get(b.kind)??noOrder);
      if(rank) return rank;
      const n=(nodeOrdinal(a)??noOrder)-(nodeOrdinal(b)??noOrder);
      if(n) return n;
      if(a.kind==='eval'&&b.kind==='eval'){
        const t=compareString(text(a.raw?.started_at),text(b.raw?.started_at));
        if(t) return t;
      }
      return humanSort.compare(text(a.title),text(b.title))||compareString(text(a.id),text(b.id));
    });
  }
  return Object.freeze({taskIdentity,evaluationLane,orderChildren,displayArchiveReason,manualArchiveAction,checkpointLineage});
});
