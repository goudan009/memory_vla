/* Private Workbench proposal review, never job submission. Uses text nodes for all manuscript data. */
(() => {
  'use strict';
  const api = '/api/paper-plan-review';
  const keys = ['paper_id','revision_id','paper_revision','manuscript_sha256'];
  const labels = {pending:'待审批',approved:'已批准',needs_revision:'需修改',private:'审批记录不可见'};
  const claimId = /^[A-Za-z0-9_-]{1,128}$/;
  const expanded = new Set();
  let gen = 0, scope, host, model, reading, active, claimText={};
  let dailyPanel = null, approvalsOpen = false;
  let chapter = null, allPlans = false, reducerPending = false;
  const element = (tag, text, cls) => {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    if (cls) el.className = cls;
    return el;
  };
  function button(text, fn, cls) {
    const b = element('button', text, cls); b.type = 'button'; b.addEventListener('click',fn); return b;
  }
  function live(text) { const l=element('p',text,'ppr-live'); l.setAttribute('role','status'); return l; }
  function reset({keepChapter=false}={}) {
    dailyPanel=null; approvalsOpen=false;
    decisionRead?.abort(); decisionRead=null; decisionPane=null;
    ++gen; reading?.abort(); reading = null; host?.replaceChildren(); host=null; scope=null; model=null; active=null;
    allPlans=false; reducerPending=false; expanded.clear();
    if (!keepChapter) {chapter=null; claimText={};}
  }
  function clear(){reset();}
  function setChapter(next) {
    if (next?.claimText && typeof next.claimText==='object') {
      claimText=Object.fromEntries(Object.entries(next.claimText).filter(([id,value])=>
        claimId.test(id) && typeof value==='string').map(([id,value])=>[id,value.slice(0,145)]));
    }
    const candidate = next && typeof next.section==='string' && Array.isArray(next.claimIds)
      ? {section:next.section.trim(), claimIds:new Set(next.claimIds.filter(id=>typeof id==='string'&&claimId.test(id)))}
      : null;
    if (!candidate && !chapter) return;
    if (candidate && chapter && candidate.section===chapter.section &&
        candidate.claimIds.size===chapter.claimIds.size && [...candidate.claimIds].every(id=>chapter.claimIds.has(id))) return;
    const affectsView=!allPlans || !!candidate!==!!chapter;
    chapter=candidate;
    if (!affectsView || !model || !host) return;
    if (active) {reducerPending=true; return;}
    render();
  }
  async function json(url, options) {
    const r=await fetch(url,{cache:'no-store',credentials:'same-origin',...options});
    const body=await r.json();
    if (!r.ok) throw new Error(typeof body.error==='string' ? body.error : '未能核验审批记录。');
    return body;
  }
  function same(result, expected) {
    return result?.schema === 'memoryvla.paper-plan-review.v1' && keys.every(k=>result[k]===expected[k]);
  }
  async function open(data, {force=false}={}) {
    const sameScope=scope && keys.every(k=>scope[k]===data?.[k]);
    if (!force && sameScope && (model || reading)) return;
    const restore=force && sameScope ? [allPlans,[...expanded],approvalsOpen] : null;
    reset({keepChapter:true});
    if (restore) {
      allPlans=restore[0]; approvalsOpen=restore[2];
      restore[1].forEach(id=>expanded.add(id));
    }
    host=document.getElementById('paper-plan-review');
    if (!host) return;
    if (!data || !keys.every(k=>typeof data[k]==='string' && data[k])) {
      host.append(live('当前暂无已登记论文稿件，或稿件身份未核验，暂不能审批研究计划。')); return;
    }
    scope=Object.fromEntries(keys.map(k=>[k,data[k]]));
    const mine=gen, identity=scope;
    reading=new AbortController(); host.append(live('正在读取这版稿件的研究计划…'));
    try {
      const result=await json(api+'?'+new URLSearchParams(scope),{signal:reading.signal});
      if (mine!==gen) return;
      if (!same(result,identity)||!Array.isArray(result.plans)) throw new Error('计划不属于当前稿件。');
      model=result; render();
    } catch(e) {
      if (mine===gen) host.replaceChildren(live(e.message || '读取失败。'),button('重新读取',()=>open(identity,{force:true})));
    } finally {if(mine===gen) reading=null;}
  }
  function field(label,text) {
    const line=element('p'); line.append(element('strong',label+'：'),document.createTextNode(text)); return line;
  }
  function filteredPlans() {
    return chapter && !allPlans ? model.plans.filter(p=>chapter.claimIds.has(p.claim_id)) : model.plans;
  }
  function chooseScope(showAll) {
    if (active) {active.focus();return;}
    allPlans=showAll;
    render();
    host.querySelector('.ppr-filters [aria-pressed="true"]')?.focus();
  }

  // One versioned research decision tree. Update these definitions when the scientific
  // direction changes, not on every run; live evidence is read from the original jobs.
  const researchDecisionTree = {
    paperId:'paper3',
    question:['怎样让全身动作在接触时','仍能推进完整任务？'],
    history:[
      '2026-12-22 · V0.4 Train004，train.log 的 V04_HINGE_GATE 显示 0/256 超限，8 批均无梯度，P99 约 0.218。停止该候选。v006 仅比较 T002 连续速度项的 5% 与 10% 标定比例，非投影方法。',
      '2026-12-22 · 春节前投稿计划。边写边验证，12 月 28 日裁决方法，1 月 17 日交完整初稿，1 月 31 日争取投稿。沿用 #80 止损条件，日期不代替证据，也不授权启动作业。',
      '2026-12-20 · Issue #76 复核。以下四批是各 10 回合的历史诊断，缺逐回合配对种子。先看最早中断阶段与可验证事件，再比较配对结果。单独阶段评估只用于诊断，工程失败和未知证据不计模型失败。',
      '旧判断保留备查：速度裕度可能改善阶段衔接，精细操作可能退化。加速度裕度曾列为候选，尚无公平对照支持。先不追加训练或构型枚举。',
      'A1 · 采集与评估源码的连续碰撞检测设置不同。原采集和正式回合的实际物性仍缺证据，保持正式配置，隔离回放不计入正式分母。',
      'A2 · 另查 Train002 Eval001（550de0f385d7）与 Train001（59a639f4388d）。前者场景 303 第 4041 步关门，终态袋仍在炉内，未启动。后者与最新批次分开。全六批 11 个抓持回合都缺同一步世界末端目标。',
      'A3 · 示教 8180，同一初态。三档质量的持稳腕高极差 0.0054 mm。轻重组腕部距离 P95 从约 0.37 mm 增至约 56 mm，分化在第 1045 步外部接触后。含固定保持，三档均未入炉，只能提出接触假设。',
      'A3 复算 · 第三组 0.5× / 1× / 1.5× 对应 20261220-220957-7a0a579f、20261220-220940-9a0112ce、20261220-221114-276442b8。第 463–1353 步输入及臂和躯干目标一致。前两组原重只有静态记录，未通过当时的静止检查。',
      'A4 · 有序第六阶段要求松爪后连续 1 秒在炉内，频率缺失时保留未知。Train003 Eval004 场景 303 在第 2799 步暂留，第 2806 步失去炉内状态。历史事件独立保留。',
      'A5 · 重构期间暂停。恢复后先核对正式入口的实际物理参数、初态、种子、时步与采集，再做 1 回合工程验证。计划四个 20K 权重各跑 10 场景 × 3 轮配对种子，分轮登记，按场景汇总。旧批次不并入。',
      '2026-12-21 · Issue #77 操作失败诊断 MVP：A5 已完成 7×10 有效回合，T012 67bd455453ef / b16c3c658304；T001 adaa41ed41bf / 94096e5c6c68；T002 6d3fe69f445b / 5b2a7f2365d3；T003 d98347536f64。历史 40 与 A5 分列。MCP 详情读取大量超时，不能把已登记等同已完成诊断。',
      '近期 Train003 d98347536f64 十回合原生事件全页可读：1次真实抓袋、入炉、稳定放置、关门且终态袋仍在；3次提前启动。场景301 抓持3234、入炉3796、松爪3864、稳定3894、关门4592。已存在操作成功反例，不支持仅凭终态进度判断。',
      '2026-12-21 · A5 最终回传纠正：四个20K权重各30有效回合，共120；T012阶段均值1.43、开门11、开门后实际持袋1、入炉0；T001为1.50/9/1/0；T002为2.03/14/7/2、严格有序持袋5；T003为2.07/14/5/3、稳定放置3、炉内关门2。T003的终态事件集中于场景301；逐回合seed字段缺失，不能称严格种子配对或因果比较。MCP完整流程的held事件字段与#80实际持袋汇总口径不同，分开标记。以#76最终回传和#80为准，旧70/40回合显示是历史状态。',
      '2026-12-21 · Issue #80 四路新模型独立研究与交叉评审：逐pair hinge只保留为条件性单变量训练消融；真实进展驱动恢复机制更贴近接触问题，但当前在线门进展、真实握持及夹爪执行能力未验收，短退/重对准与重抓必须拆开。未授权、未启动训练/推理/评估；不重复#77诊断工程。精确T002运行日志记录C_mean/Cact_mean等聚合量，不含可直接判定rho>1覆盖及阶段富集的逐pair统计；若现存登记产物也没有这些字段，不重跑旧诊断，未来候选只能把该统计放在获批训练的既有预更新校准阶段并设停机门槛。恢复仅在在线信号与执行接口通过门槛后进入独立方案。',
      'hinge候选只替换rho目标为逐pair [rho−1]+ 后按原有效样本协议平均；保持one-pair采样、数据、初始化、H=K=8、dt=1/30、Tr=8/30及其余T002配方。target_ratio保持10%，用相同校准批次和规则重标定系数并记录梯度覆盖，避免把损失形状与梯度剂量混为一项。阶段tail/CVaR暂缓，除非有不泄漏未来结果的阶段标签及简单hinge证据。',
      '门恢复后续候选先限定为：在线可用信号确认已接触且门进展停滞时，只做一次有界短退/重对准；暂不加入重抓。离线仿真真值仅作评价标签，不能送入控制。若门峰低于3°的主要样本在接触前失败、观测不可靠或动作不能改变最终下发命令，则停止该分支并转向对准/发起问题。'
    ],
    nodes:[
      {id:'goal',title:['完整任务如何持续推进？','按最早失败机制选单变量'],x:174,y:6,w:332,h:54,tone:'main',detail:'A5四个20K权重各30有效回合（120总计）：T002有序阶段均值2.03、开门14/30、开门后实际持袋7/30、入炉2/30、稳定放置与炉内关门0/30；T003为2.07、14/30、5/30、3/30、稳定放置3/30且关门2/30。场景重复但逐回合seed字段缺失；不把版本差异作因果结论。'},
      {id:'door',title:['开门 · T002优先瓶颈','16 / 30 门峰低于 3°'],x:6,y:91,w:214,h:55,tone:'pending',detail:'T002门峰<3°为16/30，开门事件14/30。门未动不能区分未接触、未对准、未发起、执行停滞或接触后无效；不重复#77诊断工程，也不把未知当失败。若以后验证恢复，只在在线确认已接触且门进展停滞时做一次有界短退/重对准；不与重抓捆绑。'},
      {id:'load',title:['持袋 · 暂缓重力补偿','夹指开度影响显示'],x:233,y:91,w:214,h:55,tone:'neutral',detail:'历史 Train002 场景 303 的 104 个持袋采样，使用相同实测夹指开度后，双指中心偏差中位数从 15.693 降至 0.132 mm。该值无法量化真实竖直下垂。三档负载的持稳腕高无单调下降。'},
      {id:'contact',title:['接触与释放 · 分开验证','恢复观测与夹爪接口未验收'],x:460,y:91,w:214,h:55,tone:'pending',detail:'A5中T002实际持袋7/30、严格有序持袋5/30、入炉2/30、稳定放置和炉内关门0/30。阶段统计不足以定位接触/夹爪因果。离线真值只作评价；在线门进展、真实握持和最终夹爪命令尚未验收，因此暂不实现接触保持或重抓。若以后做短退/重对准，必须和重抓分开成独立对照。'},
      {id:'evaluation',title:['A5 · 120 回合已完成','四权重各 30 · seed 未记录'],x:174,y:177,w:332,h:56,tone:'pending',detail:'A5正式有效回合为四模型各30、共120；评估工程冒烟及启动失败不入分母。场景按三轮冻结执行规格核对，但逐回合seed字段未填，故可报告版本分布和场景身份，不能宣称严格seed配对。下方从全部登记批次聚合读取完整流程；未知事件保持未知。流程held事件标记与#80的实际持袋计数不是同一口径。'},
      {id:'keep',title:['推进改善且操作稳定','保留较优配方'],x:6,y:266,w:214,h:58,tone:'good',detail:'若配对后有序阶段改善，开门、抓持与稳定放置未明显退化，保留较优配方。按场景报告差值和不确定性，证据不足时不选赢家。'},
      {id:'improve',title:['超限惩罚已停','T005 · 低权重对照'],x:233,y:266,w:214,h:58,tone:'pending',detail:'T004 在首次更新前校准，256 个有效样本中 0 个超限，8 个微批均无速度梯度。仅说明这批样本不支持该惩罚。T005 沿用 T002 的连续代价，标定比例从 10% 降至 5%，与位置 FK 及 T002 比较。异常恢复留作备选。'},
      {id:'pause',title:['训练与评估止损','10 回合筛查 → 条件扩至 30'],x:460,y:266,w:214,h:58,tone:'neutral',detail:'若获批：候选与现有T002按场景/初态/协议做10回合方向筛查；A5没有逐回合seed，不能自动称配对。预注册主要指标为Task40有序阶段深度，门峰<3°/开门为机制指标，实际持袋/严格有序持袋/入炉/稳定放置/关门及越限、受阻、振荡均保留。10回合只有方向改善且关键操作无退化才扩至最多30；若rho代理下降但阶段深度和门进展不变、持袋或下游退化、梯度不稳/无效样本多，立即停。30回合只做筛查，不作小差异确认。'}
    ],
    // Explicit batch IDs and checkpoint hashes. Never substitute a latest historical or stage run.
    evidence:[
      {name:'V0.0 Train012 · A5 30回合',batches:[{id:'b16c3c658304',valid:10},{id:'67bd455453ef',valid:10},{id:'a9f1afeec900',valid:10}],sha:'b51351fcfb0f247407dc63be9d8b3c94d20e35924a16d0f3c5b8f4ef6b5fac4a'},
      {name:'V0.2 Train001 · A5 30回合',batches:[{id:'94096e5c6c68',valid:10},{id:'adaa41ed41bf',valid:10},{id:'38e83359d07e',valid:4},{id:'66326b5675d0',valid:6}],sha:'7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6'},
      {name:'V0.4 Train002 · A5 30回合',batches:[{id:'5b2a7f2365d3',valid:10},{id:'6d3fe69f445b',valid:10},{id:'294269cf7f15',valid:10}],sha:'82d2ddc23d8da2e085100fc58dbd6c69b1726f73e6db66cd913da98153c20684'},
      {name:'V0.4 Train003 · A5 30回合',batches:[{id:'d98347536f64',valid:10},{id:'0fe75137908e',valid:10},{id:'dd6d3c702ece',valid:10}],sha:'b43523b3af6b47c4548f4b410af2587e68c620c796f93b44536e0daf9f4e12e7'}
    ]
  };
  let decisionPane=null, decisionRead=null;
  const flowOrder=['near_microwave','open','near_countertop','held','inside','stable_inside','closed_inside','ready_start','cooked'];
  function decisionDepth(row){
    const flow=row?.flow;
    if(flow?.schema!=='task40-full-flow-v1'||!Array.isArray(flow.ordered)||!flow.events||
      !Object.values(flow.events).some(e=>['observed','not_observed'].includes(e?.status))||flow.ordered.length>flowOrder.length)return null;
    let previous=-1;
    for(let i=0;i<flow.ordered.length;i++){
      const e=flow.ordered[i];
      if(e.id!==flowOrder[i]||!Number.isInteger(e.tick)||!Number.isInteger(e.after_tick)||e.tick<=previous||e.after_tick<previous||e.after_tick>=e.tick)return null;
      previous=e.tick;
    }
    return flow.ordered.length;
  }
  async function readDecisionFlowBatch(ref,batch,signal){
    const jobData=await json('/api/launch/jobs?'+new URLSearchParams({benchmark:'b1k2026',job_id:batch.id}),{signal});
    const rows=(jobData.jobs||[]).filter(j=>j.id===batch.id);
    if(rows.length!==1)throw new Error('评估登记不可核对');
    const j=rows[0],sha=j.checkpoint_sha256||j.policy_identity?.checkpoint_sha256||j.configuration?.policy_identity?.checkpoint_sha256;
    if(sha!==ref.sha||j.task_id!=='make_microwave_popcorn'||j.stage_protocol==='diagnostic-stage-v1'||
      j.metrics?.protocol==='diagnostic-stage-v1'||j.stage_summary?.protocol==='diagnostic-stage-v1'||
      j.evaluation_stage_ids?.length||j.evaluation_condition||j.engineering_smoke)throw new Error('身份或完整任务协议待核验');
    const n=j.metrics?.episodes_valid??j.valid_episodes, state=j.state||j.status;
    const done=['complete','completed'].includes(state);
    if(!done||n!==batch.valid)return {status:done?'有效回合不足':state==='failed'?'评估失败':state==='running'?'评估中':'待完成',n:Number.isInteger(n)?n:null};
    let offset=0,total=null,revision=null,all=[];
    do{
      const d=await json('/api/task40-flow?'+new URLSearchParams({run:'b1k2026/'+batch.id,offset:String(offset)}),{signal});
      if(d.schema!=='task40-full-flow-v1'||d.offset!==offset||!Number.isInteger(d.total)||d.total<0||d.total>1000||!Array.isArray(d.rows)||(total!==null&&d.total!==total))throw new Error('完整流程返回格式异常');
      if(d.research_matrix?.version!=='task40-research-matrix-v2'||!d.revision||(revision!==null&&revision!==d.revision))throw new Error('评估口径或批次版本变化，请刷新');
      revision=d.revision;total=d.total;all.push(...d.rows);
      if(d.next_offset==null)break;
      if(!Number.isInteger(d.next_offset)||d.next_offset<=offset||d.next_offset!==offset+d.rows.length||d.next_offset>=total)throw new Error('完整流程分页异常');
      offset=d.next_offset;
    }while(true);
    if(all.length!==total||all.some(r=>typeof r.key!=='string'||!r.key)||new Set(all.map(r=>r.key)).size!==all.length)throw new Error('回合记录不完整或重复');
    const valid=all.filter(r=>r.valid===true),depths=valid.map(decisionDepth).filter(x=>x!==null);
    if(valid.length!==n)throw new Error('有效回合分母不一致');
    // Action events can occur out of order. Keep unknown observations out of the known denominator.
    const events={};
    for(const id of ['open','held','stable_inside','placement_lost','inside_terminal']){
      const states=valid.map(r=>r.flow?.events?.[id]?.status);
      const known=states.filter(x=>x==='observed'||x==='not_observed').length;
      events[id]={observed:states.filter(x=>x==='observed').length,known,unknown:n-known};
    }
    return {status:depths.length===n?'complete':'阶段证据不齐',n,covered:depths.length,
      depthSum:depths.reduce((a,b)=>a+b,0),events};
  }
  function formatEvent(event){
    return !event?.known?'—':event.observed+'/'+event.known+(event.unknown?'（未知 '+event.unknown+'）':'');
  }
  async function readDecisionFlow(ref,signal){
    const batches=await Promise.all(ref.batches.map(batch=>readDecisionFlowBatch(ref,batch,signal)));
    const n=batches.reduce((sum,b)=>sum+(b.n||0),0),covered=batches.reduce((sum,b)=>sum+(b.covered||0),0);
    const events={};
    for(const id of ['open','held','stable_inside','placement_lost','inside_terminal'])
      events[id]=batches.reduce((sum,b)=>({observed:sum.observed+(b.events?.[id]?.observed||0),known:sum.known+(b.events?.[id]?.known||0),unknown:sum.unknown+(b.events?.[id]?.unknown||0)}),{observed:0,known:0,unknown:0});
    return {status:batches.every(b=>b.status==='complete')&&covered===n?'complete':'批次/阶段证据待核验',n,covered,
      mean:covered?batches.reduce((sum,b)=>sum+(b.depthSum||0),0)/covered:null,
      open:formatEvent(events.open),grasp:formatEvent(events.held),stable:formatEvent(events.stable_inside),
      lost:formatEvent(events.placement_lost),terminal:formatEvent(events.inside_terminal)};
  }
  function renderDecisionTree(target){
    if(scope?.paper_id!==researchDecisionTree.paperId)return;
    if(decisionPane){target.append(decisionPane);return;}
    const panel=element('section',undefined,'ppr-decision-tree');
    decisionPane=panel;
    const top=element('div',undefined,'ppr-tree-top');
    top.append(element('h3','科研决策树'));
    const reload=button('刷新评估',()=>loadEvidence());
    top.append(reload);panel.append(top);
    panel.append(element('p','论文一 · 12 月 28 日定方法，1 月 17 日交初稿，1 月 31 日争取投稿。现在就写，先验证全身动作能否推进更多阶段，同时保住抓取精度。','ppr-tree-detail'));
    const deadline=element('details');
    deadline.append(element('summary','论文写作与研究计划 · 两个科学问题、实验去留和投稿排期'));
    for(const [title,items] of [
      ["论文一 · 读完本轮结果，先决定论文能主张什么",["核心问题是机器人已经对准把手后，能否调整全身构型，让下一段拉门更容易，同时保住当前操作。正文第 III 节定义速度需求，第 IV 节给出局部投影，第 V 节分别检验对准、沿弧跟踪和任务推进。异常恢复只作备选，不再叠加记忆、触觉或新损失。","先看第 V 节 A 的配对表。20K 抓袋 T001 / T002 为 9 / 6 次，开门为 7 / 1 次，每组 10 回合。抓袋评估 c5169bbbcf96 / 23d7e94f94f4，开门 62aa0d14b68d / ea6832928154。完整任务 0f40fd634783 / 0ed4b83b7b02 另计。核对 301–310 的实际初态与种子后才能作严格配对，缺证据时只列描述统计。","10K 仅回答差距出现的时间，20K 才是预定主比较。T005 将 T002 连续速度项的目标梯度比例从 10% 减到 5%。这两个版本都没有使用 PACE。若减权已能保住精度与阶段推进，优先保留简单方案，投影还需展示独立增益。若仍退化，先查接近、闭爪、接触后三段，不能从专项输赢推断梯度冲突。"]],
      ["本轮之后 · 两个问题各用一张图做决定",["图一回答“手能不能留在原处”。复用相同动作块，比较直接加权、减权和投影。横轴为实际速度代价降幅，纵轴为重新解码后双手最大位置偏移，另列相对示教误差。只在共同降幅上比较，报告零方向、不可行和触界数。若投影只靠缩小更新获益，或网络更新后优势消失，删除对策略精度的保证。","图二回答“这份余量以后用得上吗”。先找同门角、同手位姿、同夹持但全身构型不同的起点。执行前分别用首步和整段速度排序；固定控制器、弧线、速度和预算，量到首次失抓或跟踪超差为止的弧长。起点匹配公差和失败判据在看结果前固定，另留一组起点复核。","重点看两种排序相反的样本。若整段排序在留出起点无法更好地预测弧长，只保留瞬时可行性结论。若弧长变长但抓袋下降，保留运动学观察，撤回兼顾精度与推进的主张。若找不到合格构型对，写明缺证据，不把不同初态当作构型效应。"]],
      ["写作顺序 · 先固定论点，再填入结果",["摘要与引言从同一把手的两种站姿切入。相关工作分别说明全身动作学习如何监督手位、冗余控制如何分配自由度、方向能力指标能解释多远。方法部分保留局部假设与失效条件，区分平均代价和最难方向。","结果依次放专项配对表、两张机理图、完整任务逐场景阶段表。标明每张表用的权重与起点，实际持袋和严格有序持袋分列。举一个指标改善但操作失败的反例，解释接触与控制器的限制。摘要和结论最后依据留出结果改写。","讨论时先决定是否有足够证据继续投影，再决定前瞻能否作为主要贡献。先做已有输出能回答的比较，新增训练或扩样另行决定。以下排期是目标，不要求为凑篇幅扩平台。"]],
      ['下一步与止损 · 沿用 #80',[
        'T004 超限信号校准未过，停止此方案。T005 只验证降低连续速度项权重能否保住精度和推进能力，不引入异常恢复。',
        '先比 10 对相同场景、初态和种子的完整任务。门峰达到 3° 的回合未多出至少 2 次且平均有序阶段未提高，就停。实际或严格有序持袋任一少 2 次及以上，或新增碰撞、受阻、振荡、越限、错误推进，也停。门动了不等于开门成功。',
        '初筛通过才扩至总计 30 对。只改善速度指标、持袋或后续操作退化就淘汰。开门改善不能抵消专项抓袋退步。结果不清楚时标为未证实，停止调参。短退重对准另立对照，先确认在线接触、门进展和夹爪执行可信。'
      ]],
      ['什么时候可以锁定方法、专心写结果',[
        '看 Task40 完整任务平均有序阶段。与 T002 同条件比较，在未用于选方法的起点复核，逐场景报告差值、95% 置信区间和未知数。30 对只作筛查。收益集中在单一场景或区间仍容许明显退化时，收窄结论，不宣称稳定提升。',
        '同时检查开门、实际持袋、严格有序持袋、入炉与放置，另列专项抓袋和运动异常。抓袋不退步要与位置 FK 对照验证。小样本没有明显差异，不能证明等效。',
        '保留原始模型、仅位置 FK、T002 和候选的消融，再选一个最相关的可复现方法做公平对照。核对官方 Q 与九阶段的差别，分表报告。榜单只作背景。跨策略或真机结论只写实际验证范围。',
        '只修会改变结论的问题。例如新增卡滞、越限、错误抓持判定、种子错配。两组都出现且不影响对照的记忆错误、偶发阻塞照常计入，列入局限。若它们遮住方法效果，结论记为证据不足。'
      ]],
      ['投稿倒排 · 2026 年 12 月至 2027 年 1 月',[
        '12 月 22–28 日｜写引言、相关工作与方法，核对评价口径，并行准备真机。28 日决定保留或停止候选。',
        '12 月 29 日–1 月 7 日｜核心消融、相关方法对照和主要图表，目标覆盖 2–3 个任务。',
        '1 月 8–17 日｜验证另一策略及真机抓取、开门，整理失败案例，17 日交完整初稿。',
        '1 月 18–31 日｜导师审阅，只补影响结论的实验，完成英文稿、视频与附录，争取 31 日投稿。记忆、触觉扩展和平台重构留待后续。'
      ]]
    ]){
      const steps=element('ul');
      for(const item of items)steps.append(element('li',item));
      deadline.append(element('strong',title),steps);
    }
    panel.append(deadline);
    const ns='http://www.w3.org/2000/svg';
    const svgEl=(tag,attrs={})=>{const el=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))el.setAttribute(k,String(v));return el;};
    const graphic=svgEl('svg',{viewBox:'0 0 680 330',role:'group','aria-label':'科学问题、方法候选、完整任务及下一步研究决策'});
    const wrap=element('div',undefined,'ppr-tree-wrap');wrap.append(graphic);panel.append(wrap);
    const line=svgEl('path',{d:'M340 60 V74 H113 V91 M340 74 V91 M340 74 H567 V91 M113 146 V160 H340 V177 M340 146 V160 M567 146 V160 H340 M340 233 V250 H113 V266 M340 250 V266 M340 250 H567 V266',fill:'none',stroke:'currentColor','stroke-width':1.4,class:'ppr-tree-line'});
    graphic.append(line);
    const detail=element('p',researchDecisionTree.nodes[4].detail,'ppr-tree-detail');
    const selected=new Map();
    function select(node){
      detail.textContent=node.detail;
      for(const [id,g] of selected)g.setAttribute('aria-pressed',String(id===node.id));
    }
    for(const n of researchDecisionTree.nodes){
      const g=svgEl('g',{role:'button',tabindex:'0','aria-label':n.title.join('，'),'aria-pressed':String(n.id==='evaluation'),class:'ppr-tree-node ppr-tree-'+n.tone});
      g.append(svgEl('rect',{x:n.x,y:n.y,width:n.w,height:n.h,rx:7}));
      n.title.forEach((t,i)=>{const l=svgEl('text',{x:n.x+n.w/2,y:n.y+20+i*19,'text-anchor':'middle',class:i?'ppr-tree-sub':'ppr-tree-label'});l.textContent=t;g.append(l);});
      const pick=()=>select(n);
      g.addEventListener('click',pick);
      g.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();pick();}});
      selected.set(n.id,g);graphic.append(g);
    }
    panel.append(detail);
    const stats=element('div',undefined,'ppr-tree-evidence'),note=live('正在读取四组完整任务评估…');
    panel.append(note,stats);
    const history=element('details');history.append(element('summary','决策依据与历史记录'));
    const list=element('ul');researchDecisionTree.history.forEach(t=>list.append(element('li',t)));history.append(list);
    const issue=element('a','查看 Issue #80 方法研究');
    issue.href='https://github.com/goudan009/memory_vla/issues/80';issue.target='_blank';issue.rel='noopener noreferrer';
    const priorIssue=element('a','Issue #77 既有操作诊断');
    priorIssue.href='https://github.com/goudan009/memory_vla/issues/77';priorIssue.target='_blank';priorIssue.rel='noopener noreferrer';
    history.append(issue,priorIssue);panel.append(history);
    target.append(panel);
    async function loadEvidence(){
      if(decisionRead)return;
      const controller=new AbortController();decisionRead=controller;reload.disabled=true;
      note.textContent='正在读取四组历史完整任务…';stats.replaceChildren();
      let timeout=setTimeout(()=>controller.abort(),90000);
      try{
        const results=await Promise.all(researchDecisionTree.evidence.map(async ref=>{
          try{return {ref,...await readDecisionFlow(ref,controller.signal)};}
          catch(e){return {ref,status:'数据待核验',error:e.message};}
        }));
        if(controller.signal.aborted||decisionPane!==panel){if(decisionPane===panel)note.textContent='读取超时，请刷新评估。';return;}
        for(const r of results){
          const row=element('div',undefined,'ppr-tree-eval');
          const a=element('a',r.ref.name);a.href='/?'+new URLSearchParams({page:'results',benchmark:'b1k2026',lineage_target:JSON.stringify({type:'eval',benchmark:'b1k2026',run:r.ref.batches[0].id})});a.target='_blank';a.rel='noopener noreferrer';
          a.title='A5评估批次：'+r.ref.batches.map(b=>b.id).join('、');
          const progress=r.mean==null?'—':r.mean.toFixed(2)+'/9';
          row.append(a,element('span',r.status+(r.n!=null?' · '+(r.covered??r.n)+'/'+r.n:'')),element('strong',progress));
          if(r.error)row.title=r.error;
          if(r.covered!=null)row.append(element('small','流程事件 · 开门 '+r.open+' · 持袋标记 '+r.grasp+' · 稳定放置 '+r.stable+' · 放置丢失 '+r.lost+' · 终态在炉内 '+r.terminal));
          stats.append(row);
        }
        const complete=results.filter(r=>r.covered===30&&r.n===30&&r.status==='complete').length;
        note.textContent=complete===4?'A5四个模型各30回合（120总计）· 有序均值为保守下界，流程事件按已知回合统计；逐回合seed未记录，不声称种子配对。':'A5完整30回合可读 '+complete+'/4 个模型。批次身份或阶段证据未核实的内容不参与比较。';
      }finally{
        clearTimeout(timeout);if(decisionRead===controller)decisionRead=null;reload.disabled=false;
      }
    }
    void loadEvidence();
  }

  function dailyRoadmap() {
    if (dailyPanel) return dailyPanel;
    const panel=element('section', undefined, 'ppr-roadmap');
    const content=element('div'), identity=scope;
    panel.append(element('h3','每日研究路线'),content);
    dailyPanel=panel;
    async function start() {
      try {
        const {mount}=await import('/paper_daily_roadmap.mjs?ui=4');
        if(dailyPanel===panel && scope===identity) await mount(content,identity,json);
      } catch {
        if(dailyPanel===panel) content.replaceChildren(live('暂时无法打开每日路线。'),button('重试',start));
      }
    }
    void start();
    return panel;
  }

  function render(focusPlan) {
    reducerPending=false;
    host.replaceChildren();
    if (model.can_review) host.append(dailyRoadmap());
    const hasTree=scope.paper_id===researchDecisionTree.paperId && !scope.paper_revision.startsWith('draft:');
    if (!model.plans.length && !hasTree) {
      if (!model.can_review) host.append(live('暂无公开研究计划。'));
      return;
    }
    const approvals=element('details',undefined,'ppr-approvals');
    approvals.open=approvalsOpen;
    const drawTree=()=>{
      if(approvals.isConnected) {
        approvalsOpen=approvals.open;
        if(approvalsOpen && hasTree) renderDecisionTree(treeHost);
      }
    };
    const treeHost=element('div');
    approvals.append(element('summary','冻结稿实验方案审批'),treeHost);
    host.append(approvals);
    approvals.ontoggle=drawTree;
    drawTree();
    const rows=filteredPlans();
    if (chapter && model.plans.length) {
      const filters=element('div',undefined,'ppr-filters');
      filters.setAttribute('role','group'); filters.setAttribute('aria-label','计划范围');
      const section=button('本节',()=>chooseScope(false)), all=button('全部',()=>chooseScope(true));
      section.setAttribute('aria-pressed',String(!allPlans));all.setAttribute('aria-pressed',String(allPlans));
      filters.append(section,all);
      approvals.append(filters);
      if (!allPlans && chapter.section) approvals.append(element('p',chapter.section,'ppr-section'));
    }
    const pending=model.can_review ? rows.filter(x=>x.status==='pending').length : null;
    if (!model.plans.length) return;
    if (!rows.length) {
      const empty=element('div',undefined,'ppr-empty');
      empty.append(element('p','本节暂无关联计划。','ppr-lead'),button('查看全部计划',()=>chooseScope(true)));
      approvals.append(empty);
      return;
    }
    const prefix=chapter && !allPlans ? '本节' : '';
    const count=prefix+'共 '+rows.length+' 项';
    approvals.append(element('p',model.can_review ? count+'，'+pending+' 项待审批。批准不启动实验。' :
      count+'研究计划。','ppr-lead'));
    if (!model.can_review) approvals.append(live('这里只能查看计划，不能查看或修改审批记录。'));
    for (const p of rows) {
      const item=element('article',undefined,'ppr-card'); item.dataset.planId=p.plan_id;
      const header=element('div',undefined,'ppr-top');
      const title=element('h3',p.title); title.tabIndex=-1;
      const status=model.can_review ? p.status : 'private';
      header.append(title,element('span',labels[status]||'未知','ppr-state ppr-'+status));
      item.append(header);
      const topActions=element('div',undefined,'ppr-actions ppr-index');
      topActions.append(button('定位原文',()=>window.dispatchEvent(new CustomEvent('paper:plan-claim',
        {detail:{...scope,claim_id:p.claim_id}})),'ppr-link'));
      const body=element('div',undefined,'ppr-body');
      body.id='ppr-body-'+p.plan_id;
      const more=button('看方案',()=>{
        if (active) {active.focus();return;}
        const show=body.hidden;
        if (show) expanded.add(p.plan_id); else expanded.delete(p.plan_id);
        display(show);
      });
      const display=show=>{
        body.hidden=!show;
        more.textContent=show?'收起方案':'看方案';
        more.setAttribute('aria-expanded',String(show));
      };
      more.setAttribute('aria-controls',body.id);
      display(expanded.has(p.plan_id));
      topActions.append(more);
      item.append(topActions);
      if (Object.hasOwn(claimText,p.claim_id)) body.append(field('对应正文',claimText[p.claim_id]));
      body.append(field('怎么验证',p.proposal),field('怎样算通过',p.acceptance));
      if (p.prerequisites.length) body.append(field('先做什么',p.prerequisites.join('；')));
      const history=model.can_review ? p.history : [];
      const note=history[0]?.reason;
      if (status==='needs_revision' && note) body.append(field('修改要求',note));
      if (model.can_review) {
        const actions=element('div',undefined,'ppr-actions');
        if (status!=='approved') actions.append(button('批准方案',evt=>confirmPlan(p,'approved',body,evt.currentTarget)));
        if (status!=='needs_revision') actions.append(button('退回修改',evt=>confirmPlan(p,'needs_revision',body,evt.currentTarget)));
        if (status!=='pending') actions.append(button('恢复待审批',evt=>confirmPlan(p,'pending',body,evt.currentTarget)));
        body.append(actions);
      }
      if (history.length) {
        const details=element('details'); details.append(element('summary','最近审批记录'));
        const list=element('ol');
        for(const h of history) {
          const time=new Date(h.at); const at=Number.isNaN(time.valueOf()) ? '' : time.toLocaleString();
          list.append(element('li',[at,labels[h.decision],h.reason].filter(Boolean).join(' · ')));
        }
        details.append(list);body.append(details);
      }
      item.append(body);
      approvals.append(item);
      if (focusPlan===p.plan_id) title.focus();
    }
  }
  function confirmPlan(p, decision, card, trigger) {
    if (active) { active.focus(); return; }
    const mine=gen, identity=scope;
    const text={approved:'批准这项方案',needs_revision:'退回这项方案',pending:'恢复为待审批'}[decision];
    const panel=element('div',undefined,'ppr-confirm');
    panel.tabIndex=-1; panel.setAttribute('role','group'); panel.setAttribute('aria-label',text);
    panel.append(element('strong',text+'？'),element('p','《'+p.title+'》。本次只记录工作台审批意见，不会排队、训练或评估。'));
    let reason=null;
    if(decision==='needs_revision') {
      const l=element('label','修改要求（必填，最多 400 字）');
      reason=element('textarea'); reason.maxLength=400; reason.rows=3; l.append(reason); panel.append(l);
    }
    const controls=element('div',undefined,'ppr-actions');
    const cancel=button('取消',()=>{
      active=null;panel.remove();
      if (reducerPending) {render(p.plan_id);return;}
      trigger.focus();
    });
    const error=live(''); const ok=button('确认'+({approved:'批准',needs_revision:'退回',pending:'恢复'}[decision]),async()=>{
      if (mine!==gen || (reason && !reason.value.trim())) {
        if (reason) {error.textContent='请先填写要修改的地方。';reason.focus();} return;
      }
      ok.disabled=true; cancel.disabled=true; if(reason)reason.disabled=true;
      try {
        const r=await json(api+'/decision',{method:'POST',headers:{'Content-Type':'application/json',
          'X-MemoryVLA-Paper-Intent':'review-plan'},body:JSON.stringify({...identity,plan_id:p.plan_id,
            fingerprint:p.fingerprint,expected_version:p.version,decision,reason:reason?.value.trim()||'',confirmed:true})});
        if(mine!==gen)return;
        if(!same(r,identity)||r.plan?.fingerprint!==p.fingerprint||r.plan?.status!==decision||r.plan.version!==p.version+1)
          throw new Error('返回记录与当前计划不一致。');
        model.plans=model.plans.map(row=>row.plan_id===p.plan_id?r.plan:row);
        active=null;render(p.plan_id);host.prepend(live('已记录：'+labels[decision]+'。未启动实验。'));
      } catch(e) {
        if(mine!==gen)return;
        error.textContent=(e.message||'未收到确认。')+' 请先重新读取审批状态。';
        controls.replaceChildren(button('重新读取',()=>open(identity,{force:true})));controls.firstElementChild.focus();
      }
    },'ppr-primary');
    controls.append(cancel,ok);panel.append(controls,error);card.append(panel);
    active=panel;(reason||cancel).focus();
  }
  window.PaperPlanReview=Object.freeze({open,clear,setChapter});
})();
