/* Private Workbench proposal review, never job submission. Uses text nodes for all manuscript data. */
(() => {
  'use strict';
  const api = '/api/paper-plan-review';
  const keys = ['paper_id','revision_id','paper_revision','manuscript_sha256'];
  const labels = {pending:'待审批',approved:'已批准',needs_revision:'需修改',private:'审批记录不可见'};
  const claimId = /^[A-Za-z0-9_-]{1,128}$/;
  const expanded = new Set();
  let gen = 0, scope, host, model, reading, active, claimText={};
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
    const restore=force && sameScope ? [allPlans,[...expanded]] : null;
    reset({keepChapter:true});
    if (restore) {
      allPlans=restore[0];
      restore[1].forEach(id=>expanded.add(id));
    }
    host=document.getElementById('paper-plan-review');
    if (!host) return;
    if (!data || !keys.every(k=>typeof data[k]==='string' && data[k])) {
      host.append(live('当前稿件身份未核验，不能审批。')); return;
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
      '下一步只选最早失败操作的证据核验：优先区分未对准/未发起、已下发但跟踪停滞、实握后无效果。缺真实对象参考、同一执行步预测与最后控制设定值时保持未知；不新增 Loss。当前证据不足以选唯一训练方法，等待 A5 多批有效诊断再决定。'
    ],
    nodes:[
      {id:'goal',title:['完整任务如何持续推进？','先找最早中断的操作'],x:174,y:6,w:332,h:54,tone:'main',detail:'四批共 40 回合，24 回合门角峰值不足 3°，16 回合门曾打开，6 回合抓袋，1 回合入炉，完整成功 0。事件可以跳序。先查开门，再查持袋接触和释放。'},
      {id:'door',title:['开门 · 优先','24 / 40 门几乎没动'],x:6,y:91,w:214,h:55,tone:'pending',detail:'24 回合中，8 回合提前启动，4 回合记录到实际越限或跟踪停滞，另 12 回合两类均未检出。按首次尝试复查把手对齐、接触与重试。回合内共现不能证明卡住导致失败。'},
      {id:'load',title:['持袋 · 暂缓重力补偿','夹指开度影响显示'],x:233,y:91,w:214,h:55,tone:'neutral',detail:'历史 Train002 场景 303 的 104 个持袋采样，使用相同实测夹指开度后，双指中心偏差中位数从 15.693 降至 0.132 mm。该值无法量化真实竖直下垂。三档负载的持稳腕高无单调下降。'},
      {id:'contact',title:['接触与释放 · 待验证','查首次接触后的偏离'],x:460,y:91,w:214,h:55,tone:'pending',detail:'先用连续原动作与插入保持的回放对照，核对是否能复现专家放袋。再跨不同起点对齐首次外部接触、腕部与袋子轨迹、松爪、留置和关门。先排除回放过渡影响。'},
      {id:'evaluation',title:['A5 · 70 回合已完成','诊断详情待完整读回'],x:174,y:177,w:332,h:56,tone:'pending',detail:'下方为历史固定四批，A5 新登记七批已完成70有效回合。详情接口超时的回合保留未知，不能填失败或合并成同协议配对；先保护运行评估。下一步先完成同源操作诊断再选方法。'},
      {id:'keep',title:['推进改善且操作稳定','保留较优配方'],x:6,y:266,w:214,h:58,tone:'good',detail:'若配对后有序阶段改善，开门、抓持与稳定放置未明显退化，保留较优配方。按场景报告差值和不确定性，证据不足时不选赢家。'},
      {id:'improve',title:['开门仍是首要瓶颈','按失败类型选方法'],x:233,y:266,w:214,h:58,tone:'pending',detail:'P0：用已有评估识别最早失败操作，先核同一步目标、下发、反馈、实际抓持和物理结果。若多数未对准，才选对准纠偏；若明确受阻且未恢复，才选固定权重短退重对准；若真实阶段完成前跳转，才选完成检测。暂不训练。'},
      {id:'pause',title:['持袋后反复丢失','验证接触与松爪时机'],x:460,y:266,w:214,h:58,tone:'neutral',detail:'若开门通过且多场景复现入炉后丢失，固定策略单独对照释放时机。比较松爪后稳定留置、关门时在炉内与终态留置。缺少可信增益时暂停新增裕度损失。'}
    ],
    // Explicit batch IDs and checkpoint hashes. Never substitute a latest historical or stage run.
    evidence:[
      {name:'V0.0 Train012 · 20K',id:'ec168d65ad9f',sha:'b51351fcfb0f247407dc63be9d8b3c94d20e35924a16d0f3c5b8f4ef6b5fac4a'},
      {name:'V0.2 Train001 · 20K',id:'af8d9ad4d78f',sha:'7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6'},
      {name:'V0.4 Train002 · 20K',id:'5493ba11dccf',sha:'82d2ddc23d8da2e085100fc58dbd6c69b1726f73e6db66cd913da98153c20684'},
      {name:'V0.4 Train003 · 20K',id:'eceab59b1ee5',sha:'b43523b3af6b47c4548f4b410af2587e68c620c796f93b44536e0daf9f4e12e7'}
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
  async function readDecisionFlow(ref,signal){
    const jobData=await json('/api/launch/jobs?'+new URLSearchParams({benchmark:'b1k2026',job_id:ref.id}),{signal});
    const rows=(jobData.jobs||[]).filter(j=>j.id===ref.id);
    if(rows.length!==1)throw new Error('评估登记不可核对');
    const j=rows[0],sha=j.checkpoint_sha256||j.policy_identity?.checkpoint_sha256||j.configuration?.policy_identity?.checkpoint_sha256;
    if(sha!==ref.sha||j.task_id!=='make_microwave_popcorn'||j.stage_protocol==='diagnostic-stage-v1'||
      j.metrics?.protocol==='diagnostic-stage-v1'||j.stage_summary?.protocol==='diagnostic-stage-v1'||
      j.evaluation_stage_ids?.length||j.evaluation_condition||j.engineering_smoke)throw new Error('身份或完整任务协议待核验');
    const n=j.metrics?.episodes_valid??j.valid_episodes, state=j.state||j.status;
    const done=['complete','completed'].includes(state);
    if(!done||n!==10)return {status:done?'有效回合不足':state==='failed'?'评估失败':state==='running'?'评估中':'待完成',n:Number.isInteger(n)?n:null};
    let offset=0,total=null,revision=null,all=[];
    do{
      const d=await json('/api/task40-flow?'+new URLSearchParams({run:'b1k2026/'+ref.id,offset:String(offset)}),{signal});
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
    const event=id=>{
      const states=valid.map(r=>r.flow?.events?.[id]?.status);
      const known=states.filter(x=>x==='observed'||x==='not_observed').length;
      return (known?states.filter(x=>x==='observed').length+'/'+known:'—')+(known<n?'（未知 '+(n-known)+'）':'');
    };
    return {status:depths.length===n?'有序阶段均值':'阶段证据不齐',n,covered:depths.length,
      mean:depths.length?depths.reduce((a,b)=>a+b,0)/depths.length:null,
      open:event('open'),grasp:event('held'),stable:event('stable_inside'),lost:event('placement_lost'),terminal:event('inside_terminal')};
  }
  function renderDecisionTree(){
    if(scope?.paper_id!==researchDecisionTree.paperId)return;
    if(decisionPane){host.append(decisionPane);return;}
    const panel=element('section',undefined,'ppr-decision-tree');
    decisionPane=panel;
    const top=element('div',undefined,'ppr-tree-top');
    top.append(element('h3','科研决策树'));
    const reload=button('刷新评估',()=>loadEvidence());
    top.append(reload);panel.append(top);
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
    const issue=element('a','查看 Issue #77 的操作诊断证据与决策');
    issue.href='https://github.com/goudan009/memory_vla/issues/77';issue.target='_blank';issue.rel='noopener noreferrer';
    history.append(issue);panel.append(history);
    host.append(panel);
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
          const a=element('a',r.ref.name);a.href='/?'+new URLSearchParams({page:'results',benchmark:'b1k2026',lineage_target:JSON.stringify({type:'eval',benchmark:'b1k2026',run:r.ref.id})});a.target='_blank';a.rel='noopener noreferrer';
          const progress=r.mean==null?'—':r.mean.toFixed(2)+'/9';
          row.append(a,element('span',r.status+(r.n!=null?' · '+(r.covered??r.n)+'/10':'')),element('strong',progress));
          if(r.error)row.title=r.error;
          if(r.covered!=null)row.append(element('small','事件 · 开门 '+r.open+' · 抓持 '+r.grasp+' · 稳定放置 '+r.stable+' · 放置丢失 '+r.lost+' · 终态在炉内 '+r.terminal));
          stats.append(row);
        }
        const complete=results.filter(r=>r.covered===r.n&&r.n===10).length;
        note.textContent=complete===4?'四组历史批次 · 有序均值为保守下界，事件按已知回合统计，未做种子配对。':'历史阶段可读 '+complete+'/4 组。未核实的批次不参与比较。';
      }finally{
        clearTimeout(timeout);if(decisionRead===controller)decisionRead=null;reload.disabled=false;
      }
    }
    void loadEvidence();
  }

  function render(focusPlan) {
    reducerPending=false;
    host.replaceChildren();
    renderDecisionTree();
    const rows=filteredPlans();
    if (chapter && model.plans.length) {
      const filters=element('div',undefined,'ppr-filters');
      filters.setAttribute('role','group'); filters.setAttribute('aria-label','计划范围');
      const section=button('本节',()=>chooseScope(false)), all=button('全部',()=>chooseScope(true));
      section.setAttribute('aria-pressed',String(!allPlans));all.setAttribute('aria-pressed',String(allPlans));
      filters.append(section,all);
      host.append(filters);
      if (!allPlans && chapter.section) host.append(element('p',chapter.section,'ppr-section'));
    }
    const pending=model.can_review ? rows.filter(x=>x.status==='pending').length : null;
    if (!model.plans.length) {
      host.append(element('p','这版稿件没有登记后续研究计划。','ppr-lead'));
      return;
    }
    if (!rows.length) {
      const empty=element('div',undefined,'ppr-empty');
      empty.append(element('p','本节暂无关联计划。','ppr-lead'),button('查看全部计划',()=>chooseScope(true)));
      host.append(empty);
      return;
    }
    const prefix=chapter && !allPlans ? '本节' : '';
    const count=prefix+'共 '+rows.length+' 项';
    host.append(element('p',model.can_review ? count+'，'+pending+' 项待审批。批准不启动实验。' :
      count+'研究计划。','ppr-lead'));
    if (!model.can_review) host.append(live('这里只能查看计划，不能查看或修改审批记录。'));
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
      host.append(item);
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
