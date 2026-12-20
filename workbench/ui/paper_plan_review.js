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
    question:['如何满足运动学约束','并持续推进完整任务？'],
    history:['不重复验证构型本身；优先提升完整任务表现。','单独阶段评估只做诊断，不作为主线比较。','仅在有可辨别增益和失败证据时决定训练；缺失或工程失败不算模型失败。'],
    nodes:[
      {id:'goal',title:['科学问题','满足约束并持续推进任务'],x:174,y:6,w:332,h:54,tone:'main',detail:'用完整任务的有序实际阶段推进作为主要指标；已证实的条件阶段通过率和失效诊断决定如何改方法。'},
      {id:'speed',title:['速度裕度','正在对照'],x:6,y:91,w:214,h:55,tone:'pending',detail:'V0.4 Train002 与 Train003 对照位置 FK 和无 FK。先决定速度裕度是否改善完整任务，避免重复构型枚举。'},
      {id:'accel',title:['加速度裕度','候选 · 待核对'],x:233,y:91,w:214,h:55,tone:'neutral',detail:'历史观察可能改善任务推进，但尚未确认公平完整任务增益。先找已有明确加速度配方与匹配评估；不足时提出只改这一项的训练方案。'},
      {id:'recovery',title:['异常恢复','候选 · 按失效触发'],x:460,y:91,w:214,h:55,tone:'neutral',detail:'执行受阻、动作失效后不重试有证据时，优先固定较优权重比较异常恢复；定位错误则先针对目标对齐，不把所有失败都归为构型。'},
      {id:'evaluation',title:['完整任务公平对照','读取当前四组 20K 评估'],x:174,y:177,w:332,h:56,tone:'pending',detail:'统一任务、不同公共实例、种子、步数、动作协议、有效分母及权重。只读取绑定的当前完整任务批次，不混入独立子任务。四组齐全后由 AI 核验口径和阶段推进再判断。'},
      {id:'keep',title:['保留方法','任务推进改善'],x:6,y:266,w:214,h:58,tone:'good',detail:'进度和关键操作条件通过率均未明显退化时，保留较优的配方；小样本差异不等于统计显著，必要时独立复验。'},
      {id:'improve',title:['针对性改进','按失败原因选方法'],x:233,y:266,w:214,h:58,tone:'pending',detail:'整体推进改善但抓放精度退化：先设计任务误差保护（不能原样重跑 Train003）；开门卡滞或无恢复证据：对应检查执行受阻和恢复；首次定位失败：检查操作目标对齐。'},
      {id:'pause',title:['暂停方法','无可信推进增益'],x:460,y:266,w:214,h:58,tone:'stop',detail:'不继续盲调速度裕度。核对加速度裕度的现有证据，或基于最早阻塞阶段提出一个独立新方法。不以单次训练失败宣判整个方法无效。'}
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
  const flowOrder=['near_microwave','open','near_countertop','held','inside','released_inside','closed_inside','ready_start','cooked'];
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
    let offset=0,total=null,all=[];
    do{
      const d=await json('/api/task40-flow?'+new URLSearchParams({run:'b1k2026/'+ref.id,offset:String(offset),diagnosis:'1'}),{signal});
      if(d.schema!=='task40-full-flow-v1'||d.offset!==offset||!Number.isInteger(d.total)||d.total<0||d.total>1000||!Array.isArray(d.rows)||(total!==null&&d.total!==total))throw new Error('完整流程返回格式异常');
      total=d.total;all.push(...d.rows);
      if(d.next_offset==null)break;
      if(!Number.isInteger(d.next_offset)||d.next_offset<=offset||d.next_offset!==offset+d.rows.length||d.next_offset>=total)throw new Error('完整流程分页异常');
      offset=d.next_offset;
    }while(true);
    if(all.length!==total||all.some(r=>typeof r.key!=='string'||!r.key)||new Set(all.map(r=>r.key)).size!==all.length)throw new Error('回合记录不完整或重复');
    const valid=all.filter(r=>r.valid===true),depths=valid.map(decisionDepth).filter(x=>x!==null);
    if(valid.length!==n)throw new Error('有效回合分母不一致');
    // Identical conservative ordered-depth validation as the full-task matrix;
    // no independent-stage success rates and no official progress fallback.
    const stage=(i)=>{const d=valid.map(decisionDepth),reached=d.filter(x=>x!==null&&x>i).length,eligible=d.filter(x=>x!==null&&x>=i).length;
      return eligible?reached+'/'+eligible:'—';};
    return {status:depths.length===10?'证据已齐':'阶段证据不齐',n,covered:depths.length,
      mean:depths.length?depths.reduce((a,b)=>a+b,0)/depths.length:null,
      open:stage(1),grasp:stage(3),place:stage(5)};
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
    const history=element('details');history.append(element('summary','已确定的研究原则'));
    const list=element('ul');researchDecisionTree.history.forEach(t=>list.append(element('li',t)));history.append(list);panel.append(history);
    host.append(panel);
    async function loadEvidence(){
      if(decisionRead)return;
      const controller=new AbortController();decisionRead=controller;reload.disabled=true;
      note.textContent='正在读取当前批次与有序阶段数据…';stats.replaceChildren();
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
          row.append(a,element('span',r.status+(r.n!=null?' · '+r.n+'/10':'')),element('strong',progress));
          if(r.error)row.title=r.error;
          if(r.covered!=null)row.append(element('small','阶段可读 '+r.covered+'/'+r.n+' · 开门 '+r.open+' · 抓持 '+r.grasp+' · 放置并松爪 '+r.place));
          stats.append(row);
        }
        const complete=results.filter(r=>r.status==='证据已齐').length;
        note.textContent=complete===4?'四组阶段数据已齐。先由 AI 核对配对实例、种子、预算、失败证据，再确定方法；本树不自动下结论。':'阶段证据已齐 '+complete+'/4 组；先收齐现有评估，不增加新训练。';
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
