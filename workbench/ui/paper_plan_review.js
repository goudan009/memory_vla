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
  function render(focusPlan) {
    reducerPending=false;
    host.replaceChildren();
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
