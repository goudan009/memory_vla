/* Private Workbench proposal review, never job submission. Uses text nodes for all manuscript data. */
(() => {
  'use strict';
  const api = '/api/paper-plan-review';
  const keys = ['paper_id','revision_id','paper_revision','manuscript_sha256'];
  const labels = {pending:'待审批',approved:'已批准',needs_revision:'需修改',private:'审批记录不可见'};
  let gen = 0, scope, host, model, reading, active;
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
  function clear() {
    ++gen; reading?.abort(); reading = null; host?.replaceChildren(); host=null; scope=null; model=null; active=null;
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
  async function open(data) {
    clear(); host=document.getElementById('paper-plan-review');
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
      if (mine===gen) host.replaceChildren(live(e.message || '读取失败。'),button('重新读取',()=>open(identity)));
    }
  }
  function field(label,text) {
    const line=element('p'); line.append(element('strong',label+'：'),document.createTextNode(text)); return line;
  }
  function render(focusPlan) {
    host.replaceChildren();
    const rows=model.plans;
    const pending=rows.filter(x=>x.status==='pending').length;
    host.append(element('p',rows.length ? (model.can_review ? pending+' 项待审批，共 '+rows.length+' 项。批准只记录方案，不启动实验。' : '共 '+rows.length+' 项研究计划。') :
      '这版稿件没有登记后续研究计划。','ppr-lead'));
    if (!model.can_review && rows.length) host.append(live('这里是只读视图。请从本机或已登记的私有 HTTPS 工作台审批。'));
    for (const p of rows) {
      const item=element('article',undefined,'ppr-card'); item.dataset.planId=p.plan_id;
      const header=element('div',undefined,'ppr-top');
      const title=element('h3',p.title); title.tabIndex=-1;
      header.append(title,element('span',labels[p.status]||'未知','ppr-state ppr-'+p.status));
      item.append(header,element('p',p.proposal),field('验收标准',p.acceptance));
      if (p.prerequisites.length) item.append(field('前提',p.prerequisites.join('；')));
      const note=p.history[0]?.reason;
      if (p.status==='needs_revision' && note) item.append(field('修改要求',note));
      const actions=element('div',undefined,'ppr-actions');
      actions.append(button('定位原文',()=>window.dispatchEvent(new CustomEvent('paper:plan-claim',
        {detail:{...scope,claim_id:p.claim_id}})),'ppr-link'));
      if (model.can_review) {
        if (p.status!=='approved') actions.append(button('批准方案',evt=>confirmPlan(p,'approved',item,evt.currentTarget)));
        if (p.status!=='needs_revision') actions.append(button('退回修改',evt=>confirmPlan(p,'needs_revision',item,evt.currentTarget)));
        if (p.status!=='pending') actions.append(button('恢复待审批',evt=>confirmPlan(p,'pending',item,evt.currentTarget)));
      }
      item.append(actions);
      if (p.history.length) {
        const details=element('details'); details.append(element('summary','最近审批记录'));
        const list=element('ol');
        for(const h of p.history) {
          const time=new Date(h.at); const at=Number.isNaN(time.valueOf()) ? '' : time.toLocaleString();
          list.append(element('li',[at,labels[h.decision],h.reason].filter(Boolean).join(' · ')));
        }
        details.append(list);item.append(details);
      }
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
    const cancel=button('取消',()=>{active=null;panel.remove();trigger.focus();});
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
        controls.replaceChildren(button('重新读取',()=>open(identity)));controls.firstElementChild.focus();
      }
    },'ppr-primary');
    controls.append(cancel,ok);panel.append(controls,error);card.append(panel);
    active=panel;(reason||cancel).focus();
  }
  window.PaperPlanReview=Object.freeze({open,clear});
})();
