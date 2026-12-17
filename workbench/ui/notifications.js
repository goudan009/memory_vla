/* Shared notification settings, credentials are write-only. */
(() => {
  'use strict';
  const button=document.getElementById('open-notifications');
  if(!button) return;
  const labels={training_start:'训练启动',training_complete:'训练完成',evaluation_start:'评估启动',evaluation_complete:'评估完成',exception:'作业异常',gpu_queue:'GPU 等待异常',daily:'每日汇总（北京时间 8:00）'};
  const d=document.createElement('dialog');
  d.id='notifications-dialog';
  d.style.cssText='width:min(540px,94vw);max-height:88vh;overflow:auto;padding:24px;border:1px solid var(--wb-border);border-radius:12px;background:var(--wb-surface);color:var(--wb-ink)';
  d.innerHTML='<form method="dialog" style="display:flex;justify-content:space-between;align-items:center"><h2>通知设置</h2><button aria-label="关闭">关闭</button></form>'+
    '<div style="display:grid;gap:12px"><label><input id="nc-enabled" type="checkbox"> 启用通知</label>'+
    '<label>通知渠道 <select id="nc-provider"><option value="feishu">飞书</option><option value="wecom">企业微信</option></select></label>'+
    '<label>Webhook（留空保留已保存地址）<input id="nc-url" type="password" autocomplete="off" style="width:100%"></label>'+
    '<label id="nc-secret-label">飞书签名密钥（留空保留已保存密钥）<input id="nc-secret" type="password" autocomplete="off" style="width:100%"></label>'+
    '<label><input type="checkbox" id="nc-clear-secret"> 清除已有签名密钥</label>'+
    '<div id="nc-configured" role="status"></div><fieldset><legend>事件订阅</legend>'+
    Object.entries(labels).map(([key,label])=>'<label style="display:block"><input type="checkbox" data-event="'+key+'"> '+label+'</label>').join('')+'</fieldset>'+
    '<div style="display:flex;gap:8px;flex-wrap:wrap"><button id="nc-save" type="button">保存设置</button><button id="nc-test" type="button">发送测试</button><button id="nc-refresh" type="button">刷新记录</button></div>'+
    '<div id="nc-status" role="status" aria-live="polite"></div><h3>最近发送记录</h3><div id="nc-history"></div></div>';
  document.body.append(d);
  const el=id=>d.querySelector('#nc-'+id);
  const api=async(path,body)=>{
    const r=await fetch('/api/notifications'+path,{cache:'no-store',...(body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})});
    const v=await r.json();if(!r.ok)throw Error(v.error||'通知接口不可用');return v;
  };
  const busy=async(fn)=>{
    for(const k of ['save','test','refresh'])el(k).disabled=true;
    try{await fn();}catch(e){el('status').textContent=e.message||'操作失败';}
    finally{for(const k of ['save','test','refresh'])el(k).disabled=false;}
  };
  const mode=()=>{el('secret-label').hidden=el('provider').value!=='feishu';el('clear-secret').parentElement.hidden=el('provider').value!=='feishu';};
  el('provider').onchange=mode;
  const refresh=async(load)=>{
    const v=await api('');
    if(load){
      el('enabled').checked=v.enabled;el('provider').value=v.provider;
      for(const input of d.querySelectorAll('[data-event]'))input.checked=v.events.includes(input.dataset.event);
      el('url').value='';el('secret').value='';el('clear-secret').checked=false;mode();
    }
    el('configured').textContent=(v.configured?'已保存地址':'未配置地址')+' · '+(v.signed?'已启用签名':'未启用签名')+(v.poll_error?' · 观察器异常':'');
    el('history').replaceChildren();
    const names={pending:'等待发送 / 重试',sent:'已发送',failed:'失败',cancelled:'已取消'};
    for(const row of v.history){
      const p=document.createElement('p');p.style.cssText='border-bottom:1px solid var(--wb-border);padding-bottom:6px';
      p.textContent=new Date(row.created*1000).toLocaleString()+' · '+(labels[row.event]||row.event)+' · '+(names[row.status]||row.status)+' · 尝试 '+row.attempts+' 次';
      el('history').append(p);
    }
    if(!v.history.length)el('history').textContent='暂无通知记录';
  };
  button.onclick=()=>{d.showModal();el('status').textContent='';busy(()=>refresh(true));};
  el('save').onclick=()=>busy(async()=>{
    const data={enabled:el('enabled').checked,provider:el('provider').value,events:[...d.querySelectorAll('[data-event]:checked')].map(x=>x.dataset.event)};
    if(el('url').value)data.url=el('url').value.trim();
    if(el('secret').value)data.secret=el('secret').value;
    if(el('clear-secret').checked)data.secret='';
    await api('/settings',data);await refresh(true);el('status').textContent='设置已保存；密钥不会回显。';
  });
  el('test').onclick=()=>busy(async()=>{await api('/test',{});await refresh(false);el('status').textContent='测试已加入队列，请刷新查看发送结果。';});
  el('refresh').onclick=()=>busy(()=>refresh(false));
  d.addEventListener('close',()=>{el('url').value='';el('secret').value='';});
})();
