/* Shared notification settings, credentials are write-only. */
(() => {
  'use strict';
  const button=document.getElementById('open-notifications');
  if(!button) return;
  const labels={training_start:'训练启动',training_complete:'训练完成',evaluation_start:'评估启动',evaluation_anomaly:'评估运行异常（实时预警）',evaluation_complete:'评估完成',exception:'作业异常',gpu_queue:'GPU 等待异常',daily:'每日汇总（北京时间 8:00）',issue_result:'GitHub Issue / PR 回复、提交、待审与合并结果（首轮建立基线，不补历史）'};
  const d=document.createElement('dialog');
  d.id='notifications-dialog';
  d.className='wb-status-dialog wb-notification-dialog';
  d.setAttribute('aria-labelledby','nc-title');
  d.innerHTML='<form method="dialog" class="wb-status-head"><h2 id="nc-title">通知设置</h2><button type="submit" class="wb-notification-button" aria-label="关闭通知设置">关闭</button></form>'+
    '<div class="wb-notification-body">'+
    '<section class="wb-notification-section" aria-labelledby="nc-channel-title"><h3 id="nc-channel-title">渠道与凭证</h3>'+
    '<label class="wb-notification-option"><input id="nc-enabled" type="checkbox"> 启用通知</label>'+
    '<label class="wb-notification-field">通知渠道<select id="nc-provider"><option value="feishu">飞书</option><option value="wecom">企业微信</option></select></label>'+
    '<label class="wb-notification-field">Webhook <small id="nc-url-hint">留空保留已保存地址</small><input id="nc-url" type="password" autocomplete="off" aria-describedby="nc-url-hint"></label>'+
    '<label id="nc-secret-label" class="wb-notification-field">飞书签名密钥 <small id="nc-secret-hint">留空保留已保存密钥</small><input id="nc-secret" type="password" autocomplete="off" aria-describedby="nc-secret-hint"></label>'+
    '<label class="wb-notification-option"><input type="checkbox" id="nc-clear-secret"> 清除已有签名密钥</label>'+
    '<div id="nc-configured" class="wb-notification-config" role="status"></div></section>'+
    '<fieldset class="wb-notification-section"><legend>事件订阅</legend><div class="wb-notification-events">'+
    Object.entries(labels).map(([key,label])=>'<label class="wb-notification-option"><input type="checkbox" data-event="'+key+'"> '+label+'</label>').join('')+'</div></fieldset>'+
    '<div class="wb-notification-actions"><button id="nc-save" type="button" class="wb-notification-button wb-notification-primary">保存设置</button><button id="nc-test" type="button" class="wb-notification-button">发送测试</button><button id="nc-refresh" type="button" class="wb-notification-button">刷新记录</button></div>'+
    '<div id="nc-status" class="wb-notification-status" role="status" aria-live="polite"></div><section class="wb-notification-section" aria-labelledby="nc-history-title"><h3 id="nc-history-title">最近发送记录</h3><ul id="nc-history" class="wb-notification-history"></ul></section></div>';
  document.body.append(d);
  const el=id=>d.querySelector('#nc-'+id);
  const api=async(path,body)=>{
    const r=await fetch('/api/notifications'+path,{cache:'no-store',...(body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})});
    const v=await r.json();if(!r.ok)throw Error(v.error||'通知接口不可用');return v;
  };
  const busy=async(fn)=>{
    for(const k of ['save','test','refresh'])el(k).disabled=true;
    el('status').removeAttribute('data-status');
    try{await fn();}catch(e){el('status').dataset.status='error';el('status').textContent=e.message||'操作失败';}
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
    el('configured').textContent=(v.configured?'已保存地址':'未配置地址')+' · '+(v.signed?'已启用签名':'未启用签名')+(v.poll_error?' · 观察器异常':'')+(v.issue_poll_error?' · GitHub 读取失败，请核对工作台现有 gh 只读授权':'');
    el('history').replaceChildren();
    const names={pending:'等待发送 / 重试',sent:'已发送',failed:'失败',cancelled:'已取消'};
    for(const row of v.history){
      const item=document.createElement('li');
      const info=document.createElement('div'),label=document.createElement('strong'),meta=document.createElement('small');
      label.textContent=labels[row.event]||row.event;
      meta.textContent=new Date(row.created*1000).toLocaleString()+' · 尝试 '+row.attempts+' 次';
      info.append(label,meta);
      const state=document.createElement('span');
      state.className='wb-notification-state';state.dataset.state=row.status;
      state.textContent=names[row.status]||row.status;
      item.append(info,state);el('history').append(item);
    }
    if(!v.history.length){
      const empty=document.createElement('li');empty.className='wb-notification-empty';
      empty.textContent='暂无通知记录';el('history').append(empty);
    }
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
