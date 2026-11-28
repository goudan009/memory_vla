/* Read the native training contract without passing 2026 records to the 2025 trainer. */
(() => {
  const $=id=>document.getElementById(id), esc=benchmarkEscape;
  let selected=null, jobs=[], busy=false, generation=0;
  let device='a100', checked=null;
  const visible=()=>window.benchmarkWorkbench?.current()==='b1k2026'&&!$('n17-training').hidden;
  const state=s=>({complete:'已完成',running:'训练中',starting:'启动中',paused:'已暂停',failed:'异常'})[s]||s||'未记录';
  async function read(action,run){
    const q=new URLSearchParams({device,benchmark:'b1k2026'});if(run)q.set('run',run);
    const r=await fetch('/api/training/'+action+'?'+q,{cache:'no-store'}),d=await r.json();
    if(!r.ok||d.error)throw Error(d.error||'训练记录读取失败');return d;
  }
  async function detail(run){
    const token=++generation;
    try{
      const d=await read('detail',run);if(token!==generation||selected!==run)return;
      if(d.job?.benchmark!=='b1k2026')throw Error('训练记录 Benchmark 不匹配');
      const m=d.metrics||[],j=d.job,c=d.configuration||{},last=m.at(-1),total=c.optimizer_steps;
      const points=m.filter(x=>Number.isFinite(x.loss)&&Number.isFinite(x.step));
      let chart='';
      if(points.length){const lo=Math.min(...points.map(x=>x.loss)),hi=Math.max(...points.map(x=>x.loss)),end=Math.max(1,...points.map(x=>x.step));
        chart='<svg viewBox="0 0 600 160" role="img" aria-label="记录点 Loss 曲线" style="width:100%;max-height:180px"><polyline fill="none" stroke="#285fc6" stroke-width="2" points="'+points.map(x=>(20+560*x.step/end)+','+(140-120*(x.loss-lo)/(hi-lo||1))).join(' ')+'"/></svg>';}
      $('n17-training-detail').innerHTML='<h3>'+esc(run)+'</h3><p>'+esc(state(j.state))+' · 累计优化步 '+esc(j.step??'未记录')+' / '+esc(total??'未记录')+' · '+esc(j.notes||'')+'</p>'+
        (Number.isFinite(total)&&total>0?'<progress style="width:100%" max="'+total+'" value="'+Math.min(total,j.step||0)+'"></progress>':'')+
        '<h3>训练指标</h3>'+chart+benchmarkTable(['优化步','Loss','LR','步耗时 s','样本/s','峰值显存 GiB'],m.map(x=>[x.step,x.loss??'未记录',x.lr??'未记录',x.step_seconds?.toFixed(2),x.samples_per_second?.toFixed(2),Number.isFinite(x.cuda_peak_bytes)?(x.cuda_peak_bytes/1024**3).toFixed(2):'未记录']))+
        (!last?'<p>尚无已记录的训练指标。</p>':'')+
        '<p><a href="/api/training/evidence?'+new URLSearchParams({device,benchmark:'b1k2026',run})+'">导出训练证据 ZIP</a></p>'+
        '<details><summary>实际配置与 Checkpoint</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+esc(JSON.stringify({configuration:c,checkpoint:d.checkpoint_index},null,2))+'</pre></details>'+
        '<details><summary>训练日志</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+esc(d.log_tail||'尚无日志')+'</pre></details>';
    }catch(e){if(token===generation)$('n17-training-detail').textContent='读取失败：'+e.message;}
  }
  async function refresh(){
    if(busy)return;busy=true;
    try{
      const [o,d]=await Promise.all([read('options'),read('jobs')]);
      jobs=(d.jobs||[]).filter(j=>j.benchmark==='b1k2026');
      $('n17-training-capability').textContent=o.reason||'按工作台返回的能力操作；正式训练尚未开放。';
      if(!$('n17-training-request').value && o.request_template)$('n17-training-request').value=JSON.stringify(o.request_template,null,2);
      if(!jobs.some(j=>j.run===selected))selected=jobs[0]?.run||null;
      $('n17-training-jobs').innerHTML=jobs.map(j=>'<button type="button" class="bench-job" data-native-train="'+esc(j.run)+'" aria-selected="'+(j.run===selected)+'"><strong>'+esc(j.display_version||j.version)+' · '+esc(state(j.state))+'</strong><small>'+esc(j.run)+' · step '+esc(j.step??'未记录')+'</small><small>'+esc(j.notes||'')+'</small></button>').join('')||'<p>当前 Benchmark 尚无训练记录。</p>';
      if(selected)await detail(selected);else $('n17-training-detail').textContent='当前没有训练记录。';
    }catch(e){$('n17-training-capability').textContent='读取失败：'+e.message;}finally{busy=false;}
  }
  $('n17-training-jobs').onclick=e=>{const run=e.target.closest('[data-native-train]')?.dataset.nativeTrain;if(run){selected=run;void refresh();}};
  $('n17-training-refresh').onclick=()=>void refresh();
  $('n17-training-device').onchange=()=>{device=$('n17-training-device').value;selected=null;generation++;checked=null;$('n17-training-start').disabled=true;void refresh();};
  async function post(action,payload){const r=await fetch('/api/training/'+action,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...payload,device,benchmark:'b1k2026'})});const d=await r.json();if(!r.ok||d.error)throw Error(d.error||'训练请求失败');return d;}
  $('n17-training-request').oninput=()=>{checked=null;$('n17-training-start').disabled=true;};
  $('n17-training-preview').onclick=async()=>{try{const value=$('n17-training-request').value,p=JSON.parse(value);p.initiator='user';const result=await post('preview',p);checked=value;$('n17-training-preview-result').textContent=JSON.stringify(result,null,2);$('n17-training-start').disabled=false;$('n17-training-message').textContent='预检通过，尚未启动';}catch(e){checked=null;$('n17-training-start').disabled=true;$('n17-training-message').textContent=e.message;}};
  $('n17-training-form').onsubmit=async e=>{e.preventDefault();if(checked!==$('n17-training-request').value)return;try{$('n17-training-start').disabled=true;const p=JSON.parse(checked);p.initiator='user';const result=await post('start',p);selected=result.run_id;checked=null;$('n17-training-message').textContent='已提交 '+result.job_id;await refresh();}catch(error){$('n17-training-message').textContent=error.message;}};
  window.n17Training={refresh,selectRun:async target=>{if(!['local','a100'].includes(target.device)||target.benchmark!=='b1k2026')throw Error('训练设备或 Benchmark 不匹配');device=target.device;$('n17-training-device').value=device;selected=target.run;await refresh();if(!jobs.some(j=>j.run===target.run))throw Error('找不到所选原生训练');}};
  if(visible())void refresh();setInterval(()=>{if(visible())void refresh();},5000);
})();
