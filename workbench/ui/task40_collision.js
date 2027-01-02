/* Explicit, lazy Task40 report reader. Artifact values are text, never HTML. */
(() => {
  'use strict';
  const schema='task40-collision-report-v2';
  const labels={nav_to_mw:'到微波炉',open_door:'开门',nav_to_counter:'到放袋台',
    grasp_bag:'抓袋',carry_to_mw:'持袋回炉',place_in_mw:'放袋',close_and_cook:'关门加热'};
  const txt=(tag, value)=>{const n=document.createElement(tag); if(value!=null)n.textContent=value; return n;};
  const num=n=>Number.isFinite(n)?n.toFixed(2):'—';
  const frac=(k,n)=>n>0?((100*k/n).toFixed(1)+'% ('+k+'/'+n+')'):'— (0/0)';
  const group=v=>frac(v.completed,v.eligible);
  function table(host,title,headers,rows){
    host.append(txt('h4',title));const wrap=txt('div'),t=txt('table'),h=txt('thead'),head=txt('tr'),b=txt('tbody');
    wrap.className='table-wrap';wrap.tabIndex=0;wrap.setAttribute('aria-label',title);t.className='table-small';
    headers.forEach(v=>head.append(txt('th',v)));h.append(head);t.append(h,b);
    for(const row of rows){const tr=txt('tr');row.forEach(v=>tr.append(txt('td',v)));b.append(tr);}
    wrap.append(t);host.append(wrap);
  }
  const metricRow=(name,x)=>[name,frac(x.any_episodes,x.any_eligible),frac(x.brief_only_episodes,x.brief_only_eligible),
    frac(x.sustained_episodes,x.sustained_eligible),
    x.brief_events+' / '+x.brief_frames,x.sustained_events+' / '+x.sustained_frames,
    num(x.brief_events_per_100_steps),num(x.sustained_events_per_100_steps)];
  const headings=['范围','任一接触回合','仅轻擦回合','有持续碰撞回合','轻擦 段 / 帧','持续 段 / 帧','轻擦段 / 百步','持续段 / 百步'];
  function paint(host,report){
    host.replaceChildren();
    const metric=txt('div');host.append(metric);
    function detail(d){
      metric.replaceChildren();
      table(metric,'分阶段非预期碰撞',headings,[metricRow('全程',d.global_metrics),...d.stages.map(x=>metricRow(labels[x.id],x))]);
      table(metric,'分阶段自碰撞',headings,[metricRow('全程',d.self_collision),...d.stages.map(x=>metricRow(labels[x.id],x.self_collision))]);
      table(metric,'高频自碰撞对',['连杆 A','连杆 B','接触采样帧','涉及回合'],
        d.top_self_pairs.map(p=>[p.robot_link,p.other_link,p.frames,p.episodes]));
      if(d.unclassified_external_objects.length)metric.append(txt('p','待核验的新障碍物（已计非预期）：'+d.unclassified_external_objects.join('、')));
      table(metric,'阶段首次 90 步暴露与本阶段完成率',['阶段','有碰撞','无碰撞','排除'],d.stages.map(x=>
        [labels[x.id],group(x.first90.exposed),group(x.first90.unexposed),x.first90.excluded]));
      table(metric,'上一阶段暴露与下一阶段完成率',['阶段衔接','上阶段持续碰撞','上阶段仅轻擦','上阶段零接触','排除'],d.transitions.map(x=>
        [labels[x.previous]+' → '+labels[x.next],group(x.exposure_tiers.sustained),group(x.exposure_tiers.brief_only),group(x.exposure_tiers.clean),x.tier_excluded]));
      const order=txt('select'),pairs=txt('div'),lbl=txt('label','高频碰撞对排序：');
      for(const [key,label] of [['top_pairs','采样帧数优先'],['top_pairs_by_episodes','涉及回合数优先']]){
        const o=txt('option',label);o.value=key;order.append(o);
      }
      lbl.append(order);metric.append(lbl,pairs);
      function rank(){pairs.replaceChildren();table(pairs,'高频非预期碰撞对',['机器人连杆','环境物体 / 连杆','接触采样帧','涉及回合'],
        d[order.value].map(p=>[p.robot_link,p.other_link,p.frames,p.episodes]));}
      order.onchange=rank;rank();
    }
    if(report.batches?.length){
      const select=txt('select');select.setAttribute('aria-label','选择合计或单批明细');
      [txt('option','按真实分母合并'),...report.batches.map(b=>txt('option',b.run))].forEach((o,i)=>{o.value=String(i);select.append(o);});
      const controls=txt('label','查看：');controls.append(select);host.prepend(controls);
      const comparison=txt('div');controls.after(comparison);
      table(comparison,'批次对比',headings,report.batches.map(b=>metricRow(b.run,b.global_metrics)));
      select.onchange=()=>detail(select.value==='0'?report:report.batches[Number(select.value)-1]);
    }
    detail(report);
  }
  let active;
  function mount(host,run,list){
    if(!run?.startsWith('b1k2026/'))return;
    if(active?.run===run){host.append(active.fold);return;}
    active?.dispose();
    const fold=txt('details'),body=txt('div'),select=txt('select'),button=txt('button','查看所选批次'),status=txt('p'),out=txt('div');
    fold.dataset.metricPanel='task40-collision';fold.className='result-analysis-group';
    fold.append(txt('summary','非预期碰撞 · 单批 / 多批对比'),body);host.append(fold);
    let init=false, timer, version=0, abort;
    const cancel=()=>{version++;clearTimeout(timer);abort?.abort();};
    active={run,fold,dispose:cancel};
    function initialize(){
      if(init)return;init=true;
      const lbl=txt('label','选择批次（可多选，最多 32 批）：');
      select.multiple=true;lbl.append(select);
      const options=new Map(list().map(x=>[x.run,x.label]));
      if(!options.has(run))options.set(run,run);
      options.forEach((label,id)=>{const o=txt('option',label);o.value=id;o.selected=id===run;select.append(o);});
      select.size=Math.min(5,options.size);
      button.type='button';button.className='episode-button';button.onclick=load;
      select.onchange=()=>{cancel();out.replaceChildren();status.textContent='选择完成后点击查看。';};
      status.setAttribute('role','status');
      body.append(lbl,button,status,out,txt('p','5–6 Hz 刚体接触采样，不是冲击力或因果证据。持续为连续 ≥3 个采样点；短于 90 步或窗口采样不全的阶段不参加 3 秒比较。分母为可判定回合；— 表示无证据。'));
    }
    async function load(){
      cancel();const stamp=version;out.replaceChildren();
      const ids=Array.from(select.selectedOptions,o=>o.value);
      if(!ids.length||ids.length>32){status.textContent='请选择 1 至 32 个批次。';return;}
      const q=new URLSearchParams();ids.forEach(id=>q.append('run',id));
      abort=new AbortController();status.textContent='正在读取碰撞汇总…';
      try{
        const resp=await fetch('/api/task40-collisions?'+q,{cache:'no-store',signal:abort.signal});
        const d=await resp.json();
        if(stamp!==version||!fold.isConnected||!fold.open)return;
        if(!resp.ok||d.schema!==schema)throw Error(d.error||'报告格式无法识别');
        if(d.status==='pending'||d.status==='unknown'){
          status.textContent=d.status==='pending'?'历史报告正在后台生成，不会启动仿真。':'当前报告暂不可用，稍后重试。';
          if(d.status==='pending')timer=setTimeout(()=>{if(fold.isConnected&&fold.open)load();},5000);
          return;
        }
        if(d.status!=='complete')throw Error('报告状态无法识别');
        status.textContent='已选 '+ids.length+' 批，'+d.valid+'/'+d.total+' 个有效回合；有效但无可用接触采样 '+d.without_contacts+' 个。';
        paint(out,d);
      }catch(e){if(stamp===version&&fold.isConnected)status.textContent='未能读取报告：'+e.message+'。可点击重试。';}
    }
    fold.ontoggle=()=>{if(fold.open){initialize();load();}else cancel();};
  }
  window.task40Collisions={mount};
})();
