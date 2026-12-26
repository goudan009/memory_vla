/* Read cached, registered dataset views. A scan is only triggered by the explicit CPU button. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const panel = $('resource-distribution');
  if (!panel) return;
  const dataset = $('dist-dataset'), refresh = $('dist-refresh'), list = $('dist-list');
  const status = $('dist-status'), body = $('dist-rows'), steps = $('dist-step');
  const base = '/api/data/distribution';
  const scans = new Map();
  const labels = {zero_wall:'零点贴墙', range_imbalance:'量程不对称', clipping:'截断过多'};
  const colors = {q01:'#415b9c', q99:'#7b419b', zero:'#b34038', midpoint:'#497b65'};
  const number = Number.isFinite;
  const fmt = v => number(v) ? new Intl.NumberFormat('zh-CN', {maximumSignificantDigits:7}).format(v) : '—';
  const percent = v => number(v) ? fmt(v * 100) + '%' : '—';
  const ratio = s => s.one_sided ? '∞（单侧）' : number(s.range_ratio) ? fmt(s.range_ratio) + ':1' : '—';
  const flags = s => Array.isArray(s.flags) ? s.flags : [];
  let listSeq = 0, readSeq = 0, listReady = false, listing = false, table = [], selected;
  function el(tag, text, cls) {
    const n = document.createElement(tag);
    if (text != null) n.textContent = text;
    if (cls) n.className = cls;
    return n;
  }
  function svg(tag, attrs, text) {
    const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attrs)) n.setAttribute(key, String(value));
    if (text != null) n.textContent = text;
    return n;
  }
  function newChart(name) {
    return svg('svg', {viewBox:'0 0 440 164', role:'img', 'aria-label':name});
  }
  function line(n, x1, y1, x2, y2, stroke, extra={}) {
    n.append(svg('line',{x1,y1,x2,y2,stroke,...extra}));
  }
  function tick(n, x, y, value, anchor='middle') {
    n.append(svg('text',{x,y,'text-anchor':anchor},value));
  }
  function figure(title, cls='') {
    const n = el('figure', null, 'dist-plot ' + cls);
    n.append(el('figcaption',title));
    return n;
  }
  function legend(container, text, color) {
    const tag=el('span'), sample=el('i');
    sample.style.borderColor=color;
    tag.append(sample, document.createTextNode(text));
    container.append(tag);
  }
  function histValid(h) {
    return h && Array.isArray(h.edges) && Array.isArray(h.counts) && h.counts.length > 0 &&
      h.edges.length === h.counts.length + 1 && h.edges.every((x,i,a)=>number(x) && (!i || x > a[i-1])) &&
      h.counts.every(x=>number(x) && x >= 0);
  }
  function histogram(s, unit, norm) {
    const title=norm?'归一化空间 [−1, +1]':'物理空间' + (unit?' · '+unit:'');
    const box=figure(title), h=norm?s.normalized_hist:s.physical_hist;
    if (!histValid(h)) {box.append(el('p','该通道没有可用分箱。','dist-empty')); return box;}
    const markers = norm ? [['物理 0',s.zero_normalized,colors.zero,'']] :
      [['Q01',s.q01,colors.q01,'3 2'],['Q99',s.q99,colors.q99,'3 2'],
       ['中点',s.midpoint,colors.midpoint,'5 3'],['物理 0',0,colors.zero,'']];
    const edges=h.edges, counts=h.counts, marks=markers.filter(m=>number(m[1]));
    const lo=norm?-1:Math.min(edges[0], ...marks.map(m=>m[1]));
    const hi=norm?1:Math.max(edges[edges.length-1], ...marks.map(m=>m[1]));
    const left=47, right=423, top=22, bottom=139;
    const x=v=>left+(right-left)*(v-lo)/(hi-lo||1);
    const peak=Math.max(...counts), y=v=>bottom-(bottom-top)*v/(peak||1);
    const chart=newChart(title+'直方图；纵轴为每箱样本数');
    tick(chart,left,13,'样本数','start');
    for (const [value,py] of [[peak,top],[0,bottom]]) {
      line(chart,left,py,right,py,'#d6deea'); tick(chart,left-5,py+3,fmt(value),'end');
    }
    counts.forEach((count,i)=>{
      const a=x(edges[i]), b=x(edges[i+1]);
      const bar=svg('rect',{class:'dist-bin',x:a,y:y(count),width:Math.max(0,b-a),height:bottom-y(count),fill:norm?'#7b66a7':'#6586b4'});
      bar.append(svg('title',{},fmt(edges[i])+' 至 '+fmt(edges[i+1])+'：'+fmt(count)+' 个样本'));
      chart.append(bar);
    });
    if (norm) {
      // Endpoint bins contain BOTH clipped and genuinely in-range observations.
      for (const at of [-1,1]) {
        line(chart,x(at),top,x(at),bottom,'#b56e28',{'stroke-width':2,'stroke-dasharray':'2 2'});
      }
    }
    const key=el('div',null,'dist-legend');
    for (const [label,v,color,dash] of marks) {
      if (v>=lo && v<=hi) line(chart,x(v),top,x(v),bottom,color,{'stroke-width':1.8,'stroke-dasharray':dash});
      legend(key,label+' '+fmt(v)+(v<lo||v>hi?'（图外）':''),color);
    }
    for (const v of [lo,hi]) tick(chart,x(v),155,fmt(v),v===lo?'start':'end');
    if (lo < 0 && hi > 0 && x(0)-left>50 && right-x(0)>50) tick(chart,x(0),155,'0');
    box.append(chart,key);
    if (norm) {
      box.append(el('p','虚线为截断边界。端点箱也含范围内样本；实际越界截断占比 '+percent(s.clip_fraction)+'。','hint'));
    }
    return box;
  }

  function trend(c, active) {
    const title='同一通道，各步的物理零点落在哪里？', box=figure(title,'dist-trend');
    const sorted=[...c.steps].filter(s=>Number.isInteger(s.k)).sort((a,b)=>a.k-b.k);
    const points=sorted.filter(s=>number(s.zero_normalized));
    if (!points.length) { box.append(el('p','没有可用的逐步零点记录。','dist-empty')); return box; }
    const minK=sorted[0].k, maxK=sorted[sorted.length-1].k;
    const lo=Math.min(-1,...points.map(s=>s.zero_normalized)), hi=Math.max(1,...points.map(s=>s.zero_normalized));
    const left=44,right=416,top=12,bottom=130;
    const x=k=>left+(right-left)*(k-minK)/(maxK-minK||1), y=v=>bottom-(bottom-top)*(v-lo)/(hi-lo||1);
    const chart=newChart(title);
    for (const value of [1,.7,0,-.7,-1]) {
      const warn=Math.abs(value)===.7;
      line(chart,left,y(value),right,y(value),warn?'#bd7168':'#d6deea',warn?{'stroke-dasharray':'3 3'}:{});
      tick(chart,left-5,y(value)+3,fmt(value),'end');
    }
    let previous;
    for (const s of sorted) {
      if (!number(s.zero_normalized)) {previous=null;continue;}
      if (previous && previous.k + 1 === s.k) line(chart,x(previous.k),y(previous.zero_normalized),x(s.k),y(s.zero_normalized),'#416da8',{'stroke-width':1.8});
      const dot=svg('circle',{cx:x(s.k),cy:y(s.zero_normalized),r:s.k===active?4.8:2.6,fill:s.k===active?colors.zero:'#416da8'});
      dot.append(svg('title',{},'k='+s.k+'：'+fmt(s.zero_normalized)));
      chart.append(dot);
      if (s.k===minK || s.k===maxK || (s.k===active && x(s.k)-left>33 && right-x(s.k)>33)) tick(chart,x(s.k),151,'k='+s.k);
      previous=s;
    }
    box.append(chart,el('p','红点为当前步，虚线为 ±0.7 告警线；缺失步不连线。','hint'));
    return box;
  }
  function severity(s) {
    return Math.max(Math.abs(s.zero_normalized||0)/.7, s.one_sided?Infinity:(s.range_ratio||0)/10, (s.clip_fraction||0)/.05);
  }
  function compare(a,b) {
    if (flags(a).length!==flags(b).length) return flags(b).length-flags(a).length;
    const av=severity(a),bv=severity(b);
    return av===bv?0:av>bv?-1:1;
  }
  function detail() {
    const c=selected?.c;
    const s=c?.steps.find(v=>String(v.k)===steps.value) || selected?.rep;
    $('dist-detail').hidden=!s || !c.steps.length;
    if (!s || !c.steps.length) return;
    $('dist-name').textContent=(c.group?c.group+' / ':'')+(c.name||c.id);
    const rows=[['统计界来源',c.bounds_source==='empirical_view'?'本视图实测（非训练统计）':c.bounds_source||'未提供'],['样本量',fmt(s.count)],['Q01 / Q99',fmt(s.q01)+' / '+fmt(s.q99)],
      ['有效范围',fmt(s.effective_min)+' 至 '+fmt(s.effective_max)],['物理零点映射',fmt(s.zero_normalized)],['裁剪前',fmt(s.zero_normalized_raw)],['量程比',ratio(s)],['静止（|偏移| < 0.1°）',percent(s.still_fraction)],['截断',percent(s.clip_fraction)],['低端 / 高端',percent(s.clip_low_fraction)+' / '+percent(s.clip_high_fraction)]];
    $('dist-metrics').replaceChildren(...rows.map(([k,v])=>el('span',k+'：'+v)));
    $('dist-charts').replaceChildren(histogram(s,c.unit,false),histogram(s,c.unit,true));
    $('dist-trend').replaceChildren(...(c.mode==='relative'?[trend(c,s.k)]:[]));
  }
  function pick(row) {
    selected=row;
    for (const tr of body.rows) {
      const on=tr.dataset.id===String(row.c.id);
      tr.dataset.selected=String(on);
      tr.querySelector('button').setAttribute('aria-pressed',String(on));
    }
    steps.replaceChildren(...row.c.steps.map(s=>new Option(s.k==null?'全局':'k = '+s.k,String(s.k))));
    steps.value=String(row.rep.k);
    $('dist-step-label').hidden=row.c.mode!=='relative';
    detail();
  }
  function display(report) {
    if (report?.schema_version!==1 || !Array.isArray(report.channels)) throw Error('缓存格式不兼容，请重新生成。');
    table=report.channels.map(c=>{
      const ss=Array.isArray(c.steps)?c.steps:[];
      const rep=ss.length?[...ss].sort(compare)[0]:{k:null,flags:[]};
      return {c:{...c,steps:ss},rep,all:[...new Set(ss.flatMap(flags))]};
    }).sort((a,b)=>compare(a.rep,b.rep)||String(a.c.id).localeCompare(String(b.c.id),'zh-CN',{numeric:true}));
    const profile=typeof report.profile==='string'?report.profile:'';
    const warnings=Array.isArray(report.warnings)?report.warnings.filter(w=>typeof w==='string'):[];
    $('dist-provenance').textContent=[profile?'诊断口径：'+profile:'分位数优先取统计文件，非训练统计的通道在明细标出。',...warnings].join(' · ');
    $('dist-totals').textContent=fmt(report.episode_count)+' 回合 · '+fmt(report.frame_count)+' 帧 · '+table.filter(row=>row.all.length).length+' / '+table.length+' 通道告警';
    $('dist-report').hidden=false;
    body.replaceChildren();
    for (const row of table) {
      const {c,rep:s}=row,tr=el('tr'),button=el('button',(c.name||c.id)+(c.unit?' ['+c.unit+']':''));
      button.type='button';
      const td=el('td');td.append(button);tr.append(td);
      tr.dataset.id=String(c.id);tr.dataset.alert=String(!!row.all.length);
      for (const v of [s.k==null?'全局':'k='+s.k,fmt(s.q01),fmt(s.q99),ratio(s),fmt(s.zero_normalized),percent(s.still_fraction),percent(s.clip_fraction),row.all.map(f=>labels[f]||f).join(' · ')||'—']) tr.append(el('td',v));
      tr.addEventListener('click',()=>pick(row));body.append(tr);
    }
    if (table.length) pick(table[0]);
    else {selected=null;$('dist-detail').hidden=true;}
  }

  async function api(url, options) {
    const response=await fetch(url,{cache:'no-store',...options});
    let result;
    try { result=await response.json(); } catch { throw Error('响应不是 JSON（HTTP '+response.status+'）'); }
    if (!response.ok || result?.error) throw Error(String(result?.error||'HTTP '+response.status));
    return result;
  }
  async function read(force=false) {
    const id=dataset.value, seq=++readSeq;
    $('dist-report').hidden=true;
    selected=null;table=[]; body.replaceChildren();
    if (!id) { refresh.disabled=true;return; }
    const scanning=force||scans.has(id);
    refresh.disabled=true;
    status.textContent=scanning?'正在用 CPU 生成缓存；可以切换查看其他数据集。':'正在读取所选数据集的缓存…';
    try {
      if (force && !scans.has(id)) {
        scans.set(id,api(base+'/refresh',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dataset_id:id})}).finally(()=>scans.delete(id)));
      }
      const r=await (scans.get(id)||api(base+'?'+new URLSearchParams({dataset_id:id})));
      if (seq!==readSeq) return;
      if (r.dataset_id!==id) throw Error('数据集身份与请求不匹配。');
      if (r.status==='ready') {
        display(r.report);
        status.textContent=table.length?'缓存可用。图表只展示所选数据集视图。':'缓存中没有可显示的动作通道。';
      } else if (r.status==='missing'||r.status==='stale') {
        status.textContent=(r.status==='missing'?'还没有缓存':'训练数据或统计文件已变化，旧缓存已过期')+'。点击「生成 / 刷新缓存（CPU）」。';
      } else throw Error('未知缓存状态：'+r.status);
    } catch (e) {
      if (seq===readSeq) { $('dist-report').hidden=true;status.textContent='读取失败：'+e.message; }
    } finally { if (seq===readSeq) refresh.disabled=false; }
  }
  async function datasets() {
    const seq=++listSeq, prior=dataset.value;
    ++readSeq;listing=true;listReady=false;dataset.disabled=true;refresh.disabled=true;list.disabled=true;
    $('dist-report').hidden=true;status.textContent='正在读取已登记数据集…';
    try {
      const r=await api(base+'/datasets');if(seq!==listSeq)return;
      const views=r.datasets;
      if (!Array.isArray(views)) throw Error('无效的数据集列表。');
      dataset.replaceChildren(...views.map(v=>new Option(v.label||v.id,v.id)));
      listReady=true;
      if (!views.length) { status.textContent='没有可供排查的已登记数据集。';return; }
      if (views.some(v=>v.id===prior)) dataset.value=prior;
      dataset.disabled=false;await read();
    } catch(e) {if(seq===listSeq){dataset.replaceChildren();status.textContent='数据集列表读取失败：'+e.message;}}
    finally {if(seq===listSeq){listing=false;list.disabled=false;}}
  }
  panel.addEventListener('toggle',()=>{if(panel.open&&!listReady&&!listing) datasets();});
  dataset.addEventListener('change',()=>read());
  steps.addEventListener('change',detail);
  list.addEventListener('click',datasets);
  refresh.addEventListener('click',()=>read(true));
})();
