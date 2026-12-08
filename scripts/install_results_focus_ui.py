"""Results inspector progressive disclosure and compact shared 3D view.

Pure UI patch. Exact anchors and viewer SHA required, dry-run by default.
No changes to evaluation, stored artifacts, data binding or model.
"""
import argparse
import hashlib
import re
import subprocess
import tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MARK="result-inspector-focus-20261208"

CSS=r'''
    /* result-inspector-focus-20261208 */
    #page-results #episode-diagnostic-panel .diag-focus-tabs{display:grid;grid-template-columns:1fr 1fr;gap:4px;margin:4px 0 12px}
    #page-results .diag-focus-tabs button{min-width:0;min-height:32px;padding:5px 8px;border:1px solid var(--wb-border,var(--line));background:var(--wb-subtle);border-radius:5px}
    #page-results .diag-focus-tabs button[aria-pressed=true]{background:var(--wb-selected,var(--soft));border-color:var(--wb-accent);color:var(--wb-accent)}
    #page-results .diag-focus-facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(82px,1fr));gap:6px;margin:4px 0 12px}
    #page-results .diag-focus-fact{min-width:0;background:var(--wb-subtle);padding:8px;border-radius:5px}
    #page-results .diag-focus-fact small{display:block;color:var(--muted);font-size:11px}
    #page-results .diag-focus-fact strong{display:block;margin-top:4px;font-size:15px;font-weight:600;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
    #page-results .diag-focus-fact button{border:0;background:transparent;color:var(--wb-accent);padding:2px 0;text-align:left;font-size:11px;cursor:pointer}
    #page-results .diag-focus-heading{display:flex;align-items:center;justify-content:space-between;gap:8px;font-weight:600;font-size:12px;margin:12px 0 5px}
    #page-results .diag-focus-metric{display:grid;grid-template-columns:65px minmax(0,1fr);align-items:center;gap:5px;margin:6px 0 12px}
    #page-results .diag-focus-metric select{width:100%;min-width:0;padding:5px 7px;min-height:30px;font-size:12px}
    #page-results .diag-focus-metric>span{font-size:11px;color:var(--muted)}
    #page-results .diag-focus-chart svg{display:block;width:100%;height:auto;min-height:145px}
    #page-results .diag-focus-legend{display:flex;gap:8px;flex-wrap:wrap;font-size:11px;color:var(--muted);margin:3px 0 7px}
    #page-results .diag-focus-legend i{display:inline-block;width:14px;height:2px;margin-right:4px;vertical-align:middle}
    #page-results .diag-focus-conditions{display:grid;gap:4px;margin:6px 0}
    #page-results .diag-focus-condition{display:flex;align-items:flex-start;gap:7px;font-size:11px;line-height:1.5}
    #page-results .diag-focus-condition strong{flex:0 0 68px;font-size:11px;font-weight:500;color:var(--muted)}
    #page-results .diag-focus-condition span{min-width:0;overflow-wrap:anywhere}
    #page-results .diag-focus-target{display:grid;gap:4px;font-size:11px;margin:4px 0}
    #page-results .diag-focus-target-row{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr) minmax(0,1fr);gap:5px;align-items:center;padding:5px 3px;border-bottom:1px solid var(--wb-border,var(--line));font-variant-numeric:tabular-nums}
    #page-results .diag-focus-target-row span:nth-child(n+2){text-align:right}
    #page-results .diag-focus-target-row strong{font-weight:500}
    #page-results .diag-focus-action-groups .diag-switches button{flex:1}
    #page-results #episode-common-pose{padding:8px 9px;gap:4px}
    #page-results #episode-common-pose canvas{max-height:245px;aspect-ratio:640/420;object-fit:contain;background:var(--wb-surface);border-radius:5px}
    #page-results #episode-common-pose.pose-large canvas{max-height:440px}
    #page-results #episode-common-pose.pose-collapsed>:not(.diag-common-pose-head){display:none!important}
    #page-results #episode-common-pose .diag-common-pose-head{gap:6px;flex-wrap:wrap}
    #page-results #episode-common-pose .diag-pose-actions{display:flex;gap:4px;align-items:center;margin-left:auto}
    #page-results #episode-common-pose .diag-pose-actions button,#page-results #episode-common-pose .diag-pose-views button{min-height:24px;padding:3px 7px;font-size:11px;border:1px solid var(--wb-border,var(--line));background:var(--wb-surface);border-radius:4px}
    #page-results #episode-common-pose .diag-pose-views{display:flex;gap:3px;flex-wrap:wrap}
    #page-results #episode-common-pose .diag-pose-views button[aria-pressed=true]{color:var(--wb-accent);border-color:var(--wb-accent)}
    #page-results #episode-common-pose .diag-common-options{gap:4px 10px}
    #page-results #episode-common-pose .diag-common-note{font-size:11px}
    @media(max-width:540px){#page-results .diag-focus-metric{grid-template-columns:1fr}}
'''

BEHAVIOR=r'''
  // result-inspector-focus-20261208
  function diagFocusFacts(parent,items,s,draw){
    const host=diagnosticNode('div',null,'diag-focus-facts');
    for(const [label,value,tick] of items){
      if(value==null)continue;
      const card=diagnosticNode('div',null,'diag-focus-fact');
      card.append(diagnosticNode('small',label),diagnosticNode('strong',value));
      if(Number.isInteger(tick)&&tick>=0){
        const b=diagnosticNode('button','Step '+tick+' · 定位');b.type='button';
        b.onclick=()=>{s.tick=tick;diagnosticSeekVideo(s,tick);draw();};card.append(b);
      }
      host.append(card);
    }
    if(host.children.length)parent.append(host);
  }
  function diagFocusSelect(parent,label,choices,value,change){
    const row=diagnosticNode('label',null,'diag-focus-metric');
    row.append(diagnosticNode('span',label));
    const select=diagnosticNode('select');select.setAttribute('aria-label',label);
    for(const [k,name] of choices){
      const op=diagnosticNode('option',name);op.value=k;select.append(op);
    }
    select.value=value;select.onchange=()=>change(select.value);row.append(select);parent.append(row);
  }
  function diagFocusDetails(parent,s,key,label,render){
    const details=diagnosticNode('details',null,'diag-advanced');
    details.open=s[key]===true;
    details.addEventListener('toggle',()=>{if(details.isConnected)s[key]=details.open;});
    details.append(diagnosticNode('summary',label));parent.append(details);
    // Render on demand, including after a timeline redraw.
    const fill=()=>{if(details.open&&!details._filled){details._filled=true;render(details);}};
    details.addEventListener('toggle',fill);fill();
  }
  function diagFocusPlot(parent,title,ticks,series,s,draw,opts={}){
    if(!Array.isArray(ticks)||ticks.length<2||ticks.some(t=>!diagFinite(t)))return false;
    series=series.filter(v=>Array.isArray(v.values)&&v.values.length===ticks.length&&v.values.some(diagFinite));
    if(!series.length)return false;
    const valid=series.flatMap(v=>v.values.filter(diagFinite));
    let lo=opts.symmetric?-Math.max(...valid.map(Math.abs),.1):Math.min(0,...valid),
        hi=opts.symmetric?Math.max(...valid.map(Math.abs),.1):Math.max(0,...valid);
    if(hi-lo<.01)hi=lo+1;
    const left=48,right=410,top=12,bottom=119,end=Math.max(1,ticks.at(-1));
    const x=t=>left+Math.max(0,Math.min(end,t))/end*(right-left);
    const y=v=>bottom-(v-lo)/(hi-lo)*(bottom-top);
    const chart=diagChart(parent,title);chart.classList.add('diag-focus-chart');
    const {svg,add}=diagSvg(chart,title,420,150);
    const fmt=v=>Number(v.toPrecision(3)).toString();
    for(let i=0;i<=4;i++){
      const v=lo+(hi-lo)*i/4,yy=y(v);
      add('line',{x1:left,x2:right,y1:yy,y2:yy,stroke:'currentColor','stroke-opacity':.12});
      add('text',{x:left-6,y:yy+3,'text-anchor':'end','font-size':10,fill:'currentColor'},fmt(v));
    }
    if(lo<0&&hi>0)add('line',{x1:left,x2:right,y1:y(0),y2:y(0),stroke:'currentColor','stroke-opacity':.35,'stroke-dasharray':'3 3'});
    const at=nearestDiagnosticTick(ticks,s.tick),idx=ticks.indexOf(at);
    for(const line of series){
      let d='',prev=false;
      line.values.forEach((v,i)=>{
        if(!diagFinite(v)){prev=false;return;}
        d+=(prev?' L':' M')+x(ticks[i])+' '+y(v);prev=true;
      });
      add('path',{d,fill:'none',stroke:line.color,'stroke-width':1.8});
      const dot=add('circle',{cx:x(at),cy:diagFinite(line.values[idx])?y(line.values[idx]):0,r:3,fill:line.color,stroke:'white','stroke-width':1});
      dot.style.display=diagFinite(line.values[idx])?'':'none';line.dot=dot;
    }
    const cursor=add('line',{x1:x(s.tick),x2:x(s.tick),y1:top,y2:bottom,stroke:'currentColor','stroke-opacity':.4,'stroke-dasharray':'3 3'});
    for(const t of [...new Set([0,Math.round(end/2),end])])
      add('text',{x:x(t),y:139,'text-anchor':t===0?'start':t===end?'end':'middle','font-size':10,fill:'currentColor'},t===end?t+' 步':t);
    const hit=add('rect',{x:left,y:top,width:right-left,height:bottom-top,fill:'transparent',tabindex:0,role:'button','aria-label':'点击定位录像，方向键逐采样步移动'});
    hit.style.cursor='crosshair';
    function seek(t){s.tick=t;diagnosticSeekVideo(s,t);draw();}
    hit.addEventListener('click',e=>{
      const pt=svg.createSVGPoint();pt.x=e.clientX;pt.y=e.clientY;
      const ctm=svg.getScreenCTM();if(!ctm)return;
      const q=pt.matrixTransform(ctm.inverse());
      seek(nearestDiagnosticTick(ticks,Math.max(0,Math.min(end,(q.x-left)/(right-left)*end))));
    });
    hit.addEventListener('keydown',e=>{
      if(!['ArrowLeft','ArrowRight'].includes(e.key))return;
      e.preventDefault();seek(ticks[Math.max(0,Math.min(ticks.length-1,idx+(e.key==='ArrowRight'?1:-1)))]);
    });
    const legend=diagnosticNode('div',null,'diag-focus-legend'),live=[];
    for(const line of series){
      const span=diagnosticNode('span'),i=diagnosticNode('i');
      i.style.background=line.color;
      const value=document.createTextNode(line.name+' '+(diagFinite(line.values[idx])?fmt(line.values[idx]):'—')+(opts.unit?' '+opts.unit:''));
      span.append(i,value);legend.append(span);live.push([line,value]);
    }
    chart.append(legend);
    const note=diagnosticNode('div','','diag-key');chart.append(note);
    s.updateFocusPlot=()=>{
      if(!chart.isConnected)return;
      const tick=nearestDiagnosticTick(ticks,s.tick),i=ticks.indexOf(tick);
      cursor.setAttribute('x1',x(s.tick));cursor.setAttribute('x2',x(s.tick));
      for(const [line,node] of live){const v=line.values[i];node.textContent=line.name+' '+(diagFinite(v)?fmt(v):'—')+(opts.unit?' '+opts.unit:'');
        line.dot.style.display=diagFinite(v)?'':'none';line.dot.setAttribute('cx',x(tick));if(diagFinite(v))line.dot.setAttribute('cy',y(v));}
      note.textContent='显示采样 Step '+tick+(tick===s.tick?'':'（与当前步有偏移）')+' · 点击曲线定位 · '+(opts.symmetric?'对称局部纵轴':'局部纵轴');
    };
    s.updateFocusPlot();
    return true;
  }
  function diagFocusTask(body,data,s,draw){
    const c=data.curves||{},summary=data.summary||{},p=data.recorded_spatial||{};
    const arms=Object.keys(p.arms||{}).filter(k=>['left','right'].includes(k));
    if(!arms.includes(s.spatialArm))s.spatialArm=arms.includes('right')?'right':arms[0];
    const arm=p.arms?.[s.spatialArm];
    const reference=Array.isArray(c.grasp_distance_m)&&c.grasp_distance_m.some(diagFinite);
    const min=reference?summary.min_grasp_distance_m:arm?.min_distance_m;
    const tick=reference?null:arm?.nearest_tick;
    const held=summary.ever_held===true?'曾抓持':summary.ever_held===false?'未抓持':null;
    const terminal=data.task_conditions||[];
    const metric=(v,unit='cm',factor=100)=>diagFinite(v)?diagnosticNumber(v,factor)+' '+unit:null;
    const facts=[
      ['已满足条件',terminal.length?terminal.filter(v=>v.satisfied===true).length+'/'+terminal.length:null],
      ['抓持结果',held],
      [reference?'最近参考距离':'最近末端距离',metric(min),tick],
      ['最大物体抬升',metric(summary.bag_max_lift_m)],
      ['执行步数',diagFinite(summary.control_steps)?String(summary.control_steps):null]
    ];
    diagFocusFacts(body,facts,s,draw);
    const choices=[];
    if(reference||arm)choices.push(['distance','目标距离']);
    if(reference&&Array.isArray(c.grasp_object_frame_error_m))choices.push(['xyz','XYZ 参考偏差']);
    else if(arm&&Array.isArray(arm.base_error_m))choices.push(['xyz','XYZ 相对偏差']);
    if(reference&&Array.isArray(c.grasp_angle_deg)&&c.grasp_angle_deg.some(diagFinite))choices.push(['angle','操作姿态误差']);
    if(Array.isArray(c.bag_lift_m)&&c.bag_lift_m.some(diagFinite))choices.push(['lift','物体抬升']);
    if(terminal.length)choices.push(['conditions','任务条件']);
    if(Array.isArray(p.bag_displacement_m)||Array.isArray(p.base_displacement_m))choices.push(['motion','物体与底盘位移']);
    if(!choices.length){diagEmpty(body,'本回合缺少可核验的行为或空间时序；仍可查看录像与动作质量。');return;}
    if(!choices.some(v=>v[0]===s.focusMetric))s.focusMetric=terminal.length?'conditions':choices[0][0];
    // The combined view is a single task diagnosis. Keep the legacy state
    // keys used by the shared 3D inspector, but do not expose a third tab.
    s.behaviorView=['distance','xyz','angle','motion'].includes(s.focusMetric)?'spatial':'task';
    if(arms.length>1&&!reference&&['distance','xyz'].includes(s.focusMetric))
      diagSwitch(body,arms.map(k=>[k,k==='right'?'右末端':'左末端']),s.spatialArm,v=>{s.spatialArm=v;draw();},'末端选择');
    diagFocusSelect(body,'分析指标',choices,s.focusMetric,v=>{s.focusMetric=v;draw();});
    const cm=a=>a?.map(v=>diagFinite(v)?v*100:null);
    const line=(name,values,color='#477cb6')=>({name,values,color});
    const cur=s.focusMetric;
    if(cur==='conditions'){
      const list=diagnosticNode('div',null,'diag-focus-conditions');
      terminal.forEach(v=>{
        const item=diagnosticNode('div',null,'diag-focus-condition');
        item.append(diagnosticNode('strong',v.satisfied===true?'终态满足':v.ever_satisfied===true?'曾满足':'未确认满足'),diagnosticNode('span',v.label));list.append(item);
      });
      body.append(list);
      diagFocusDetails(body,s,'focusConditionsOpen','查看条件时间轴与事件',h=>diagFullConditions(h,data,s,draw));
    }else if(cur==='distance'){
      diagFocusPlot(body,reference?'到有效操作参考的距离（cm）':'末端到物体原点的距离（cm）',reference?c.control_tick:p.ticks,[line('距离',cm(reference?c.grasp_distance_m:arm.distance_m))],s,draw,{unit:'cm'});
      body.append(diagnosticNode('div',reference?'依据已绑定的操作参考位姿。':'物体原点不是成功抓取位姿；距离近不代表能够抓取。','diag-key'));
    }else if(cur==='xyz'){
      const a=reference?c.grasp_object_frame_error_m:arm.base_error_m;
      const colors=['#477cb6','#b17f53','#8473ad'];
      diagFocusPlot(body,reference?'物体坐标系 XYZ 偏差（cm）':'底盘坐标系 XYZ 相对偏差（cm）',reference?c.control_tick:p.ticks,
        ['X','Y','Z'].map((k,j)=>line(k,cm(a.map(v=>v?.[j])),colors[j])),s,draw,{unit:'cm',symmetric:true});
      body.append(diagnosticNode('div',reference?'物体参考坐标系；正负值表示相对方向。':'末端 − 物体原点；+X 前、+Y 左、+Z 上。','diag-key'));
    }else if(cur==='angle'){
      diagFocusPlot(body,'操作姿态误差（°）',c.control_tick,[line('角度误差',c.grasp_angle_deg)],s,draw,{unit:'°'});
    }else if(cur==='lift'){
      diagFocusPlot(body,'物体抬升（cm）',c.control_tick,[line('抬升',cm(c.bag_lift_m))],s,draw,{unit:'cm'});
    }else if(cur==='motion'){
      diagFocusPlot(body,'相对初始位置位移（cm）',p.ticks,[line('物体',cm(p.bag_displacement_m)),line('底盘',cm(p.base_displacement_m),'#8473ad')],s,draw,{unit:'cm'});
    }
    if(Array.isArray(data.held_events)&&data.held_events.length)
      diagFocusDetails(body,s,'focusHeldOpen','查看抓持状态时间轴',h=>diagHeld(h,data.held_events,summary.control_steps));
  }
  function diagBehavior(body,data,s,draw){
    const quality=s.behaviorView==='quality';
    const header=diagnosticNode('div',null,'diag-focus-tabs');body.append(header);
    for(const [key,label] of [['task','任务与定位'],['quality','动作质量']]){
      const b=diagnosticNode('button',label);b.type='button';
      b.setAttribute('aria-pressed',String(key==='quality'?quality:!quality));
      b.onclick=()=>{s.behaviorView=key;draw();};header.append(b);
    }
    if(quality)diagR1Quality(body,data,s,draw);
    else diagFocusTask(body,data,s,draw);
  }
'''

TARGET=r'''
  function diagTargetEvidence(body,data,s,draw,tick){
    const sample=diagTargetSample(data,tick);
    if(!sample)return;
    const group=s.query,kind=s.mode==='semantic'?'semantic_weight':'fused_weight';
    const rows=sample.rows.filter(r=>r.group===group&&r.kind===kind&&r.head==='mean');
    if(!rows.length)return;
    const host=diagChart(body,'目标关注 · 实例真值');
    const list=diagnosticNode('div',null,'diag-focus-target');
    function row(values,header=false){
      const el=diagnosticNode('div',null,'diag-focus-target-row');
      for(const v of values)el.append(diagnosticNode(header?'strong':'span',v));
      list.append(el);
    }
    row(['相机','目标权重','富集度'],true);
    for(const r of rows)row([diagNames[r.camera]||r.camera,
      !r.target_visible?'不可见':r.active&&diagFinite(r.target_mass)?(r.target_mass*100).toFixed(1)+'%':'—',
      r.target_visible&&r.active&&diagFinite(r.enrichment)?r.enrichment.toFixed(2)+'×':'—']);
    host.append(list);
    host.append(diagnosticNode('div','1× = 均匀基准 · Step '+tick+' · 共 '+data.target_attention.length+' 组采样','diag-key'));
    diagFocusDetails(host,s,'targetMasksOpen','查看真值掩码与详细统计',h=>{
      const grid=diagnosticNode('div',null,'diag-camera-grid');
      for(const k of diagCameras)if(sample.masks[k])diagImage(grid,sample.masks[k],(diagNames[k]||k)+' · 真值掩码',s);
      h.append(grid);
      for(const r of rows)if(r.target_visible&&r.active&&diagFinite(r.peak_hit))
        h.append(diagnosticNode('div',(diagNames[r.camera]||r.camera)+' · 峰值命中 '+(r.peak_hit*100).toFixed(0)+'%','diag-key'));
      h.append(diagnosticNode('div','富集度为相机内目标权重 / 均匀基准；不等于因果贡献，不是原生 DiT。','diag-key'));
    });
  }
'''

def once(s,a,b):
    if s.count(a)!=1:raise ValueError("anchor mismatch: "+repr(a[:180]))
    return s.replace(a,b,1)
def between(s,a,b,fn):
    if s.count(a)!=1 or s.count(b)!=1:raise ValueError("boundary mismatch: "+a+" / "+b)
    i=s.index(a);j=s.index(b,i+len(a))
    return s[:i]+fn(s[i:j])+s[j:]

def transform(s):
    if MARK in s:raise ValueError("already installed")
    s=once(s,"    /* Launch management: direct service controls",CSS+"\n    /* Launch management: direct service controls")
    s=between(s,"  function diagBehavior(body,data,s,draw){","  // R1Pro: one view per actual policy control",lambda _:BEHAVIOR+"\n")
    s=between(s,"  function diagTargetEvidence(body,data,s,draw,tick){","  function diagPilotChunk(body,data,s,draw,tick){",lambda _:TARGET+"\n")
    def quality(q):
        q=once(q,"    const at=c.action_control_tick||[],qt=c.control_tick||[];",
          r'''    const raw=c.applied_physical_action||[];
    const over=raw.map((v,i)=>({v:v?.[m.index],i})).filter(({v})=>diagFinite(v)&&(m.kind==='angle'?v*180/Math.PI<m.lower||v*180/Math.PI>m.upper:v< -1||v>1));
    const valid=raw.filter(v=>diagFinite(v?.[m.index])).length;
    const worst=over.length?over.reduce((a,b)=>Math.abs(b.v)>Math.abs(a.v)?b:a):null;
    diagFocusFacts(body,[
      ['越界采样',valid?over.length+'/'+valid:null],
      ['最大绝对越界原值',worst?diagnosticNumber(worst.v,1,4)+(m.kind==='angle'?' rad':''):null,worst?(c.action_control_tick||[])[worst.i]:null]
    ],s,draw);
    const choices=[['position','位置 / 控制目标']];
    if(view.state_available&&m.state_indices.length&&Array.isArray(c.joint_velocities))choices.push(['velocity','实测速度']);
    if(m.kind!=='angle')choices.push(['raw','原始归一化指令']);
    if(!choices.some(v=>v[0]===s.qualityMetric))s.qualityMetric='position';
    diagFocusSelect(body,'分析指标',choices,s.qualityMetric,v=>{s.qualityMetric=v;draw();});
    if(s.qualityMetric==='velocity'){
      const factor=m.kind==='angle'?180/Math.PI:1000,unit=m.kind==='angle'?'°/s':'mm/s';
      const series=m.state_indices.map((j,i)=>({name:m.kind==='angle'?'实测速度':'手指 '+(i+1),color:i?'#8473ad':'#477cb6',values:c.joint_velocities.map(v=>diagFinite(v?.[j])?v[j]*factor:null)}));
      if(!diagFocusPlot(body,group+' · '+m.label+' 速度（'+unit+'）',c.control_tick,series,s,draw,{unit,symmetric:true}))diagEmpty(body,'无有效实测速度记录');
      return;
    }
    if(s.qualityMetric==='raw'){
      if(!diagFocusPlot(body,group+' · '+m.label+' 原始指令',c.action_control_tick,[{name:'未截断命令',color:'#477cb6',values:raw.map(v=>v?.[m.index])}],s,draw,{symmetric:true}))diagEmpty(body,'无有效指令');
      body.append(diagnosticNode('div','控制器输入参考范围 −1 至 +1；原值不截断。','diag-key'));return;
    }
    const at=c.action_control_tick||[],qt=c.control_tick||[];''')
        q=once(q,"    diagSelectedVelocity(body,data,s,m);","")
        return q
    s=once(s,"        s.updateR1Pro?.();\n        return;", "        s.updateR1Pro?.();s.updateFocusPlot?.();\n        return;")
    # Existing function ends immediately before shared pose component (or
    # renderer depending on exact local deployment); use stable suffix anchor
    # instead of replacing unrelated functions.
    a=s.index("  function diagR1Quality(body,data,s,draw){")
    b=s.index("    diagSelectedVelocity(body,data,s,m);",a)+len("    diagSelectedVelocity(body,data,s,m);")
    s=s[:a]+quality(s[a:b])+s[b:]
    s=once(s,"    diagPilotChunk(body,data,s,draw,p.control_tick);",
        r'''    const networkChoices=[['flow','网络修正']];
    if(diagTargetSample(data,p.control_tick)?.decoded_chunk?.length)networkChoices.push(['chunk','解码动作']);
    if(!networkChoices.some(v=>v[0]===s.focusNetworkMetric))s.focusNetworkMetric='flow';
    if(networkChoices.length>1)diagFocusSelect(body,'分析指标',networkChoices,s.focusNetworkMetric,v=>{s.focusNetworkMetric=v;draw();});
    if(s.focusNetworkMetric==='chunk'){diagPilotChunk(body,data,s,draw,p.control_tick);return;}''')
    # Keep the same verified kinematics and pose highlight, only change viewer controls.
    s=once(s,"  title.append(diagnosticNode('strong','3D 机器人姿态'));",
       "  title.append(diagnosticNode('strong','三维姿态'));")
    s=once(s,"  const tickLabel=diagnosticNode('span','','diag-common-note');title.append(tickLabel);host.append(title);",
       r'''  const tickLabel=diagnosticNode('span','','diag-common-note');title.append(tickLabel);host.append(title);
  const actions=diagnosticNode('div',null,'diag-pose-actions');
  const size=diagnosticNode('button'),collapse=diagnosticNode('button');
  size.type=collapse.type='button';actions.append(size,collapse);title.append(actions);
  function sizeUI(){
    host.classList.toggle('pose-large',s.poseLarge===true);
    host.classList.toggle('pose-collapsed',s.poseCollapsed===true);
    size.textContent=s.poseLarge?'还原':'放大';size.disabled=s.poseCollapsed===true;
    collapse.textContent=s.poseCollapsed?'展开':'收起';
    collapse.setAttribute('aria-expanded',String(!s.poseCollapsed));
  }
  size.onclick=()=>{s.poseLarge=!s.poseLarge;sizeUI();s.updateCommonPose?.();};
  collapse.onclick=()=>{s.poseCollapsed=!s.poseCollapsed;sizeUI();if(!s.poseCollapsed)s.updateCommonPose?.();};
  sizeUI();''')
    s=once(s,"  const opts=diagnosticNode('div',null,'diag-common-options');host.append(opts);",
       r'''  const views=diagnosticNode('div',null,'diag-pose-views');host.append(views);
  const opts=diagnosticNode('div',null,'diag-common-options');host.append(opts);''')
    s=once(s,"  const orbit=s.r1orbit||(s.r1orbit={yaw:.65,pitch:.23,zoom:1});",
       r'''  const orbit=s.r1orbit||(s.r1orbit={yaw:.65,pitch:.23,zoom:1});
  const presets=[['iso','轴测',.65,.23],['front','正视',Math.PI/2,0],['side','侧视',0,0],['top','俯视',0,Math.PI/2]];
  const viewButtons=[];
  function updateViewButtons(){
    for(const [b,yaw,pitch] of viewButtons)b.setAttribute('aria-pressed',String(Math.abs(orbit.yaw-yaw)<.001&&Math.abs(orbit.pitch-pitch)<.001));
  }
  for(const [id,name,yaw,pitch] of presets){
    const b=diagnosticNode('button',name);b.type='button';b.dataset.poseView=id;
    b.onclick=()=>{Object.assign(orbit,{yaw,pitch});updateViewButtons();paint();};
    viewButtons.push([b,yaw,pitch]);views.append(b);
  }
  updateViewButtons();''')
    s=once(s,"    if(diagnosticSelection!==s||host._selection!==s)return;",
       "    if(diagnosticSelection!==s||host._selection!==s||s.poseCollapsed)return;\n    updateViewButtons();")
    s=once(s,"    note.textContent='真实 URDF 骨架 · 底盘局部坐标 · 拖动旋转 / 滚轮缩放'+(trails?' · 近120步双指关节中心轨迹（不含底盘运动）':'');",
       "    note.textContent='底盘局部坐标 · 拖动旋转 / 滚轮缩放'+(trails?' · 近120步双指中心轨迹':'');")
    s=once(s,"    for(let k=-4;k<=4;k++){const t=k*.25;line([-1,t,0],[1,t,0],'#a7b8cc40',1);line([t,-1,0],[t,1,0],'#a7b8cc40',1);}",
      r'''    for(let k=-4;k<=4;k++){const t=k*.25;line([-1,t,0],[1,t,0],'#a7b8cc28',1);line([t,-1,0],[t,1,0],'#a7b8cc28',1);}
    for(const [axis,label,color] of [[[.35,0,0],'X','#ad776e'],[[0,.35,0],'Y','#527eaf'],[[0,0,.35],'Z','#8b78a8']]){
      line([0,0,0],axis,color,1.6);
      const p=project(axis);ctx.font='11px sans-serif';ctx.fillStyle=color;ctx.fillText(label,p[0]+4,p[1]-3);
    }''')
    # Fix empty pose view persisting CSS classes across episodes.
    s=once(s,"  host.hidden=true;host.replaceChildren();host._selection=null;",
       "  host.hidden=true;host.classList.remove('pose-large','pose-collapsed');host.replaceChildren();host._selection=null;")
    return s

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply",action="store_true")
    p.add_argument("--expect-viewer-sha",required=True)
    a=p.parse_args();path=ROOT/"workbench/ui/result_viewer.html";original=path.read_bytes()
    if hashlib.sha256(original).hexdigest()!=a.expect_viewer_sha:raise ValueError("viewer changed")
    result=transform(original.decode("utf-8"))
    with tempfile.TemporaryDirectory() as td:
        scripts=re.findall(r'<script(?:\s[^>]*)?>([\s\S]*?)</script>',result)
        if not scripts:raise ValueError("no inline scripts")
        for i,js in enumerate(scripts):
            if not js.strip():continue
            f=Path(td)/f"{i}.js";f.write_text(js);subprocess.run(["node","--check",str(f)],check=True)
    print("candidate SHA256",hashlib.sha256(result.encode()).hexdigest())
    if a.apply:
        if path.read_bytes()!=original:raise ValueError("viewer changed during validation")
        path.write_text(result,encoding="utf-8");print("applied exact UI patch")
    else:print("dry-run passed; no files changed")
if __name__=="__main__":main()
