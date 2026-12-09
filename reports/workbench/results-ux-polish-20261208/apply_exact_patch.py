from pathlib import Path
p=Path('workbench/ui/result_viewer.html')
s=p.read_text()
def replace(old,new):
    global s
    n=s.count(old)
    if n!=1: raise SystemExit(f'expected exactly one anchor, got {n}: {old[:100]}')
    s=s.replace(old,new,1)

# Keep diagnostic navigation preferences across adjacent episodes; never retain the old tick/data.
replace("    diagnosticSelection=target?{key,target,loaded:false,pending:false,tab:'behavior',behaviorView:'task',jointView:'action',actionGroup:'right_arm',actionChannel:0,jointChannel:0,query:'right_arm',mode:'fused',tick:0,flow:'effective_delta'}:null;",
"""    const previous=diagnosticSelection;
    const prefs=previous?{tab:previous.tab,behaviorView:previous.behaviorView,jointView:previous.jointView,
      actionGroup:previous.actionGroup,query:previous.query,mode:previous.mode,showOriginal:!!previous.showOriginal,
      poseNetworkGroup:previous.poseNetworkGroup,networkAdvanced:previous.networkAdvanced===true,
      visualHelp:previous.visualHelp===true}: {};
    diagnosticSelection=target?{key,target,loaded:false,pending:false,tab:'behavior',behaviorView:'task',jointView:'action',actionGroup:'right_arm',actionChannel:0,jointChannel:0,query:'right_arm',mode:'fused',tick:0,flow:'effective_delta',...prefs}:null;
    document.querySelectorAll('[data-diag-tab]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.diagTab===(diagnosticSelection?.tab||'behavior'))));""")

# Put the single shared control axis directly below video, before the tall 3D and camera preview.
replace('        <section id="episode-common-pose" aria-label="常驻机器人姿态" hidden></section>',
'''        <div id="episode-shared-timeline" hidden></div>
        <section id="episode-common-pose" aria-label="常驻机器人姿态" hidden></section>''')
replace('        <div id="episode-shared-timeline" hidden></div>\n        <div id="episode-video-events" hidden></div>',
'        <div id="episode-video-events" hidden></div>')

# Stable focus keys for rebuilt controls; visible group labels only for the compact visual toolbar.
replace("""      const b=diagnosticNode('button',name);b.type='button';b.setAttribute('aria-pressed',String(id===value));b.onclick=()=>onChange(id);bar.append(b);""",
"""      const b=diagnosticNode('button',name);b.type='button';b.setAttribute('aria-pressed',String(id===value));
      b.dataset.diagFocus=label+':'+String(id);b.onclick=()=>{if(id!==value)onChange(id);};bar.append(b);""")

replace("""      if(queries.length)diagSwitch(body,queries.map(k=>[k,diagQueryNames[k]||k]),s.query,v=>{s.query=v;s.showOriginal=false;draw();},'身体query');
      diagSwitch(body,modes,s.mode,v=>{s.mode=v;s.showOriginal=false;draw();},'图像视图');
      diagSwitch(body,[[false,'返回热图'],[true,'原图']],!!s.showOriginal,v=>{s.showOriginal=v;draw();},'原图切换');""",
"""      const toolbar=diagnosticNode('div',null,'diag-visual-toolbar');body.append(toolbar);
      const section=(label,options,value,change)=>{
        const group=diagnosticNode('div',null,'diag-visual-control');
        group.append(diagnosticNode('span',label,'diag-control-label'));toolbar.append(group);
        diagSwitch(group,options,value,change,label);
      };
      if(queries.length) section('关注部件',queries.map(k=>[k,diagQueryNames[k]||k]),s.query,v=>{s.query=v;draw();});
      section('显示内容',[['original','原图'],...modes],s.showOriginal?'original':s.mode,v=>{
        s.showOriginal=v==='original';if(!s.showOriginal)s.mode=v;draw();
      });""")

replace("""      body.append(diagnosticNode('div','V0.1 结构检索 · 非原生 DiT · 左右末端 query 为实际 link7','diag-question'));""",
"""      body.append(diagnosticNode('div','结构检索注意力 · 非原生 DiT','diag-question'));""")
replace("      if(current){\n        const key=diagnosticNode('div',null,'diag-key');key.append(document.createTextNode('0'),diagnosticNode('i',null,'diag-gradient'),document.createTextNode(Number(current.scale_max.toPrecision(3)).toString()+' · 共用色标'));body.append(key);\n      }",
"""      if(current&&!s.showOriginal){
        const key=diagnosticNode('div',null,'diag-key');key.append(document.createTextNode('0'),diagnosticNode('i',null,'diag-gradient'),document.createTextNode(Number(current.scale_max.toPrecision(3)).toString()+' · 同时刻共用色标'));body.append(key);
      }""")
replace("""      const help=diagnosticNode('details',null,'diag-advanced');help.append(diagnosticNode('summary','如何理解这些图'),diagnosticNode('div','百分比为该相机的真实注意力质量，不是目标占比。目标mask未发布。全局语义/融合仅在已校验图片内容、mass及色标一致时合并。热图共用色标，不按各相机单独归一化。','diag-question'));body.append(help);""",
"""      const help=diagnosticNode('details',null,'diag-advanced');help.open=s.visualHelp===true;
      help.addEventListener('toggle',()=>{if(help.isConnected)s.visualHelp=help.open;});
      help.append(diagnosticNode('summary','如何理解这些图'),diagnosticNode('div','百分比表示该相机获得的注意力权重，不是目标区域占比。目标掩码未发布。左右末端对应 link7。语义是无几何偏置对照，融合是实际检索权重。全局仅在已校验图像、权重和色标一致时合并。色标不用于跨时刻比较。','diag-question'));body.append(help);""")
replace("""    img.alt=diagNames[camera]+(s.showOriginal?' · 原图':' · '+(mode==='semantic'?'语义注意力':'融合注意力'));img.loading='lazy';figure.append(img,diagnosticNode('figcaption',s.showOriginal?'原图':(mode==='semantic'?'语义注意力':'融合注意力')));
    const mass=current?.camera_mass?.[camera],massText=diagFinite(mass)?'注意力 '+(mass*100).toFixed(1)+'%':'注意力未记录';
    card.append(diagnosticNode('div',diagNames[camera],'diag-camera-title'),diagnosticNode('div',massText,'diag-camera-mass'),figure);parent.append(card);""",
"""    img.alt=diagNames[camera]+(s.showOriginal?' · 原图':' · '+(mode==='semantic'?'语义注意力':'融合注意力'));img.loading='lazy';figure.append(img);
    img.onerror=()=>{if(img.isConnected)figure.append(diagnosticNode('figcaption','图像读取失败'));};
    const mass=current?.camera_mass?.[camera],head=diagnosticNode('div',null,'diag-camera-head');
    head.append(diagnosticNode('span',diagNames[camera],'diag-camera-title'));
    if(!s.showOriginal&&diagFinite(mass)){
      const value=diagnosticNode('span',(mass*100).toFixed(1)+'%','diag-camera-mass');value.title='相机注意力权重占比（非目标区域）';head.append(value);
    }
    card.append(head,figure);parent.append(card);""")
# Avoid stale asynchronous PNG equality comparison redrawing a different sample.
replace("if(diagnosticSelection===s&&s.tab==='visual'&&s.query==='global')draw();",
"if(diagnosticSelection===s&&s.tab==='visual'&&s.query==='global'&&s.lastDisplayedSample===tick)draw();")
# Single sampled frame navigation: accessible, compact, and stable after redraw.
replace("    prev.type=next.type='button';prev.title='上一采集时刻';next.title='下一采集时刻';prev.disabled=index<=0;next.disabled=index>=ticks.length-1;",
"""    prev.type=next.type='button';prev.title='上一采集时刻';next.title='下一采集时刻';
    prev.setAttribute('aria-label',prev.title);next.setAttribute('aria-label',next.title);
    prev.dataset.diagFocus='sample:prev';next.dataset.diagFocus='sample:next';
    prev.disabled=index<=0;next.disabled=index>=ticks.length-1;""")
replace("      item.title='实际施加残差与原生flow的RMS比值；分母为零时不可算';item.onclick=()=>{s.poseNetworkGroup=k;draw();};summary.append(item);",
"""      item.title='实际施加残差与原生flow的RMS比值；分母为零时不可算';item.dataset.diagFocus='network:'+k;
      item.onclick=()=>{if(s.poseNetworkGroup!==k){s.poseNetworkGroup=k;draw();}};summary.append(item);""")
# Restore keyboard focus to an equivalent button after the diagnostic body is rebuilt.
replace("      const body=$('episode-diagnostic-body');body.replaceChildren();selection.updateR1Pro=null;",
"""      const body=$('episode-diagnostic-body'),active=document.activeElement;
      const focusKey=active&&body.contains(active)?active.dataset?.diagFocus:null;
      body.replaceChildren();selection.updateR1Pro=null;""")
replace("      diagCommonPose(data,selection);\n      const note=diagnosticNode('details');",
"""      diagCommonPose(data,selection);
      if(focusKey){
        const next=[...body.querySelectorAll('[data-diag-focus]')].find(el=>el.dataset.diagFocus===focusKey&&!el.disabled);
        if(next)next.focus({preventScroll:true});
      }
      const note=diagnosticNode('details');""")
# Scope all styles to results. Keep existing responsive layout and color tokens.
anchor='    /* Launch management: direct service controls, visible blockers, consistent compact navigation. */'
replace(anchor,'''    /* Result inspector interaction polish. */
    #page-results #episode-diagnostic-panel .diag-tabs{gap:3px;padding:3px;background:var(--wb-subtle);border-radius:7px}
    #page-results #episode-diagnostic-panel .diag-tabs button{min-height:32px;background:transparent}
    #page-results #episode-diagnostic-panel .diag-tabs button[aria-pressed=true]{background:var(--wb-surface);color:var(--wb-accent)}
    #page-results .diag-visual-toolbar{display:grid;gap:6px;padding:8px;background:var(--wb-subtle);border-radius:6px}
    #page-results .diag-visual-control{display:grid;grid-template-columns:60px minmax(0,1fr);align-items:center;gap:5px}
    #page-results .diag-control-label{font-size:11px;color:var(--muted);white-space:nowrap}
    #page-results .diag-visual-control .diag-switches{display:flex;gap:3px;flex-wrap:wrap}
    #page-results .diag-visual-control .diag-switches button{flex:1;min-height:29px;padding:4px 6px;background:transparent;white-space:nowrap}
    #page-results .diag-visual-control .diag-switches button[aria-pressed=true]{background:var(--wb-surface);color:var(--wb-accent)}
    #page-results .diag-camera-head{display:flex;align-items:center;justify-content:space-between;gap:3px;flex-wrap:wrap;min-height:16px}
    #page-results .diag-camera-head .diag-camera-mass{white-space:nowrap}
    #page-results #episode-shared-timeline .diag-time output{font-variant-numeric:tabular-nums;white-space:nowrap}
    #page-results #episode-diagnostic-body .diag-time button{min-width:30px;min-height:28px}
    #page-results #episode-diagnostic-body .diag-time span{flex:1;text-align:center;font-variant-numeric:tabular-nums}
    #page-results #episode-diagnostic-body .diag-advanced>summary{padding:6px 0}
    #page-results #episode-diagnostic-panel button:not(:disabled):hover{filter:brightness(.97)}
    @media(max-width:540px){#page-results .diag-visual-control{grid-template-columns:minmax(0,1fr)}}
'''+anchor)
p.write_text(s)
print('Applied exact-anchor UX patch to',p)
