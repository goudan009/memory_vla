/* Shared R1Pro pose inspector; same renderer as result_viewer.html. */
function diagCommonPoseReset(){
  const host=$('episode-common-pose');
  if(!host)return;
  host.hidden=true;host.classList.remove('pose-large','pose-collapsed');host.replaceChildren();host._selection=null;
}
function diagCommonPose(data,s){
  const host=$('episode-common-pose'),view=data.r1pro_control,c=data.curves||{};
  if(!host)return;
  const q=c.joint_positions,ticks=c.control_tick;
  if(!data.available||!view?.state_available||!view.pose_model||
      !Array.isArray(q)||!q.length||!Array.isArray(ticks)||ticks.length!==q.length){
    if(host._selection!==s){host.replaceChildren();host._selection=s;}
    host.hidden=false;
    if(!host.firstChild)host.append(diagnosticNode('div','3D姿态未采集或未绑定真实关节状态','diag-common-note'));
    s.updateCommonPose=null;return;
  }
  host.hidden=false;
  if(host._selection===s&&s.updateCommonPose){s.updateCommonPose();return;}
  host.replaceChildren();host._selection=s;
  const title=diagnosticNode('div',null,'diag-common-pose-head');
  title.append(diagnosticNode('strong','三维姿态'));
  const tickLabel=diagnosticNode('span','','diag-common-note');title.append(tickLabel);host.append(title);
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
  sizeUI();
  const views=diagnosticNode('div',null,'diag-pose-views');host.append(views);
  const opts=diagnosticNode('div',null,'diag-common-options');host.append(opts);
  if(s.r1ShowTarget===undefined)s.r1ShowTarget=false;
  if(s.r1ShowTrail===undefined)s.r1ShowTrail=true;
  function toggle(label,key){
    const wrap=diagnosticNode('label'),input=diagnosticNode('input');
    input.type='checkbox';input.checked=s[key]===true;
    input.onchange=()=>{s[key]=input.checked;s.updateCommonPose?.();};
    wrap.append(input,document.createTextNode(label));opts.append(wrap);return input;
  }
  const targetToggle=toggle('控制目标','r1ShowTarget');
  if(s.r1ShowGraspRegion===undefined)s.r1ShowGraspRegion=true;
  const spatial=data.recorded_spatial,region=spatial?.target_region;
  const regionByTick=new Map((spatial?.ticks||[]).map((t,i)=>[t,spatial.bag_base_m?.[i]]));
  const stageTargetByTick=new Map((spatial?.ticks||[]).map((t,i)=>[t,spatial.stage_targets?.[i]]));
  const stageTargetsReady=Array.from(stageTargetByTick.values()).some(v=>v?.world_m);
  const regionReady=modelFrameMatches()||stageTargetsReady;
  function modelFrameMatches(){return view.pose_model?.frame==='robot_base_local'&&region?.frame==='robot_base_local'&&region?.kind==='approximate_bag_origin_neighborhood'&&diagFinite(region.radius_m)&&region.radius_m>0&&regionByTick.size>0;}
  const frameToggle=diagnosticNode('select');frameToggle.setAttribute('aria-label','姿态坐标系');
  for(const [value,label] of [['fixed','初始底盘系'],['local','随动底盘系']]){const option=diagnosticNode('option',label);option.value=value;frameToggle.append(option);}
  opts.append(frameToggle);
  const regionToggle=toggle('目标','r1ShowGraspRegion');
  regionToggle.parentElement.title='阶段对应物体的真实原点；袋子10 cm示意区不是物体尺寸或抓取容差。';
  regionToggle.disabled=!regionReady;
  toggle('末端轨迹','r1ShowTrail');
  const reset=diagnosticNode('button','重置视角');reset.type='button';opts.append(reset);
  const canvas=diagnosticNode('canvas');canvas.width=640;canvas.height=420;
  canvas.setAttribute('aria-label','真实 R1Pro 三维运动学姿态');
  host.append(canvas);
  const legend=diagnosticNode('div',null,'diag-common-legend');host.append(legend);
  const note=diagnosticNode('div','','diag-common-note');host.append(note);
  const extra=diagnosticNode('div','','diag-common-note');host.append(extra);extra.hidden=true;
  const ctx=canvas.getContext('2d');
  if(!ctx){note.textContent='浏览器不支持 Canvas 姿态显示';return;}
  const orbit=s.r1orbit||(s.r1orbit={yaw:.65,pitch:.23,zoom:1,panX:0,panY:0});
  orbit.panX??=0;orbit.panY??=0;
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
  updateViewButtons();
  const model=view.pose_model,controls=view.controls||[];
  const I=[1,0,0,0,1,0,0,0,1];
  const mul=(a,b)=>Array.from({length:9},(_,i)=>{const r=Math.floor(i/3)*3,k=i%3;return a[r]*b[k]+a[r+1]*b[k+3]+a[r+2]*b[k+6];});
  const mv=(a,v)=>[a[0]*v[0]+a[1]*v[1]+a[2]*v[2],a[3]*v[0]+a[4]*v[1]+a[5]*v[2],a[6]*v[0]+a[7]*v[1]+a[8]*v[2]];
  const plus=(a,b)=>a.map((v,i)=>v+b[i]);
  const clip=(v,a,b)=>Math.max(a,Math.min(b,v));
  const rot=(a,t)=>{const [x,y,z]=a,c=Math.cos(t),k=1-c,n=Math.sin(t);return [c+x*x*k,x*y*k-z*n,x*z*k+y*n,y*x*k+z*n,c+y*y*k,y*z*k-x*n,z*x*k-y*n,z*y*k+x*n,c+z*z*k];};
  const rpy=v=>mul(rot([0,0,1],v[2]),mul(rot([0,1,0],v[1]),rot([1,0,0],v[0])));
  const edges=model.joints.map(j=>({...j,R:rpy(j.rpy)}));
  const vec=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(diagFinite);
  const sub=(a,b)=>a.map((v,i)=>v-b[i]);
  const transpose=a=>[a[0],a[3],a[6],a[1],a[4],a[7],a[2],a[5],a[8]];
  function quaternionMatrix(q){
    if(!vec(q,4))return null;
    const norm=Math.hypot(...q);if(Math.abs(norm-1)>.001)return null;
    const [x,y,z,w]=q.map(v=>v/norm);
    return [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)];
  }
  const origin=spatial?.initial_base_world_m,initialR=quaternionMatrix(spatial?.initial_base_quaternion_xyzw);
  const initialInverse=initialR?transpose(initialR):null;
  const baseByTick=new Map((spatial?.ticks||[]).flatMap((t,i)=>{
    const p=spatial.base_world_m?.[i],r=quaternionMatrix(spatial.base_quaternion_xyzw?.[i]);
    return vec(origin,3)&&initialInverse&&vec(p,3)&&r?[[t,{p:mv(initialInverse,sub(p,origin)),r:mul(initialInverse,r)}]]:[];
  }));
  const worldTargetByTick=new Map((spatial?.ticks||[]).map((t,i)=>[t,spatial.bag_world_m?.[i]]));
  const fixedReady=model.frame==='robot_base_local'&&baseByTick.size>0;
  if(!fixedReady)s.r1Frame='local';else if(!s.r1Frame)s.r1Frame='fixed';
  frameToggle.value=s.r1Frame;frameToggle.disabled=!fixedReady;
  frameToggle.title=fixedReady?'初始底盘位置和方向固定；随动模式仅显示局部姿态':'本回合没有绑定真实底盘世界位姿';
  frameToggle.onchange=()=>{s.r1Frame=frameToggle.value;Object.assign(orbit,{panX:0,panY:0,zoom:1});paint();};
  const fixedFrame=()=>fixedReady&&s.r1Frame==='fixed';
  const transformPoint=(p,t,vector=false)=>{
    if(!p)return null;if(!fixedFrame())return p;
    const base=baseByTick.get(t);if(!base)return null;
    const rotated=mv(base.r,p);return vector?rotated:plus(base.p,rotated);
  };
  function transformPose(p,t){
    if(!p||!fixedFrame())return p;
    if(!baseByTick.has(t))return null;
    return {lines:p.lines.map(e=>({...e,a:transformPoint(e.a,t),b:transformPoint(e.b,t)})),marks:p.marks.map(j=>({...j,p:transformPoint(j.p,t),axis:transformPoint(j.axis,t,true)})),tips:Object.fromEntries(Object.entries(p.tips).map(([side,v])=>[side,transformPoint(v,t)]))};
  }
  const extent=Math.max(1,...Array.from(baseByTick.values(),v=>Math.max(Math.abs(v.p[0]),Math.abs(v.p[1]))));
  const gridRadius=Math.ceil(extent+1.25);
  const fixedScale=205/Math.max(1,extent/1.35);
  function fk(state){
    if(!Array.isArray(state)||state.length!==28||!state.every(diagFinite))return null;
    const trans=new Map([[model.root,{p:[0,0,0],r:I}]]),lines=[],marks=[];
    for(const j of edges){
      const parent=trans.get(j.parent);if(!parent)return null;
      const R=mul(parent.r,j.R),pivot=plus(parent.p,mv(parent.r,j.xyz));
      const v=j.index>=0?state[j.index]:0;
      let r=R,p=pivot;
      if(j.kind==='revolute'||j.kind==='continuous')r=mul(R,rot(j.axis,v));
      if(j.kind==='prismatic')p=plus(pivot,mv(R,j.axis.map(x=>x*v)));
      trans.set(j.child,{p,r});
      lines.push({a:parent.p,b:p,index:j.index,name:j.name,child:j.child});
      if(j.index>=0)marks.push({p:pivot,axis:mv(R,j.axis),index:j.index,name:j.name});
    }
    // Distal finger-joint centers are real URDF points, not a guessed TCP.
    const tips={};
    for(const side of ['left','right']){
      const fingers=edges.filter(j=>j.name===side+'_gripper_finger_joint1'||j.name===side+'_gripper_finger_joint2');
      if(fingers.length===2){
        const a=trans.get(fingers[0].child)?.p,b=trans.get(fingers[1].child)?.p;
        if(a&&b)tips[side]=a.map((v,i)=>(v+b[i])/2);
      }
    }
    return {trans,lines,marks,tips};
  }
  // FK once for each sampled state, not once per playback redraw.
  const cache=new Map();
  function atIndex(i){if(!cache.has(i))cache.set(i,fk(q[i]));return cache.get(i);}
  const actionByTick=new Map((c.action_control_tick||[]).map((t,i)=>[t,c.applied_physical_action?.[i]]));
  function targetState(state,tick){
    const action=actionByTick.get(tick);
    if(tick<=0||!Array.isArray(action)||action.length!==23||!action.every(diagFinite)||controls.length!==23)return null;
    const result=state.slice(),over=[];
    for(const m of controls){
      if(m.kind==='angle'){
        const value=action[m.index];result[m.state_indices[0]]=value;
        const d=value*180/Math.PI;
        if(d<m.lower||d>m.upper)over.push(m.group+' '+m.label);
      }else if(m.kind==='finger_target'){
        const value=(clip(action[m.index],-1,1)+1)*.025;
        for(const i of m.state_indices)result[i]=value;
      }
      // The three base controls are velocities, not an absolute base pose.
    }
    return {pose:fk(result),over};
  }
  function groupIndices(group){
    return controls.filter(m=>m.group===group).flatMap(m=>m.state_indices||[]);
  }
  const names={base:'底盘',torso:'躯干',left_arm:'左臂',right_arm:'右臂',left_gripper:'左夹爪',right_gripper:'右夹爪',global:'全局'};
  function highlight(){
    let indices=[],label='',axes=false;
    if(s.tab==='behavior'&&s.behaviorView==='quality'){
      const m=controls.find(v=>v.id===s.r1id);
      if(m){indices=m.state_indices||[];label=(names[m.group]||m.group)+' '+m.label;axes=true;}
    }else if(s.tab==='visual'){
      // Only highlight a query actually present in the selected capture.
      const p=(data.presentation||[]).find(p=>p.control_tick===s.lastDisplayedSample);
      const legacy=(data.frames||[]).some(f=>f.kind==='attention'&&f.control_tick===s.lastDisplayedSample&&diagLegacyQuery(f)===s.query);
      if(p?.queries?.[s.query]||legacy){
        const group=s.query;
        if(group.endsWith('_gripper'))indices=controls.find(m=>m.id===group)?.state_indices||[];
        else indices=groupIndices(group);
        label='结构 Query · '+(names[group]||group);
        if(s.lastDisplayedSample!==s.tick)label+='（采集 Step '+s.lastDisplayedSample+'）';
      }
    }else if(s.tab==='network'){
      const p=(data.presentation||[]).find(p=>p.control_tick===s.lastDisplayedSample&&p.network);
      const group=s.poseNetworkGroup;
      if(group&&p?.network?.[s.flow]?.[group]){
        indices=group.endsWith('_gripper')?(controls.find(m=>m.id===group)?.state_indices||[]):groupIndices(group);
        label='网络残差分组 · '+names[group]+'（采集 Step '+p.control_tick+'）';
      }
    }else if(s.tab==='behavior'&&s.behaviorView==='spatial'){
      label='末端轨迹 · 双指关节中心';
    }
    return {indices:new Set(indices),label,axes};
  }
  function paint(){
    if(diagnosticSelection!==s||host._selection!==s)return;
    diagLimitButtons(data,s.tick);
    if(s.poseCollapsed)return;
    updateViewButtons();
    const tick=nearestDiagnosticTick(ticks,s.tick),i=ticks.indexOf(tick),actual=transformPose(atIndex(i),tick);
    if(!actual){ctx.clearRect(0,0,canvas.width,canvas.height);note.textContent=fixedFrame()?'该采样步缺少实测底盘世界位姿':'当前实测姿态无效';return;}
    // The skeleton may use the nearest state sample. Limit colouring must
    // instead use the requested step, identical to the control buttons.
    const sel=highlight(),target=targetState(q[i],tick),over=diagLimitAt(data,s.tick);
    // Transform the local target for this draw only; it may be cached by tick.
    const targetPose=transformPose(target?.pose,tick);
    const stageTarget=stageTargetByTick.get(tick);
    const targetWorld=stageTargetsReady?stageTarget?.world_m:worldTargetByTick.get(tick);
    const targetLocal=stageTargetsReady?stageTarget?.base_m:regionByTick.get(tick);
    const center=regionReady&&s.r1ShowGraspRegion?(fixedFrame()?(vec(targetWorld,3)?mv(initialInverse,sub(targetWorld,origin)):null):targetLocal):null;
    const targetRadius=stageTarget&&stageTarget.key!=='bag'?0:(region?.radius_m||0);
    const showRegion=Array.isArray(center)&&center.length===3&&center.every(diagFinite);
    canvas.dataset.limitIndices=[...over.indices].join(',');
    canvas.dataset.limitGroups=[...over.groups].join(',');
    canvas.dataset.targetRegion=showRegion?'recorded-origin-approximation':'unavailable';
    targetToggle.disabled=actionByTick.size===0;
    tickLabel.textContent='Step '+tick;tickLabel.title=tick!==s.tick?'姿态采样偏移 '+(tick-s.tick)+' 步':'当前步实测姿态';
    const w=canvas.width,h=canvas.height,scale=(fixedFrame()?fixedScale:205)*orbit.zoom;
    function project(p){const x=Math.cos(orbit.yaw)*p[0]-Math.sin(orbit.yaw)*p[1],y=Math.sin(orbit.yaw)*p[0]+Math.cos(orbit.yaw)*p[1],z=p[2]-.85;
      return [w*.5+orbit.panX+x*scale,h*.53+orbit.panY-(z*Math.cos(orbit.pitch)-y*Math.sin(orbit.pitch))*scale,y*Math.cos(orbit.pitch)+z*Math.sin(orbit.pitch)];}
    ctx.clearRect(0,0,w,h);ctx.lineCap='round';ctx.lineJoin='round';ctx.setLineDash([]);
    const line=(a,b,color,width,dashed=false)=>{const p=project(a),q=project(b);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dashed?[7,5]:[]);ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.stroke();ctx.setLineDash([]);};
    const radius=fixedFrame()?gridRadius:1,spacing=Math.max(.25,Math.ceil(radius/16*4)/4);
    for(let t=-radius;t<=radius+.001;t+=spacing){line([-radius,t,0],[radius,t,0],'#a7b8cc28',1);line([t,-radius,0],[t,radius,0],'#a7b8cc28',1);}
    if(fixedFrame()){
      let previous=null;
      for(let k=0;k<=i;k++){const p=baseByTick.get(ticks[k])?.p;if(previous&&p)line(previous,p,'#527eaf99',2);previous=p||null;}
      const base=baseByTick.get(tick);
      if(base){const p=base.p,front=plus(p,mv(base.r,[.32,0,0]));line(p,front,'#527eaf',3);}
    }
    for(const [axis,label,color] of [[[.35,0,0],'X','#ad776e'],[[0,.35,0],'Y','#527eaf'],[[0,0,.35],'Z','#8b78a8']]){
      line([0,0,0],axis,color,1.6);
      const p=project(axis);ctx.font='11px sans-serif';ctx.fillStyle=color;ctx.fillText(label,p[0]+4,p[1]-3);
    }
    if(showRegion){
      // Orthographic projection of an explicitly illustrative spherical region.
      const p=project(center),radius=targetRadius*scale;
      if(targetRadius>0){
      ctx.beginPath();ctx.arc(p[0],p[1],radius,0,Math.PI*2);
      ctx.fillStyle='#c79a5330';ctx.fill();ctx.strokeStyle='#b38643';ctx.lineWidth=1.5;ctx.setLineDash([4,3]);ctx.stroke();ctx.setLineDash([]);
      for(const axes of [[0,1],[0,2],[1,2]]){
        let prev=null;
        for(let k=0;k<=32;k++){
          const a=k/32*2*Math.PI,pt=center.slice();
          pt[axes[0]]+=Math.cos(a)*targetRadius;pt[axes[1]]+=Math.sin(a)*targetRadius;
          if(prev)line(prev,pt,'#b3864370',1);prev=pt;
        }
      }
      }
      ctx.fillStyle='#b38643';ctx.beginPath();ctx.arc(p[0],p[1],5,0,Math.PI*2);ctx.fill();
      if(stageTarget){ctx.font='11px sans-serif';ctx.fillText(({microwave:'微波炉',bag:'爆米花袋',bar:'台面'})[stageTarget.key]||stageTarget.key,p[0]+7,p[1]-6);}

    }
    const trails=s.r1ShowTrail===true;
    if(trails){
      for(const side of ['left','right']){
        let previous=null;
        for(let k=0;k<=i;k++){
          if(ticks[k]<tick-120)continue;
          const p=transformPoint(atIndex(k)?.tips[side],ticks[k]);
          if(previous&&p)line(previous,p,side==='left'?'#608cc5aa':'#8c83b9aa',2);
          previous=p||null;
        }
      }
    }
    const sorted=[...actual.lines].sort((a,b)=>(project(a.a)[2]+project(a.b)[2])-(project(b.a)[2]+project(b.b)[2]));
    for(const e of sorted){
      const bad=over.indices.has(e.index),active=sel.indices.has(e.index);
      line(e.a,e.b,bad?'#c33c40':active?'#3979c9':'#8198b5',bad||active?9:6);
    }
    if(over.groups.has('base')){
      const p=project(transformPoint([0,0,0],tick));ctx.strokeStyle='#c33c40';ctx.lineWidth=3;ctx.beginPath();ctx.arc(p[0],p[1],12,0,Math.PI*2);ctx.stroke();
    }
    for(const j of actual.marks){
      const p=project(j.p),active=sel.indices.has(j.index),bad=over.indices.has(j.index),color=bad?'#c33c40':active?'#3979c9':'#607e9f';
      ctx.beginPath();ctx.arc(p[0],p[1],bad?6.5:active?5.5:3,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();
      if(active&&sel.axes){line(j.p,plus(j.p,j.axis.map(v=>v*.16)),color,3);ctx.font='12px sans-serif';ctx.fillStyle=color;ctx.fillText(j.name,p[0]+8,p[1]-8);}
    }
    if(s.r1ShowTarget&&targetPose){
      for(const e of targetPose.lines)line(e.a,e.b,'#bf9159bb',3,true);
      for(const side of ['left','right']){
        const a=actual.tips[side],b=targetPose.tips[side];
        if(a&&b)line(a,b,'#bf9159',1.5,true);
      }
    }
    legend.replaceChildren();
    for(const [color,label] of [['#8198b5','实测'],['#c33c40','越界'],...(sel.label?[['#3979c9',sel.label]]:[]),...(s.r1ShowTarget?[['#bf9159','控制目标']]:[]),...(trails?[['#608cc5','左轨迹'],['#8c83b9','右轨迹']]:[])]){
      const item=diagnosticNode('span'),dot=diagnosticNode('i');dot.style.background=color;item.append(dot,document.createTextNode(label));legend.append(item);
    }
    note.textContent=fixedReady?'':'缺少实测底盘世界位姿 · 仅局部姿态';
    canvas.title=(fixedFrame()?'初始底盘固定坐标系':'随动底盘坐标系')+' · 左键旋转 / 右键或 Shift 拖动平移 / 滚轮缩放'+(trails?' · 近120步双指关节中心轨迹':'');
    const facts=[];
    if(s.tab==='behavior'&&s.behaviorView==='task'&&Array.isArray(c.held)){
      const held=c.held[i];if(held===true||held===false)facts.push(held?'当前对象已抓持':'当前对象未抓持');
    }
    if(s.r1ShowTarget){
      if(!targetPose)facts.push('当前采样步缺少同一步控制目标');
      else {facts.push('橙色为同一步 TE 后关节位置目标（底盘保持实测构型），非原始预测');if(target.over.length)facts.push('未裁剪越限：'+target.over.join('、'));}
    }
    if(s.tab==='visual')facts.push('相机视锥仅在真实相机安装与内参绑定后显示');
    if(s.r1ShowGraspRegion){
      if(showRegion)facts.push(stageTarget?stageTarget.stage+' · 物体原点，非把手/按钮/放置接触点':'袋子原点示意区，非物体尺寸或有效抓取容差');
      else facts.push('当前采样未绑定目标局部位置，不绘制推测范围');
    }
    const limitLabels=items=>items.map(m=>(names[m.group]||m.group)+' '+m.label).join('、');
    if(over.command.length)facts.push('控制指令越界：'+limitLabels(over.command));
    if(over.measured.length)facts.push('实测位置越界：'+limitLabels(over.measured));
    extra.textContent=facts.join(' · ');canvas.title+=(facts.length?' · '+facts.join(' · '):'');
  }
  reset.onclick=()=>{Object.assign(orbit,{yaw:.65,pitch:.23,zoom:1,panX:0,panY:0});paint();};
  const panToggle=diagnosticNode('button','平移');panToggle.type='button';panToggle.setAttribute('aria-pressed','false');views.append(panToggle);
  let panMode=false;panToggle.onclick=()=>{panMode=!panMode;panToggle.setAttribute('aria-pressed',String(panMode));};
  let drag=null;
  canvas.oncontextmenu=e=>e.preventDefault();
  canvas.onpointerdown=e=>{drag={x:e.clientX,y:e.clientY,pan:panMode||e.shiftKey||e.button===1||e.button===2};canvas.setPointerCapture(e.pointerId);};
  canvas.onpointermove=e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    if(drag.pan){const r=canvas.getBoundingClientRect(),ratio=canvas.width/Math.max(1,r.width);orbit.panX+=dx*ratio;orbit.panY+=dy*ratio;}
    else{orbit.yaw+=dx*.012;orbit.pitch=clip(orbit.pitch+dy*.01,-1.55,1.55);}
    drag.x=e.clientX;drag.y=e.clientY;paint();};
  canvas.onpointerup=canvas.onpointercancel=()=>{drag=null;};
  canvas.addEventListener('wheel',e=>{e.preventDefault();orbit.zoom=clip(orbit.zoom*Math.exp(-e.deltaY*.001),.45,3);paint();},{passive:false});
  s.updateCommonPose=paint;paint();
}

