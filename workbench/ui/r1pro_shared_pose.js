/* Cloud-authored shared R1Pro pose inspector.
 * Embedded by install_shared_pose.py into the existing result viewer.
 * All data are from the same registered episode and the actual URDF tree.
 * Post-TE commands are not raw model predictions or executed joint states.
 */
function diagCommonPoseReset(){
  const host=$('episode-common-pose');
  if(!host)return;
  host.hidden=true;host.replaceChildren();host._selection=null;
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
  title.append(diagnosticNode('strong','3D 机器人姿态'));
  const tickLabel=diagnosticNode('span','','diag-common-note');title.append(tickLabel);host.append(title);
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
  toggle('末端轨迹','r1ShowTrail');
  const reset=diagnosticNode('button','重置视角');reset.type='button';opts.append(reset);
  const canvas=diagnosticNode('canvas');canvas.width=640;canvas.height=420;
  canvas.setAttribute('aria-label','真实 R1Pro 三维运动学姿态');
  host.append(canvas);
  const legend=diagnosticNode('div',null,'diag-common-legend');host.append(legend);
  const note=diagnosticNode('div','','diag-common-note');host.append(note);
  const extra=diagnosticNode('div','','diag-common-note');host.append(extra);
  const ctx=canvas.getContext('2d');
  if(!ctx){note.textContent='浏览器不支持 Canvas 姿态显示';return;}
  const orbit=s.r1orbit||(s.r1orbit={yaw:.65,pitch:.23,zoom:1});
  const model=view.pose_model,controls=view.controls||[];
  const I=[1,0,0,0,1,0,0,0,1];
  const mul=(a,b)=>Array.from({length:9},(_,i)=>{const r=Math.floor(i/3)*3,k=i%3;return a[r]*b[k]+a[r+1]*b[k+3]+a[r+2]*b[k+6];});
  const mv=(a,v)=>[a[0]*v[0]+a[1]*v[1]+a[2]*v[2],a[3]*v[0]+a[4]*v[1]+a[5]*v[2],a[6]*v[0]+a[7]*v[1]+a[8]*v[2]];
  const plus=(a,b)=>a.map((v,i)=>v+b[i]);
  const clip=(v,a,b)=>Math.max(a,Math.min(b,v));
  const rot=(a,t)=>{const [x,y,z]=a,c=Math.cos(t),k=1-c,n=Math.sin(t);return [c+x*x*k,x*y*k-z*n,x*z*k+y*n,c+y*y*k,y*z*k-x*n,z*x*k-y*n,z*y*k+x*n,c+z*z*k];};
  const rpy=v=>mul(rot([0,0,1],v[2]),mul(rot([0,1,0],v[1]),rot([1,0,0],v[0])));
  const edges=model.joints.map(j=>({...j,R:rpy(j.rpy)}));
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
    const tick=nearestDiagnosticTick(ticks,s.tick),i=ticks.indexOf(tick),actual=atIndex(i);
    if(!actual){ctx.clearRect(0,0,canvas.width,canvas.height);note.textContent='当前实测姿态无效';return;}
    const sel=highlight(),target=targetState(q[i],tick);
    targetToggle.disabled=!target?.pose;
    tickLabel.textContent='Step '+tick+(tick!==s.tick?'（偏移 '+(tick-s.tick)+' 步）':'');
    const w=canvas.width,h=canvas.height,scale=205*orbit.zoom;
    function project(p){const x=Math.cos(orbit.yaw)*p[0]-Math.sin(orbit.yaw)*p[1],y=Math.sin(orbit.yaw)*p[0]+Math.cos(orbit.yaw)*p[1],z=p[2]-.85;
      return [w*.5+x*scale,h*.53-(z*Math.cos(orbit.pitch)-y*Math.sin(orbit.pitch))*scale,y*Math.cos(orbit.pitch)+z*Math.sin(orbit.pitch)];}
    ctx.clearRect(0,0,w,h);ctx.lineCap='round';ctx.lineJoin='round';ctx.setLineDash([]);
    const line=(a,b,color,width,dashed=false)=>{const p=project(a),q=project(b);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dashed?[7,5]:[]);ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.stroke();ctx.setLineDash([]);};
    for(let k=-4;k<=4;k++){const t=k*.25;line([-1,t,0],[1,t,0],'#a7b8cc40',1);line([t,-1,0],[t,1,0],'#a7b8cc40',1);}
    const trails=s.r1ShowTrail===true||s.behaviorView==='spatial'&&s.tab==='behavior';
    if(trails){
      for(const side of ['left','right']){
        let previous=null;
        for(let k=0;k<=i;k++){
          if(ticks[k]<tick-120)continue;
          const p=atIndex(k)?.tips[side];
          if(previous&&p)line(previous,p,side==='left'?'#608cc5aa':'#8c83b9aa',2);
          previous=p||null;
        }
      }
    }
    const sorted=[...actual.lines].sort((a,b)=>(project(a.a)[2]+project(a.b)[2])-(project(b.a)[2]+project(b.b)[2]));
    for(const e of sorted)line(e.a,e.b,sel.indices.has(e.index)?'#3979c9':'#8198b5',sel.indices.has(e.index)?9:6);
    for(const j of actual.marks){
      const p=project(j.p),active=sel.indices.has(j.index);ctx.beginPath();ctx.arc(p[0],p[1],active?5.5:3,0,Math.PI*2);ctx.fillStyle=active?'#3979c9':'#607e9f';ctx.fill();
      if(active&&sel.axes){line(j.p,plus(j.p,j.axis.map(v=>v*.16)),'#3979c9',3);ctx.font='12px sans-serif';ctx.fillStyle='#3979c9';ctx.fillText(j.name,p[0]+8,p[1]-8);}
    }
    if(s.r1ShowTarget&&target?.pose){
      for(const e of target.pose.lines)line(e.a,e.b,'#bf9159bb',3,true);
      for(const side of ['left','right']){
        const a=actual.tips[side],b=target.pose.tips[side];
        if(a&&b)line(a,b,'#bf9159',1.5,true);
      }
    }
    legend.replaceChildren();
    for(const [color,label] of [['#8198b5','实测'],...(sel.label?[['#3979c9',sel.label]]:[]),...(s.r1ShowTarget&&target?.pose?[['#bf9159','执行控制目标']]:[]),...(trails?[['#608cc5','左轨迹'],['#8c83b9','右轨迹']]:[])]){
      const item=diagnosticNode('span'),dot=diagnosticNode('i');dot.style.background=color;item.append(dot,document.createTextNode(label));legend.append(item);
    }
    note.textContent='真实 URDF 骨架 · 底盘局部坐标 · 拖动旋转 / 滚轮缩放'+(trails?' · 近120步双指关节中心轨迹（不含底盘运动）':'');
    const facts=[];
    if(s.tab==='behavior'&&s.behaviorView==='task'&&Array.isArray(c.held)){
      const held=c.held[i];if(held===true||held===false)facts.push(held?'当前对象已抓持':'当前对象未抓持');
    }
    if(s.r1ShowTarget){
      if(!target?.pose)facts.push('当前采样步缺少同一步控制目标');
      else {facts.push('橙色为同一步 TE 后关节位置目标（底盘保持实测构型），非原始预测');if(target.over.length)facts.push('未裁剪越限：'+target.over.join('、'));}
    }
    if(s.tab==='visual')facts.push('相机视锥仅在真实相机安装与内参绑定后显示');
    if(s.tab==='behavior'&&s.behaviorView==='spatial')facts.push('未绑定操作参考时不显示虚构目标');
    extra.textContent=facts.join(' · ');
  }
  reset.onclick=()=>{Object.assign(orbit,{yaw:.65,pitch:.23,zoom:1});paint();};
  let drag=null;
  canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);};
  canvas.onpointermove=e=>{if(!drag)return;orbit.yaw+=(e.clientX-drag[0])*.012;orbit.pitch=clip(orbit.pitch+(e.clientY-drag[1])*.01,-1.3,1.3);drag=[e.clientX,e.clientY];paint();};
  canvas.onpointerup=canvas.onpointercancel=()=>{drag=null;};
  canvas.addEventListener('wheel',e=>{e.preventDefault();orbit.zoom=clip(orbit.zoom*Math.exp(-e.deltaY*.001),.45,3);paint();},{passive:false});
  s.updateCommonPose=paint;paint();
}
