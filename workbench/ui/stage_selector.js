/* Shared stage selector. Not mounted until verified registry/capabilities arrive. */
(function(root){
const api=(function factory(){
  const own=(obj,key)=>Object.prototype.hasOwnProperty.call(obj,key);
  function init(options, kind){
    if(!["train","eval"].includes(kind))throw Error("Unknown stage selector kind");
    if(!options||!Number.isInteger(options.task_id)||options.task_id<0||
       !/^[a-f0-9]{64}$/.test(options.registry_sha256||"")||!Array.isArray(options.stages)||!options.stages.length)
      throw Error("Invalid stage registry options");
    const stages=options.stages.map(s=>{
      if(typeof s.stage_id!=="string"||!s.stage_id.trim()||typeof s.label!=="string"||!s.label.trim())
        throw Error("Invalid stage descriptor");
      return {stage_id:s.stage_id,label:s.label,episode_count:Number.isInteger(s.episode_count)&&s.episode_count>=0?s.episode_count:null};
    });
    if(new Set(stages.map(s=>s.stage_id)).size!==stages.length)throw Error("Duplicate stage ID");
    const cap=options.stage_capabilities||{};
    return {kind,task_id:options.task_id,registry_sha256:options.registry_sha256,stages,
      capability:cap[kind]===true||options.stage_routes?.[kind]===true,skillLanguage:cap[kind+"_skill_language"]===true,
      certifiedIds:Array.isArray(options.available_stage_ids)&&options.stage_routes?.eval?options.available_stage_ids:(Array.isArray(options.certified_stage_ids)&&options.stage_routes?.eval?options.certified_stage_ids:null),
      sourceEpisode:options.snapshot_source_episode_id??options.certified_source_episode_id,
      ids:stages.map(s=>s.stage_id),execution:"continuous",language:"task",scopeMode:"auto"};
  }
  function consecutive(state){
    const positions=state.stages.map((s,i)=>state.ids.includes(s.stage_id)?i:-1).filter(i=>i>=0);
    return positions.length>0&&positions[positions.length-1]-positions[0]+1===positions.length;
  }
  function change(state, action){
    let ids=state.ids.slice(),execution=state.execution,language=state.language;
    if(action.type==="scope"){
      if(state.kind!=="eval"||!["full","partial"].includes(action.value))throw Error("Invalid evaluation scope");
      if(action.value==="full")return {...state,scopeMode:"full",ids:state.stages.map(s=>s.stage_id),execution:"continuous",language:"task"};
      return {...state,scopeMode:"partial",ids:[],execution:"independent",language:"task"};
    }
    if(action.type==="toggle"){
      if(!state.stages.some(s=>s.stage_id===action.id))throw Error("Unknown stage");
      ids=ids.includes(action.id)?ids.filter(s=>s!==action.id):[...ids,action.id];
    }else if(action.type==="all"){ids=state.stages.map(s=>s.stage_id);}
    else if(action.type==="clear"){ids=[];}
    else if(action.type==="range"){
      const a=state.stages.findIndex(s=>s.stage_id===action.start),b=state.stages.findIndex(s=>s.stage_id===action.end);
      if(a<0||b<0)throw Error("Unknown range boundary");
      ids=state.stages.slice(Math.min(a,b),Math.max(a,b)+1).map(s=>s.stage_id);
    }else if(action.type==="execution"){
      if(state.kind!=="eval"||!["continuous","independent"].includes(action.value))throw Error("Invalid execution");
      execution=action.value;
    }else if(action.type==="language"){
      if(!["task","skill"].includes(action.value))throw Error("Invalid language");
      language=action.value;
    }else throw Error("Unknown selection action");
    ids=state.stages.filter(s=>ids.includes(s.stage_id)).map(s=>s.stage_id);
    const next={...state,ids,execution,language};
    if(state.kind==="eval"&&!consecutive(next))next.execution="independent";
    return next;
  }
  function inspect(state){
    if(!state.ids.length)return {ok:false,reason:"请选择至少一个阶段"};
    const full=state.ids.length===state.stages.length&&state.language==="task"&&
      (state.kind==="train"||state.execution==="continuous");
    if(full&&state.scopeMode==="partial")return {ok:false,reason:"全部阶段连续执行等同完整任务，请切换完整任务或选择独立评估"};
    if(full)return {ok:true,route:"native_full",selection:null};
    if(!state.capability)return {ok:false,reason:"阶段执行尚未验收，仅可预览选择"};
    if(state.language==="skill"&&!state.skillLanguage)return {ok:false,reason:"阶段语言尚未验收"};
    if(state.kind==='eval'&&state.certifiedIds&&state.ids.some(id=>!state.certifiedIds.includes(id)))return {ok:false,reason:'所选阶段缺少原生快照'};
    if(state.kind==="eval"&&state.execution==="continuous"&&!consecutive(state))
      return {ok:false,reason:"非连续阶段必须独立评估"};
    return {ok:true,route:"stage",selection:{stage_ids:state.ids.slice(),
      execution:state.kind==="train"?"continuous":state.execution,
      language:state.language,registry_sha256:state.registry_sha256}};
  }
  function mount(root,options,kind,onChange){
    if(!root||typeof root.replaceChildren!=="function")throw Error("Missing stage selector root");
    let state=init(options,kind),disposed=false;
    if(kind==="eval")state=change(state,{type:"scope",value:"full"});
    const doc=root.ownerDocument;
    function node(tag,text,cls){
      const n=doc.createElement(tag);if(text!=null)n.textContent=text;if(cls)n.className=cls;return n;
    }
    function dispatch(action){
      if(disposed)return;
      state=change(state,action);
      if(kind==="eval"&&state.scopeMode==="partial"&&state.ids.length===1)state={...state,execution:"independent"};
      render();if(onChange)onChange(inspect(state),state);
    }
    function button(text,type){
      const b=node("button",text,"stage-selector-action");b.type="button";
      b.addEventListener("click",()=>dispatch({type}));return b;
    }
    function select(label,items,value,action){
      const wrapper=node("label",null,"stage-selector-option");wrapper.append(node("span",label));
      const s=node("select");
      for(const [v,t,disabled] of items){const o=node("option",t);o.value=v;o.disabled=!!disabled;s.append(o);}
      s.value=value;s.addEventListener("change",()=>dispatch({type:action,value:s.value}));wrapper.append(s);return wrapper;
    }
    function renderEval(){
      const panel=node("section",null,"stage-selector stage-selector-compact");
      panel.setAttribute("aria-label","评估范围");
      function choice(text,key,value,selected,disabled=false,title=""){
        const b=node("button",text,"stage-compact-choice");b.type="button";b.dataset.stageControl=key+":"+value;
        b.setAttribute("aria-pressed",String(selected));b.disabled=disabled;if(title)b.title=title;
        b.addEventListener("click",()=>{if(!b.disabled)dispatch({type:key,value});});return b;
      }
      function group(label,items){const row=node("div",null,"stage-compact-row");row.setAttribute("role","group");row.setAttribute("aria-label",label);row.append(...items);return row;}
      const heading=node("div",null,"stage-compact-head");heading.append(node("span","评估范围","stage-compact-label"));
      heading.append(group("评估范围",[choice("完整任务","scope","full",state.scopeMode==="full"),choice("分段评估","scope","partial",state.scopeMode==="partial",!state.capability,"未验收时不可启动分段评估")]));
      panel.append(heading);
      if(state.scopeMode==="partial"){
        const header=node("div",null,"stage-compact-meta");header.append(node("span","选择阶段 · "+state.ids.length+"/"+state.stages.length));
        const clear=button("清空","clear");clear.dataset.stageControl="clear";clear.disabled=!state.ids.length;header.append(clear);panel.append(header);
        const chips=node("div",null,"stage-compact-grid");chips.setAttribute("role","group");chips.setAttribute("aria-label","选择可用阶段");
        for(const [i,s] of state.stages.entries()){
          const disabled=Boolean(state.certifiedIds&&!state.certifiedIds.includes(s.stage_id));
          const b=node("button",null,"stage-compact-chip");b.type="button";b.dataset.stageControl="stage:"+s.stage_id;
          b.setAttribute("aria-pressed",String(state.ids.includes(s.stage_id)));b.disabled=disabled;
          b.title=disabled?s.label+" · 缺少原生快照":s.label;
          b.append(node("span",String(i+1).padStart(2,"0"),"stage-compact-index"),node("span",s.label,"stage-compact-name"));
          b.addEventListener("click",()=>{if(!b.disabled)dispatch({type:"toggle",id:s.stage_id});});chips.append(b);
        }
        panel.append(chips);
        if(state.certifiedIds&&state.certifiedIds.length<state.stages.length)panel.append(node("small","灰色阶段缺少快照，暂不可选","stage-compact-note"));
        if(state.ids.length>1){const line=node("div",null,"stage-compact-head");line.append(node("span","执行方式","stage-compact-label"),group("执行方式",[choice("独立评估","execution","independent",state.execution==="independent"),choice("连续执行","execution","continuous",state.execution==="continuous",!consecutive(state),"仅连续阶段可连续执行")]));panel.append(line);}
        if(state.skillLanguage){const line=node("div",null,"stage-compact-head");line.append(node("span","语言条件","stage-compact-label"),group("语言条件",[choice("原始任务","language","task",state.language==="task"),choice("阶段指令","language","skill",state.language==="skill")]));panel.append(line);}
        const status=inspect(state),summary=node("div",status.ok?`重建诊断 · 示教 ${state.sourceEpisode??"待核对"} · 非官方测试实例`:status.reason,"stage-selector-summary");
        summary.setAttribute("role","status");summary.dataset.state=status.ok?"ready":"error";panel.append(summary);
      }
      const focused=doc.activeElement?.dataset?.stageControl;
      root.replaceChildren(panel);
      if(focused){const next=[...root.querySelectorAll("[data-stage-control]")].find(n=>n.dataset.stageControl===focused);if(next&&!next.disabled)next.focus();}
    }
    function render(){
      if(kind==="eval"){renderEval();return;}
      const panel=node("section",null,"stage-selector");
      panel.setAttribute("aria-label","任务阶段");
      const head=node("div",null,"stage-selector-head");
      head.append(node("strong","任务阶段"),node("span",state.ids.length+" / "+state.stages.length,"stage-selector-count"),button("全选","all"),button("清空","clear"));
      panel.append(head);
      const list=node("div",null,"stage-selector-list");
      for(const [i,s] of state.stages.entries()){
        const label=node("label",null,"stage-selector-item");const input=node("input");
        input.type="checkbox";input.checked=state.ids.includes(s.stage_id);
        input.addEventListener("change",()=>dispatch({type:"toggle",id:s.stage_id}));
        label.append(input,node("span",String(i+1).padStart(2,"0"),"stage-selector-ordinal"),node("span",s.label,"stage-selector-label"));
        if(s.episode_count!==null)label.append(node("small",s.episode_count+" 条","stage-selector-count"));
        list.append(label);
      }
      panel.append(list);
      if(state.kind==="eval")panel.append(select("执行方式",[["continuous","连续执行",!consecutive(state)],["independent","逐阶段独立"]],state.execution,"execution"));
      panel.append(select("语言条件",[["task","原始任务"],["skill","阶段指令",!state.skillLanguage]],state.language,"language"));
      const status=inspect(state);
      const summary=node("div",status.ok?(status.route==="native_full"?"完整任务 · 原始执行链路":state.kind==='train'?"已选 "+state.ids.length+" 个阶段 · 提交时校验预检":`重建诊断 · 示教 ${state.sourceEpisode??'待核对'} · 非官方测试实例`):status.reason,"stage-selector-summary");
      summary.setAttribute("role","status");panel.append(summary);
      // Restore keyboard focus after re-render when possible.
      const active=doc.activeElement, focusedIndex=Array.from(root.querySelectorAll("input,button,select")).indexOf(active);
      root.replaceChildren(panel);
      if(focusedIndex>=0){const focusable=root.querySelectorAll("input,button,select")[focusedIndex];if(focusable&&!focusable.disabled)focusable.focus();}
    }
    render();
    return {getState:()=>({...state,ids:state.ids.slice(),stages:state.stages.map(s=>({...s}))}),
      inspect:()=>inspect(state),dispatch,dispose:()=>{disposed=true;root.replaceChildren();}};
  }
  return {init,change,inspect,consecutive,mount};
})();
if(typeof module!=="undefined"&&module.exports)module.exports=api;
else root.workbenchStageSelector=api;
})(typeof window==="undefined"?globalThis:window);
