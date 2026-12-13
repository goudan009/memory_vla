/* Shared stage-selector lifecycle. Partial execution stays fail-closed. */
(function(root){
  function create(host,kind,onChange=()=>{}){
    let scope=null,component=null,generation=0,previewGeneration=0,pending=false,error=null,lockedSelection=null;
    const body=document.createElement("div"),status=document.createElement("div");
    status.className="stage-selector-summary";status.setAttribute("role","status");
    host.replaceChildren(body,status);host.hidden=true;
    function dispose(){
      generation++;previewGeneration++;scope=null;pending=false;error=null;lockedSelection=null;body.replaceChildren();
      component?.dispose();component=null;status.textContent="";host.hidden=true;
    }
    async function preview(){
      if(kind!=="train"||!component||!scope)return;
      const stride=scope.stride?.()||1, state=component.getState();
      const token=++previewGeneration,gen=generation;
      status.textContent="";
      if(!state.ids.length)return;
      try{
        const q=new URLSearchParams({task:String(scope.task),device:scope.device,sha:state.registry_sha256,stride:String(stride)});
        state.ids.forEach(id=>q.append("stage",id));
        const response=await fetch("/api/b1k2026/stages/preview?"+q,{cache:"no-store"});
        const data=await response.json();
        if(token!==previewGeneration||gen!==generation)return;
        if(!response.ok)throw Error(data.error||"预览失败");
        if(!data.available){status.textContent=data.reason;return;}
        const a=data.splits.train,b=data.splits.validation;
        status.textContent="训练 "+a.selected_episodes+"/"+a.episodes+" 集 · "+a.effective_anchors.toLocaleString()+" 窗口；验证 "+b.effective_anchors.toLocaleString()+" 窗口（只读预览）";
      }catch(e){if(token===previewGeneration&&gen===generation)status.textContent=e.message;}
    }
    async function setScope(next){
      if(!next){dispose();return;}
      const key=JSON.stringify([next.task,next.device,next.trainingScope||null,Object.prototype.hasOwnProperty.call(next,'fixedTrainingSelection'),next.fixedTrainingSelection]);
      if(scope?.key===key){scope.stride=next.stride;return;}
      dispose();scope={...next,key};const token=generation;pending=true;
      try{
        const q=new URLSearchParams({task:String(next.task),device:next.device});
        const response=await fetch("/api/b1k2026/stages/options?"+q,{cache:"no-store"});
        const data=await response.json();
        if(token!==generation)return;
        if(!response.ok)throw Error(data.error||"阶段索引读取失败");
        pending=false;
        if(kind==='train'&&Object.prototype.hasOwnProperty.call(next,'fixedTrainingSelection')){
          const selected=next.fixedTrainingSelection;
          if(selected){
            if(!data.available||data.registry_sha256!==selected.registry_sha256||!selected.stage_ids.every(id=>data.stages?.some(s=>s.stage_id===id)))throw Error('预检阶段绑定已变化');
            lockedSelection={...selected,stage_ids:selected.stage_ids.slice()};
            status.textContent='专项训练 · '+selected.stage_ids.map(id=>data.stages.find(s=>s.stage_id===id).label).join(' / ')+'（随预检锁定）';
          }else status.textContent='完整任务（随预检锁定）';
          host.hidden=false;onChange();return;
        }
        if(kind==="eval"&&next.trainingScope?.kind==="unknown")throw Error("权重训练阶段待核实");
        if(kind==="eval"&&next.trainingScope?.kind==="stage"){
          const s=next.trainingScope;
          if(!data.available||s.registry_sha256!==data.registry_sha256||s.task_id!==next.task||!s.stage_ids?.every(id=>(data.available_stage_ids||data.certified_stage_ids)?.includes(id)))throw Error("权重阶段缺少可用的仿真快照");
          lockedSelection={stage_ids:s.stage_ids.slice(),registry_sha256:s.registry_sha256,execution:"independent",language:s.language};
          status.textContent="专项评估 · "+s.label+"（随权重锁定）";host.hidden=false;onChange();return;
        }
        if(data.available===false)return;
        if(data.available!==true)throw Error("阶段索引响应不完整");
        if(data.task_id!==next.task||data.device!==next.device)throw Error("阶段作用域不匹配");
        component=root.workbenchStageSelector.mount(body,data,kind,()=>{void preview();onChange();});
        host.hidden=false;void preview();onChange();
      }catch(e){
        if(token!==generation)return;
        pending=false;error=e;host.hidden=false;
        status.textContent="阶段索引读取失败："+e.message+"；切换任务或重新加载后重试。";onChange();
      }
    }
    function request(){
      if(pending)throw Error("阶段索引正在读取");
      if(error)throw Error("阶段索引读取失败，请重新加载");
      if(lockedSelection)return {...lockedSelection,stage_ids:lockedSelection.stage_ids.slice()};
      if(!component)return null;
      const result=component.inspect();
      if(!result.ok)throw Error(result.reason);
      return result.selection;
    }
    return {setScope,dispose,preview,request};
  }
  root.workbenchStageScope={create};
})(window);
