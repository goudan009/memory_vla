(() => {
 "use strict";
 const fields=[["objective","在研究什么",600],["verified","已核实的发现",2400],
 ["hypotheses","待验证的假设或阻塞",1600],["next_step","下一步",1600],["sources","证据出处",1800]];
 const cards=new WeakMap();
 const PAPER_TOPIC='rg-paper1-whole-body-motion', PAPER_PARENT='["engineering","b1k2026"]';
 const isPaper=node=>node.id===PAPER_TOPIC&&node.scope==="b1k2026"&&node.kind==="topic"&&node.parent===PAPER_PARENT;
 const paperFields=[["objective","AI 在研究什么",600],["next_step","怎么跑",1600],["verified","Agent 进展",2400]];
 const el=(tag,value)=>{const e=document.createElement(tag);if(value)e.textContent=value;return e;};
 const button=(label,fn)=>{const e=el("button",label);e.type="button";e.onclick=fn;return e;};
 async function request(node, change) {
  const line=node.id;
  const res=await fetch("/api/research-line-memory?line="+encodeURIComponent(line),change?{
   method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(change)
  }:{cache:"no-store"});
  const data=await res.json();
  if(!res.ok||data.schema!=="research-line-memory-v1"||data.line?.id!==line||data.line?.scope!==node.scope||data.line?.kind!==node.kind){
   const error=new Error(data.error||"研究线记忆暂不可用");error.status=res.status;throw error;
  }
  return data;
 }
 function add(host,node) {
  const box=host.parentElement;
  const perLine=cards.get(box)||new Map();cards.set(box,perLine);
  const binding=JSON.stringify([node.scope,node.kind,node.id]);
  if(perLine.has(binding)){host.append(perLine.get(binding));return;}
  const card=el("details");card.className="rg-editor rg-line-memory";card.dataset.line=node.id;
  const paper=isPaper(node);
  const currentFields=paper?paperFields:fields;
  if(paper)card.classList.add("rg-paper-memory");
  const heading=el("summary",paper?"科研记忆":"AI 记忆");
  const body=el("div"), status=el("small");status.setAttribute("role","status");
  card.append(heading,status,body);host.append(card); perLine.set(binding,card);
  if(perLine.size>16)perLine.delete(perLine.keys().next().value);
  let result=null, busy=false, editor=null, stale=false;
  const renderFields=(data,parent)=>{
   for(const [key,label] of fields)if(data?.[key]){
    const name=el("strong",label), text=el("div",data[key]);
    text.style.whiteSpace="pre-wrap";text.style.overflowWrap="anywhere";
    parent.append(name,text);
   }
  };
  function renderPaper(data){
   const current=el("div");current.className="rg-paper-memory-current";
   if(data?.objective)current.append(el("h4","AI 在研究什么"),el("p",data.objective));
   if(data?.next_step){
    const steps=el("ol");
    for(const step of data.next_step.split(/\r?\n/).map(s=>s.trim()).filter(Boolean))
     steps.append(el("li",step.replace(/^\d+[.、)）]\s*/,"")));
    current.append(el("h4","怎么跑"),steps);
   }
   const lines=(data?.verified||"").split(/\r?\n/).map(s=>s.trim()).filter(Boolean);
   if(lines.length){
    const agents=el("ul");agents.className="rg-paper-agent-list";
    for(const line of lines){
     const row=el("li"), split=line.indexOf("｜");
     if(split>0){row.append(el("strong",line.slice(0,split).trim()),el("span",line.slice(split+1).trim()));}
     else row.append(el("span",line));
     agents.append(row);
    }
    current.append(el("h4","Agent 进展"),agents);
   }
   body.append(current);
  }
  function readMode(){
   editor=null;stale=false;body.replaceChildren();
   status.textContent=result.current?"当前记忆 · 第 "+result.revision+" 次更新":"还没有保存记忆";
   const actions=el("div");actions.className="rg-note-actions";
   actions.append(button(result.current?"更新记忆":"记录这条线",()=>edit(result.current)));
   if(result.current)actions.append(button("复制接续摘要", async ()=>{
    try{
     const lines=["科研线："+result.line.title+"（"+result.line.id+"）","当前记忆 #"+result.revision];
     for(const [key,label] of currentFields)if(result.current[key])lines.push(label+"："+result.current[key]);
     await navigator.clipboard.writeText(lines.join("\n"));
     status.textContent="已复制这条线的摘要";
    }catch{status.textContent="暂时不能复制。可直接选中这条线的文字。";}
   }));
   if(paper){renderPaper(result.current);body.append(actions);}
   else{body.append(actions);renderFields(result.current,body);}
   if(result.history.length){
    const history=el("details");history.append(el("summary","修改历史（最近 "+result.history.length+" 条）"));
    for(const old of result.history){
     const entry=el("details"), date=new Date(old.updated_at);
     entry.append(el("summary","第 "+old.revision+" 次 · "+(Number.isNaN(date.valueOf())?old.updated_at:date.toLocaleString())));
     renderFields(old,entry);entry.append(button("以此继续编辑",()=>edit(old)));history.append(entry);
    }
    body.append(history);
   }
  }
  function edit(initial){
   editor={};body.replaceChildren();
   for(const [key,label,max] of currentFields){
    const description=el("label",label);
    const input=el("textarea");input.maxLength=max;input.rows=paper&&key==="verified"?7:2;input.value=initial?.[key]||"";
    if(paper&&key==="verified")input.placeholder="每行：Agent 角色｜一句已核进展或当前卡点";
    description.append(input);body.append(description);editor[key]=input;
   }
   const save=button("保存本次更新",async()=>{
    if(busy||stale)return;
    busy=true;save.disabled=true;status.textContent="正在保存…";
    try{
     const data=Object.fromEntries(fields.map(([key])=>[key,editor[key]?.value??(paper?"":result.current?.[key]??"")]));
     result=await request(node,{line:node.id,expected_revision:result.revision,
      expected_scope:result.line.scope,expected_kind:result.line.kind,memory:data});
     readMode();status.textContent="已保存 · 第 "+result.revision+" 次更新";
    }catch(err){
     status.textContent=err.message;
     if(err.status===409){
      stale=true;
      // Do not rewrite a draft on top of newer text. Keep it visible for reconciliation.
      status.textContent+=" 你这边的草稿仍保留在下方。";
      if(!body.querySelector("[data-line-compare]")){
       const latest=button("查看最新内容",async()=>{
        try{
         const updated=await request(node);
         const compare=el("details");compare.dataset.lineCompare="1";compare.open=true;
         compare.append(el("summary","已保存的最新版本 #"+updated.revision));
         renderFields(updated.current,compare);
         compare.append(button("放弃本页草稿，继续最新版本",()=>{result=updated;readMode();}));
         latest.replaceWith(compare);
        }catch(error){status.textContent=error.message;}
       });latest.dataset.lineCompare="1";body.append(latest);
      }
     }
    }finally{busy=false;save.disabled=stale;}
   });
   body.append(save,button("取消",()=>{if(!busy)readMode();}));
   editor.objective.focus();
  }
  const load=async()=>{
   if(busy)return;
   busy=true;body.replaceChildren();status.textContent="正在读取这条线…";
   try{result=await request(node);readMode();}
   catch(error){status.textContent=error.message;body.append(button("重新读取",load));}
   finally{busy=false;}
  };
  card.ontoggle=()=>{if(card.open&&!result&&!busy)void load();};
  if(paper){card.open=true;void load();}
 }
 window.ResearchLineMemory=Object.freeze({add});
})();
