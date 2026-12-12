/* Native Workbench storage and transfer API, no independent file backend. */
(() => {
  'use strict';
  const $=id=>document.getElementById(id);
  let pending=null,crossPlan=null,offset=0,rootList=[],treeHost=null,busy=false,epoch=0,browseSeq=0,editable=null;
  const readOnly=new Set(['read','versions','version_read']);
  const size=n=>n==null?'—':n>=1e9?(n/1e9).toFixed(2)+' GB':n>=1e6?(n/1e6).toFixed(2)+' MB':n>=1024?(n/1024).toFixed(1)+' KiB':n+' B';
  const show=(id,value)=>{$(id).textContent=typeof value==='string'?value:JSON.stringify(value,null,2)};
  const rpc=async(url,body)=>{
    const response=await fetch(url,body===undefined?{cache:'no-store'}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const result=await response.json();
    if(!response.ok||result.error)throw Error(result.error||('HTTP '+response.status));
    return result;
  };
  const file=(req,host=$('host').value)=>rpc('/api/registry/storage',{host,action:'file_manage',file_request:req});
  const transfers=(query)=>rpc('/api/resources/transfers?'+new URLSearchParams(query));
  const transferWrite=req=>rpc('/api/resources/transfers',req);
  function action(id,output,fn){
    $(id).addEventListener('click',async()=>{
      if(busy)return;busy=true;$(id).disabled=true;
      try{await fn()}catch(error){show(output,'操作未确认：'+error.message+'。请查询原事务状态，不要盲目重试。')}
      finally{busy=false;$(id).disabled=(id==='commit'&&!pending)||(id==='recipe-start'&&!crossPlan);}
    });
  }
  function invalidate(){epoch++;pending=null;$('commit').disabled=true}
  function invalidateCross(){crossPlan=null;$('recipe-start').disabled=true}
  function clearFile(){editable=null;$('hash').value='';$('version').replaceChildren();$('content').value=''}
  function choose(path){$('path').value=path;show('selection',path);clearFile();invalidate()}
  function opt(value,label){const node=document.createElement('option');node.value=value;node.textContent=label;return node}
  async function roots(){
    const host=$('host').value,seq=++browseSeq;
    const r=await file({op:'roots'},host);
    if(seq!==browseSeq||host!==$('host').value)return;
    rootList=r.roots||[];
    $('root').replaceChildren(...rootList.map(row=>opt(row.path,row.path+(row.exists?'':'（未创建）'))));
    $('dir').value=(rootList[0]&&rootList[0].path)||'';$('entries').replaceChildren();choose($('dir').value);offset=0;
    if(rootList[0]&&rootList[0].exists)await browse();
  }
  async function browse(){
    const path=$('dir').value.trim(),host=$('host').value,page=offset,seq=++browseSeq;
    const r=await file({op:'list',path,offset:page,limit:100},host);
    if(seq!==browseSeq||host!==$('host').value||path!==$('dir').value.trim())return;
    $('entries').replaceChildren(...r.entries.map(row=>{
      const button=document.createElement('button');button.className='entry';button.type='button';
      button.textContent=(row.kind==='directory'?'▸ ':'')+row.name+' · '+size(row.size);
      button.disabled=!!row.is_symlink;
      button.onclick=()=>{choose(row.path);if(row.kind==='directory'){$('dir').value=row.path;offset=0;void browse().catch(e=>show('result',e.message))}};
      return button;
    }));
    $('prev').disabled=offset===0;$('next').disabled=offset+r.entries.length>=r.total;
    show('selection',path+' · '+r.total+' 项');
  }
  function fields(){
    const op=$('op').value;
    $('dest-field').hidden=!['copy','move','tree_copy'].includes(op);
    $('target-field').hidden=op!=='cross_register';
    $('text-field').hidden=!['edit','write','read','version_read'].includes(op);
    $('hash-field').hidden=!['edit','version_restore','read'].includes(op);
    $('version-field').hidden=!['versions','version_read','version_restore'].includes(op);
    invalidate();
  }
  function recordVersions(r){
    $('version').replaceChildren(...r.entries.map(row=>opt(row.version_token,new Date(row.recorded_at*1000).toLocaleString()+' · '+size(row.size)+' · '+row.sha256.slice(0,10))));
  }
  function buildRequest(){
    const op=$('op').value,path=$('path').value.trim(),req={op,path};
    if(!path)throw Error('请选择路径');
    if(['copy','move','tree_copy'].includes(op))req.destination=$('destination').value.trim();
    if(['write','edit'].includes(op))req.text=$('content').value;
    if(['edit','version_restore'].includes(op)){
      if(!editable||editable.host!==$('host').value||editable.path!==path||!$('hash').value)throw Error('先读取当前完整 UTF-8 小文件，获取内容校验值');
      req.expected_sha256=$('hash').value;
    }
    if(['version_read','version_restore'].includes(op)){
      req.version_token=$('version').value;if(!req.version_token)throw Error('先查询历史版本');
    }
    if(op==='cross_register')req.target_host=$('target-host').value;
    else if(!readOnly.has(op))req.transaction_id='ui-'+Array.from(crypto.getRandomValues(new Uint8Array(16)),x=>x.toString(16).padStart(2,'0')).join('');
    return req;
  }
  async function prepare(){
    invalidate();
    const req=buildRequest(),host=$('host').value,generation=epoch;
    const r=await file(readOnly.has(req.op)?req:{...req,preview:true},host);
    if(generation!==epoch||host!==$('host').value)return;
    if(req.op==='read'){
      const complete=r.next_offset==null&&r.size<=32768;
      let valid=false;
      if(complete&&r.base64){
        try{new TextDecoder('utf-8',{fatal:true}).decode(Uint8Array.from(atob(r.base64),c=>c.charCodeAt(0)));valid=!r.text.includes('\x00')}catch{}
      }else if(complete&&r.size===0)valid=true;
      editable=valid?{host,path:req.path}:null;
      $('hash').value=valid?r.sha256:'';$('content').value=r.text||'';
      show('result',{size:r.size,sha256:r.sha256,next_offset:r.next_offset,editable:valid,note:valid?'完整文本可编辑':'仅预览；大文件或二进制文件不可在此编辑'});
    }
    else if(req.op==='versions'){recordVersions(r);show('result',{total:r.total,unavailable_records:r.unavailable_records})}
    else if(req.op==='version_read'){$('content').value=r.text||'';show('result',{sha256:r.sha256,size:r.size})}
    else if(r.state==='preview'&&r.token){pending={host,req,token:r.token};$('commit').disabled=false;show('result',r)}
    else show('result',r);
  }
  async function commit(){
    if(!pending)return;
    const p=pending;
    if(!confirm('执行已预览的 '+p.req.op+' 操作？'))return;
    invalidate();
    // Retain the exact transaction identity even if the HTTP response is lost.
    const identity={host:p.host,path:p.req.path,token:p.token,operation:p.req.op};
    show('last-transaction',identity);
    if(p.req.op==='tree_copy'){
      treeHost=p.host;$('tree-path').value=p.req.path;$('tree-token').value=p.token;$('tree-source-id').value=p.req.source_id||'';
    }
    const r=await file({...p.req,preview:false,token:p.token},p.host);
    show('result',r);
    if(p.req.op==='tree_copy'){
      treeHost=p.host;$('tree-path').value=p.req.path;$('tree-token').value=p.token;$('tree-source-id').value=p.req.source_id||'';
      showTree(r);
    }else if(p.req.op==='cross_register'&&r.state==='complete'){
      await loadRecipes(r.recipe_id);show('cross-result','已登记任务，执行传输预检后启动。');
    }else if(r.state==='complete'){
      if(p.host===$('host').value&&p.req.path===$('path').value.trim()){
        if(['edit','version_restore','write'].includes(p.req.op)){editable=null;$('hash').value='';}
        await browse().catch(()=>{});
      }
    }
  }
  function showTree(r){show('tree-result',r);$('tree-progress').value=r.progress_percent||0}
  async function treeAction(op){
    const path=$('tree-path').value.trim(),token=$('tree-token').value.trim(),source_id=$('tree-source-id').value.trim();
    if(!path||!/^[a-f0-9]{64}$/.test(token))throw Error('需要完整源路径及事务摘要');
    const req={op,path,token};if(source_id)req.source_id=source_id;
    const query=['tree_status','tree_residue'].includes(op);
    if(!query){if(!confirm('对当前迁移事务执行 '+op+'？'))return;req.preview=false;}
    showTree(await file(req,treeHost||$('host').value));
  }
  async function loadRecipes(select){
    invalidateCross();
    const r=await transfers({action:'options'});
    $('recipe').replaceChildren(...r.recipes.map(row=>opt(row.id,row.source_host+' → '+row.target_host+' · '+row.id)));
    if(select)$('recipe').value=select;
  }
  function showCross(r){
    show('cross-result',r);
    const n=r.total_bytes||0;
    $('cross-progress').value=r.status==='complete'||r.status==='existing'?100:n?Math.min(100,100*(r.transferred_bytes||0)/n):0;
  }
  $('host').onchange=()=>{browseSeq++;clearFile();invalidate();$('entries').replaceChildren();void roots().catch(e=>show('result',e.message))};
  $('root').onchange=()=>{$('dir').value=$('root').value;choose($('dir').value);offset=0;void browse().catch(e=>show('result',e.message))};
  $('op').onchange=fields;
  for(const id of ['path','destination','content','target-host','version'])$(id).addEventListener('input',()=>{if(id==='path')clearFile();invalidate()});
  $('dir').oninput=()=>{browseSeq++;offset=0};
  $('tree-path').oninput=$('tree-token').oninput=$('tree-source-id').oninput=()=>{treeHost=null};
  $('recipe').onchange=invalidateCross;
  action('roots','result',roots);action('browse','result',async()=>{offset=0;await browse()});
  action('up','result',async()=>{const path=$('dir').value.replace(/\/[^/]+\/?$/,'');if(rootList.some(r=>path===r.path||path.startsWith(r.path+'/'))){$('dir').value=path;offset=0;await browse()}});
  action('prev','result',async()=>{offset=Math.max(0,offset-100);await browse()});action('next','result',async()=>{offset+=100;await browse()});
  action('prepare','result',prepare);action('commit','result',commit);
  for(const op of ['status','run','pause','resume','cancel','residue'])action('tree-'+op,'tree-result',()=>treeAction('tree_'+op));
  action('recipe-refresh','cross-result',()=>loadRecipes());
  action('recipe-status','cross-result',async()=>showCross(await transfers({action:'status',recipe_id:$('recipe').value})));
  action('recipe-preview','cross-result',async()=>{invalidateCross();const id=$('recipe').value;if(!id)throw Error('请选择任务');const r=await transferWrite({action:'preview',recipe_id:id});if($('recipe').value!==id)return;showCross(r);if(r.job_id){crossPlan={id,job:r.job_id};$('recipe-start').disabled=false}});
  action('recipe-start','cross-result',async()=>{if(!crossPlan||!confirm('启动已预检的跨设备复制任务？'))return;const p=crossPlan;invalidateCross();showCross(await transferWrite({action:'start',recipe_id:p.id,expected_job_id:p.job}))});
  fields();void roots().catch(e=>show('result',e.message));void loadRecipes().catch(e=>show('cross-result',e.message));
})();
