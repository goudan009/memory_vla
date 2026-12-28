/* Explicitly opt-in editor for the Workbench's shared manuscript copy. */
(() => {
  'use strict';
  const root=document.querySelector('[data-paper-reader]');
  if(!root)return;
  const actions=root.querySelector('.reader-review-actions');
  const dialog=root.querySelector('[data-paper-shared]');
  if(!actions||!dialog)return;
  const one=selector=>dialog.querySelector(selector);
  const button=document.createElement('button');
  button.type='button';button.textContent='共享工作稿';button.setAttribute('aria-haspopup','dialog');
  actions.append(button);
  const paperSelect=one('[data-shared-paper]'),sectionSelect=one('[data-shared-section]');
  const text=one('[data-shared-text]'),reason=one('[data-shared-reason]');
  const status=one('[data-shared-status]'),diff=one('[data-shared-diff]');
  const comments=one('[data-shared-comments]'),history=one('[data-shared-history]');
  const previewButton=one('[data-shared-preview]');
  const submit=one('[data-shared-submit]'),more=one('[data-shared-more]');
  let current=null,listing=null,historyOffset=0,pending=null,loading=false;
  const pathKey=path=>JSON.stringify(path||[]);
  const sectionPath=()=>JSON.parse(sectionSelect.value||'[]');
  function say(value){status.textContent=value||'';}
  function setControlsEnabled(enabled){
    paperSelect.disabled=!enabled;sectionSelect.disabled=!enabled;
    text.disabled=!enabled;reason.disabled=!enabled;
    if(previewButton)previewButton.disabled=!enabled;
  }
  function renderEmptyState(message){
    current=null;resetPreview();setControlsEnabled(false);
    const emptyPaper=document.createElement('option');emptyPaper.value='';emptyPaper.textContent='暂无已登记论文';
    paperSelect.replaceChildren(emptyPaper);
    const emptySection=document.createElement('option');emptySection.value='[]';emptySection.textContent='—';
    sectionSelect.replaceChildren(emptySection);
    text.value='';reason.value='';more.hidden=true;
    one('[data-shared-meta]').textContent='当前暂无已登记论文稿件（0 篇）。';
    comments.textContent='暂无已登记论文，无法加载共享批注。';
    history.textContent='暂无章节修订历史。';
    say(message||'当前暂无已登记论文稿件；可通过 MCP 新建未冻结工作稿，然后在此同步编辑。');
  }
  async function request(url,options={}){
    const response=await fetch(url,{cache:'no-store',credentials:'same-origin',mode:'same-origin',redirect:'error',...options});
    const value=await response.json();
    if(!response.ok){const error=new Error(value.error||`HTTP ${response.status}`);error.status=response.status;throw error;}
    return value;
  }
  function scoped(){
    if(!current)throw new Error('尚未读取共享稿件');
    return {paper_id:current.paper_id,revision_id:current.revision_id,
      paper_revision:current.paper_revision,manuscript_sha256:current.manuscript_sha256};
  }
  function resetPreview(){pending=null;submit.disabled=true;diff.replaceChildren();}
  function renderComments(rows){
    comments.replaceChildren();
    if(!rows.length){comments.textContent='本节暂无共享批注。';return;}
    for(const item of rows){
      const card=document.createElement('article');card.className='paper-shared-comment';
      const quote=document.createElement('blockquote');quote.textContent=item.anchor_quote;card.append(quote);
      const field=document.createElement('textarea');field.value=item.body;field.rows=3;field.setAttribute('aria-label','批注内容');
      const save=document.createElement('button');save.type='button';save.textContent='保存批注';
      save.onclick=async()=>{
        try{await commentWrite({action:'update',comment_id:item.comment_id,expected_updated_at:item.updated_at,
          anchor_quote:item.anchor_quote,body:field.value});say('批注已保存并回读验证。');await loadSection();}
        catch(error){say(error.status===409?'批注已被他处修改，请重新读取。':error.message);}
      };
      const remove=document.createElement('button');remove.type='button';remove.textContent='删除批注';
      remove.onclick=async()=>{
        try{await commentWrite({action:'delete',comment_id:item.comment_id,expected_updated_at:item.updated_at,
          anchor_quote:item.anchor_quote,body:''});say('批注已删除并回读验证。');await loadSection();}
        catch(error){say(error.status===409?'批注已被他处修改，请重新读取。':error.message);}
      };
      card.append(field,save,remove);comments.append(card);
    }
  }
  async function commentWrite(values){
    await request('/api/paper-manuscripts/comments',{method:'POST',headers:{'Content-Type':'application/json',
      'X-MemoryVLA-Paper-Intent':'manuscript-comments'},body:JSON.stringify({...scoped(),section_path:sectionPath(),...values})});
    document.dispatchEvent(new CustomEvent('paper:shared-comments',{detail:{paperId:current?.paper_id,source:'panel'}}));
  }
  function addCommentControl(){
    const form=document.createElement('form');form.className='paper-shared-new-comment';
    const quote=document.createElement('input');quote.placeholder='选填：本节中的原文摘录';quote.setAttribute('aria-label','批注原文摘录');
    const body=document.createElement('textarea');body.rows=2;body.placeholder='添加共享批注';body.setAttribute('aria-label','新批注');
    const add=document.createElement('button');add.type='submit';add.textContent='添加批注';form.append(quote,body,add);
    form.onsubmit=async event=>{event.preventDefault();try{
      const anchor=quote.value.trim()||text.value.split(/\n/).map(line=>line.trim()).find(Boolean)||'';
      await commentWrite({action:'create',anchor_quote:anchor,body:body.value});body.value='';quote.value='';
      say('批注已添加并回读验证。');await loadSection();
    }catch(error){say(error.status===409?'原文摘录已变化，请刷新章节后重试。':error.message);}};
    comments.append(form);
  }
  async function loadHistory(reset=true){
    if(reset){historyOffset=0;history.replaceChildren();}
    const params=new URLSearchParams({paper_id:paperSelect.value,section_path:pathKey(sectionPath()),
      offset:String(historyOffset),limit:'20',include_text:'true'});
    const value=await request('/api/paper-manuscripts/history?'+params);
    if(reset)history.replaceChildren();
    for(const row of value.revisions){
      const card=document.createElement('article');card.className='paper-shared-history';
      const heading=document.createElement('strong');heading.textContent=`${row.created_at} · ${row.reason}`;
      const detail=document.createElement('details');const summary=document.createElement('summary');summary.textContent='查看前后差异';
      const before=document.createElement('pre');before.textContent='修改前\n'+row.before;
      const after=document.createElement('pre');after.textContent='修改后\n'+row.after;
      detail.append(summary,before,after);
      const rollback=document.createElement('button');rollback.type='button';rollback.textContent='预览回滚';
      rollback.onclick=()=>preview({rollback_revision_id:row.revision_id});
      card.append(heading,detail,rollback);history.append(card);
    }
    historyOffset=value.next_offset??value.total;more.hidden=value.next_offset===null;
  }
  async function loadSection(){
    if(!paperSelect.value){renderEmptyState(listing?.message);return;}
    resetPreview();say('正在读取共享稿件…');
    const params=new URLSearchParams({paper_id:paperSelect.value});
    const path=sectionPath();if(path.length)params.set('section',pathKey(path));
    const value=await request('/api/paper-manuscripts/content?'+params);
    current=value;
    const selected=value.section?.text??value.text;
    text.value=selected;
    one('[data-shared-meta]').textContent=`${value.source_kind==='local_draft'?'未冻结初稿':'冻结稿'} ${value.revision_id} · 工作稿 SHA-256 ${value.working_sha256}`;
    renderComments(value.comments||[]);addCommentControl();
    await loadHistory(true);say('已与网页及 MCP 共用工作稿同步。');
  }
  async function loadAll(){
    if(loading)return;loading=true;say('正在读取稿件列表…');
    try{
      listing=await request('/api/paper-manuscripts');
      const papers=Array.isArray(listing?.papers)?listing.papers:[];
      if(!papers.length){renderEmptyState(listing?.message);return;}
      setControlsEnabled(true);
      paperSelect.replaceChildren(...papers.map(p=>{
        const option=document.createElement('option');option.value=p.paper_id;
        option.textContent=(p.current?'当前 · ':'')+p.title;return option;
      }));
      if(listing.current_paper_id)paperSelect.value=listing.current_paper_id;
      fillSections();await loadSection();
    }catch(error){say(error.message||'稿件读取失败。');}
    finally{loading=false;}
  }
  function fillSections(){
    const paper=listing?.papers.find(item=>item.paper_id===paperSelect.value);
    const rows=paper?.chapters||[];
    sectionSelect.replaceChildren(...rows.filter(row=>row.path.length).map(row=>{
      const option=document.createElement('option');option.value=pathKey(row.path);
      option.textContent=row.path.join(' / ');return option;
    }));
    if(!sectionSelect.options.length){const option=document.createElement('option');option.value='[]';option.textContent='整稿';sectionSelect.append(option);}
  }
  async function preview(operation=null){
    if(!current){say('当前暂无已登记论文稿件，无法预览修改。');return;}
    try{
      const payload={...scoped(),expected_working_sha256:current.working_sha256,
        section_path:sectionPath(),reason:reason.value,...(operation||{text:text.value})};
      if(!payload.reason.trim())throw new Error('请填写修改原因。');
      const value=await request('/api/paper-manuscripts/update',{method:'POST',headers:{'Content-Type':'application/json',
        'X-MemoryVLA-Paper-Intent':'manuscript-update'},body:JSON.stringify(payload)});
      pending={payload,preview_sha256:value.preview_sha256};
      const before=document.createElement('pre');before.textContent='修改前\n'+value.before;
      const after=document.createElement('pre');after.textContent='修改后\n'+value.after;
      diff.replaceChildren(before,after);submit.disabled=false;say('预览已生成；提交前会再次检查版本与工作稿摘要。');
    }catch(error){resetPreview();say(error.status===409?'稿件已变化，请重新读取后预览。':error.message);}
  }
  button.onclick=()=>{dialog.showModal();void loadAll();};
  one('[data-shared-close]').onclick=()=>dialog.close();
  paperSelect.onchange=()=>{if(!paperSelect.value)return;fillSections();void loadSection();};
  sectionSelect.onchange=()=>{if(!paperSelect.value)return;void loadSection();};
  if(previewButton)previewButton.onclick=()=>preview();
  submit.onclick=async()=>{
    if(!pending)return;
    const work=pending;submit.disabled=true;say('正在提交章节修订…');
    try{
      const result=await request('/api/paper-manuscripts/update',{method:'POST',headers:{'Content-Type':'application/json',
        'X-MemoryVLA-Paper-Intent':'manuscript-update'},body:JSON.stringify({...work.payload,preview:false,preview_sha256:work.preview_sha256})});
      pending=null;await loadSection();say(result.readback?.verified?'章节修订已提交并回读验证。':'提交完成，请核对回读结果。');
    }catch(error){say(error.status===409?'版本冲突：未覆盖他人修改，请重新读取并预览。':error.message);}
  };
  more.onclick=()=>loadHistory(false).catch(error=>say(error.message));
  dialog.addEventListener('close',()=>{pending=null;submit.disabled=true;});
})();
