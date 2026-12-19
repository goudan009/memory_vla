/* Local-only, revision-bound manuscript annotations. Never writes to the workbench or GitHub. */
(() => {
  'use strict';
  const schema = 'memoryvla.paper-review.local.v1';
  const cleanId = /^[A-Za-z0-9_-]{1,128}$/;
  const commitId = /^[a-f0-9]{40}$/;
  const selector = 'p[data-paper-block][id],p[id^="paper-block-"][data-paper-section]';
  const maxNotes = 160, maxBody = 3000, maxQuote = 600, contextWidth = 80;
  const byId = id => document.getElementById(id);
  function element(tag, content, className) {
    const node = document.createElement(tag);
    if (content != null) node.textContent = content;
    if (className) node.className = className;
    return node;
  }
  function button(label, flag) {
    const node = element('button', label, 'paper-note-btn');
    node.type = 'button';
    if (flag) node.setAttribute('data-paper-' + flag, '');
    return node;
  }
  function nonempty(value, limit) {
    return typeof value === 'string' && value.trim() && value.length <= limit;
  }
  function storageBase(context) {
    if (!cleanId.test(context?.paperId || '') || !cleanId.test(context?.revisionId || '') ||
        !commitId.test(context?.revisionSha || '')) return null;
    return ['memoryvla', 'paper-review', 'v1', context.paperId, context.revisionId, context.revisionSha].join(':');
  }
  function sameScope(note, context) {
    return note?.paperId === context?.paperId && note?.revisionId === context?.revisionId &&
      note?.revisionSha === context?.revisionSha;
  }
  function isAnchor(anchor, context) {
    return Boolean(sameScope(anchor, context) && cleanId.test(anchor.paragraphId || '') &&
      cleanId.test(anchor.headingId || '') && nonempty(anchor.heading,240) &&
      nonempty(anchor.quote, maxQuote) &&
      typeof anchor.prefix === 'string' && anchor.prefix.length <= contextWidth &&
      typeof anchor.suffix === 'string' && anchor.suffix.length <= contextWidth &&
      Number.isInteger(anchor.start) && Number.isInteger(anchor.end) &&
      anchor.start >= 0 && anchor.end - anchor.start === anchor.quote.length);
  }
  function exactAnchor(value, anchor, section) {
    return anchor.heading === section && anchor.end <= value.length &&
      value.slice(anchor.start, anchor.end) === anchor.quote &&
      value.slice(Math.max(0, anchor.start - contextWidth), anchor.start) === anchor.prefix &&
      value.slice(anchor.end, anchor.end + contextWidth) === anchor.suffix;
  }
  function makeAnchor(context, paragraphId, headingId, heading, text, start, end) {
    let quote = text.slice(start, end);
    if (!nonempty(quote, maxQuote)) return null;
    const value = {paperId:context.paperId, revisionId:context.revisionId, revisionSha:context.revisionSha,
      paragraphId, headingId, heading, quote, start, end,
      prefix:text.slice(Math.max(0,start-contextWidth),start), suffix:text.slice(end,end+contextWidth)};
    return isAnchor(value, context) ? value : null;
  }
  function safeNotes(raw, context) {
    const rows = Array.isArray(raw?.notes) ? raw.notes : [];
    const ids = new Set();
    return rows.slice(0,maxNotes).filter(note => {
      if (!isAnchor(note,context) || !cleanId.test(note.id || '') || ids.has(note.id) ||
          !nonempty(note.body,maxBody) || !nonempty(note.createdAt,50) || !nonempty(note.updatedAt,50)) return false;
      ids.add(note.id);
      return true;
    });
  }
  // Pure tests can load the same data and anchoring primitives in Node.
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {schema, storageBase, exactAnchor, makeAnchor, safeNotes};
    return;
  }
  const panel = byId('paper-review-notes'), content = byId('paper-review-notes-content');
  const layout = byId('paper-layout'), toggle = byId('paper-notes-toggle'), close = byId('close-paper-notes');
  if (!panel || !content || !toggle || !layout) return;
  const wide = matchMedia('(min-width:1100px)');
  let ctx, key, firstBlock, composer, composerNodes, lastFocus, toolbar, lastAnchor, storageNotice = '', selected = new Set();
  let nonce = 0;
  const id = () => globalThis.crypto?.randomUUID?.() || 'note-'+Date.now().toString(36)+'-'+(++nonce)+'-'+Math.random().toString(36).slice(2,10);
  function notify(message) {
    storageNotice = message || '';
    const messageNode = content.querySelector('#paper-review-message');
    if (messageNode) messageNode.textContent = storageNotice;
  }
  function read(discriminator = '') {
    try {
      const raw = localStorage.getItem(key+discriminator);
      return raw ? JSON.parse(raw) : null;
    } catch (_) {
      notify('读取本机批注失败。浏览器可能禁止了本地存储。');
      return null;
    }
  }
  function write(value, discriminator = '') {
    try {
      if (value == null) localStorage.removeItem(key+discriminator);
      else localStorage.setItem(key+discriminator, JSON.stringify(value));
      return true;
    } catch (_) {
      notify('本机保存失败。请保留当前页面，并先复制批注内容。');
      return false;
    }
  }
  function saved() {
    const raw = read();
    return raw?.schema === schema ? safeNotes(raw,ctx) : [];
  }
  function receipts() {
    const raw = read(':receipts');
    return Array.isArray(raw) ? raw.slice(0,4*maxNotes).filter(r => r && cleanId.test(r.commentId || '') &&
      nonempty(r.noteUpdatedAt,50) && nonempty(r.why,8000) &&
      ['applied','partial','rejected','needs_confirm'].includes(r.resolution)) : [];
  }
  function paragraphById(anchor) {
    const block = byId(anchor.paragraphId);
    return block && ctx.content?.contains(block) && block.matches(selector) ? block : null;
  }
  function sectionHeading(block) { return block.dataset.paperSection || '稿件开头'; }
  function sectionId(block) { return block.dataset.paperHeadingId || 'paper-opening'; }
  function anchored(anchor) {
    const block = paragraphById(anchor);
    if (!block) return false;
    return anchor.headingId === sectionId(block) && exactAnchor(block.textContent, anchor, sectionHeading(block));
  }
  function currentWrite() {
    return ctx?.current === true && (!ctx.mode || ['read','body','reading','text','正文'].includes(ctx.mode));
  }
  function hideToolbar() {
    toolbar?.remove();
    toolbar = null;
    lastAnchor = null;
  }
  function open(resetFocus = true) {
    if (!key) return;
    if (panel.hidden) {
      lastFocus = document.activeElement;
      panel.hidden = false;
      toggle.setAttribute('aria-expanded','true');
      layout.classList.add('with-notes');
      document.dispatchEvent(new CustomEvent('paper:notes-opened'));
      render();
    }
    if (resetFocus) {
      const target = close || panel;
      target.focus({preventScroll:true});
      if (!wide.matches) panel.scrollIntoView({block:'start'});
    }
  }
  function dismiss(restoreFocus = true) {
    if (panel.hidden) return;
    syncDraft();
    panel.hidden = true;
    toggle.setAttribute('aria-expanded','false');
    layout.classList.remove('with-notes');
    document.dispatchEvent(new CustomEvent('paper:notes-closed'));
    if (restoreFocus) (lastFocus?.isConnected ? lastFocus : toggle)?.focus({preventScroll:wide.matches});
  }
  function syncDraft() {
    if (!key || !composer || !composerNodes?.textarea) return;
    const body = composerNodes.textarea.value;
    if (!body.trim()) write(null,':draft');
    else write({...composer,body},':draft');
  }
  function begin(anchor, editing = null) {
    if (!key || !currentWrite() || !isAnchor(anchor,ctx) || !anchored(anchor)) return;
    open(false);
    if (composer && composerNodes?.textarea?.value.trim()) {
      // One in-flight draft per frozen version. Keep it rather than replace it on another click.
      notify('还有未保存的批注。请先保存或放弃这条批注。');
      composerNodes.textarea.focus();
      return;
    }
    composer = {anchor, body:editing?.body || '', noteId:editing?.id || null, previousEdit:editing?.updatedAt || null};
    if (editing) write(composer,':draft');
    render();
    composerNodes.textarea.focus({preventScroll:true});
    if (!wide.matches) panel.scrollIntoView({block:'start'});
  }
  function submit() {
    if (!key || !currentWrite() || !composer || !composerNodes) return;
    const body = composerNodes.textarea.value.trim();
    if (!body) { notify('请先输入批注内容。'); composerNodes.textarea.focus(); return; }
    if (!anchored(composer.anchor)) { notify('原文未能核对。批注草稿已保留，未保存到其他位置。'); return; }
    const rows = saved();
    const existing=composer.noteId&&rows.find(note=>note.id===composer.noteId);
    if (composer.noteId && (!existing || existing.updatedAt!==composer.previousEdit)) {
      notify('此批注已在另一页面改动。草稿仍保留，未覆盖另一版。'); return;
    }
    if (!existing && rows.length >= maxNotes) { notify('这一版的本机批注已达到上限。'); return; }
    const now = new Date().toISOString();
    const note = {...composer.anchor, id:existing?.id || id(), body,
      createdAt:existing?.createdAt || now, updatedAt:now, status:'pending'};
    const next=existing?rows.map(row=>row.id===note.id?note:row):[...rows,note];
    if (!write({schema,notes:next})) return;
    if (!write(null,':draft')) {
      notify('批注已保存，但本机草稿副本未清除。请先保留页面。');
      return;
    }
    composer = null;
    selected.add(note.id);
    notify('已保存在此浏览器，尚未交给 AI。');
    render();
    content.querySelector('[data-paper-note-id="'+note.id+'"]')?.querySelector('button')?.focus({preventScroll:true});
  }
  function ensureComposer() {
    const form = element('form');
    form.id = 'paper-review-compose';
    const composeHeading = element('h3',composer.noteId?'编辑已保存批注':'新批注');
    const label = element('label','给这句原文的意见');
    label.htmlFor = 'paper-review-body';
    const textarea = element('textarea');
    textarea.id = label.htmlFor;
    textarea.maxLength = maxBody;
    textarea.rows = 5;
    textarea.placeholder = '例：把这句的判断限定在已验证的抓袋阶段。';
    textarea.value = composer.body || '';
    textarea.addEventListener('input',() => {composer.body=textarea.value; syncDraft();});
    textarea.addEventListener('keydown', event => {
      if ((event.ctrlKey || event.metaKey) && event.key==='Enter') {event.preventDefault(); submit();}
    });
    const actions = element('div',null,'paper-note-actions');
    const save = button(composer.noteId?'更新批注':'保存批注','save-note'), cancel = button('放弃草稿','cancel-note');
    save.type='submit';
    save.classList.add('primary');
    cancel.onclick = () => {
      if (textarea.value.trim() && !window.confirm('放弃这条未保存的批注草稿？')) return;
      if (!write(null,':draft')) return;
      composer = null;
      notify('');
      render();
    };
    const source = element('blockquote', composer.anchor.quote, 'paper-note-quote');
    const detail = element('p', composer.anchor.heading || '稿件开头','paper-note-muted');
    if (!anchored(composer.anchor)) {
      save.disabled = true;
      form.append(element('p','草稿所指原文位置待核对，不会自动挪到新段落。','paper-note-warning'));
    }
    actions.append(save,cancel);
    form.append(composeHeading,detail,source,label,textarea,actions);
    form.onsubmit=event=>{event.preventDefault();submit();};
    composerNodes = {textarea};
    content.append(form);
  }
  function receiptFor(note, records) {
    return records.filter(r=>r.commentId===note.id && r.noteUpdatedAt===note.updatedAt).at(-1);
  }
  function exportPacket(kind) {
    const handoff = window.paperReviewHandoff;
    if (!handoff) {notify('AI 交接模块还未加载。');return;}
    try {
      const rows = saved().map(note => ({...note, anchorState:anchored(note)?'exact':'needs_review'}));
      const selectedIds = rows.filter(x => selected.has(x.id)).map(x=>x.id);
      const packet = handoff.buildHandoff(ctx, rows, {selectedIds, comparison:ctx.comparison || null});
      handoff.download((ctx.paperId+'-'+ctx.revisionId).slice(0,85)+'-review.'+(kind==='json'?'json':'md'),
        kind==='json'?packet.packet:packet.markdown);
      notify('已导出所选批注。文件需由你自行交给 AI，没有自动发送。');
    } catch (error) { notify(error.message || '批注暂不能导出。'); }
  }
  async function importFile(input) {
    const handoff = window.paperReviewHandoff, file=input.files?.[0];
    input.value='';
    if (!file || !handoff) return;
    if (file.size>512*1024) {notify('回执文件太大，请逐批导入。');return;}
    const scope = key, selectedContext=ctx;
    try {
      const parsed = await file.text();
      if (scope!==key || selectedContext!==ctx) return;
      const result=handoff.parseReceipts(parsed,ctx,saved(),ctx.knownRevisions||[]);
      if (!result?.receipts?.length) throw new Error('没有可对应的回执。');
      const next = receipts();
      const signature=r=>JSON.stringify([r.id,r.resolution,r.why,r.resultRevision?.id||null,r.resultRevision?.sha||null]);
      const seen = new Set(next.map(signature));
      for (const r of result.receipts) if (!seen.has(signature(r))) { next.push(r); seen.add(signature(r)); }
      if (next.length>4*maxNotes) throw new Error('本机回执已达到上限。');
      if (!write(next,':receipts')) return;
      notify('已导入 AI 处理回执，未更改稿件，也不代表作者确认。');
      render();
    } catch (error) { notify(error.message || '回执暂不能导入。'); }
  }
  function noteItem(note, records, refreshControls) {
    const item=element('li',null,'paper-note-card');
    item.setAttribute('data-paper-note-id',note.id);
    const line=element('div',null,'paper-note-line');
    const isExact=anchored(note);
    const label=element('strong',note.heading||'稿件开头');
    const jump=button('跳到原文','jump-note');
    jump.disabled=!isExact;
    jump.onclick=()=>{
      const paragraph=paragraphById(note);
      if (!paragraph || !anchored(note)) {notify('原文位置待核对。');return;}
      paragraph.classList.add('paper-note-target');
      paragraph.scrollIntoView({block:'center'});
      if (!paragraph.hasAttribute('tabindex')) paragraph.tabIndex=-1;
      paragraph.focus({preventScroll:true});
      setTimeout(()=>paragraph.classList.remove('paper-note-target'),1800);
    };
    line.append(label,jump);
    if (isExact && currentWrite()) {
      const edit=button('编辑','edit-note');
      edit.onclick=()=>begin(note,note);
      line.append(edit);
    }
    const source=element('blockquote',note.quote,'paper-note-quote');
    const body=element('p',note.body,'paper-note-body');
    item.append(line,source,body);
    if (!isExact) item.append(element('p','原文位置待核对，不会自动移到其他段落。','paper-note-warning'));
    const receipt=receiptFor(note, records);
    if (receipt) {
      item.append(element('p',window.paperReviewHandoff?.receiptLabel(receipt) || 'AI 已提交处理回执（未确认）','paper-note-receipt'),
        element('p',receipt.why,'paper-note-body'));
    }
    if (isExact && currentWrite()) {
      const choose=element('input');
      choose.type='checkbox'; choose.checked=selected.has(note.id);
      const pick=element('label',' 选入交接包'); pick.prepend(choose);
      choose.onchange=()=>{ if (choose.checked) selected.add(note.id); else selected.delete(note.id); refreshControls(); };
      item.append(pick);
    }
    return item;
  }
  function render() {
    if (panel.hidden || !key) return;
    content.replaceChildren();
    composerNodes=null;
    const info=element('p','批注和草稿仅存此浏览器，不写工作台或 GitHub。导出文件后，需你自行交给 AI。','paper-note-muted');
    const message=element('p',storageNotice,'paper-note-message');
    message.id='paper-review-message'; message.role='status';
    content.append(info,message);
    if (!currentWrite()) content.append(element('p',ctx.current?'返回正文后可按原句添加批注。':'历史稿只读。新批注请切回当前稿。','paper-note-muted'));
    if (composer && currentWrite()) ensureComposer();
    const records=receipts(), notes=saved();
    const json=button('导出 JSON','export-notes');
    const md=button('导出给 AI（Markdown）','export-markdown');
    const input=element('input');
    input.type='file'; input.accept='.json,application/json'; input.hidden=true;
    input.setAttribute('data-paper-import-receipts','');
    const upload=button('导入 AI 回执','import-notes');
    upload.onclick=()=>input.click();
    input.onchange=()=>void importFile(input);
    json.onclick=()=>exportPacket('json');
    md.onclick=()=>exportPacket('md');
    const controls=element('div',null,'paper-note-actions');
    controls.append(md,json,upload,input);
    const refreshControls=()=>{
      const has=notes.some(note=> selected.has(note.id) && anchored(note));
      json.disabled=md.disabled= !currentWrite() || !has;
    };
    refreshControls();
    if (currentWrite()) content.append(controls);
    const label=element('h3', '已保存批注（'+notes.length+'）');
    content.append(label);
    if (notes.length) {
      const entries=element('ul',null,'paper-note-entries');
      for (const note of [...notes].reverse()) entries.append(noteItem(note,records,refreshControls));
      content.append(entries);
    } else {
      content.append(element('p',currentWrite()?'划选正文中的一句，或点段落旁的「＋批注」。':'此浏览器未保存这一版的批注。','paper-note-muted'));
    }
  }
  function controlsForBlocks() {
    if (!ctx.content || !currentWrite()) return;
    for (const block of ctx.content.querySelectorAll(selector)) {
      if (block.nextElementSibling?.hasAttribute('data-paper-add-note')) continue;
      const add=button('＋批注','add-note');
      add.classList.add('paper-note-add');
      add.setAttribute('aria-label','批注该段');
      add.onclick=()=>{
        const value=block.textContent;
        const first=value.search(/\S/);
        if (first<0) return;
        const end=Math.min(value.trimEnd().length,first+maxQuote);
        const anchor=makeAnchor(ctx,block.id,sectionId(block),sectionHeading(block),value,first,end);
        if (anchor) begin(anchor);
      };
      let row = block.parentElement;
      if (!row.classList.contains('paper-note-anchored-row')) {
        row=element('div',null,'paper-note-anchored-row');
        block.replaceWith(row);
        row.append(block);
      }
      row.append(add);
      block.classList.add('paper-note-anchor');
    }
  }
  function handleSelection(){
    if (!ctx?.content || !currentWrite()) { hideToolbar(); return; }
    const selection=window.getSelection();
    if (!selection || selection.isCollapsed || selection.rangeCount!==1) {hideToolbar();return;}
    const range=selection.getRangeAt(0);
    const parent=node=>node.nodeType===1?node:node.parentElement;
    const first=parent(range.startContainer)?.closest(selector);
    const last=parent(range.endContainer)?.closest(selector);
    if (!first || first!==last || !ctx.content.contains(first)) {hideToolbar();return;}
    const full=first.textContent;
    const preceding=document.createRange();
    preceding.selectNodeContents(first);
    preceding.setEnd(range.startContainer,range.startOffset);
    const before=preceding.toString().length;
    const chosen=range.toString();
    const trim=chosen.trim();
    if (!trim || trim.length>maxQuote) {hideToolbar();return;}
    const offset=before+chosen.indexOf(trim);
    if (full.slice(offset,offset+trim.length)!==trim) {hideToolbar();return;}
    lastAnchor=makeAnchor(ctx,first.id,sectionId(first),sectionHeading(first),full,offset,offset+trim.length);
    if (!lastAnchor) {hideToolbar();return;}
    if (!toolbar) {
      toolbar=button('批注选句','select-note');
      toolbar.classList.add('paper-note-floater');
      toolbar.onpointerdown=event=>event.preventDefault();
      toolbar.onclick=()=>{
        const anchor=lastAnchor;
        const focusSource=anchor&&paragraphById(anchor);
        hideToolbar();
        if (anchor) {
          window.getSelection()?.removeAllRanges();
          begin(anchor);
          if (focusSource?.isConnected) lastFocus=focusSource.nextElementSibling;
        }
      };
      document.body.append(toolbar);
    }
    const rect=range.getBoundingClientRect(), w=toolbar.offsetWidth||88;
    toolbar.style.left=Math.max(8,Math.min(rect.left,window.innerWidth-w-8))+'px';
    toolbar.style.top=Math.max(72,Math.min(window.innerHeight-43,rect.bottom+5))+'px';
  }
  function mount(next){
    const nextKey=storageBase(next);
    const nextFirst=next?.content?.querySelector(selector) || null;
    const different=nextKey!==key;
    const sameView=!different && nextFirst===firstBlock && ctx?.mode===next?.mode;
    if (sameView) { ctx=next; return; }
    if (different) {
      if (composer && !panel.hidden) syncDraft();
      composer=null;
      selected=new Set();
      storageNotice='';
    }
    hideToolbar();
    ctx=next;
    key=nextKey;
    firstBlock=nextFirst;
    if (!key) { dismiss(false); return; }
    if (!composer && currentWrite()) {
      const draft=read(':draft');
      if (isAnchor(draft?.anchor,ctx) && nonempty(draft.body,maxBody) &&
          (draft.noteId == null || (cleanId.test(draft.noteId) && nonempty(draft.previousEdit,50)))) composer=draft;
    }
    if (different) selected=new Set(saved().filter(n=>anchored(n)).map(n=>n.id));
    for (const stale of ctx.content?.querySelectorAll('[data-paper-add-note]')||[]) stale.remove();
    controlsForBlocks();
    toggle.disabled=false;
    toggle.setAttribute('aria-controls',panel.id);
    toggle.setAttribute('aria-expanded',String(!panel.hidden));
    render();
  }
  toggle.addEventListener('click',()=>panel.hidden?open():dismiss());
  close?.addEventListener('click',()=>dismiss());
  document.addEventListener('paper:context',event=>mount(event.detail));
  document.addEventListener('paper:notes-open',()=>open());
  document.addEventListener('paper:notes-close',()=>dismiss(false));
  document.addEventListener('keydown',event=>{
    if (event.key==='Escape' && !panel.hidden) {event.preventDefault();dismiss();}
  });
  document.addEventListener('selectionchange',handleSelection);
  window.addEventListener('pagehide',syncDraft);
  window.addEventListener('storage',event=>{
    if (key && (event.key===key || event.key===key+':receipts') && !composer && !panel.hidden) render();
  });
  window.PaperReviewNotes = {mount,open,close:dismiss};
})();
