/* Exact-base private authoring. Draft edits never mutate a registered manuscript. */
(() => {
  'use strict';
  const LIMIT = 512 * 1024;
  const MAX_COPIES = 8;
  const PREFIX = 'memoryvla.paper-author.v1:';
  const SCHEMA = 'memoryvla.paper-author.v1';
  const ID = /^[A-Za-z0-9_-]{1,100}$/;
  const COMMIT = /^[a-f0-9]{40}$/;
  const DIGEST = /^[a-f0-9]{64}$/;
  const WRITER = /^[a-f0-9]{32}$/;
  const encoder = new TextEncoder();
  const bytes = s => encoder.encode(s).byteLength;
  const normalize = s => s.replace(/\r\n?/g,'\n');
  const identity = ctx => {
    if (!ctx || !ID.test(ctx.paperId || '') || !ID.test(ctx.revisionId || '') ||
        !COMMIT.test(ctx.revisionSha || '') || !DIGEST.test(ctx.manuscriptSha256 || '') ||
        typeof ctx.manuscript !== 'string' || !ctx.manuscript.length || bytes(ctx.manuscript)>LIMIT) return null;
    return [ctx.paperId,ctx.revisionId,ctx.revisionSha,ctx.manuscriptSha256].join(':');
  };

  // Sections are a source index, never a serializer. Headings inside fenced code and
  // displayed math are ignored; changing one section leaves all other bytes intact.
  function ranges(text) {
    const headings=[], ancestry=[];
    let fence=null, math=false;
    for (const m of text.matchAll(/[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+$/g)) {
      const line=m[0].replace(/[\r\n]+$/,'');
      if (fence) {
        const close=/^ {0,3}(`{3,}|~{3,})[ \t]*$/.exec(line);
        if (close && close[1][0]===fence[0] && close[1].length>=fence.length) fence=null;
        continue;
      }
      if (/^\s*\$\$\s*$/.test(line)) { math=!math; continue; }
      if (math) continue;
      const opener=/^ {0,3}(`{3,}|~{3,})/.exec(line);
      if (opener) { fence=opener[1]; continue; }
      const heading=/^ {0,3}(#{1,6})[ \t]+(.+?)\s*$/.exec(line);
      if (heading) {
        const level=heading[1].length;
        while (ancestry.length && ancestry.at(-1).level>=level) ancestry.pop();
        if (level>1) {
          const entry={start:m.index,level,label:heading[2]};
          entry.path=[...ancestry.map(x=>x.label),entry.label];
          headings.push(entry); ancestry.push(entry);
        }
      }
    }
    const min=headings.reduce((a,x)=>Math.min(a,x.level),7);
    const chapters=headings.filter(x=>x.level===min);
    if (!chapters.length) return {headings,sections:[]};
    const sections=chapters.map((h,i)=>({...h,end:chapters[i+1]?.start??text.length}));
    if (sections[0].start>0) sections.unshift({start:0,end:sections[0].start,label:'标题与前言'});
    return {headings,sections};
  }

  // Resolve a heading in the exact source ancestry, rather than by visible
  // heading number or a same-name subsection in a different chapter.
  function sectionForTarget(text,target) {
    if (target?.whole===true) return {start:0,end:text.length,label:'全文',path:[]};
    if (typeof target?.heading!=='string' || !target.heading) return null;
    const {headings,sections}=ranges(text);
    const samePath=(a,b)=>a.length===b.length && a.every((label,i)=>label===b[i]);
    if (target.path!=null && (!Array.isArray(target.path) || !target.path.length ||
        target.path.some(s=>typeof s!=='string'||!s) || target.path.at(-1)!==target.heading)) return null;
    const matches=headings.filter(h=>h.label===target.heading &&
      (target.path==null || samePath(h.path,target.path)));
    if (matches.length!==1) return null;
    const chapter=sections.find(s=>s.level && s.start<=matches[0].start && matches[0].start<s.end);
    if (!chapter || headings.filter(h=>samePath(h.path,chapter.path)).length!==1) return null;
    return chapter;
  }

  // textarea exposes LF, even when the source uses CRLF. Patch only the actual
  // edited interval, preserving CRLF, BOM and untouched spans outside that interval.
  function applyEdit(raw, value) {
    const before=normalize(raw);
    if (before===value) return raw;
    let p=0,s=0;
    while (p<before.length && p<value.length && before[p]===value[p]) p++;
    while (s<before.length-p && s<value.length-p && before.at(-1-s)===value.at(-1-s)) s++;
    const stop=before.length-s;
    let startRaw=0,endRaw=0;
    for (let i=0;i<stop;i++) {
      endRaw+=raw[endRaw]==='\r' && raw[endRaw+1]==='\n'?2:1;
      if (i+1===p) startRaw=endRaw;
    }
    const newline=raw.match(/\r\n|\n|\r/)?.[0]||'\n';
    // Standalone CR plus adjacent LF would otherwise collapse two logical
    // newlines into one after joining independently preserved source fragments.
    const join=(a,b)=>a.endsWith('\r') && b.startsWith('\n')?a+'\n'+b:a+b;
    return join(join(raw.slice(0,startRaw),value.slice(p,value.length-s).replaceAll('\n',newline)),raw.slice(endRaw));
  }

  function repository(storage, base) {
    const prefix=PREFIX+base+':';
    function valid(record) {
      return record?.schema===SCHEMA && record.base===base && WRITER.test(record.writer||'') &&
        typeof record.text==='string' && record.text.length<=LIMIT && bytes(record.text)<=LIMIT &&
        record.text.indexOf('\0')===-1 && Number.isFinite(record.time) && record.time>0 &&
        (record.position===null || (Number.isSafeInteger(record.position) && record.position>=0 && record.position<=record.text.length));
    }
    function list() {
      const out=[];
      for (let i=0;i<storage.length;i++) {
        const key=storage.key(i);
        if (!key?.startsWith(prefix)) continue;
        try {
          const r=JSON.parse(storage.getItem(key));
          if (valid(r) && key===prefix+r.writer) out.push(r);
        } catch (error) {
          if (!(error instanceof SyntaxError)) throw error;
        }
      }
      return out.sort((a,b)=>b.time-a.time || a.writer.localeCompare(b.writer));
    }
    function save(writer,text,position,time=Date.now()) {
      const record={schema:SCHEMA,base,writer,text,position,time};
      if (!valid(record)) throw new Error('invalid_draft');
      const key=prefix+writer;
      if (storage.getItem(key)===null && list().length>=MAX_COPIES) throw new Error('recovery_limit');
      const payload=JSON.stringify(record);
      storage.setItem(key,payload);
      if (storage.getItem(key)!==payload) throw new Error('storage_readback');
      return record;
    }
    // Caller must hold an exclusive lock for this exact base when adopting an
    // existing writer. If the predecessor changed, keep both edits as branches.
    function reconcile(writer,expected,text,position,newWriter) {
      if (expected) {
        let actual;
        try {actual=JSON.parse(storage.getItem(prefix+writer));}
        catch (error) {if (!(error instanceof SyntaxError)) throw error;}
        if (!valid(actual) || actual.writer!==writer || actual.time!==expected.time ||
            actual.text!==expected.text || actual.position!==expected.position) writer=newWriter();
      }
      return save(writer,text,position);
    }
    function remove(writer) {
      if (WRITER.test(writer)) storage.removeItem(prefix+writer);
    }
    return {list,save,reconcile,remove};
  }

  function mount({slot,trigger,getContext,renderMarkdown,compareLines,onToggle,onScope,onView,onReviewDraft,onInlineStatus}) {
    if (!slot || !trigger || typeof renderMarkdown!=='function' || typeof compareLines!=='function') return;
    const make=(tag,text,id)=>{
      const n=document.createElement(tag);
      if (text!==null) n.textContent=text;
      if (id) n.id=id;
      return n;
    };
    const btn=(id,text)=>{const n=make('button',text,'paper-author-'+id); n.type='button'; return n;};
    const label=(node,title)=>{const n=make('label',title);n.htmlFor=node.id;return n;};
    const title=make('h2','本地草稿','paper-author-title'), origin=make('p','','paper-author-origin');
    const chapter=make('select',null,'paper-author-chapter'), chapterLabel=label(chapter,'编辑范围');
    const text=make('textarea',null,'paper-author-text'); text.spellcheck=false;
    text.setAttribute('autocomplete','off');
    const textLabel=label(text,'Markdown 正文');textLabel.className='sr-only';
    const edit=btn('edit','编辑'), preview=btn('preview','版式预览'), diff=btn('diff','核对改动');
    const saveBtn=btn('save','保存本地草稿');
    saveBtn.title='只保存到当前浏览器，不修改已登记原稿';
    const download=btn('download','下载整稿'), closeBtn=btn('close','返回阅读');
    const status=make('p','','paper-author-status');status.setAttribute('role','status');
    const rendered=make('article',null,'paper-author-rendered');
    rendered.className='paper-author-output';
    const changed=make('section',null,'paper-author-changes');changed.setAttribute('aria-label','整稿改动');
    const recover=make('details',null,'paper-author-recover');
    const choices=make('select',null,'paper-author-recovery-list'), restore=btn('restore','恢复副本');
    const deleteBtn=btn('delete','删除所选副本');
    const header=make('header',null);header.className='paper-author-head';
    const heading=make('div',null);heading.append(title,origin);
    header.append(heading,closeBtn);
    const controls=make('div',null);controls.className='paper-author-tools';
    const backupHost=make('div',null);backupHost.className='paper-author-backup';
    const scope=make('div',null);scope.className='paper-author-scope';scope.append(chapterLabel,chapter);
    const tabs=make('div',null);tabs.className='paper-author-modes';tabs.setAttribute('role','group');tabs.setAttribute('aria-label','写稿查看方式');
    tabs.append(edit,preview,diff);
    const reviewDraft=btn('candidate','核对这份写稿');
    reviewDraft.hidden=typeof onReviewDraft!=='function';reviewDraft.disabled=true;
    controls.append(scope,tabs,saveBtn);
    const advanced=make('details',null,'paper-author-advanced');
    advanced.className='paper-author-advanced';
    advanced.append(make('summary','更多操作'),reviewDraft,download,backupHost,recover);

    const editBox=make('div',null);editBox.append(textLabel,text);
    recover.append(make('summary','历史本地副本'),label(choices,'此基准的历史副本'),choices,restore,deleteBtn);
    slot.replaceChildren(header,controls,status,editBox,rendered,changed,advanced);
    trigger.setAttribute('aria-controls',slot.id);
    trigger.setAttribute('aria-expanded','false');
    let active=null, backup=null, inlineReadKey=null;
    const inMemory=new Map();
    const locks=window.navigator.locks;
    const timeFormat=new Intl.DateTimeFormat('zh-CN',{month:'numeric',day:'numeric',hour:'2-digit',minute:'2-digit',second:'2-digit'});
    const all={start:0,end:0,label:'全文'};
    function showStatus(message) { if (status.textContent!==message) status.textContent=message; }
    function stateMessage() {
      if (!active) return;
      saveBtn.disabled=active.saving || active.text===active.source && !active.record;
      if (active.error) showStatus(active.error);
      else if (active.saving) showStatus('正在保存这份本地稿…');
      else if (active.text===active.source) showStatus('当前与冻结基准相同；写稿不会修改原稿。');
      else if (active.record) showStatus((active.restored?'已恢复本地副本 · ':'已在此浏览器保存 · ')+timeFormat.format(active.record.time)+'。未上传或登记。');
      else showStatus('仅保留在当前标签页。请下载整稿。');
    }
    function save(a=active) {
      if (!a || !a.dirty) return;
      if (a.text===a.source && !a.record && !a.saving) {
        a.dirty=false; a.error='';
        if (inMemory.get(a.key)===a) inMemory.delete(a.key);
        if (a===active) stateMessage();
        reportInline(a); return;
      }
      inMemory.set(a.key,a);
      if (a.saving) return;
      if (bytes(a.text)>LIMIT) {
        a.error='超过 512 KiB，未更新本地副本。请先下载整稿或缩短再继续。';
        if (a===active) stateMessage();
        reportInline(a); return;
      }
      function conclude(error) {
        a.saving=false;
        if (error) a.error=error?.message==='recovery_limit'?'此基准已有 8 份本地副本。请先下载当前整稿，或删除不需要的旧副本后继续。':
          '浏览器未能保存此稿。内容暂留此标签页，请下载整稿以免丢失。';
        if (a===active) {stateMessage();recovery();}
        reportInline(a);
      }
      function write() {
        if (!a.dirty) return conclude();
        if (bytes(a.text)>LIMIT) {
          a.saving=false;a.error='超过 512 KiB，未更新本地副本。请先下载整稿或缩短再继续。';
          if (a===active) stateMessage();
          reportInline(a); return;
        }
        try {
          const repo=repository(window.localStorage,a.key);
          const next=repo.reconcile(a.writer,a.expected,a.text,a.position,newWriter);
          a.forked=Boolean(a.expected && a.writer!==next.writer);
          a.writer=next.writer; a.record=next; a.expected=next;
          a.dirty=false; a.restored=false; a.error='';
          if (inMemory.get(a.key)===a) inMemory.delete(a.key);
          conclude();
        } catch (error) {conclude(error);}
      }
      if (locks?.request) {
        a.saving=true;
        if (a===active) stateMessage();
        locks.request(PREFIX+a.key,{mode:'exclusive'},write).catch(conclude);
      } else {
        // No safe cross-tab lock in legacy contexts: never adopt a restored
        // writer. Our unique writer can still keep updating its own record.
        write();
      }
    }
    function recovery() {
      if (!active) return;
      let records=[];
      try { records=repository(window.localStorage,active.key).list(); } catch (_) { /* status reports failure on save */ }
      const ids=records.filter(x=>x.writer!==active.record?.writer);
      const old=choices.value;
      choices.replaceChildren(...ids.map((r,i)=>{
        const op=make('option',timeFormat.format(r.time)+' · 副本 '+(i+1)); op.value=r.writer;return op;
      }));
      if (ids.some(r=>r.writer===old)) choices.value=old;
      recover.hidden=!ids.length;
    }
    function choose(pos, initialHeading) {
      const {headings,sections}=ranges(active.text);
      if (Number.isFinite(pos)) {
        const section=sections.find(x=>x.start<=pos && (pos<x.end || (pos===active.text.length && pos===x.end)));
        if (section) return section;
      }
      if (initialHeading) {
        const matches=headings.filter(x=>x.label===initialHeading);
        if (matches.length===1) {
          const h=matches[0];
          const chapterRange=sections.find(x=>x.start<=h.start && h.start<x.end);
          if (chapterRange) return chapterRange;
        }
      }
      return initialHeading ? (sections.find(s=>s.level)||all) : all;
    }
    function setChapter(pos,initialHeading) {
      const selected=choose(pos,initialHeading);
      chapter.replaceChildren();
      const whole=make('option','全文');whole.value='all';chapter.append(whole);
      let n=0;
      for (const x of ranges(active.text).sections) {
        const op=make('option',(x.level?++n+' · ':'')+x.label);op.value=String(x.start);chapter.append(op);
      }
      chapter.value=selected===all?'all':String(selected.start);
      active.range=selected===all?{...all,end:active.text.length}:{...selected};
      if (selected!==all && selected.end<active.text.length) {
        // A following chapter starts after these separators. Editing this
        // chapter cannot concatenate the next heading onto a nonempty line.
        const separator=active.text.slice(selected.start,selected.end).match(/(?:\r\n|\r|\n)+$/)?.[0];
        if (separator) active.range.end-=separator.length;
      }
      active.position=selected===all?null:selected.start;
      text.value=normalize(active.text.slice(active.range.start,active.range.end));
    }
    function currentSection() {
      if (!active) return null;
      const {range}=active, path=range.path||[];
      return {path:[...path],heading:range.level?range.label:'',label:range.label,
        whole:active.position===null};
    }
    function reportScope() { onScope?.(currentSection()); }
    function showView(view) {
      if (!active || !['edit','preview','diff'].includes(view)) return false;
      save(); active.view=view; slot.dataset.paperAuthorView=view;
      title.textContent=view==='diff'?'本地修订':view==='preview'?'草稿预览':'本地草稿';
      for (const [id,b] of Object.entries({edit,preview,diff})) b.setAttribute('aria-pressed',String(view===id));
      editBox.hidden=view!=='edit'; rendered.hidden=view!=='preview'; changed.hidden=view!=='diff';
      if (view==='preview') renderMarkdown(rendered,active.text.slice(active.range.start,active.range.end),active.ctx.sourceUrl);
      if (view==='diff') {
        const selection=currentSection();
        const before=selection.heading && sectionForTarget(active.source,selection);
        const after=before && sectionForTarget(active.text,selection);
        const section=before && after && after.start===active.range.start;
        const source=section?active.source.slice(before.start,before.end):active.source;
        const updated=section?active.text.slice(after.start,after.end):active.text;
        const label=section?'「'+selection.heading+'」':'整稿';
        const vector=compareLines(source,updated);
        changed.replaceChildren();
        changed.setAttribute('aria-label',label+'改动');
        if (!vector.beforeCount && !vector.afterCount) {
          changed.append(make('p',source===updated?label+'没有改动。':'行内容一致，但字节不同（例如换行）。'));
        } else {
          const intro=make('p',label+'对冻结基准：−'+vector.beforeCount+' 行 / ＋'+vector.afterCount+' 行');
          const pair=make('div',null);pair.className='paper-author-delta';
          for (const [i,rows] of [vector.before,vector.after].entries()) {
            const side=make('div',null), head=make('h3',i?'修改稿新增 / 替换':'基准稿移除 / 替换');
            const p=make('pre',rows.length?null:'—');for (const [num,line] of rows) p.append(make(i?'ins':'del',num+'  '+line));
            side.append(head,p);pair.append(side);
          }
          if (vector.coarse || vector.beforeCount>70 || vector.afterCount>70) changed.append(make('p','只显示每侧前 70 行变动；下载会保留完整稿件。'));
          changed.append(intro,pair);
        }
      }
      download.disabled=active.text===active.source;
      reviewDraft.disabled=download.disabled || bytes(active.text)>LIMIT;
      stateMessage(); onView?.(view);
      return true;
    }
    function setView(view,{focus=false}={}) {
      if (!showView(view)) return false;
      if (focus && view==='edit') text.focus({preventScroll:true});
      return true;
    }
    function changeText() {
      if (!active) return;
      const a=active;
      const {start,end}=a.range;
      const edited=applyEdit(a.text.slice(start,end),text.value);
      const next=a.text.slice(0,start)+edited+a.text.slice(end);
      if (next===a.text) return;
      backup?.invalidate();
      a.text=next;a.range.end=start+edited.length;a.dirty=true;
      download.disabled=a.text===a.source;
      reviewDraft.disabled=download.disabled || bytes(a.text)>LIMIT;
      save(); recovery();
    }
    const newWriter=()=>[...crypto.getRandomValues(new Uint8Array(16))].map(x=>x.toString(16).padStart(2,'0')).join('');
    function loadLocal(ctx,key) {
      const unsaved=inMemory.get(key);
      if (unsaved) return {draft:unsaved, value:unsaved.text, position:unsaved.position};
      let local, readIssue=false;
      try { local=repository(window.localStorage,key).list()[0]; } catch (_) { readIssue=true; }
      return {local, readIssue, value:local?.text??ctx.manuscript, position:local?.position};
    }
    function openWorking(ctx,key,{draft,local,readIssue}) {
      return draft || {ctx,key,source:ctx.manuscript,text:local?.text??ctx.manuscript,
        writer:locks?.request && local?local.writer:newWriter(),expected:locks?.request?local:null,
        exported:null,record:local,restored:Boolean(local),dirty:false,view:'edit',saving:false,
        position:local?.position??null,
        error:readIssue?'本地副本不可读；此会话的编辑可下载。':''};
    }
    function inlineResult(a) {
      const state=a.saving?'saving':a.error||a.dirty?'memory_only':
        a.record && a.record.text===a.text?'saved':'unchanged';
      const message=state==='saving'?'正在保存本地草稿…':state==='memory_only'?
        a.error||'仅保留在当前标签页，请下载整稿。':state==='saved'?
        (a.forked?'另一标签页有新改动；本次已单独保存为本地副本。':'已保存在此浏览器，原稿未改动。'):
        '没有待保存的变更。';
      return {ok:true,state,message,scope:a.key};
    }
    function reportInline(a) {
      if (!a.inlineChanged || typeof onInlineStatus!=='function' || identity(getContext())!==a.key) return;
      // A status UI failure must not turn a verified persistent save into a
      // storage failure or make the draft retry over another writer.
      try { onInlineStatus(inlineResult(a)); } catch (_) {}
    }
    function inlineText() {
      const ctx=getContext(), key=identity(ctx);
      inlineReadKey=ctx?.current===true?key:null;
      if (!inlineReadKey) return null;
      return active?.key===key ? active.text : loadLocal(ctx,key).value;
    }
    function applyInline({before,after,scope}={}) {
      const ctx=getContext(), key=identity(ctx);
      const stop=(state,message)=>({ok:false,state,message,scope:key});
      if (!key || ctx.current!==true || inlineReadKey!==key || (scope!=null && scope!==key)) {
        return stop('unavailable','已切换稿件或当前稿未核实，未保存这次改动。');
      }
      if (active) return stop('editor_open','请先返回正文，再直接改稿。');
      if (typeof before!=='string' || typeof after!=='string' || !after.length ||
          after.includes('\0') || bytes(after)>LIMIT) {
        return stop('invalid','本地稿超过 512 KiB 或包含无效内容，未更新草稿。');
      }
      const current=loadLocal(ctx,key);
      if (current.value!==before) return stop('conflict','本地稿已有其他改动；请重新核对这段。');
      if (before===after && !current.draft?.dirty) {
        return {ok:true,state:'unchanged',message:'这次没有修改。',scope:key};
      }
      const a=openWorking(ctx,key,current);
      a.text=after; a.dirty=true; a.error=''; a.inlineChanged=true;
      // Absorb input arriving while another local save is waiting for the
      // browser lock. The single working object is also what 写稿 recovers.
      save(a);
      return inlineResult(a);
    }
    function open(target=null,{focus=true,view='edit'}={}) {
      const ctx=getContext(), key=identity(ctx);
      if (!key || ctx.current===false || active || !['edit','preview','diff'].includes(view)) return false;
      if (target && !sectionForTarget(ctx.manuscript,target)) return false;
      const current=loadLocal(ctx,key);
      const selected=current.draft||current.local;
      const intended=target && sectionForTarget(current.value,target);
      if (target && !intended) return false;
      active=openWorking(ctx,key,current);
      origin.textContent='仅保存在此浏览器，不改已登记稿。';
      origin.title=(ctx.revisionLabel||'冻结基准')+' · '+ctx.revisionSha.slice(0,12);
      slot.hidden=false;trigger.setAttribute('aria-expanded','true');
      if (intended) setChapter(target.whole===true?null:intended.start);
      else setChapter(selected?.position,selected ? '' : ctx.heading);
      onToggle?.(true);
      showView(view); recovery(); reportScope();
      if (focus && view==='edit') text.focus({preventScroll:true});
      return true;
    }
    function openSection(target,{focus=false,view='edit'}={}) {
      if (!target || !['edit','preview','diff'].includes(view)) return false;
      if (!active) return open(target,{focus,view});
      const ctx=getContext();
      if (identity(ctx)!==active.key || ctx.current===false) return false;
      const frozen=sectionForTarget(active.source,target);
      const intended=frozen && sectionForTarget(active.text,target);
      if (!intended) {
        showStatus('本地稿中无法唯一定位这一节；未切换编辑范围。');
        return false;
      }
      const position=target.whole===true?null:intended.start;
      if (active.position!==position) {
        setChapter(position);
        // Preserve this tab's working copy and update only the remembered
        // chapter, never another browser writer or the registered manuscript.
        if (active.text!==active.source && active.record?.writer===active.writer) active.dirty=true;
      }
      setView(view,{focus}); reportScope();
      return true;
    }
    function close({focus=true}={}) {
      if (!active) return true;
      // Preserve even an oversized/blocked draft in the running document. A
      // page navigation will guard such drafts; switching same-shell views won't.
      save();backup?.reset();active=null;slot.hidden=true;delete slot.dataset.paperAuthorView;trigger.setAttribute('aria-expanded','false');
      onToggle?.(false);
      if (focus && !trigger.disabled) trigger.focus({preventScroll:true});
      return true;
    }
    chapter.onchange=()=>{
      if (!active) return;
      const choice=chapter.value;
      setChapter(choice==='all'?null:Number(choice));
      if (active.text!==active.source && active.record?.writer===active.writer) {active.dirty=true;save();}
      showView(active.view); reportScope();
    };
    text.addEventListener('input',changeText);
    edit.onclick=()=>{showView('edit');text.focus({preventScroll:true});};
    preview.onclick=()=>showView('preview');
    diff.onclick=()=>showView('diff');
    saveBtn.onclick=()=>{
      if (!active) return;
      if (active.text!==active.source || active.record) active.dirty=true;
      save(); stateMessage();
    };
    trigger.onclick=()=>active?close():open();
    closeBtn.onclick=()=>close();
    reviewDraft.onclick=()=>{
      if (!active || reviewDraft.disabled) return;
      onReviewDraft?.({ctx:active.ctx,text:active.text,opener:reviewDraft});
    };
    download.onclick=()=>{
      if (!active || download.disabled) return;
      const a=make('a',null);
      const url=URL.createObjectURL(new Blob([active.text],{type:'text/markdown;charset=utf-8'}));
      a.href=url;a.download=active.ctx.paperId+'-'+active.ctx.revisionId+'-写稿.md';
      document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1500);
      if (active.dirty) {
        active.exported=active.text;
        inMemory.set(active.key,active);
        showStatus('已下载整稿；浏览器副本未更新，原稿未修改。');
      } else showStatus('已下载整稿；未上传或登记。');
    };
    restore.onclick=()=>{
      if (!active || !choices.value) return;
      if (active.dirty && active.exported!==active.text) {showStatus('当前稿还没有保存。请先下载整稿，再恢复其他副本。');return;}
      try {
        const r=repository(window.localStorage,active.key).list().find(x=>x.writer===choices.value);
        if (!r) {recovery();showStatus('所选副本已不存在。');return;}
        backup?.reset();active.text=r.text;active.record=r;active.restored=true;active.error='';
        // Restoring never edits the previously stored source or this tab's old branch.
        active.writer=newWriter();active.expected=null;active.dirty=false;active.exported=null;inMemory.delete(active.key);
        setChapter(r.position);showView('edit');recovery();reportScope();text.focus({preventScroll:true});
      } catch (_) { showStatus('无法读取所选本地副本；当前稿保持不变。'); }
    };
    deleteBtn.onclick=()=>{
      if (!active || !choices.value || choices.value===active.record?.writer) return;
      const id=choices.value;
      if (!window.confirm('删除所选本地副本？冻结原稿不受影响。')) return;
      const a=active;
      const remove=()=>{
        try {repository(window.localStorage,a.key).remove(id);if (a===active) {save();recovery();stateMessage();}}
        catch (_) {if (a===active) showStatus('没有删除本地副本。');}
      };
      if (locks?.request) locks.request(PREFIX+a.key,{mode:'exclusive'},remove).catch(()=>showStatus('没有删除本地副本。'));
      else remove();
    };
    document.addEventListener('paper:context',e=>{
      const key=identity(e.detail);
      if (inlineReadKey!==key || e.detail?.current!==true) inlineReadKey=null;
      trigger.disabled=!key || e.detail?.current===false;
      if (active && (key!==active.key || e.detail?.current===false)) close({focus:false});
    });
    window.addEventListener('storage',e=>{
      if (active && (e.key===null || e.key.startsWith(PREFIX+active.key+':'))) recovery();
    });
    window.addEventListener('beforeunload',e=>{
      if ((active?.dirty && active.exported!==active.text) || [...inMemory.values()].some(x=>x.exported!==x.text)) {e.preventDefault();e.returnValue='';}
    });
    backup=window.paperAuthorBackup?.mount(backupHost,{
      getScope:()=>active?.ctx,
      getText:()=>active?.text,
      onRestore:value=>{
        if (!active || typeof value!=='string' || bytes(value)>LIMIT || value.includes('\0')) {
          throw new Error('备份内容无法用作此稿。');
        }
        if (active.dirty && active.exported!==active.text) {
          throw new Error('当前稿尚未保存。先下载整稿，再恢复备份。');
        }
        active.text=value;active.writer=newWriter();active.expected=null;active.record=null;active.dirty=true;active.exported=null;
        setChapter(null);showView('edit');recovery();reportScope();text.focus({preventScroll:true});
        // An imported copy that cannot fit remains in memory, with a visible
        // recovery failure and whole-manuscript download available.
      }
    });
    const initial=getContext();
    trigger.disabled=!identity(initial) || initial.current===false;
    return Object.freeze({open,openSection,setView,currentSection,close,inlineText,applyInline,isOpen:()=>Boolean(active)});
  }
  const api=Object.freeze({mount,ranges,sectionForTarget,applyEdit,identity,repository});
  if (typeof module==='object' && module.exports) module.exports=api;
  else window.paperAuthoring=api;
})();
