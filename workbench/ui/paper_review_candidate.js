/* Local candidate review. No server writes, publication, automatic confirmation, or raw HTML. */
(() => {
  'use strict';
  const LIMIT=512*1024;
  const MAX_REASON=2000, MAX_BUNDLE=6*LIMIT;
  const PREFIX='memoryvla.paper-candidate.v1:';
  const SCHEMA='memoryvla.paper-candidate.decision.v1';
  const hex40=/^[a-f0-9]{40}$/;
  const hex64=/^[a-f0-9]{64}$/;
  const idPattern=/^[A-Za-z0-9_-]{1,100}$/;
  const uuidPattern=/^[a-f0-9-]{36}$/;
  const decoder=new TextDecoder('utf-8',{fatal:true,ignoreBOM:true});
  const encoder=new TextEncoder();
  const make=(tag,text,cls)=>{
    const node=document.createElement(tag);
    if (text!=null) node.textContent=text;
    if (cls) node.className=cls;
    return node;
  };
  const button=(id,text)=>{
    const node=make('button',text); node.id=id; node.type='button'; return node;
  };
  const field=(id,accept)=>{
    const node=make('input'); node.id=id; node.type='file'; node.accept=accept; return node;
  };
  const label=(id,text)=>{
    const node=make('label',text); node.htmlFor=id; return node;
  };

  async function digest(bytes) {
    if (!window.isSecureContext || !crypto.subtle?.digest) {
      throw new Error('当前页面不能计算 SHA-256；请使用工作台的 HTTPS 地址。未记录确认。');
    }
    const result=await crypto.subtle.digest('SHA-256',bytes);
    return [...new Uint8Array(result)].map(x=>x.toString(16).padStart(2,'0')).join('');
  }

  function topScope(ctx) {
    return ctx && idPattern.test(ctx.paperId||'') && idPattern.test(ctx.revisionId||'') &&
      hex40.test(ctx.revisionSha||'') && typeof ctx.manuscript==='string' &&
      typeof ctx.revisionLabel==='string' && /^paper\/drafts\/(?:[A-Za-z0-9_-]+\/)*[A-Za-z0-9_-]+\.md$/.test(ctx.sourcePath||'');
  }

  async function verifiedBase(ctx) {
    if (!topScope(ctx) || !hex64.test(ctx.manuscriptSha256||'')) {
      throw new Error('缺少已登记基准的正文 SHA-256；不能确认候选稿。');
    }
    const data=encoder.encode(ctx.manuscript);
    if (!data.byteLength || data.byteLength>LIMIT || await digest(data)!==ctx.manuscriptSha256) {
      throw new Error('正文和登记的基准 SHA-256 不一致；不能确认候选稿。');
    }
    return {
      id:ctx.revisionId, revision_sha:ctx.revisionSha, sha256:ctx.manuscriptSha256,
      label:ctx.revisionLabel, path:ctx.sourcePath, source_url:ctx.sourceUrl, bytes:data.byteLength, text:ctx.manuscript
    };
  }

  async function readFile(file,extension) {
    if (!file || !extension.test(file.name) || !file.size || file.size>LIMIT) {
      throw new Error('文件为空、类型错误或超过 512 KiB。');
    }
    const bytes=await file.arrayBuffer();
    if (bytes.byteLength!==file.size || bytes.byteLength>LIMIT) throw new Error('文件大小与读取结果不一致。');
    let text;
    try { text=decoder.decode(bytes); } catch (_) { throw new Error('无法读取 UTF-8 文件，请用 UTF-8 编码保存后再导入。'); }
    if (text.includes('\u0000')) throw new Error('文件中含有非文本字节。');
    return {text,bytes};
  }

  function ledgerKey(paperId) { return PREFIX+paperId+':'; }
  function validRow(value,paperId) {
    return value?.schema===SCHEMA && value.paper_id===paperId &&
      typeof value.id==='string' && uuidPattern.test(value.id) &&
      typeof value.decision?.at==='string' && Number.isFinite(Date.parse(value.decision.at)) &&
      value.decision.status==='author_confirmed_local' && value.decision.git_registered===false &&
      value.decision.evidence_confirmed===false &&
      typeof value.decision.reason==='string' && value.decision.reason.length<=MAX_REASON && value.decision.reason.trim() &&
      idPattern.test(value.base?.id||'') && hex40.test(value.base?.revision_sha||'') &&
      hex64.test(value.base?.sha256||'') && hex64.test(value.candidate?.sha256||'') &&
      typeof value.base?.text==='string' && value.base.text.length<=LIMIT &&
      typeof value.candidate?.text==='string' && value.candidate.text.length<=LIMIT &&
      Number.isInteger(value.base.bytes) && value.base.bytes>0 && value.base.bytes<=LIMIT &&
      Number.isInteger(value.candidate.bytes) && value.candidate.bytes>0 && value.candidate.bytes<=LIMIT &&
      typeof value.candidate.filename==='string' && value.candidate.filename.length>0 && value.candidate.filename.length<=220 &&
      value.candidate.sha256!==value.base.sha256 && Array.isArray(value.ai_receipts?.notes);
  }

  function listLedger(paperId) {
    if (!idPattern.test(paperId)) return [];
    const rows=[];
    for (let i=0;i<localStorage.length;i++) {
      const key=localStorage.key(i);
      if (!key?.startsWith(ledgerKey(paperId))) continue;
      const raw=localStorage.getItem(key);
      if (!raw || raw.length>MAX_BUNDLE) continue;
      try {
        const row=JSON.parse(raw);
        if (validRow(row,paperId) && key===ledgerKey(paperId)+row.id) rows.push(row);
      } catch (_) { /* Preserve unrecognised records, never repair or delete them automatically. */ }
    }
    rows.sort((a,b)=>b.decision.at.localeCompare(a.decision.at));
    return rows;
  }

  function appendDecision(row) {
    if (!validRow(row,row.paper_id)) throw new Error('本地记录缺少有效身份。');
    const key=ledgerKey(row.paper_id)+row.id, json=JSON.stringify(row);
    if (json.length>MAX_BUNDLE) throw new Error('审阅包太大，未保存或覆写任何记录。');
    if (localStorage.getItem(key)!==null) throw new Error('记录编号已占用，未覆写旧记录。');
    localStorage.setItem(key,json);
    if (localStorage.getItem(key)!==json) throw new Error('无法核对本地保存结果。');
  }

  async function exportRow(row,paperId) {
    if (!validRow(row,paperId) ||
        encoder.encode(row.base.text).byteLength!==row.base.bytes ||
        encoder.encode(row.candidate.text).byteLength!==row.candidate.bytes ||
        await digest(encoder.encode(row.base.text))!==row.base.sha256 ||
        await digest(encoder.encode(row.candidate.text))!==row.candidate.sha256) {
      throw new Error('记录保存的正文与摘要不匹配，没有导出。');
    }
    const blob=new Blob([JSON.stringify(row,null,2)+'\n'],{type:'application/json;charset=utf-8'});
    const u=URL.createObjectURL(blob);
    const link=make('a'); link.href=u;
    link.download='candidate-review-'+paperId+'-'+row.id.slice(0,8)+'.json';
    document.body.append(link);
    try { link.click(); } finally { link.remove(); setTimeout(()=>URL.revokeObjectURL(u),1500); }
  }

  function mount({getContext,compareLines,trigger}) {
    if (typeof getContext!=='function' || typeof compareLines!=='function' || !trigger || document.getElementById('paper-candidate-dialog')) return;
    const dialog=make('dialog'); dialog.id='paper-candidate-dialog'; dialog.setAttribute('aria-labelledby','paper-candidate-title');
    const head=make('header',null,'candidate-review-header');
    const heading=make('h2','候选稿核对'); heading.id='paper-candidate-title';
    const baseDescription=make('p','尚未核验冻结稿。','candidate-provenance');
    baseDescription.id='paper-candidate-base';
    const close=button('paper-candidate-close','×'); close.setAttribute('aria-label','关闭候选稿核对');
    const headerText=make('div'); headerText.append(heading,baseDescription); head.append(headerText,close);
    const body=make('div',null,'candidate-review-body');
    const disclaimer=make('p','候选稿和确认记录只保存在此浏览器。确认只表示作者接受这份候选稿，不覆盖原稿、不登记 Git、不确认实验证据。','candidate-warning');
    const tabs=make('div',null,'candidate-tabbar'); tabs.role='group'; tabs.setAttribute('aria-label','候选稿审阅范围');
    const newTab=button('paper-candidate-review-tab','核对候选稿'), ledgerTab=button('paper-candidate-ledger-tab','本地确认台账');
    newTab.setAttribute('aria-pressed','true'); ledgerTab.setAttribute('aria-pressed','false'); tabs.append(newTab,ledgerTab);
    const review=make('section'); review.id='paper-candidate-review';
    const input=field('paper-candidate-file','.md,.markdown,text/markdown');
    const candidateStatus=make('p','请先核对所选冻结稿，再导入候选 Markdown。文件本身不证明它基于哪个版本。','candidate-file-status');
    candidateStatus.id='paper-candidate-file-status'; candidateStatus.setAttribute('aria-live','polite');
    const compare=make('section'); compare.id='paper-candidate-comparison'; compare.hidden=true;
    const reason=make('textarea'); reason.id='paper-candidate-reason'; reason.maxLength=MAX_REASON;
    reason.placeholder='例如：改写方法段，保留原有证据范围；统一表格指标定义。';
    const receiptFile=field('paper-candidate-receipts','.json,application/json'); receiptFile.disabled=true;
    const receiptStatus=make('p','AI 回执可选，只收与当前基准及现有批注相符的记录。','candidate-file-status');
    receiptStatus.id='paper-candidate-receipts-status'; receiptStatus.setAttribute('aria-live','polite');
    const controls=make('div',null,'candidate-review-actions');
    const confirm=button('paper-candidate-confirm','确认候选稿'); confirm.disabled=true;
    const status=make('span'); status.id='paper-candidate-status'; status.role='status';
    controls.append(confirm,status);
    review.append(label(input.id,'候选 Markdown'),input,candidateStatus,compare,
      label(reason.id,'修订理由（必填）'),reason,label(receiptFile.id,'关联 AI 回执（可选，JSON）'),receiptFile,receiptStatus,controls);
    const ledgerSection=make('section'); ledgerSection.hidden=true;
    const ledgerStatus=make('p',null,'candidate-warning'); ledgerStatus.role='status';
    const ledger=make('ol'); ledger.id='paper-candidate-ledger'; ledgerSection.append(ledgerStatus,ledger);
    body.append(disclaimer,tabs,review,ledgerSection); dialog.append(head,body); (trigger.closest('[data-paper-reader]') || document.body).append(dialog);

    let scope, base, candidate, comparison, receiptDoc, receipts=[], binding, candidateGeneration=0, epoch=0, confirmed=false, busy=false;
    function sameBase(ctx=getContext()) {
      return topScope(ctx) && scope && ctx.paperId===scope.paperId && ctx.revisionId===scope.revisionId &&
        ctx.revisionSha===scope.revisionSha && ctx.manuscriptSha256===scope.manuscriptSha256 && ctx.manuscript===scope.manuscript;
    }
    function enable() {
      const truth=Boolean(base && candidate && candidate.sha256!==base.sha256 && sameBase());
      input.disabled=!base || busy || confirmed;
      receiptFile.disabled=!truth || busy || confirmed;
      reason.disabled=!base || busy || confirmed;
      confirm.disabled=!truth || !reason.value.trim() || confirmed || busy;
    }

    function decideRows() {
      ledger.replaceChildren();
      if (!scope) return;
      try {
        const rows=listLedger(scope.paperId);
        ledgerStatus.textContent=rows.length?'本机已确认 '+rows.length+' 份候选稿，按确认时间排序。记录不能在此修改或删除。':'此浏览器没有已确认的候选稿。';
        for (const row of rows) {
          const node=make('li',null,'candidate-decision');
          node.dataset.candidateDecision=row.id;
          const stamp=new Date(row.decision.at).toLocaleString('zh-CN',{hour12:false});
          const ident=make('code','SHA-256 '+row.candidate.sha256,'candidate-digest');
          const fileLabel=String(row.candidate.filename||'候选 Markdown');
          const action=button('candidate-export-'+row.id,'导出审阅包');
          action.dataset.candidateExport='1';
          action.onclick=async()=>{
            action.disabled=true;
            try { await exportRow(row,scope.paperId); ledgerStatus.textContent='已触发下载。审阅包包含私有稿件及选入的 AI 回执，请按需分享。'; }
            catch (error) { ledgerStatus.textContent=error.message || '导出失败，原记录未修改。'; }
            finally { action.disabled=false; }
          };
          node.append(make('strong',fileLabel),make('p','本地作者已确认 · '+stamp+' · 未登记 Git','candidate-badge'),
            make('p','基准：'+row.base.label+' · '+row.base.revision_sha.slice(0,12)),
            make('p','修订理由：'+row.decision.reason),ident,
            make('p','关联 AI 回执：'+row.ai_receipts.notes.length+' 条'),action);
          ledger.append(node);
        }
      } catch (_) { ledgerStatus.textContent='无法读取此浏览器的本地台账。'; }
    }

    function tab(which) {
      const showLedger=which==='ledger';
      newTab.setAttribute('aria-pressed',String(!showLedger)); ledgerTab.setAttribute('aria-pressed',String(showLedger));
      review.hidden=showLedger; ledgerSection.hidden=!showLedger;
      if (showLedger) decideRows();
    }

    function paintPreview() {
      compare.replaceChildren();
      if (!base || !candidate) { compare.hidden=true; return; }
      const delta=compareLines(base.text,candidate.text);
      comparison={before_lines:delta.beforeCount,after_lines:delta.afterCount,bounded_interval:Boolean(delta.coarse)};
      compare.hidden=false;
      const head=make('h3','基准稿与候选稿');
      const pair=make('div',null,'candidate-change-pair');
      for (const [i,rows] of [delta.before, delta.after].entries()) {
        const side=make('div',null,'candidate-change-side'), lines=make('pre');
        for (const [n,text] of rows) lines.append(make(i?'ins':'del',n+'  '+text));
        if (!rows.length) lines.textContent='—';
        side.append(make('strong',(i?'候选稿':'基准稿')+'（'+(i?delta.afterCount:delta.beforeCount)+' 行）'),lines); pair.append(side);
      }
      compare.append(head,pair);
      if (delta.coarse || delta.beforeCount>70 || delta.afterCount>70) compare.append(make('p',delta.coarse?
        '修改较大，显示两边变化区间的前 70 行，未自动逐行配对。':'仅显示两边各前 70 条变动；审阅包包含完整原文。','candidate-warning'));
      if (!delta.beforeCount && !delta.afterCount && candidate.sha256!==base.sha256) {
        compare.append(make('p','行内容相同，文件字节不同（例如换行格式）；请核对。','candidate-warning'));
      }
    }

    function scopedNotes() {
      const value=window.paperReviewNotesSnapshot?.(scope);
      return Array.isArray(value?.notes)?value.notes:[];
    }

    function validateReceipts(raw) {
      if (!candidate) throw new Error('请先导入候选稿。');
      const parser=window.paperReviewHandoff?.parseReceipts;
      if (typeof parser!=='function') throw new Error('回执核对组件暂不可用。');
      if (raw?.candidate_sha256!==undefined &&
          (!hex64.test(raw.candidate_sha256) || raw.candidate_sha256!==candidate.sha256)) {
        throw new Error('回执附带的候选稿 SHA-256 与此文件不一致。');
      }
      const notes=scopedNotes();
      const result=parser(raw,scope,notes,scope.knownRevisions||[]);
      return {rows:result.receipts,binding:raw.candidate_sha256===candidate.sha256?'same_candidate_sha256':'verified_base_only'};
    }

    let returnFocus=trigger;
    async function openDialog(localDraft=null){
      const ctx=getContext();
      if (dialog.open || !topScope(ctx)) return;
      if (localDraft && (!localDraft.ctx || typeof localDraft.text!=='string' ||
          ['paperId','revisionId','revisionSha','manuscriptSha256'].some(k=>localDraft.ctx[k]!==ctx[k]))) return;
      returnFocus=localDraft?.opener||trigger;
      const opening=++epoch;
      scope=ctx; base=null; candidate=null; comparison=null; receiptDoc=null; receipts=[]; binding=null;
      confirmed=false; busy=false; input.value=''; reason.value=''; receiptFile.value='';
      baseDescription.textContent='所选基准：'+ctx.revisionLabel+' · '+ctx.revisionSha.slice(0,12)+' · 核对正文摘要中';
      status.textContent=''; compare.hidden=true;
      candidateStatus.textContent='请先核对所选冻结稿，再导入候选 Markdown。文件本身不证明它基于哪个版本。';
      receiptStatus.textContent='AI 回执可选，只收与当前基准及现有批注相符的记录。';
      tab('review'); enable(); dialog.showModal(); close.focus();
      try {
        const value=await verifiedBase(scope);
        if (opening!==epoch || !dialog.open) return;
        if (!sameBase()) throw new Error('当前已打开其他稿件，请关闭后重新核对。');
        base=value;
        baseDescription.textContent='已核验基准：'+value.label+' · Git '+value.revision_sha.slice(0,12)+' · SHA-256 '+value.sha256;
      } catch (error) {
        if (opening===epoch && dialog.open) baseDescription.textContent=error.message || '无法验证冻结基准。';
      }
      enable();
      if (base && localDraft && opening===epoch && dialog.open) {
        const file=new File([localDraft.text],ctx.paperId+'-'+ctx.revisionId+'-本地写稿.md',{type:'text/markdown;charset=utf-8'});
        await loadCandidate(file);
      }
    }
    trigger.onclick=()=>void openDialog();
    async function loadCandidate(file){
      if (!base || !sameBase()) return;
      const current=++candidateGeneration, opening=epoch;
      candidate=null; comparison=null; receiptDoc=null; receipts=[]; binding=null; receiptFile.value=''; confirmed=false;
      receiptStatus.textContent='AI 回执可选，只收与当前基准及现有批注相符的记录。'; compare.hidden=true;
      busy=true; enable(); status.textContent=''; candidateStatus.textContent='正在读取候选稿并核对字节摘要…';
      try {
        const data=await readFile(file,/\.(?:md|markdown)$/i);
        if (!data.text.trim()) throw new Error('候选 Markdown 只有空白。');
        const sha=await digest(data.bytes);
        if (current!==candidateGeneration || opening!==epoch || !dialog.open) return;
        if (!sameBase()) throw new Error('所选冻结稿已变化，请重新打开候选稿核对。');
        candidate={filename:String(file.name).slice(0,220),sha256:sha,bytes:data.bytes.byteLength,text:data.text};
        candidateStatus.textContent=sha===base.sha256?'文件与冻结基准完全相同，没有可确认的改动。':
          candidate.filename+' · SHA-256 '+sha+'。请确认它与当前基准的对应关系。';
        paintPreview();
      } catch (error) {
        if (current===candidateGeneration && opening===epoch && dialog.open) {
          candidate=null; candidateStatus.textContent=error.message || '候选稿读取失败。';
        }
      } finally {
        if (current===candidateGeneration && opening===epoch) { busy=false; enable(); }
      }
    }
    input.onchange=()=>void loadCandidate(input.files[0]);

    receiptFile.onchange=async()=>{
      if (!candidate || !sameBase() || busy) return;
      const version=candidateGeneration, opening=epoch;
      busy=true; enable();
      try {
        const file=receiptFile.files[0];
        const {text}=await readFile(file,/\.json$/i);
        let raw;
        try { raw=JSON.parse(text); } catch (_) { throw new Error('AI 回执不是有效 JSON。'); }
        if (version!==candidateGeneration || opening!==epoch || !dialog.open) return;
        const validated=validateReceipts(raw);
        receiptDoc=raw; receipts=validated.rows; binding=validated.binding;
        receiptStatus.textContent='已核对 '+receipts.length+' 条 AI 回执。'+(binding==='same_candidate_sha256'?
          '文件 SHA-256 相符，仍不表示实验证据已确认。':'仅核对到同一基准和批注；回执没有声明候选稿摘要。');
      } catch (error) {
        if (version===candidateGeneration && opening===epoch && dialog.open) {
          receiptStatus.textContent=(error.message || '核对失败。')+(receiptDoc?' 保留上一次已核对的回执。':' 未加入回执。');
        }
      } finally {
        if (version===candidateGeneration && opening===epoch) { busy=false; enable(); }
      }
    };

    confirm.onclick=()=>{
      if (confirm.disabled || !base || !candidate || !comparison || !sameBase() || confirmed || busy) return;
      const why=reason.value.trim();
      if (!why || why.length>MAX_REASON || candidate.sha256===base.sha256) return;
      busy=true; enable();
      try {
        const validated=receiptDoc ? validateReceipts(receiptDoc):{rows:[],binding:'none'};
        const row={
          schema:SCHEMA, id:crypto.randomUUID(), paper_id:scope.paperId, base, candidate, preview:comparison,
          decision:{status:'author_confirmed_local',at:new Date().toISOString(),reason:why,git_registered:false,evidence_confirmed:false},
          ai_receipts:{binding:validated.binding,notes:validated.rows},
        };
        appendDecision(row);
        confirmed=true;
        tab('ledger');
      } catch (error) {
        status.textContent=error?.name==='QuotaExceededError'?'此浏览器存储空间不足；没有确认候选稿，旧台账未动。':
          (error.message || '无法写入本地确认台账；原稿未修改。');
      } finally { busy=false; enable(); }
    };

    dialog.addEventListener('close',()=>{
      epoch++;busy=false;scope=base=candidate=comparison=receiptDoc=null;receipts=[];
      if (returnFocus?.isConnected && returnFocus.getClientRects().length) returnFocus.focus({preventScroll:true});
      returnFocus=trigger;
    });
    close.onclick=()=>dialog.close();
    reason.oninput=enable;
    newTab.onclick=()=>tab('review'); ledgerTab.onclick=()=>tab('ledger');
    document.addEventListener('paper:context',event=>{
      trigger.disabled=!topScope(event.detail);
      if (dialog.open && !sameBase(event.detail)) {
        status.textContent='冻结稿已切换，请关闭后重新选择基准。'; enable();
      }
    });
    return Object.freeze({openDraft:openDialog});
  }

  window.paperReviewCandidate=Object.freeze({mount});
})();
