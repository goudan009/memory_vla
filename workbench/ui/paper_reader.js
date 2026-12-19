/* Read-only manuscript view. Repository text is untrusted: never insert it as HTML. */
(() => {
  'use strict';
  const root=document.querySelector('[data-paper-reader]');
  if (!root || root.dataset.paperInitialized) return;
  root.dataset.paperInitialized='true';
  const byId = id => root.querySelector('#'+id);
  const embedded=root.dataset.paperEmbedded==='true';
  const headerNode=root.querySelector('.reader-header');
  const onPaperRoute=()=>!embedded ||
    (/^\/workbench\/?$/.test(location.pathname) && new URLSearchParams(location.search).get('section')==='paper');
  const paneVisible=()=>onPaperRoute() && !root.closest('[hidden]');
  let author, candidateReview, authoring=false, routeHash=null;
  const knownMode=value=>['revision','compare'].includes(value)?value:'read';
  function writeView(next) {
    if (mode==='read') {
      next.searchParams.delete('mode'); next.searchParams.delete('baseline');
    } else {
      next.searchParams.set('mode',mode);
      if (baselineId) next.searchParams.set('baseline',baselineId);
      else next.searchParams.delete('baseline');
    }
  }
  function updateRoute(change) {
    if (!onPaperRoute()) return;
    const next=new URL(location.href);
    change(next);
    routeHash=next.hash;
    if (next.href!==location.href) {
      history.replaceState(history.state,'',next);
      if (embedded) window.dispatchEvent(new Event('workbench:paper-routechange'));
    }
  }
  const title = byId('paper-title'), subtitle = byId('paper-subtitle');
  const article = byId('manuscript'), layout = byId('paper-layout'), status = byId('paper-status');
  const controls = byId('paper-controls'), selectPaper = byId('paper-select'), selectRevision = byId('paper-revision');
  const original = byId('paper-original'), changeBox = byId('paper-changes');
  const toc = byId('paper-toc'), tocList = toc.querySelector('ol'), tocToggle = byId('toc-toggle');
  const baseline=byId('paper-baseline'), modeButtons=[...root.querySelectorAll('[data-reader-mode]')];
  const compare=byId('paper-comparison'), compareStatus=byId('paper-comparison-status');
  const compareFilters=byId('paper-compare-filters'), compareContent=byId('paper-comparison-content');
  const revisionStatus=byId('paper-revision-status');
  const onlyChanges=byId('paper-only-changes'), onlyNumeric=byId('paper-only-numerics');
  let mode='read', baselineId, compareGeneration=0, lastComparison, verifiedManuscript;
  let readingChapters=[], readingPosition=null, pinnedSection=null, renderMath=null, writingOptions=null;
  const compareCache=new Map(), viewedPairs=new Map();
  const rail = byId('paper-evidence-rail'), railContent = byId('reader-evidence-content');
  const wide = matchMedia('(min-width:1100px)');
  let railOwner, activeDisclosure, disclosureId=0;
  const safeId = /^[a-zA-Z0-9_-]{1,100}$/;
  const url = (path, query) => path + '?' + new URLSearchParams(query);
  let papers = [], selectedPaper, selectedRevision, generation = 0, observer;
  const evidenceCache = new Map();

  function make(tag, value, css) {
    const el = document.createElement(tag);
    if (value != null) el.textContent = value;
    if (css) el.className = css;
    return el;
  }

  function safeLink(value, base) {
    if (typeof value !== 'string' || /^[\u0000-\u0020/\\]/.test(value) || value.includes('\\')) return null;
    try {
      const u = new URL(value, base);
      return u.protocol === 'https:' && !u.username && !u.password ? u : null;
    } catch (_) { return null; }
  }

  function inline(element, source, base) {
    // Intentionally supports the inline constructs actually used in registered manuscripts.
    // Unsupported syntax and raw HTML remain literal, not executable or silently discarded.
    const syntax = /(!?)\[([^\]\n]+)\]\(([^ ()\n]+)\)|\*\*([^*\n]+)\*\*|`([^`\n]+)`|\$([^$\n]+)\$|(?<!\*)\*([^*\n]+)\*(?!\*)/g;
    let end = 0;
    for (const match of source.matchAll(syntax)) {
      element.append(source.slice(end, match.index));
      const [, image, label, href, bold, code, math, italic] = match;
      if (href) {
        const target = safeLink(href, base);
        if (target && !image) {
          const a = make('a', label);
          a.href = target.href;
          a.target = '_blank';
          a.rel = 'noopener noreferrer';
          element.append(a);
        } else if (target && image) {
          // Keep image references readable without silently making network requests.
          const a = make('a', '图：' + label);
          a.href = target.href;
          a.target = '_blank';
          a.rel = 'noopener noreferrer';
          element.append(a);
        } else element.append(match[0]);
      } else if (bold) element.append(make('strong', bold));
      else if (code) element.append(make('code', code));
      else if (math) element.append(renderMath ? renderMath(math) : make('span', math, 'paper-inline-math'));
      else element.append(make('em', italic));
      end = match.index + match[0].length;
    }
    element.append(source.slice(end));
    return element;
  }

  const mdHeading = /^(#{1,6})\s+(.+?)\s*$/;
  const mdList = /^\s*(?:(\d+)[.)]|[-*+])\s+(.*)$/;
  const mdFence = /^\s*(```+|~~~+)/;
  const mdMath = /^\s*\$\$\s*$/;
  const mdRule = /^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/;
  const tableCells = line => line.trim().replace(/^\|/, '').replace(/(?<!\\)\|$/, '').split(/(?<!\\)\|/).map(c => c.trim().replace(/\\\|/g, '|'));
  const tableStart = (lines,i) => lines[i].includes('|') && /^\s*\|?\s*:?-{3,}/.test(lines[i+1] || '') && tableCells(lines[i+1]).every(c => /^:?-{3,}:?$/.test(c));
  const norm = value => String(value || '').normalize('NFC').replace(/\s+/g, ' ').trim();

  function manuscriptBlocks(source) {
    const lines = source.replace(/\r\n?/g,'\n').split('\n');
    const out = [];
    let section = '';
    let index = 0;
    const moreBlock = i => mdHeading.test(lines[i]) || mdList.test(lines[i]) || mdFence.test(lines[i]) ||
      mdMath.test(lines[i]) || mdRule.test(lines[i]) || /^\s*>/.test(lines[i]) || tableStart(lines,i);
    while (index < lines.length) {
      const start = index, line = lines[index++];
      if (!line.trim()) continue;
      const heading = mdHeading.exec(line), fence = mdFence.exec(line), item = mdList.exec(line);
      if (heading) {
        if (heading[1].length > 1) section = heading[2];
        out.push({kind:'heading', raw:heading[2], section, level:heading[1].length, sourceLine:start});
        continue;
      }
      if (mdMath.test(line) || fence) {
        const math = !fence;
        const close = value => math ? mdMath.test(value) : value.trim().startsWith(fence[1]);
        while (index < lines.length && !close(lines[index])) index++;
        out.push({kind:math?'math':'code', raw:lines.slice(start+1,index).join('\n'), section});
        if (index < lines.length) index++;
        continue;
      }
      if (mdRule.test(line)) { out.push({kind:'hr', raw:line, section}); continue; }
      if (/^\s*>/.test(line)) {
        while (index < lines.length && /^\s*>/.test(lines[index])) index++;
        const parts = lines.slice(start,index).map(value=>value.replace(/^\s*>[ \t]?/, ''));
        const raw = parts.join('\n');
        out.push({kind:'quote', raw, parts:raw.split(/\n\s*\n/), section});
        continue;
      }
      if (tableStart(lines,start)) {
        const header = tableCells(line);
        index++;
        const rows = [];
        while (index < lines.length && lines[index].includes('|') && tableCells(lines[index]).length===header.length) {
          rows.push(tableCells(lines[index++]));
        }
        out.push({kind:'table', raw:lines.slice(start,index).join('\n'), header, rows, section});
        continue;
      }
      if (item) {
        const ordered = Boolean(item[1]), rows = [item[2]];
        for (let m; index < lines.length && (m=mdList.exec(lines[index])) && Boolean(m[1])===ordered; index++) rows.push(m[2]);
        out.push({kind:'list', raw:lines.slice(start,index).join('\n'), ordered, start:Number(item[1] || 1), rows, section});
        continue;
      }
      while (index < lines.length && lines[index].trim() && !moreBlock(index)) index++;
      out.push({kind:'paragraph', raw:lines.slice(start,index).join(' '), section});
    }
    return out;
  }

  function table(block, base) {
    const container = make('div', null, 'paper-table-scroll');
    container.tabIndex = 0;
    container.role = 'region';
    container.setAttribute('aria-label', '稿件表格');
    const target = make('table'), head = make('thead'), tr = make('tr'), body = make('tbody');
    for (const col of block.header) {
      const th = inline(make('th'), col, base);
      th.scope = 'col';
      tr.append(th);
    }
    head.append(tr);
    for (const values of block.rows) {
      const row = make('tr');
      for (const cell of values) row.append(inline(make('td'), cell, base));
      body.append(row);
    }
    target.append(head, body);
    container.append(target);
    return container;
  }

  function contentNode(block, base) {
    if (block.kind === 'math' && renderMath) return renderMath(block.raw,true);
    if (block.kind === 'math' || block.kind === 'code') {
      const node = make('pre', null, block.kind==='math'?'paper-math':'paper-code');
      if (block.kind==='math') node.setAttribute('aria-label', '公式（TeX 原式）');
      node.append(make('code', block.raw));
      return node;
    }
    if (block.kind === 'quote') {
      const node = make('blockquote');
      for (const part of block.parts) {
        const paragraph=make('p');
        const lines=part.split(/ {2,}\n/);
        lines.forEach((line,index)=>{
          if (index) paragraph.append(make('br'));
          inline(paragraph,line.replace(/\n/g,' '),base);
        });
        node.append(paragraph);
      }
      return node;
    }
    if (block.kind === 'table') return table(block, base);
    if (block.kind === 'list') {
      const node = make(block.ordered?'ol':'ul');
      if (block.ordered && block.start!==1) node.start = block.start;
      for (const item of block.rows) node.append(inline(make('li'), item, base));
      return node;
    }
    if (block.kind === 'hr') return make('hr');
    if (block.kind === 'heading') return inline(make('h'+Math.max(2,block.level)), block.raw, base);
    return inline(make('p'), block.raw, base);
  }

  function anchors(blocks, paper, revision) {
    const at = new Map();
    // Evidence in the manifest is current-claim data, not an archive of
    // historical evidence. Never attach newer links to a frozen older draft.
    if (!revision.current) return at;
    for (const exp of paper.experiments || []) {
      for (const anchor of exp.anchors || []) {
        const wanted = anchor.revision_id || anchor.revision;
        if (wanted ? wanted!==revision.id && wanted!==revision.revision : !revision.current) continue;
        const heading = norm(anchor.heading), quote = norm(anchor.quote);
        if (!heading && !quote) continue;
        const candidates = blocks.filter(b => heading ?
          norm(b.section)===heading : b.kind==='paragraph'||b.kind==='table'||b.kind==='list'||b.kind==='quote');
        // Only exact, unique matches attach to the manuscript. Never guess near a similar sentence.
        const matches = candidates.filter(b => quote ?
          b.kind!=='heading' && norm(b.raw).includes(quote) : b.kind==='heading' && norm(b.raw)===heading);
        if (matches.length!==1) continue;
        if (!at.has(matches[0])) at.set(matches[0], new Map());
        at.get(matches[0]).set(exp.claim_id, exp);
      }
    }
    return at;
  }

  const evidenceStates = {
    observed: '已核对有效回合', not_complete: '无可引用的完成结果',
    no_valid_result: '没有有效回合', terminal_no_result: '已结束，没有可引用的有效回合',
    not_research_record: '工程检查，不纳入科研结果', identity_unknown: '训练或权重身份待核对',
    unavailable: '记录暂不可读', mismatch: '登记与结果不一致', pairing_unknown: '尚未核对逐回合配对',
    different_conditions: '条件不同，不合并比较', matched_conditions: '逐回合条件已匹配',
    matched_subset: '仅部分回合可配对', receipt_verified: '已核对原诊断回执及产物',
  };

  function evaluationLine(value={}) {
    const line = make('p');
    const valid = Number.isInteger(value.measurement?.effective_n) && value.measurement.effective_n > 0 &&
      Number.isInteger(value.measurement?.successes) && value.measurement.successes>=0 &&
      value.measurement.successes<=value.measurement.effective_n;
    const result = valid ? value.measurement.successes+'/'+value.measurement.effective_n+' 成功'
      : evidenceStates[value.verification] || '待核对';
    line.append([value.method_version, value.label, result].filter(Boolean).join(' · '));
    if (valid && typeof value.eval_id==='string' && safeId.test(value.eval_id)) {
      const a = make('a','打开评估');
      a.href = url('/', {page:'results',benchmark:'b1k2026',
        lineage_target:JSON.stringify({type:'eval',benchmark:'b1k2026',run:value.eval_id})});
      a.target='_blank'; a.rel='noopener noreferrer';
      line.append('　', a);
    }
    return line;
  }

  function renderEvidence(panel, exp) {
    const state = [exp.scientific_status, exp.review_status].filter(Boolean).join(' · ');
    panel.replaceChildren(make('p', exp.question || '实验依据', 'evidence-eval-label'));
    if (state) panel.append(make('p',state,'evidence-status'));
    if (exp.limits) panel.append(make('p','证据边界：'+exp.limits));
    const list = make('div',null,'evidence-eval-list');
    for (const record of exp.evidence || []) {
      const row = make('div',null,'evidence-eval');
      if (record.type==='paired_comparison') {
        let label = (record.label || '配对评估')+' · '+(evidenceStates[record.verification] || '待核对');
        if (Number.isInteger(record.paired_n) && record.paired_n>0) label += '（'+record.paired_n+' 个配对有效回合）';
        row.append(make('p',label,'evidence-eval-label'), evaluationLine(record.a), evaluationLine(record.b),
          make('p','成功数按各自批次统计，不是配对子集的成绩。','evidence-status'));
      } else if (record.type==='diagnostic_receipt') {
        row.append(make('p',(record.label || '诊断')+' · '+(evidenceStates[record.verification] || '待核对'),'evidence-eval-label'));
        if (record.verification==='receipt_verified' && record.observation) row.append(make('p', record.observation));
      } else row.append(evaluationLine(record));
      list.append(row);
    }
    if (!list.childElementCount) list.append(make('p','还没有可引用的实验结果。'));
    panel.append(list);
    if (exp.next) panel.append(make('p','待补：'+exp.next,'evidence-status'));
  }

  async function get(query) {
    const response = await fetch(url('/api/paper-traceability', query), {cache:'no-store'});
    const value = await response.json();
    if (!response.ok) {
      const error = new Error(value.error || '读取失败');
      error.status = response.status;
      throw error;
    }
    return value;
  }

  function unmountRail() {
    if (!railOwner) return;
    railOwner.detail.append(railOwner.panel);
    railOwner=null;
    rail.hidden=true;
    layout.classList.remove('with-evidence');
  }

  function closeRail(restoreFocus) {
    const previous=railOwner;
    if (!previous) return;
    unmountRail();
    previous.detail.open=false;
    if (activeDisclosure===previous) activeDisclosure=null;
    if (restoreFocus) previous.summary.focus({preventScroll:true});
  }

  function openRail(owner) {
    if (!wide.matches || railOwner===owner) return;
    if (railOwner) closeRail(false);
    document.dispatchEvent(new CustomEvent('paper:notes-close'));
    railOwner=owner;
    railContent.replaceChildren(owner.panel);
    rail.hidden=false;
    layout.classList.add('with-evidence');
  }

  function evidenceDisclosure(paper, revision, exp) {
    const detail = make('details',null,'paper-evidence');
    const panel = make('div',null,'evidence-panel');
    detail.dataset.claim=exp.claim_id;
    panel.id='paper-evidence-detail-'+(++disclosureId);
    panel.setAttribute('aria-live','polite');
    const summary=make('summary','查看实验依据 · '+exp.paper_experiment_id);
    summary.setAttribute('aria-controls',panel.id);
    const owner={detail,panel,summary};
    detail.append(summary,panel);
    // Same claim IDs may recur in later manuscripts. Read and cache only against
    // the revision that actually rendered this disclosure, not the newest registry entry.
    const key=JSON.stringify([paper.paper_id,revision.id,revision.revision,exp.claim_id]);
    let loading = false, done = false;
    async function load() {
      if (loading || done) return;
      if (evidenceCache.has(key)) {
        renderEvidence(panel,evidenceCache.get(key)); done=true; return;
      }
      loading = true;
      panel.replaceChildren(make('p','读取实验依据…'));
      try {
        const {experiment,paper_revision:origin}=await get({view:'evidence',paper:paper.paper_id,
          claim:exp.claim_id,revision:revision.id,paper_commit:revision.revision});
        if (origin?.revision_id!==revision.id || origin?.commit!==revision.revision ||
            !experiment || experiment.claim_id!==exp.claim_id) throw new Error('记录与当前冻结稿及段落不匹配');
        evidenceCache.set(key, experiment);
        renderEvidence(panel,experiment);
        done = true;
      } catch (error) {
        if (error?.status===409) {
          panel.replaceChildren(make('p','稿件版本已更新。刷新工作台后再查看实验依据。'));
          return;
        }
        const retry = make('button','重新读取','evidence-retry');
        retry.type='button'; retry.onclick=load;
        panel.replaceChildren(make('p','实验依据暂时不可读。'), retry);
      } finally { loading=false; }
    }
    detail.addEventListener('toggle', () => {
      if (detail.open) { activeDisclosure=owner; openRail(owner); void load(); }
      else {
        if (railOwner===owner) unmountRail();
        if (activeDisclosure===owner) activeDisclosure=null;
      }
    });
    return detail;
  }

  function revisionItems(paper) {
    if (Array.isArray(paper.revisions) && paper.revisions.length) return paper.revisions;
    return [{id:null, current:true, revision:paper.manuscript?.revision, label:'当前稿件',url:paper.manuscript?.url}];
  }

  function activeChapter(id) {
    for (const a of tocList.querySelectorAll('a')) {
      if (a.getAttribute('href')==='#'+id) a.setAttribute('aria-current','location');
      else a.removeAttribute('aria-current');
    }
  }

  function syncModeControls() {
    const possible = selectedPaper && revisionItems(selectedPaper).filter(v=>v.id).length>1;
    byId('paper-review-bar').hidden = !selectedPaper;
    root.querySelector('.reader-modes').hidden = !possible;
    byId('paper-baseline-label').hidden = authoring || mode==='read' || !possible;
    root.querySelector('.reader-control-caption').textContent=mode==='read'||authoring?'稿件版本':'目标版';
    for (const button of modeButtons) {
      button.setAttribute('aria-pressed',String(!authoring && button.dataset.readerMode===mode));
      button.disabled = button.dataset.readerMode!=='read' && !possible;
      if (button.disabled) button.title='只有一份冻结稿件，暂无对照';
      else button.removeAttribute('title');
    }
    const alternatives=revisionItems(selectedPaper||{}).filter(v=>v.id && v.id!==selectedRevision?.id);
    if (!alternatives.some(v=>v.id===baselineId)) baselineId=alternatives[0]?.id || null;
    baseline.replaceChildren(...alternatives.map(v=>{
      const option=make('option',v.label || '已登记稿件');
      option.value=v.id;
      return option;
    }));
    baseline.value=baselineId||'';
    article.hidden=authoring || mode==='compare';
    compare.hidden=authoring || mode!=='compare';
    revisionStatus.hidden=authoring || mode!=='revision' || !revisionStatus.childElementCount;
    root.querySelector('.paper-heading').hidden=authoring;
    root.querySelector('.reader-aside').hidden=authoring;
    layout.classList.toggle('with-authoring',authoring);
    root.toggleAttribute('data-paper-authoring',authoring);
    if(authoring || mode==='compare')byId('paper-options-dialog')?.close();
    byId('paper-author-open').setAttribute('aria-expanded',String(authoring));
  }

  function context(locationState=readingPosition) {
    if (!selectedPaper || !verifiedManuscript) return null;
    const selectedBase = revisionItems(selectedPaper).find(v=>v.id===baselineId);
    const viewed=viewedPairs.get(selectedPaper.paper_id+':'+selectedRevision.id);
    const comparison=viewed && (mode==='read' || viewed.baselineRevisionId===selectedBase?.id)?viewed:null;
    const block = locationState?.section && readingChapters.find(node=>node.dataset.paperSection===locationState.section);
    const sourceUrl = verifiedManuscript.url;
    const sourcePath = safeLink(sourceUrl)?.pathname.match(/\/blob\/[a-f0-9]{40}\/(paper\/drafts\/[^?#]+\.md)$/)?.[1];
    return {
      paperId:selectedPaper.paper_id, revisionId:selectedRevision.id,
      revisionSha:verifiedManuscript.revision || selectedRevision.revision,
      sourceUrl, sourcePath, headingId:block?.id||null, heading:locationState?.section||'',
      excerpt:locationState?.excerpt||'', mode, current:Boolean(selectedRevision.current),
      manuscript:verifiedManuscript.text, content:article,
      manuscriptSha256:verifiedManuscript.manuscript_sha256,
      revisionLabel:selectedRevision.label||'已登记稿件',
      knownRevisions:revisionItems(selectedPaper).map(v=>({id:v.id,revision:v.revision})),
      comparison,
    };
  }

  // Nothing is fetched or dispatched merely by viewing a manuscript. The plan
  // surface has its own retryable asset loader so a plan outage does not break reading.
  const planTrigger=byId('paper-plan-toggle'), planDialog=byId('paper-plan-dialog');
  const planFeedback=byId('paper-plan-feedback');
  let planEpoch=0, planAsset=null, planStyle=null;
  function loadPlanScript(){
    if (window.PaperPlanReview) return Promise.resolve();
    if (planAsset) return planAsset;
    planAsset=new Promise((resolve,reject)=>{
      const script=document.createElement('script'); script.src='/paper_plan_review.js?ui=1';
      script.onload=()=>{if (window.PaperPlanReview) resolve(); else {script.remove();planAsset=null;reject(new Error('plan module unavailable'));}};
      script.onerror=()=>{script.remove();planAsset=null;reject(new Error('plan module unavailable'));};
      document.head.append(script);
    }); return planAsset;
  }
  function ensurePlanStyle(){
    if (planStyle) return;
    planStyle=document.createElement('link');planStyle.rel='stylesheet';planStyle.href='/paper_plan_review.css?ui=1';
    planStyle.onerror=()=>{planStyle?.remove();planStyle=null;};
    document.head.append(planStyle);
  }
  function syncPlan(ctx){
    planTrigger.disabled=!ctx?.current || !ctx?.manuscriptSha256;
    planTrigger.title=ctx && !ctx.current?'历史稿只读；切到当前稿查看关联计划。':'';
    if (planTrigger.disabled && planDialog.open) planDialog.close();
  }
  async function openPlan(){
    const ctx=window.paperReaderContext(), ticket=++planEpoch;
    if (!ctx?.current || planTrigger.disabled || !paneVisible()) return;
    if (!planDialog.open) planDialog.showModal();
    planFeedback.hidden=false;planFeedback.textContent='正在打开这版稿件的计划…';
    ensurePlanStyle();
    const fresh=()=>{const now=window.paperReaderContext();return ticket===planEpoch && planDialog.open && now?.current && now.paperId===ctx.paperId &&
      now.revisionId===ctx.revisionId && now.revisionSha===ctx.revisionSha && now.manuscriptSha256===ctx.manuscriptSha256;};
    try {
      await loadPlanScript(); if (!fresh()) return;
      planFeedback.hidden=true;
      await window.PaperPlanReview.open({paper_id:ctx.paperId,revision_id:ctx.revisionId,
        paper_revision:ctx.revisionSha,manuscript_sha256:ctx.manuscriptSha256});
    } catch (_) {
      if (!fresh()) return;
      const retry=make('button','重试'); retry.type='button';retry.onclick=openPlan;
      planFeedback.hidden=false;planFeedback.replaceChildren('暂时打不开研究计划。 ',retry);
    }
  }
  planTrigger.onclick=openPlan;
  byId('paper-plan-close').onclick=()=>planDialog.close();
  planDialog.addEventListener('close',()=>{
    ++planEpoch; window.PaperPlanReview?.clear(); planFeedback.hidden=true;
  });
  function jumpPlanClaim(event){
    const r=event.detail||{}, ctx=window.paperReaderContext();
    if (!planDialog.open || !ctx?.current || ctx.paperId!==r.paper_id || ctx.revisionId!==r.revision_id ||
        ctx.revisionSha!==r.paper_revision || ctx.manuscriptSha256!==r.manuscript_sha256 ||
        typeof r.claim_id!=='string' || !/^[A-Za-z0-9_-]{1,128}$/.test(r.claim_id)) return;
    const match=[...article.querySelectorAll('details[data-claim]')].filter(node=>node.dataset.claim===r.claim_id);
    if (match.length!==1) {
      planFeedback.hidden=false;planFeedback.textContent='这项主张在当前稿中没有唯一的原文位置。';return;
    }
    planDialog.close();
    if (mode!=='read') void setMode('read');
    updateRoute(next=>{next.hash='paper-claim-'+r.claim_id;});focusClaimFromHash();
    match[0].querySelector('summary')?.focus({preventScroll:true});
  }
  window.addEventListener('paper:plan-claim',jumpPlanClaim);
  function notifyContext() {
    syncPlan(context());
    document.dispatchEvent(new CustomEvent('paper:context',{detail:context()}));
  }

  function position() {
    if (pinnedSection) return pinnedSection;
    if (!paneVisible() || authoring || layout.hidden || !readingChapters.length) return readingPosition;
    const threshold=(headerNode?.getBoundingClientRect().bottom||0)+35;
    const collection=mode==='compare' ? [...compareContent.querySelectorAll('.paper-diff-section')] : readingChapters;
    if (!collection.length) return readingPosition;
    const before=collection.filter(node=>node.getBoundingClientRect().top<=threshold);
    const nearest=before.at(-1)||collection[0];
    const selected=mode==='compare' ? null : [...article.querySelectorAll('[data-paper-block]')]
      .find(node=>node.dataset.paperPath===nearest.dataset.paperPath && node.getBoundingClientRect().bottom>threshold);
    return {section:nearest.dataset.paperSection,path:nearest.dataset.paperPath,
      id:mode==='compare'?null:nearest.id,excerpt:selected?.dataset.paperSource?.slice(0,140)||''};
  }

  function sectionKey(path,label) {
    const filtered=(Array.isArray(path)?path:[]).filter(v=>v && v!==title.textContent && v!==subtitle.textContent);
    return JSON.stringify(filtered.length?filtered:label?[label]:[]);
  }

  function bySection(nodes, locationState) {
    if (!locationState) return null;
    if (locationState.path) {
      const exactPath=nodes.filter(node=>node.dataset.paperPath===locationState.path);
      if (exactPath.length===1) return exactPath[0];
    }
    const section=norm(locationState.section);
    if (!section) return null;
    const exact=nodes.filter(node=>norm(node.dataset.paperSection)===section);
    return exact.length===1?exact[0]:null;
  }

  function restorePosition(saved, findNearest=false) {
    if (!saved || !paneVisible() || authoring) return false;
    const candidates=mode==='compare' ? [...compareContent.querySelectorAll('.paper-diff-section')] : readingChapters;
    let target=bySection(candidates,saved);
    const exact=Boolean(target);
    if (!target && findNearest && mode!=='compare') {
      let path=[];
      try { path=JSON.parse(saved.path||'[]'); } catch (_) { /* old link without ancestry */ }
      for (let length=path.length-1; !target && length>0; length--) {
        target=bySection(candidates,{path:JSON.stringify(path.slice(0,length))});
      }
      if (!target && saved.id) target=candidates.find(node=>node.id===saved.id);
    }
    if (!target) return false;
    if (mode!=='compare' && exact && saved.excerpt) {
      const matches=[...article.querySelectorAll('[data-paper-block]')].filter(node=>
        node.dataset.paperPath===target.dataset.paperPath && node.dataset.paperSource?.startsWith(saved.excerpt));
      if (matches.length===1) matches[0].scrollIntoView({block:'start'});
      else target.scrollIntoView({block:'start'});
    } else target.scrollIntoView({block:'start'});
    if (mode!=='compare') {
      readingPosition={...saved,section:target.dataset.paperSection,path:target.dataset.paperPath,id:target.id};
      if (pinnedSection) pinnedSection=readingPosition;
      activeChapter(target.id);
    } else {
      const anchor=bySection(readingChapters,saved);
      if (anchor) activeChapter(anchor.id);
    }
    return exact;
  }

  function externalSource(label, value) {
    const link=safeLink(value?.url);
    if (!link) return null;
    const el=make('a',label,'paper-diff-source');
    el.href=link.href; el.target='_blank'; el.rel='noopener noreferrer';
    return el;
  }

  const diffLabels={added:'新增',removed:'删除',changed:'修改',ambiguous:'对应关系待核对',unchanged:'未变化'};
  function contrastText(el,value,other,tag) {
    if (!value) { el.textContent='—'; return; }
    if (!other) { el.append(make(tag,value)); return; }
    const a=Array.from(value), b=Array.from(other);
    let start=0,end=0;
    while (start<a.length && start<b.length && a[start]===b[start]) start++;
    while (end<a.length-start && end<b.length-start && a[a.length-1-end]===b[b.length-1-end]) end++;
    const change=a.slice(start,a.length-end).join('');
    if (change) el.append(a.slice(0,start).join(''),make(tag,change),a.slice(a.length-end).join(''));
    else el.textContent=value;
  }

  function comparisonTable(value,other,tag,align) {
    if (!value || !value.includes('|')) return null;
    const blocks=manuscriptBlocks(value);
    if (blocks.length!==1 || blocks[0].kind!=='table' || !blocks[0].rows.length) return null;
    const own=blocks[0], peer=other&&manuscriptBlocks(other);
    const paired=align && peer?.length===1 && peer[0].kind==='table' &&
      own.header.join('\u0000')===peer[0].header.join('\u0000') && own.rows.length===peer[0].rows.length &&
      own.rows.every((row,i)=>row[0]===peer[0].rows[i][0]) &&
      new Set(own.rows.map(row=>row[0])).size===own.rows.length;
    const view=table(own);
    if (paired) [...view.querySelectorAll('tbody tr')].forEach((tr,i)=>{
      [...tr.cells].forEach((td,j)=>{
        const a=own.rows[i][j], b=peer[0].rows[i][j];
        if (a!==b) { td.replaceChildren(); contrastText(td,a,b,tag); }
      });
    });
    return view;
  }

  function comparisonRow(row) {
    const item=make('article',null,'paper-diff-row');
    item.dataset.changeState=row.state;
    item.append(make('h3',diffLabels[row.state]||'待核对'));
    const pair=make('div',null,'diff-pair');
    const clear = row.state!=='ambiguous';
    for (const [value,other,kind,label,tag] of [
      [row.before,row.after,'before','基准版','del'],[row.after,row.before,'after','目标版','ins']]) {
      const cell=make('div',null,'diff-cell diff-'+kind), copy=make('p');
      const parsed=!row.partial_excerpt && comparisonTable(value,other,tag,row.state==='changed');
      cell.append(make('b',label),parsed||copy);
      if (!parsed) {
        if (clear) contrastText(copy,value,other,tag);
        else copy.textContent=value||'—';
      }
      pair.append(cell);
    }
    item.append(pair);
    if (row.numeric_state==='aligned' && row.numeric?.length) {
      const numbers=make('ul',null,'diff-numeric');
      for (const change of row.numeric) numbers.append(make('li','数值：'+change.before+' → '+change.after));
      item.append(numbers);
    } else if (row.numeric_state==='ambiguous') {
      item.append(make('p','数值位置或单位未可靠对齐，请核对原文。','diff-numeric-unknown'));
    }
    return item;
  }

  function paintComparison(result,saved) {
    const numeric=onlyNumeric.checked, changed=onlyChanges.checked || numeric;
    const shown=(result.rows||[]).filter(row=>!numeric || row.numeric_state==='aligned' && row.numeric?.length);
    const sections=new Map();
    const keyOf=(path,label)=>sectionKey(path,label||'标题与卷首');
    for (const outline of result.sections||[]) {
      sections.set(keyOf(outline.path,outline.title),{outline,rows:[]});
    }
    for (const row of shown) {
      const label=row.section||'标题与卷首', key=keyOf(row.section_path,label);
      if (!sections.has(key)) sections.set(key,{outline:{title:label,path:row.section_path},rows:[]});
      sections.get(key).rows.push(row);
    }
    compareContent.replaceChildren();
    for (const {outline,rows} of sections.values()) {
      if (!rows.length && (changed || !Number.isInteger(outline.unchanged) || outline.unchanged<1)) continue;
      const group=make('section',null,'paper-diff-section');
      const heading=outline.path?.at(-1)||outline.title||'标题与卷首';
      group.dataset.paperSection=heading;
      group.dataset.paperPath=sectionKey(outline.path,heading);
      group.append(make('h2',heading));
      if (!changed && outline.unchanged>0) group.append(make('p',outline.unchanged+' 个段落一致，完整上下文见「正文」。','paper-diff-notice'));
      group.append(...rows.map(comparisonRow));
      compareContent.append(group);
    }
    if (!compareContent.childElementCount) compareContent.append(make('p',numeric?
      '已加载的内容没有对齐的数值变化。单位不明或未能逐项对齐的变化仍可在普通对照核查。':'没有可显示的差异。','paper-diff-notice'));
    if (Number.isInteger(result.next_offset) && result.next_offset>0) {
      const more=make('button','加载更多变动','paper-more-differences');
      more.type='button'; more.onclick=()=>void moreDifferences(result,more);
      compareContent.append(more);
    }
    const sum=result.summary||{};
    const bits=[['added','新增'],['removed','删除'],['changed','修改'],['ambiguous','待核对']].filter(([key])=>Number.isInteger(sum[key]) && sum[key]>0)
      .map(([key,label])=>label+' '+sum[key]);
    compareStatus.replaceChildren(make('span',(result.from?.label||'基准版')+' → '+(result.to?.label||'目标版')+'　'+(bits.join(' · ')||'没有检出的段落差异')));
    if (sum.omitted) compareStatus.append(make('p','还有 '+sum.omitted+' 条尚未显示，不代表它们没有变化。'));
    if (numeric) compareStatus.append(make('p','只列已对齐的数值；未对齐不代表数值没有变化。','evidence-status'));
    if (saved?.section && !restorePosition(saved)) {
      compareStatus.append(make('p','在当前筛选中未找到「'+saved.section+'」的对应变动。返回正文仍可从该节继续。','evidence-status'));
    }
  }

  function clearRevisionMarks() {
    for (const node of article.querySelectorAll('.revision-note')) node.remove();
    for (const node of article.querySelectorAll('.revision-mark')) {
      node.classList.remove('revision-mark'); delete node.dataset.revisionState;
    }
    revisionStatus.hidden=true;
  }

  function paintRevision(result,saved) {
    clearRevisionMarks();
    const blocks=[...article.querySelectorAll('[data-paper-block]')];
    let aligned=0;
    for (const row of result.rows||[]) {
      if (!['changed','added'].includes(row.state) || !row.after || row.partial_excerpt) continue;
      const path=sectionKey(row.section_path,row.section);
      const matches=blocks.filter(node=>node.dataset.paperPath===path &&
        norm(node.dataset.paperSource)===norm(row.after));
      // Never pin a model-assumed pairing or a deleted paragraph to different prose.
      if (matches.length!==1) continue;
      const node=matches[0];
      node.classList.add('revision-mark'); node.dataset.revisionState=row.state; aligned++;
      if (row.before) {
        const note=make('details',null,'revision-note revision-old');
        const copy=make('p'); copy.append(make('del',row.before));
        note.append(make('summary','修改 · 查看基准版原句'),copy);
        node.after(note);
      } else node.after(make('div','新增','revision-note'));
    }
    revisionStatus.hidden=authoring;
    revisionStatus.replaceChildren(make('span',aligned?
      '已标出 '+aligned+' 处能定位到正文的修订。删除及无法准确定位的段落请看「两版对照」。'
      :'没有能准确定位到本稿正文的修订标记。可在「两版对照」核查两稿内容。'));
    const link=make('button','打开并排对照');
    link.type='button'; link.onclick=()=>void setMode('compare');
    revisionStatus.append('　',link);
    restorePosition(saved,true);
  }

  async function requestComparison(saved=readingPosition) {
    const seq=++compareGeneration;
    const paper=selectedPaper, target=selectedRevision?.id;
    if (!paper || !target || !baselineId || baselineId===target || mode==='read') return;
    const from=baselineId, key=[paper.paper_id,from,target].join(':');
    const state=mode;
    const holder=state==='compare'?compareStatus:revisionStatus;
    clearRevisionMarks();
    if (state==='compare') { compareContent.replaceChildren(); compareFilters.hidden=true; }
    holder.hidden=state==='revision' && authoring;
    holder.replaceChildren(make('span','正在核对两份冻结稿件…'));
    try {
      const result=compareCache.get(key) || (await get({view:'compare',paper:paper.paper_id,from,to:target})).comparison;
      if (seq!==compareGeneration || state!==mode) return;
      const baselineMeta=revisionItems(paper).find(r=>r.id===from);
      if (!result || result.from?.revision_id!==from || result.to?.revision_id!==target ||
          result.from.revision!==baselineMeta?.revision || result.to.revision!==selectedRevision.revision ||
          !/^[a-f0-9]{64}$/.test(result.from.manuscript_sha256||'') ||
          result.to.manuscript_sha256!==verifiedManuscript?.manuscript_sha256) throw new Error('稿件对照身份不符');
      lastComparison=result;
      const readable=result.state==='ready' && Array.isArray(result.rows);
      if (!readable) {
        holder.replaceChildren(make('span','至少一份冻结稿件的原文暂不可用，未生成差异。'));
        for (const source of [externalSource('基准版原稿',result.from),externalSource('目标版原稿',result.to)]) if (source) holder.append('　',source);
        return;
      }
      compareCache.set(key,result);
      viewedPairs.set(paper.paper_id+':'+target,{
        baselineRevisionId:from, baselineRevisionSha:result.from.revision,
        targetRevisionId:target, targetRevisionSha:result.to.revision,
      });
      notifyContext();
      if (state==='compare') { compareFilters.hidden=false; paintComparison(result,saved); }
      else paintRevision(result,saved);
    } catch (_) {
      if (seq!==compareGeneration || state!==mode) return;
      const retry=make('button','重试'); retry.type='button'; retry.onclick=()=>void requestComparison(saved);
      holder.replaceChildren(make('span','对照暂不可读。'), '　', retry);
    }
  }

  async function moreDifferences(result,button) {
    const scope=compareGeneration, saved=position();
    const from=result.from.revision_id,to=result.to.revision_id, paper=selectedPaper.paper_id;
    button.disabled=true; button.textContent='正在加载更多变动…';
    try {
      const {comparison:page}=await get({view:'compare',paper,from,to,offset:result.next_offset});
      if (mode!=='compare' || scope!==compareGeneration) return;
      if (page.state!=='ready' || page.offset!==result.next_offset ||
          page.from?.revision_id!==from || page.to?.revision_id!==to ||
          page.from.revision!==result.from.revision || page.to.revision!==result.to.revision ||
          page.from.manuscript_sha256!==result.from.manuscript_sha256 ||
          page.to.manuscript_sha256!==result.to.manuscript_sha256 || !Array.isArray(page.rows)) throw new Error('对照页身份不符');
      const merged={...page,rows:[...result.rows,...page.rows]};
      lastComparison=merged;
      compareCache.set([paper,from,to].join(':'),merged);
      paintComparison(merged,saved);
    } catch (_) {
      button.textContent='加载失败，点击重试'; button.disabled=false;
    }
  }

  async function setMode(next, fromRoute=false, destination=null) {
    author?.close({focus:false});
    if (!['read','revision','compare'].includes(next) || next===mode || !selectedPaper ||
        next!=='read' && revisionItems(selectedPaper).filter(v=>v.id).length<2) return;
    const saved=destination||position();
    if (mode!=='compare') readingPosition=saved;
    mode=next; ++compareGeneration; lastComparison=null;
    clearRevisionMarks(); closeRail(false); syncModeControls();
    if (!fromRoute) updateRoute(writeView);
    notifyContext();
    if (mode==='read') restorePosition(saved) || restorePosition(readingPosition,true);
    else await requestComparison(saved);
  }

  function onCompareFilter() {
    if (mode==='compare' && lastComparison && lastComparison.state!=='snapshot_unavailable') {
      paintComparison(lastComparison,position());
    }
  }

  function focusClaimFromHash() {
    const match = /^#paper-claim-([A-Za-z0-9_-]{1,128})$/.exec(location.hash);
    if (!match || mode!=='read' || authoring || !selectedRevision?.current || !onPaperRoute() || !paneVisible()) return false;
    const matches = Array.from(article.querySelectorAll('details[data-claim]'))
      .filter(node=>node.dataset.claim===match[1]);
    if (matches.length!==1) return false;
    const target=matches[0];
    requestAnimationFrame(()=>{
      if (mode!=='read' || authoring || !onPaperRoute() || !paneVisible() ||
          location.hash!==match[0] || !target.isConnected || !article.contains(target)) return;
      target.open=true;
      const offset=article.closest('[data-paper-reader]')?.querySelector('.reader-header')?.getBoundingClientRect().bottom ?? 0;
      window.scrollTo(0, Math.max(0,window.scrollY+target.getBoundingClientRect().top-Math.max(0,offset)-12));
    });
    return true;
  }

  function renderDraft(paper, revision, manuscript, saved) {
    verifiedManuscript=manuscript;
    renderMath=window.paperMath?.createRenderer?.() || null;
    const blocks = manuscriptBlocks(manuscript.text);
    const top = blocks.find(b=>b.kind==='heading' && b.level===1);
    const other = blocks.filter(b=>b.kind==='heading' && b.level===1)[1];
    title.textContent = top?.raw || paper.title;
    subtitle.textContent = other?.raw || '';
    subtitle.hidden = !other;
    byId('paper-kicker').textContent = revision.label || manuscript.label || paper.title;
    changeBox.open = false;
    changeBox.hidden = !revision.summary;
    byId('paper-change-summary').textContent = revision.summary || '';
    const base = safeLink(manuscript.url);
    original.hidden = !base;
    if (base) original.href = base.href;

    observer?.disconnect();
    unmountRail(); activeDisclosure=null;
    tocList.replaceChildren();
    article.replaceChildren();
    const mobile = matchMedia('(max-width:730px)');
    const mapping = anchors(blocks, paper, revision);
    const chapters = [], ancestry=[];
    const scopeTargets=new Map(), hasMenus=Boolean(revision.current);
    const sourceLines=manuscript.text.split(/\n/);
    const exactSlice=(start,end)=>sourceLines.slice(start,end).join('\n');
    const endOfHeading=(index,ownTree=true)=>blocks.slice(index+1)
      .find(b=>b.kind==='heading' && (!ownTree || b.level<=blocks[index].level))?.sourceLine ?? sourceLines.length;
    let introRegistered=false;
    const addWritingButton=(anchor,target,klass='')=>{
      if(!hasMenus || !target?.source.trim())return;
      scopeTargets.set(target.id,target);
      const button=make('button',null,'paper-context-options '+klass);
      button.type='button';button.setAttribute('aria-controls','paper-options-dialog');
      button.setAttribute('aria-haspopup','dialog');button.setAttribute('aria-expanded','false');
      button.setAttribute('aria-label',target.label+' · AI 方案');
      button.title='为「'+target.label+'」比较 AI 写法';
      const label=make('span','AI 方案');label.setAttribute('aria-hidden','true');button.append(label);
      button.dataset.scope=target.id;
      if(target.id==='intro')button.id='paper-options-open';
      button.onclick=()=>writingOptions?.openTarget(target,button);
      anchor.after(button);target.button=button;
    };
    root.querySelector('.paper-heading .paper-context-options')?.remove();
    if(top) {
      const start=top.sourceLine, end=endOfHeading(blocks.indexOf(other||top),false);
      addWritingButton(other?subtitle:title,{id:'titles',label:'论文标题',source:exactSlice(start,end),
        anchor:title},'paper-title-options');
    }
    let currentHeading=null, blockNumber=0;
    for (const block of blocks) {
      if (block===top || block===other) continue;
      const node = contentNode(block, base?.href);
      if (block.kind==='heading') {
        node.id='chapter-'+(chapters.length+1); node.tabIndex=-1;
        while (ancestry.length && ancestry.at(-1).level>=block.level) ancestry.pop();
        ancestry.push(block);
        node.dataset.paperSection=block.raw;
        node.dataset.paperPath=JSON.stringify(ancestry.map(v=>v.raw));
        currentHeading=node;
        chapters.push(node);
        const li = make('li',null,block.level>2?'toc-sub':null);
        const a = make('a',block.raw); a.href='#'+node.id;
        a.onclick = event => {
          event.preventDefault();
          if (mobile.matches) tocToggle.setAttribute('aria-expanded','false');
          const saved={section:node.dataset.paperSection,path:node.dataset.paperPath,id:node.id};
          readingPosition=pinnedSection=saved;
          if (mode==='compare') {
            if (!restorePosition(saved)) {
              const note=make('p','当前筛选不含「'+saved.section+'」的变动，正文仍保留该节。','evidence-status');
              compareStatus.querySelector('[data-missing-section]')?.remove();
              note.dataset.missingSection='1'; compareStatus.append(note);
              compareStatus.scrollIntoView({block:'start'});
            }
          } else { node.focus({preventScroll:true}); node.scrollIntoView(); }
          updateRoute(next=>{next.hash=node.id;});
          activeChapter(node.id); notifyContext();
        };
        li.append(a); tocList.append(li);
      } else {
        node.id='paper-block-'+(++blockNumber);
        node.dataset.paperBlock='1';
        node.dataset.paperSource=block.raw;
        node.dataset.paperHeadingId=currentHeading?.id||'';
        node.dataset.paperSection=currentHeading?.dataset.paperSection||'';
        node.dataset.paperPath=currentHeading?.dataset.paperPath||'[]';
      }
      article.append(node);
      if(block.kind==='heading' && block.level>=2 && !/^(?:参考文献|references|bibliography)\s*$/i.test(block.raw.trim())){
        const intro=!introRegistered && /^(?:[\dIVXLCDM]+[.、]\s*)?(?:引言|introduction)$/i.test(block.raw.trim());
        if(intro)introRegistered=true;
        const target={id:intro?'intro':node.id, label:block.raw,
          source:exactSlice(block.sourceLine,endOfHeading(blocks.indexOf(block))),anchor:node};
        addWritingButton(node,target);
      }
      for (const exp of mapping.get(block)?.values() || []) article.append(evidenceDisclosure(paper, revision, exp));
    }
    readingChapters=chapters; writingOptions?.setTargets(scopeTargets);
    if (!embedded) document.title='论文稿件 · '+paper.title;
    layout.hidden = false;
    status.hidden = true;
    syncModeControls();
    const linked = onPaperRoute() && chapters.find(node=>location.hash==='#'+node.id);
    let current = saved;
    if (!current && linked) current=pinnedSection={section:linked.dataset.paperSection,path:linked.dataset.paperPath,id:linked.id};
    if (!current && chapters[0]) current={section:chapters[0].dataset.paperSection,path:chapters[0].dataset.paperPath,id:chapters[0].id};
    readingPosition=current;
    if (mode!=='compare') {
      if (saved || linked) restorePosition(current,true);
      else { if (paneVisible()) window.scrollTo(0,0); activeChapter(chapters[0]?.id); }
    }
    if ('IntersectionObserver' in window) {
      observer = new IntersectionObserver(entries => {
        if (!paneVisible() || authoring || mode==='compare' || layout.hidden || pinnedSection) return;
        const first=entries.find(entry=>entry.isIntersecting);
        if (first) {
          activeChapter(first.target.id);
          readingPosition={section:first.target.dataset.paperSection,path:first.target.dataset.paperPath,id:first.target.id};
          notifyContext();
        }
      },{rootMargin:'-17% 0px -54% 0px'});
      for (const chapter of chapters) observer.observe(chapter);
    }
    notifyContext();
    if (mode!=='read') void requestComparison(current);
    else focusClaimFromHash();
  }

  function setStatus(message, retry, label='重试') {
    status.hidden = false;
    status.replaceChildren(make('span',message));
    if (retry) {
      const button=make('button',label); button.type='button'; button.onclick=retry;
      status.append('　',button);
    }
  }

  async function openDraft(paper, revision, resetHash=false, fromRoute=false) {
    const saved=resetHash || fromRoute ? null : position();
    const requestedHash=resetHash ? '' : location.hash;
    author?.close({focus:false}); dismissPaperDialogs();
    const seq=++generation; ++compareGeneration;
    lastComparison=null; verifiedManuscript=null;
    notifyContext();
    byId('paper-candidate-open').disabled=true;
    byId('paper-author-open').disabled=true;
    if (resetHash || fromRoute) {
      const query=new URLSearchParams(location.search);
      mode=fromRoute ? knownMode(query.get('mode')) : 'read';
      if (revisionItems(paper).length<2) mode='read';
      baselineId=fromRoute ? query.get('baseline') : null;
      readingPosition=null; pinnedSection=null;
    }
    clearRevisionMarks();
    selectedPaper=paper; selectedRevision=revision;
    layout.hidden=true; original.hidden=true; changeBox.open=false;
    setStatus('正在打开稿件…');
    const params={draft:paper.paper_id};
    if (revision.id) params.revision=revision.id;
    try {
      const {manuscript} = await get(params);
      if (seq!==generation) return;
      if (manuscript?.state!=='verified_snapshot' || typeof manuscript.text!=='string' ||
          (revision.id && manuscript.revision_id!==revision.id) || manuscript.revision!==revision.revision ||
          !/^[a-f0-9]{64}$/.test(manuscript.manuscript_sha256||'') ||
          (revision.current && paper.manuscript?.manuscript_sha256 &&
            paper.manuscript.manuscript_sha256!==manuscript.manuscript_sha256)) {
        setStatus('该冻结稿件在工作台暂不可读。',()=>openDraft(paper,revision));
        const external=safeLink(manuscript?.url||revision.url);
        if (external) {
          const a=make('a','打开 GitHub 原稿'); a.href=external.href; a.rel='noopener noreferrer'; a.target='_blank';
          status.append('　',a);
        }
        return;
      }
      updateRoute(next=>{
        next.hash=requestedHash;
        next.searchParams.set('paper',paper.paper_id);
        if (revision.id) next.searchParams.set('revision',revision.id);
        else next.searchParams.delete('revision');
      });
      renderDraft(paper,revision,manuscript,saved);
      updateRoute(writeView);
      if (saved && requestedHash && readingPosition?.id) {
        updateRoute(next=>{next.hash=readingPosition.id;});
      }
    } catch (_) {
      if (seq===generation) setStatus('暂时打不开稿件。',()=>openDraft(paper,revision));
    }
  }

  function choosePaper(paper, requested, resetHash=false, fromRoute=false) {
    const revisions=revisionItems(paper);
    const current=revisions.find(v=>v.current)||revisions[0];
    const selected=revisions.find(v=>v.id===requested)||current;
    selectPaper.value=paper.paper_id;
    selectRevision.replaceChildren(...revisions.map(v=>{
      const el=make('option',(v.label || '已登记稿件')+(v.current?' · 当前':''));
      el.value=v.id||''; return el;
    }));
    selectRevision.value=selected.id||'';
    selectRevision.disabled=revisions.length<2;
    void openDraft(paper,selected,resetHash,fromRoute);
  }

  async function start() {
    try {
      const data=await get({view:'reader'});
      papers=data.papers || [];
      if (!papers.length) { setStatus('还没有登记论文稿件。'); return; }
      selectPaper.replaceChildren(...papers.map(p=>{
        const el=make('option',p.title); el.value=p.paper_id; return el;
      }));
      selectPaper.disabled=papers.length<2;
      controls.hidden=false;
      readLocation();
    } catch (_) { setStatus('暂时读不到稿件目录。',start); }
  }

  function dismissPaperDialogs() {
    for (const modal of root.querySelectorAll('dialog[open]')) modal.close();
    document.getElementById('paper-handoff-dialog')?.close();
  }
  function readLocation() {
    if (!onPaperRoute() || !papers.length) return;
    const view=new URL(location.href);
    const paperId=view.searchParams.get('paper');
    const revId=view.searchParams.get('revision');
    const paper=view.searchParams.has('paper') ? papers.find(value=>value.paper_id===paperId) : papers[0];
    const revisions=paper ? revisionItems(paper) : [];
    const desired=view.searchParams.has('revision') ? revisions.find(value=>value.id===revId) :
      (revisions.find(value=>value.current)||revisions[0]);
    if (!paper || !desired) {
      // A removed/mistyped deep link must never identify a different manuscript.
      ++generation; ++compareGeneration; author?.close(); dismissPaperDialogs();
      selectedPaper=null; selectedRevision=null; verifiedManuscript=null;
      notifyContext(); layout.hidden=true; original.hidden=true;
      byId('paper-review-bar').hidden=true; controls.hidden=true;
      setStatus(paper?'链接中的冻结版本未登记。':'链接中的论文未登记。',()=>{
        const fallback=paper||papers[0];
        controls.hidden=false;
        updateRoute(next=>{
          next.searchParams.set('paper',fallback.paper_id); next.searchParams.delete('revision');
          next.searchParams.delete('mode'); next.searchParams.delete('baseline'); next.hash='';
        });
        choosePaper(fallback,null,true);
      },'打开当前登记稿');
      return;
    }
    controls.hidden=false;
    if (selectedPaper!==paper || selectedRevision!==desired) {
      choosePaper(paper,desired.id,false,true);
      return;
    }
    const sameHash=routeHash===view.hash;
    routeHash=view.hash;
    if (focusClaimFromHash()) return;
    const linked=readingChapters.find(node=>view.hash==='#'+node.id);
    const saved=linked && {section:linked.dataset.paperSection,path:linked.dataset.paperPath,id:linked.id};
    if (!sameHash && saved && verifiedManuscript && !layout.hidden) {
      author?.close(); readingPosition=pinnedSection=saved;
    }
    const nextMode=revisions.length>1 ? knownMode(view.searchParams.get('mode')) : 'read';
    const baselineOptions=revisions.filter(value=>value.id && value.id!==desired.id);
    const requestedBase=view.searchParams.get('baseline');
    const nextBase=baselineOptions.find(value=>value.id===requestedBase)?.id ?? baselineOptions[0]?.id ?? null;
    const previousBase=baselineId;
    if (nextMode!=='read') baselineId=nextBase;
    if (mode!==nextMode) {
      void setMode(nextMode,true,saved);
      return;
    }
    if (nextMode!=='read' && previousBase!==nextBase) {
      syncModeControls();
      void requestComparison(saved||position());
      return;
    }
    if (sameHash) return;
    if (saved && verifiedManuscript && !layout.hidden) {
      restorePosition(saved,true);
      notifyContext();
    } else if (!view.hash && paneVisible()) {
      pinnedSection=null;
      activeChapter(readingChapters[0]?.id);
      window.scrollTo(0,0);
    }
  }
  window.paperWorkspaceReadLocation=readLocation;
  window.paperWorkspaceDeactivate=()=>{
    dismissPaperDialogs();
    window.PaperReviewNotes?.deactivate?.();
  };
  window.addEventListener('hashchange',readLocation);

  selectPaper.onchange=()=>{
    const paper=papers.find(p=>p.paper_id===selectPaper.value);
    if (paper && paper!==selectedPaper) choosePaper(paper,null,true);
  };
  selectRevision.onchange=()=>{
    if (!selectedPaper) return;
    const revision=revisionItems(selectedPaper).find(v=>v.id===selectRevision.value);
    if (revision && revision!==selectedRevision) void openDraft(selectedPaper,revision);
  };
  function textLines(s) { return s.replace(/\r\n?/g,'\n').split('\n'); }
  function lineDifferences(before,after) {
    const old=textLines(before), newer=textLines(after);
    let start=0,end=0;
    while (start<old.length && start<newer.length && old[start]===newer[start]) start++;
    while (end<old.length-start && end<newer.length-start && old[old.length-1-end]===newer[newer.length-1-end]) end++;
    const a=old.slice(start,old.length-end), b=newer.slice(start,newer.length-end);
    if (a.length*b.length>150000) {
      return {before:a.slice(0,70).map((text,i)=>[start+i+1,text]),
        after:b.slice(0,70).map((text,i)=>[start+i+1,text]), beforeCount:a.length, afterCount:b.length, coarse:true};
    }
    const stride=b.length+1, lcs=new Uint16Array((a.length+1)*stride);
    for (let i=a.length-1;i>=0;i--) for (let j=b.length-1;j>=0;j--) {
      lcs[i*stride+j]=a[i]===b[j] ? 1+lcs[(i+1)*stride+j+1] :
        Math.max(lcs[(i+1)*stride+j],lcs[i*stride+j+1]);
    }
    const result={before:[],after:[],beforeCount:0,afterCount:0};
    for (let i=0,j=0; i<a.length || j<b.length;) {
      if (i<a.length && j<b.length && a[i]===b[j]) { i++; j++; }
      else if (i<a.length && (j>=b.length || lcs[(i+1)*stride+j]>=lcs[i*stride+j+1])) {
        if (++result.beforeCount<=70) result.before.push([start+i+1,a[i]]);
        i++;
      } else {
        if (++result.afterCount<=70) result.after.push([start+j+1,b[j]]);
        j++;
      }
    }
    return result;
  }

  for (const button of modeButtons) button.onclick=()=>void setMode(button.dataset.readerMode);
  baseline.onchange=()=>{
    const saved=position(); baselineId=baseline.value; lastComparison=null;
    updateRoute(writeView); notifyContext();
    if (mode!=='read') void requestComparison(saved);
  };
  onlyChanges.onchange=onCompareFilter; onlyNumeric.onchange=onCompareFilter;
  window.paperReaderContext=()=>paneVisible()?context(position()):null;
  author=window.paperAuthoring?.mount({
    slot:byId('paper-authoring'),trigger:byId('paper-author-open'),
    getContext:window.paperReaderContext,compareLines:lineDifferences,
    onReviewDraft:window.paperReviewCandidate ? value=>candidateReview?.openDraft(value) : undefined,
    renderMarkdown:(target,source,sourceUrl)=>target.replaceChildren(
      ...manuscriptBlocks(source).map(block=>contentNode(block,safeLink(sourceUrl)?.href))),
    onToggle:open=>{
      if (open) {
        readingPosition=position();
        closeRail(false);
        window.PaperReviewNotes?.close(false);
      }
      authoring=Boolean(open); syncModeControls();
      if (!open && paneVisible()) restorePosition(readingPosition,true);
    }
  });
  for (const name of ['paper-candidate-open','paper-notes-toggle']) {
    byId(name).addEventListener('click',()=>author?.close({focus:false}),{capture:true});
  }
  if (window.paperReviewCandidate) {
    candidateReview=window.paperReviewCandidate.mount({
      getContext:window.paperReaderContext,
      compareLines:lineDifferences,
      trigger:byId('paper-candidate-open'),
    });
  }
  document.addEventListener('paper:reveal-note',event=>{
    const note=event.detail, ctx=window.paperReaderContext();
    if (!ctx || !note || ctx.paperId!==note.paperId || ctx.revisionId!==note.revisionId || ctx.revisionSha!==note.revisionSha) return;
    if (mode!=='read') void setMode('read');
  });
  document.addEventListener('paper:notes-opened',()=>closeRail(false));
  if (headerNode && 'ResizeObserver' in window) {
    new ResizeObserver(()=>{
      const height=Math.ceil(headerNode.getBoundingClientRect().height);
      if (height>0) root.style.setProperty('--reader-header-height',height+'px');
    }).observe(headerNode);
  }
  byId('close-paper-evidence').onclick=()=>closeRail(true);
  wide.addEventListener('change',() => {
    if (!wide.matches) unmountRail();
    else if (activeDisclosure?.detail.open) openRail(activeDisclosure);
  });
  document.addEventListener('keydown',event=>{
    if (paneVisible() && event.key==='Escape' && railOwner && !document.querySelector('dialog[open]')) { event.preventDefault(); closeRail(true); }
  });
  function releasePinned(event) {
    if (paneVisible() && !authoring && !event.target.closest?.('.reader-evidence-rail,dialog,select,input,textarea')) pinnedSection=null;
  }
  document.addEventListener('wheel',releasePinned,{passive:true});
  document.addEventListener('touchmove',releasePinned,{passive:true});
  document.addEventListener('keydown',event=>{
    if (['PageUp','PageDown','Home','End','ArrowUp','ArrowDown'].includes(event.key) &&
        !event.target.closest?.('button,[role=tab],a,summary')) releasePinned(event);
  });
  tocToggle.onclick=()=>tocToggle.setAttribute('aria-expanded',String(tocToggle.getAttribute('aria-expanded')!=='true'));
  // A private link carries data in its fragment; the server never receives it.
  // Round, votes and notes stay local. No automatic application to the manuscript.
  (() => {
    const get=byId, box=get('paper-options-dialog'), copyRequest=get('popt-request'), back=get('popt-return');
    if (!box) return;
    let targets=new Map(), target=null, opener=null;
    const forIntro=()=>target?.id==='intro';
    const content=get('popt-content'), note=get('popt-note'), left=get('popt-left'), right=get('popt-right'),
      round=get('popt-round'), file=get('popt-file'), status=get('popt-status'),
      layerNav=get('popt-layer-nav'), layerNote=get('popt-layer-note'), layerFilter=get('popt-filter'),
      layerGrid=get('popt-layer-grid');
    const names=['场景与价值','前人路线','科学缺口','本文方法'];
    const all='all', bytesLimit=384*1024, notesLimit=2000;
    const idPattern=/^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$/;
    const size=(s,min,max)=>typeof s==='string' && s.trim().length>=min && s.length<=max;
    const parts=v=>v.body.split(/\n\s*\n/);
    const layerKey=i=>'layer-'+i;
    const keyFor=(c,t=target)=>t && c?.current && /^[a-f0-9]{40}$/.test(c.revisionSha) && /^[a-f0-9]{64}$/.test(c.manuscriptSha256)
      ? 'memoryvla:writing-options:v1:'+JSON.stringify([c.paperId,c.revisionId,c.revisionSha,c.manuscriptSha256,t.id==='intro'?'引言':t.id]) : null;
    let key=null, sessionContext=null, state, snapshot=null, epoch=0, linkEpoch=0, pending=null, view=all;
    let filters=new Map(), drafts=new Map();
    const blank=()=>({rounds:[],active:null});
    const live=()=>Boolean(box.open && key && key===keyFor(window.paperReaderContext?.()));
    const current=()=>state?.rounds.find(r=>r.id===state.active);
    const structured=r=>forIntro() && r?.variants.every(v=>parts(v).length===names.length);
    const layer=(r,i)=>r.layers?.[layerKey(i)]||{};
    const candidateNote=(layer,id)=>Array.isArray(layer.candidateNotes)
      ?layer.candidateNotes.find(item=>item.id===id)?.text||'':'';
    const layerDraft=(i,id='')=>JSON.stringify([current().id,i,id]);
    function clean(raw,c,fromLink=false) {
      if (!raw || raw.schema_version!==1 || raw.paper_id!==c.paperId || raw.revision_id!==c.revisionId ||
          raw.manuscript_sha256!==c.manuscriptSha256 ||
          ((fromLink || !forIntro() || raw.paper_revision!=null) && raw.paper_revision!==c.revisionSha) ||
          (forIntro() ? (raw.section!=='引言' || (raw.scope_id!=null && raw.scope_id!=='intro'))
            : (raw.scope_id!==target?.id || raw.section!==target?.label || raw.variants?.length!==5)) ||
          typeof raw.batch_id!=='string' || !idPattern.test(raw.batch_id) ||
          !Array.isArray(raw.variants) || raw.variants.length<2 || raw.variants.length>12)
        throw Error('这不是当前冻结稿的方案包（稿件信息不匹配），未导入。');
      const ids=new Set();
      const variants=raw.variants.map(v=>{
        if (!v || typeof v.id!=='string' || !idPattern.test(v.id) || ids.has(v.id) ||
            !size(v.title,1,100) || !size(v.summary,0,300) || !size(v.body,1,24000))
          throw Error('候选的编号、标题或正文不完整或重复。');
        ids.add(v.id); return {id:v.id,title:v.title.trim(),summary:v.summary.trim(),body:v.body.trim()};
      });
      if(fromLink && forIntro() && !variants.every(v=>parts(v).length===names.length)) throw Error('私有方案链接需要每版恰好四层，未导入。');
      return {id:raw.batch_id,variants};
    }
    function load(){
      snapshot=localStorage.getItem(key); const value=snapshot===null?blank():JSON.parse(snapshot);
      if (!Array.isArray(value.rounds)||value.rounds.length>24||
          value.rounds.some(r=>!Array.isArray(r.variants)||!r.variants.length))
        throw Error('本浏览器内的方案记录格式异常，未覆盖。');
      state=value;
    }
    function change(fn) {
      if(!live() || !state)return false;
      try {
        if(localStorage.getItem(key)!==snapshot){load();paint(view);status.textContent='另一个标签页更新了选择。已刷新，请核对后重试。';return false;}
        const next=JSON.parse(JSON.stringify(state));fn(next);
        const serialized=JSON.stringify(next);localStorage.setItem(key,serialized);snapshot=serialized;state=next;return true;
      } catch(_) {status.textContent='未能保存；请检查浏览器存储空间或隐私设置。';return false;}
    }
    function btn(label,act){const b=make('button',label);b.type='button';b.onclick=act;return b;}
    function option(value,label){const opt=make('option',label);opt.value=value;return opt;}
    function hideExport(){get('popt-export-label').hidden=true;get('popt-export').value='';}
    function drawSide(sel,pane,choose) {
      const r=current(), v=r?.variants.find(x=>x.id===sel.value);pane.replaceChildren();
      if(v) {
        pane.append(make('p',v.summary,'popt-summary'),...parts(v).map(p=>make('p',p)));
        choose.textContent=r.selected===v.id?'已选 '+v.id:'选择 '+v.id;choose.disabled=r.selected===v.id;
      }
      choose.hidden=!v;
    }
    function sides(){
      drawSide(left,get('popt-left-prose'),get('popt-choose-left'));
      drawSide(right,get('popt-right-prose'),get('popt-choose-right'));
      for(const o of right.options)o.disabled=o.value!=='' && o.value===left.value;
      const r=current();get('popt-selection').textContent=r?.selected?
        '整篇选择：'+r.selected+' · '+r.variants.find(x=>x.id===r.selected)?.title:'尚未选择';
    }
    function showLayer(next){
      const r=current(), isFull=next===all || !structured(r);view=isFull?all:next;
      get('popt-entire').hidden=!isFull;get('popt-layers').hidden=isFull;
      for(const b of layerNav.querySelectorAll('button')) {
        b.setAttribute('aria-pressed',String(b.dataset.layer===String(view)));
        const chosen=b.dataset.layer===all?null:layer(r,b.dataset.layer).selected;
        b.textContent=b.dataset.label+(chosen?' · '+chosen:'');
      }
      if(isFull){sides();return;}
      const i=Number(view), spec=layer(r,i), shown=filters.get(layerDraft(i))||new Set(r.variants.map(v=>v.id));
      get('popt-layer-heading').textContent=(i+1)+' · '+names[i];
      get('popt-layer-choice').textContent=spec.selected?'本层选择：'+spec.selected:'本层尚未选择';
      get('popt-layer-unset').hidden=!spec.selected;
      layerNote.value=drafts.get(layerDraft(i,'shared'))??spec.note??'';
      for(const label of layerFilter.querySelectorAll('label'))label.remove();
      for(const v of r.variants){
        const c=make('input');c.type='checkbox';c.checked=shown.has(v.id);
        const label=make('label');label.append(c,v.id);layerFilter.append(label);
        c.onchange=()=>{if(c.checked)shown.add(v.id);else shown.delete(v.id);filters.set(layerDraft(i),shown);drawLayerCards(i,shown);};
      }
      drawLayerCards(i,shown);
    }
    function drawLayerCards(i,shown){
      const r=current(), spec=layer(r,i);layerGrid.replaceChildren();
      for(const v of r.variants.filter(v=>shown.has(v.id))){
        const card=make('article',null,'popt-card');card.dataset.optionId=v.id;card.classList.toggle('popt-is-chosen',spec.selected===v.id);
        const select=btn(spec.selected===v.id?'已选 '+v.id:'选 '+v.id+' 作为这一层',()=>saveLayer(i,{selected:v.id}));
        select.disabled=spec.selected===v.id;
        const previous=candidateNote(spec,v.id), detail=make('details',null,'popt-note-specific');
        detail.append(make('summary',previous?'查看或修改 '+v.id+' 的批注':'批注 '+v.id+' 的这一层'));
        const area=make('textarea');area.rows=2;area.maxLength=notesLimit;area.setAttribute('aria-label',v.id+' · '+names[i]+' · 批注');
        area.value=drafts.get(layerDraft(i,'candidate:'+v.id))??previous;
        area.oninput=()=>{drafts.set(layerDraft(i,'candidate:'+v.id),area.value);hideExport();};
        detail.append(area,btn('保存 '+v.id+' 的批注',()=>saveLayer(i,{id:v.id,text:area.value})));
        card.append(make('h4',v.id+' · '+v.title),make('p',parts(v)[i]),select,detail);layerGrid.append(card);
      }
      if(!layerGrid.childElementCount)layerGrid.append(make('p','未勾选任何写法。勾选上面的 A、B 等编号即可恢复。','popt-empty-filter'));
    }
    function saveLayer(i,action={}){
      const r=current();if(!r || view!==i || !structured(r))return;
      if(!change(next=>{
        const target=next.rounds.find(x=>x.id===r.id);target.layers??={};
        const spec=target.layers[layerKey(i)]??={};
        spec.note=layerNote.value.slice(0,notesLimit);
        if('selected' in action)spec.selected=action.selected;
        if(action.id){
          spec.candidateNotes=(spec.candidateNotes||[]).filter(v=>v.id!==action.id);
          const text=action.text.slice(0,notesLimit);if(text.trim())spec.candidateNotes.push({id:action.id,text});
        }
      }))return;
      drafts.delete(layerDraft(i,'shared'));if(action.id)drafts.delete(layerDraft(i,'candidate:'+action.id));
      hideExport();
      // Saving should not replace the focused control or discard another draft.
      if('selected' in action){
        const ci=layer(current(),i).selected,b=layerNav.querySelector('[data-layer="'+i+'"]');
        if(b)b.textContent=b.dataset.label+(ci?' · '+ci:'');
        get('popt-layer-choice').textContent=ci?'本层选择：'+ci:'本层尚未选择';
        get('popt-layer-unset').hidden=!ci;
        for(const card of layerGrid.querySelectorAll('[data-option-id]')){
          const id=card.dataset.optionId, chosen=id===ci, select=card.querySelector('button');
          card.classList.toggle('popt-is-chosen',chosen);select.textContent=chosen?'已选 '+id:'选 '+id+' 作为这一层';select.disabled=chosen;
        }
        get('popt-layer-choice').tabIndex=-1;get('popt-layer-choice').focus({preventScroll:true});
      }
      if(action.id)layerGrid.querySelector('[data-option-id="'+action.id+'"] summary')?.replaceChildren(
        action.text.trim()?'查看或修改 '+action.id+' 的批注':'批注 '+action.id+' 的这一层');
      status.textContent='本层选择或批注已保存在当前浏览器，正式稿未修改。';
    }
    function paint(wanted=all){
      hideExport();const r=current();
      round.replaceChildren(...state.rounds.map(x=>option(x.id,x.id)));round.value=r?.id||'';
      get('popt-round-label').hidden=state.rounds.length<2;content.hidden=!r;
      if(!r){status.textContent='还没有候选。复制这一处的请求到 AI 对话，收到方案链接后在这里比较。';return;}
      const opts=()=>r.variants.map(v=>option(v.id,v.id+' · '+v.title));
      left.replaceChildren(...opts());left.value=r.selected||r.variants[0].id;
      right.replaceChildren(option('','不对照'),...opts());right.value=matchMedia('(min-width:761px)').matches?
        (r.variants.find(v=>v.id!==left.value)?.id||''):'';
      const split=structured(r);
      layerNav.hidden=!split;layerNav.replaceChildren();
      if(split)for(const [idx,name] of [...names.map((v,i)=>[i,(i+1)+' '+v]),[all,'全文对照']]){
        const b=btn(name,()=>showLayer(idx));b.dataset.layer=String(idx);b.dataset.label=name;layerNav.append(b);
      }
      note.value=r.note||'';status.textContent='本轮 '+r.variants.length+' 种写法';sides();showLayer(wanted);
    }
    function save(selected){
      const r=current();if(!r)return false;
      if(!change(next=>{const target=next.rounds.find(x=>x.id===r.id);if(selected)target.selected=selected;target.note=note.value.slice(0,notesLimit);} ))return false;
      sides();hideExport();status.textContent='已保存到本浏览器，正式稿未修改。';return true;
    }
    get('popt-choose-left').onclick=()=>save(left.value);get('popt-choose-right').onclick=()=>save(right.value);
    get('popt-save').onclick=()=>save();note.oninput=hideExport;
    layerNote.oninput=()=>{if(view!==all && current())drafts.set(layerDraft(view,'shared'),layerNote.value);hideExport();};
    get('popt-layer-save').onclick=()=>saveLayer(view);get('popt-layer-unset').onclick=()=>saveLayer(view,{selected:null});
    left.onchange=()=>{if(right.value===left.value)right.value='';sides();};right.onchange=sides;
    round.onchange=()=>{const target=round.value;if(!live())return;
      if(note.value!==(current()?.note||'') && !save()){round.value=state.active;return;}
      if(change(n=>{n.active=target;}))paint(structured(current())?0:all);};
    get('popt-handoff').onclick=()=>{
      const r=current();if(!live()||!r)return;
      const whole=r.variants.find(x=>x.id===r.selected), layers=[];
      if(structured(r))for(const [i,name] of names.entries()){
        const spec=layer(r,i), chosen=r.variants.find(x=>x.id===spec.selected);
        const shared=(drafts.get(layerDraft(i,'shared'))??spec.note??'').trim();
        const notes=r.variants.flatMap(v=>{
          const val=(drafts.get(layerDraft(i,'candidate:'+v.id))??candidateNote(spec,v.id)).trim();
          return val?[v.id+' 批注：'+val]:[];
        });
        if(chosen||shared||notes.length)layers.push([name+'：'+(chosen?'选 '+chosen.id:'未选择'),
          ...(chosen?[parts(chosen)[i]]:[]),...(shared?['本层整体批注：'+shared]:[]),...notes].join('\n'));
      }
      if(!whole && !layers.length && !note.value.trim()){status.textContent='先选一层、选完整稿，或留一条批注再生成说明。';return;}
      const out=get('popt-export');out.value=['下一轮只修改「'+target.label+'」，暂不改正式稿。',
        sessionContext.revisionLabel+' / '+r.id,
        ...(note.value.trim()?['整体偏好：'+note.value.trim()]:[]),
        ...(whole?['全文参考：'+whole.id+' · '+whole.title,...(!layers.length?[whole.body]:[])]:[]),
        ...(layers.length?['逐层选择优先于全文参考；未选层按批注处理。',...layers]:[])].join('\n\n');
      get('popt-export-label').hidden=false;out.focus();out.select();status.textContent='说明已生成，请自行复制给 AI。尚未发送。';};
    function accept(raw,fromLink){
      if(!live()||!state)return;
      const proposal=clean(raw,sessionContext,fromLink),old=state.rounds.find(x=>x.id===proposal.id);
      if(old && JSON.stringify(old.variants)!==JSON.stringify(proposal.variants))throw Error('同名轮次已存在但正文不同，原选择和批注未覆盖。');
      if(!old && state.rounds.length>=24)throw Error('这一稿的方案轮次已满。');
      if(!change(n=>{const prev=n.rounds.find(x=>x.id===n.active);if(prev && !content.hidden)prev.note=note.value.slice(0,notesLimit);
        if(!old)n.rounds.push({...proposal,selected:null,note:''});n.active=proposal.id;}))return;
      paint(fromLink?0:all);
      status.textContent=old?'已打开这轮方案，原选择和批注仍在。':'已打开 '+proposal.variants.length+' 个方案。';
    }
    get('popt-import').onclick=()=>{file.value='';file.click();};
    file.onchange=async()=>{
      const f=file.files[0],ticket=++epoch;if(!f || !live())return;
      try{
        if(f.size>bytesLimit)throw Error('方案包过大（上限 384 KiB）。');
        const text=await f.text();if(ticket!==epoch||!live())return;
        let obj;try{obj=JSON.parse(text);}catch(_){throw Error('不是可读取的 JSON 方案包。');}
        accept(obj,false);
      }catch(err){if(ticket===epoch&&live())status.textContent=err.message;}
    };
    function open(ctx,t,wanted=all,fromButton=null){
      if(!t || !keyFor(ctx,t))return false;
      if(opener)opener.setAttribute('aria-expanded','false');
      // Switch section without copying notes across different source scopes.
      ++epoch; drafts=new Map();filters=new Map();target=t;sessionContext=ctx;key=keyFor(ctx);
      opener=fromButton||t.button;opener?.setAttribute('aria-expanded','true');
      get('paper-options-heading').textContent=t.label+' · AI 方案';
      back.href='#'+t.anchor.id;back.onclick=event=>{event.preventDefault();jump(t);box.close();};
      get('popt-request-copy-label').hidden=true;get('popt-request-copy').value='';
      if(!box.open)box.show();
      copyRequest.focus({preventScroll:true});
      try{load();paint(wanted);return true;}catch(_){content.hidden=true;get('popt-round-label').hidden=true;
        status.textContent='无法读取本浏览器的方案记录，未改动原数据。';state=null;return false;}
    }
    function jump(t){
      if(!t?.anchor.isConnected)return;
      updateRoute(loc=>{loc.hash=t.anchor.id;});
      t.anchor.scrollIntoView({block:'start'});
    }
    function requestText(){
      if(!live())return '';
      const r=current(), ctx=sessionContext, spec={
        schema_version:1,paper_id:ctx.paperId,revision_id:ctx.revisionId,
        paper_revision:ctx.revisionSha,manuscript_sha256:ctx.manuscriptSha256,
        scope_id:target.id,section:forIntro()?'引言':target.label,
        batch_id:'round-'+new Date().toISOString().replace(/[^0-9]/g,'')};
      const ret=new URL(location.href);ret.hash='';
      if(r){
        get('popt-handoff').onclick();
      }
      const feedback=get('popt-export').value||note.value.trim();
      hideExport();
      return [
        '请为「'+target.label+'」同步写 5 个有实质区别的学术稿件方案（A–E）。只做这一处，我会选择一个再迭代；不覆盖正式稿件，不启动实验。',
        forIntro()?'按倒漏斗四层写，每种方案恰好四段：场景与价值、归类对比前人路线、科学缺口、本文方法。':
          '保持本节的学术功能，与上下文及现有证据一致；改变叙述和组织方式，不改事实、指标或结果。若这一处是标题，每版只给标题。不要写成实验报告。',
        '只使用稿件已有文献，不编造引用或未验证收益。每版字段 id、title、summary、body；正文不要夹入点评。按下面稿件绑定生成方案 JSON（添加 variants 数组，恰好 5 项），通过此对话返回工作台方案链接，不要把草稿写入公开仓库。',
        '返回链接底址：'+ret.href+'；将 UTF-8 JSON gzip 后转无填充 base64url，追加 #intro-pack=g. 和编码结果。', '方案绑定：'+JSON.stringify(spec),
        ...(feedback?['已有选择和批注（新一轮应延续）：\n'+feedback]:[]),
        '此处当前稿原文：\n'+target.source
      ].join('\n\n');
    }
    copyRequest.onclick=async()=>{
      const contextKey=key,text=requestText(), out=get('popt-request-copy');if(!text)return;
      const secure=navigator.clipboard?.writeText;
      if(secure)try{
        await navigator.clipboard.writeText(text);
        if(live()&&key===contextKey)status.textContent='已复制。发到 AI 对话后才会生成方案。';
        return;
      }catch(_){/* fallback: expose exactly what the action would copy */}
      if(!live()||key!==contextKey)return;
      out.value=text;get('popt-request-copy-label').hidden=false;out.focus();out.select();
      status.textContent='请求已选中，请复制并发到 AI 对话。工作台没有自动发送。';
    };
    // Read and remove even malformed payloads as early as the real paper module loads.
    // The captured token is memory-only and is cleared before asynchronous decoding.
    function capture(){
      if(!onPaperRoute() || !location.hash.startsWith('#intro-pack='))return;
      const loc=new URL(location.href), value=loc.hash.slice('#intro-pack='.length);
      loc.hash='';
      let navState=history.state;
      if(typeof navState?.workbenchPaper==='string'){
        try{
          const saved=new URL(navState.workbenchPaper,location.origin);
          if(saved.origin===location.origin && saved.hash.startsWith('#intro-pack=')){
            saved.hash='';navState={...navState,workbenchPaper:saved.pathname+saved.search};
          }
        }catch(_){/* unrelated state */}
      }
      history.replaceState(navState,'',loc);
      if(embedded)window.dispatchEvent(new Event('workbench:paper-routechange'));
      ++linkEpoch;pending={value:value.length<=128*1024?value:'',paper:loc.searchParams.get('paper'),rev:loc.searchParams.get('revision')};
      deliver(window.paperReaderContext?.());
    }
    async function decode(encoded){
      const m=/^([gr])\.([A-Za-z0-9_-]+)$/.exec(encoded);
      if(!m)throw Error('引言链接内容不完整，请用对话里的原始链接。');
      const raw=Uint8Array.from(atob(m[2].replace(/-/g,'+').replace(/_/g,'/')),v=>v.charCodeAt(0));
      if(m[1]==='r')return new TextDecoder('utf-8',{fatal:true}).decode(raw);
      if(typeof DecompressionStream!=='function')throw Error('此浏览器无法打开压缩方案，可用「从文件打开」。');
      const reader=new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip')).getReader();
      const chunks=[];let length=0;
      try {
        while(true){
          const {value,done}=await reader.read();if(done)break;
          length+=value.byteLength;if(length>bytesLimit)throw Error('引言链接解压后过大，未导入。');
          chunks.push(value);
        }
      } finally {
        if(length>bytesLimit)await reader.cancel().catch(()=>{});
        reader.releaseLock();
      }
      return new TextDecoder('utf-8',{fatal:true}).decode(await new Blob(chunks).arrayBuffer());
    }
    async function deliver(ctx){
      if(!pending || !ctx?.current || !paneVisible() || !targets.size)return;
      const item=pending;pending=null;
      if(item.paper!==ctx.paperId || item.rev!==ctx.revisionId)return;
      const ticket=linkEpoch, identityTarget=targets.values().next().value;
      const stillCurrent=()=>ticket===linkEpoch && paneVisible() &&
        keyFor(window.paperReaderContext?.(),identityTarget)===keyFor(ctx,identityTarget);
      try{
        const text=await decode(item.value);
        if(!stillCurrent())return;
        let obj;try{obj=JSON.parse(text);}catch(_){throw Error('方案链接格式有误，未导入。');}
        const t=targets.get(obj.scope_id ?? (obj.section==='引言'?'intro':''));
        if(!t)throw Error('此链接指定的章节不是当前稿中的写作位置。');
        if(!open(ctx,t,t.id==='intro'?0:all))return;
        accept(obj,true);
        // The URL has already been scrubbed, so retaining the section anchor is safe.
        jump(t);
      }catch(err){
        if(!stillCurrent())return;
        const t=targets.get('intro')||targets.values().next().value;
        if(!live()&&!open(ctx,t))return;
        status.textContent=err.name==='Error' && /^[\u3400-\u9fff]/.test(err.message)
          ?err.message:'方案链接内容无法读取，原选择和批注未修改。';
      }
    }
    writingOptions={
      setTargets(next){targets=next;},
      openTarget(t,button){const ctx=window.paperReaderContext?.();
        if(open(ctx,t,t.id==='intro'?0:all,button))jump(t);
      }
    };
    get('popt-close').onclick=()=>box.close();
    box.addEventListener('close',()=>{if(box.open)return;++epoch;key=null;state=null;sessionContext=null;snapshot=null;
      opener?.setAttribute('aria-expanded','false');
      if(opener?.isConnected && paneVisible() && !authoring)opener.focus({preventScroll:true});
      opener=null;target=null;note.value='';layerNote.value='';hideExport();file.value='';
      get('popt-request-copy-label').hidden=true;get('popt-request-copy').value='';
      drafts=new Map();filters=new Map();layerGrid.replaceChildren();
      get('popt-left-prose').replaceChildren();get('popt-right-prose').replaceChildren();});
    document.addEventListener('paper:context',ev=>{
      if(box.open && keyFor(ev.detail)!==key)box.close();
      if(ev.detail?.current)void deliver(ev.detail);
    });
    document.addEventListener('keydown',event=>{
      if(event.key==='Escape' && box.open && paneVisible()){box.close();event.preventDefault();}
    });
    window.addEventListener('hashchange',capture,{capture:true});
    capture();
  })();

  void start();
})();
