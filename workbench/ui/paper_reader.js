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
  let author, candidateReview, authoring=false, authorView='edit', authorReturn=null, authorScope=null, routeHash=null;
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
  let readingChapters=[], readingPosition=null, pinnedSection=null, renderMath=null;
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

  const inlineSources = new WeakMap();

  function inline(element, source, base, quote=false) {
    // Intentionally supports the inline constructs actually used in registered manuscripts.
    // Unsupported syntax and raw HTML remain literal, not executable or silently discarded.
    const syntax = /(!?)\[([^\]\n]+)\]\(([^ ()\n]+)\)|\*\*([^*\n]+)\*\*|`([^`\n]+)`|\$([^$\n]+)\$|(?<!\*)\*([^*\n]+)\*(?!\*)/g;
    let end = 0, offset = 0;
    const spans = [];
    function append(node, from, to, literal = true) {
      const length = typeof node === 'string' ? node.length : node.textContent.length;
      if (length) spans.push({from,to,start:offset,end:offset+length,literal});
      offset += length;
      element.append(node);
    }
    function appendText(from,to) {
      if (quote) {
        const prefix=/^(?:[ \t]*>[ \t]?)|(?: {2,})?\r?\n[ \t]*>[ \t]?/g;
        const origin=from;
        for (const match of source.slice(from,to).matchAll(prefix)) {
          const start=origin+match.index;
          if (start && !match[0].includes('\n')) continue;
          append(source.slice(from,start),from,start);
          from=start+match[0].length;
          if (start) append(match[0].startsWith('  ')?make('br'):' ',start,from,false);
        }
      }
      append(source.slice(from,to),from,to);
    }
    for (const match of source.matchAll(syntax)) {
      appendText(end,match.index);
      const start=match.index;
      end=start+match[0].length;
      const [, image, label, href, bold, code, math, italic] = match;
      if (href) {
        const target = safeLink(href, base);
        if (target && !image) {
          const a = make('a', label);
          a.href = target.href;
          a.target = '_blank';
          a.rel = 'noopener noreferrer';
          append(a,start+1,start+1+label.length);
        } else if (target && image) {
          // Keep image references readable without silently making network requests.
          const a = make('a', '图：' + label);
          a.href = target.href;
          a.target = '_blank';
          a.rel = 'noopener noreferrer';
          append(a,start,end,false);
        } else append(match[0],start,end);
      } else if (bold) append(make('strong',bold),start+2,end-2);
      else if (code) append(make('code',code),start+1,end-1);
      else if (math) append(renderMath ? renderMath(math) : make('span',math,'paper-inline-math'),start,end,false);
      else append(make('em',italic),start+1,end-1);
    }
    appendText(end,source.length);
    inlineSources.set(element,{source,spans});
    return element;
  }

  function sourceExcerpt(node, start, end) {
    const entry=inlineSources.get(node);
    if (!entry) return null;
    const first=entry.spans.find(span=>span.end>start);
    const last=entry.spans.findLast(span=>span.start<end);
    if (!first || !last) return null;
    const from=first.literal ? first.from+start-first.start : first.from;
    const to=last.literal ? last.from+end-last.start : last.to;
    return entry.source.slice(from,to);
  }

  function renderedExcerpts(node, quote) {
    const entry=inlineSources.get(node);
    if (!entry) return [];
    const matches=[];
    for (let from=entry.source.indexOf(quote); from!==-1; from=entry.source.indexOf(quote,from+1)) {
      const to=from+quote.length;
      const first=entry.spans.find(span=>span.to>from && span.from<to);
      const last=entry.spans.findLast(span=>span.from<to && span.to>from);
      if (!first || !last) continue;
      const start=first.literal ? first.start+Math.max(0,from-first.from) : first.start;
      const end=last.literal ? last.end-Math.max(0,last.to-to) : last.end;
      if (end>start) matches.push({start,end});
    }
    return matches;
  }

  const mdHeading = /^(#{1,6})\s+(.+?)\s*$/;
  const mdList = /^([ \t]*)(?:(\d+)[.)]|[-*+])[ \t]+(.*)$/;
  const mdFence = /^\s*(```+|~~~+)/;
  const mdMath = /^\s*\$\$\s*$/;
  const mdRule = /^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/;
  const tableCells = line => line.trim().replace(/^\|/, '').replace(/(?<!\\)\|$/, '').split(/(?<!\\)\|/).map(c => c.trim().replace(/\\\|/g, '|'));
  const tableStart = (lines,i) => lines[i].includes('|') && /^\s*\|?\s*:?-{3,}/.test(lines[i+1] || '') && tableCells(lines[i+1]).every(c => /^:?-{3,}:?$/.test(c));
  const norm = value => String(value || '').normalize('NFC').replace(/\s+/g, ' ').trim();

  function manuscriptBlocks(source) {
    const lines = source.replace(/\r\n?/g,'\n').split('\n');
    const starts=[0], endings=[];
    for (const match of source.matchAll(/\r\n?|\n/g)) {
      starts.push(match.index+match[0].length); endings.push(match[0].length);
    }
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
        out.push({kind:'heading', raw:heading[2], section, level:heading[1].length});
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
        const raw=lines.slice(start,index).map(value=>value.replace(/^\s*>[ \t]?/,'')).join('\n');
        const sourceEnd=index<starts.length?starts[index]-endings[index-1]:source.length;
        const parts=source.slice(starts[start],sourceEnd).split(/\r?\n(?:[ \t]*>[ \t]*\r?\n)+/);
        out.push({kind:'quote',raw,parts,section});
        continue;
      }
      if (tableStart(lines,start)) {
        const header = tableCells(line);
        index++;
        const rows = [], rowSources=[];
        while (index < lines.length && lines[index].includes('|') && tableCells(lines[index]).length===header.length) {
          rowSources.push(lines[index]);
          rows.push(tableCells(lines[index++]));
        }
        out.push({kind:'table', raw:lines.slice(start,index).join('\n'), header, rows, rowSources, section});
        continue;
      }
      if (item) {
        const items=[];
        const indent=m=>m[1].replace(/\t/g,'    ').length;
        const rootIndent=indent(item);
        index=start;
        for (let m=item; m; m=mdList.exec(lines[index]||'')) {
          if (indent(m)<rootIndent || (indent(m)===rootIndent && Boolean(m[2])!==Boolean(item[2]))) break;
          items.push({indent:indent(m),ordered:Boolean(m[2]),start:Number(m[2]||1),text:m[3],raw:m[0]});
          index++;
        }
        out.push({kind:'list', raw:lines.slice(start,index).join('\n'), items, section});
        continue;
      }
      while (index < lines.length && lines[index].trim() && !moreBlock(index)) index++;
      const sourceStart=starts[start], sourceEnd=index<starts.length?starts[index]-endings[index-1]:source.length;
      out.push({kind:'paragraph',raw:lines.slice(start,index).join(' '),section,
        sourceStart,sourceEnd,source:source.slice(sourceStart,sourceEnd)});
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
    for (const [index,values] of block.rows.entries()) {
      const row = make('tr');
      row.dataset.paperSource=block.rowSources[index];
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
        if (part.replace(/^[ \t]*>/,'').trim()) node.append(inline(make('p'),part,base,true));
      }
      return node;
    }
    if (block.kind === 'table') return table(block, base);
    if (block.kind === 'list') {
      const lists=[];
      let rootList;
      for (const item of block.items) {
        while (lists.length && lists.at(-1).indent>item.indent) lists.pop();
        if (lists.at(-1)?.indent===item.indent && lists.at(-1).ordered!==item.ordered) lists.pop();
        if (lists.at(-1)?.indent!==item.indent) {
          const list=make(item.ordered?'ol':'ul');
          if (item.ordered && item.start!==1) list.start=item.start;
          const parent=lists.at(-1)?.list.lastElementChild;
          if (parent) parent.append(list);
          else rootList=list;
          lists.push({...item,list});
        }
        const li=make('li');
        li.dataset.revisionItem='1';
        li.dataset.paperSource=item.raw;
        li.append(inline(make('div',null,'paper-list-item-text'),item.text,base));
        lists.at(-1).list.append(li);
      }
      return rootList;
    }
    if (block.kind === 'hr') return make('hr');
    if (block.kind === 'heading') return inline(make('h'+Math.max(2,block.level)), block.raw, base);
    return inline(make('p'),block.source??block.raw,base);
  }

  // Preserve the underlying text offsets when decorating author placeholders.
  const introductionFillIns = /\[(?:两台|N|基线|主指标|XX%|示教噪声／动作块长度变化|VLA 骨干|五次|未见构型／物体位置改变|链接)\]/gu;
  function markFillIns(paragraph, introduction=false) {
    const markers=/🟡\s*【[^】\n]+】/gu;
    const pattern=introduction ? new RegExp(markers.source+'|'+introductionFillIns.source,'gu') : markers;
    const walker=document.createTreeWalker(paragraph,NodeFilter.SHOW_TEXT,{
      acceptNode:n=>n.parentElement?.closest('a,code,.paper-inline-math,.katex')
        ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT
    });
    const nodes=[];
    while(walker.nextNode())nodes.push(walker.currentNode);
    for(const node of nodes){
      const literal=node.data,matches=[...literal.matchAll(pattern)];
      if(!matches.length)continue;
      const replacement=document.createDocumentFragment();
      let end=0;
      for(const m of matches){
        const mark=make('mark',m[0],'paper-intro-fill-in');
        if (m[0].startsWith('🟡')) {
          const prefix=m[0].slice(0,m[0].indexOf('【'));
          const marker=make('span',prefix);
          marker.hidden=true;
          mark.replaceChildren(marker,m[0].slice(prefix.length));
        }
        replacement.append(literal.slice(end,m.index),mark);
        end=m.index+m[0].length;
      }
      replacement.append(literal.slice(end));
      node.replaceWith(replacement);
    }
  }

  // Only the two registered introduction placeholders are drawn inline.
  // Use text nodes and local layout; never resolve a manuscript-provided image URL.
  function introductionFigure(raw) {
    const placeholder=/^!\[([^\]\n]{1,160})\]\(figures\/intro-fig([12])-placeholder\.svg\)$/.exec(raw.trim());
    if (!placeholder) return null;
    const figure=make('figure',null,'paper-intro-figure');
    const frame=make('div','图 '+placeholder[2]+' · 图片占位','paper-intro-figure-frame');
    frame.setAttribute('aria-hidden','true');
    const caption=make('figcaption'), paragraph=make('p',placeholder[1]);
    caption.append(paragraph);figure.append(frame,caption);
    return {figure,paragraph};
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
    queueMicrotask(syncReviewPresence);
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
        if (railOwner===owner) { unmountRail(); queueMicrotask(syncReviewPresence); }
        if (activeDisclosure===owner) activeDisclosure=null;
      }
    });
    return detail;
  }

  function revisionItems(paper) {
    if (Array.isArray(paper.revisions) && paper.revisions.length) return paper.revisions.filter(v=>!isDeleted(paper,v));
    return [{id:null, current:true, revision:paper.manuscript?.revision, label:'当前稿件',url:paper.manuscript?.url}];
  }

  // Revision IDs identify immutable text for notes and evidence. Only the
  // manuscript ID belongs in the version picker. Older servers omit version_id.
  function manuscriptGroups(paper,includeTrash=false) {
    const groups=new Map();
    for (const v of (includeTrash && paper.revisions?.length ? paper.revisions : revisionItems(paper))) {
      const legacy=/^(paper\d+-ref\d+)(?:\s*·|$)/i.exec(v.label||'')?.[1];
      const id=v.version_id || legacy || v.id;
      if (!groups.has(id)) groups.set(id,{id,head:v,entries:[]});
      const group=groups.get(id);
      if (v.current) group.head=v;
      group.entries.push(v);
    }
    return [...groups.values()];
  }

  function shortRevision(v,group) {
    const name=v.label||'稿件';
    const suffix=name.startsWith(group.id+' · ')?name.slice(group.id.length+3):name;
    return suffix===group.id?'初稿':suffix;
  }

  const returnButton=make('button','返回最新稿','paper-history-action');
  returnButton.type='button'; returnButton.hidden=true;
  const historyPanel=make('div',null,'revision-manage');
  const historyButton=make('button',null,'paper-history-action');
  historyButton.id='paper-history-open'; historyButton.type='button';
  const pop=make('section',null,'revision-pop');
  pop.id='paper-history'; pop.hidden=true; pop.setAttribute('aria-label','修订历史');
  const historyList=make('ol'); historyList.id='paper-history-list';
  const historyHint=make('div',null,'timeline-hint'); historyHint.setAttribute('role','status');
  const tabs=make('div',null,'revision-tabs');
  const trashPath='/api/paper-revision-trash';
  let trash=[], trashReady=false, trashMode=false, busy=false, pending=null;
  const isDeleted=(p,v)=>!v.current && trash.some(x=>x.paper_id===p.paper_id && x.id===v.id && x.revision===v.revision);
  function historyControl(label,action,cls='') {
    const b=make('button',label,cls); b.type='button'; b.onclick=action; return b;
  }
  function closeHistory() {
    pop.hidden=true; pending=null; historyButton.setAttribute('aria-expanded','false');
  }
  function displayHistory(deleted=false) {
    if (busy) return;
    trashMode=deleted; pending=null; historyHint.textContent='';
    syncTimeline(); historyList.scrollTop=0;
  }
  historyButton.setAttribute('aria-expanded','false');
  historyButton.setAttribute('aria-controls',pop.id);
  historyButton.onclick=()=>{
    if (selectedPaper?.source_kind==='local_draft') return openSharedSection('history');
    if (!pop.hidden) return closeHistory();
    pop.hidden=false; historyButton.setAttribute('aria-expanded','true');
    displayHistory();

  };

  historyPanel.addEventListener('keydown',e=>{
    if(e.key==='Escape' && !pop.hidden){e.stopPropagation();closeHistory();historyButton.focus();}
  });

  pop.append(tabs,historyList,historyHint); historyPanel.append(historyButton,pop);


  async function readTrash() {
    try {
      const res=await fetch(trashPath,{cache:'no-store'});
      const data=await res.json();
      if (!res.ok || !Array.isArray(data.deleted)) throw new Error();
      trash=data.deleted; trashReady=true;
    } catch (_) { trashReady=false; }
  }

  async function changeTrash(v,restore) {
    if (busy || !trashReady || !selectedPaper || v.current) return;
    const paper=selectedPaper;
    busy=true; pending=null; ++historySeq;
    historyHint.textContent=restore?'正在恢复…':'正在移入回收站…';
    syncTimeline();
    try {
      const res=await fetch(trashPath,{method:'POST',headers:{'Content-Type':'application/json',
        'X-MemoryVLA-Paper-Intent':'revision-trash'},body:JSON.stringify({
          paper_id:paper.paper_id,id:v.id,revision:v.revision,action:restore?'restore':'delete'})});
      const data=await res.json();
      if (!res.ok || !Array.isArray(data.deleted)) throw new Error();
      trash=data.deleted; viewedPairs.clear(); compareCache.clear();
      historyHint.textContent=restore?'已恢复到修订历史。':'已移入回收站，可随时恢复。';
      if (selectedPaper!==paper) return;
      if (isDeleted(paper,selectedRevision) || (mode!=='read' && (baselineId===v.id || revisionItems(paper).length<2))) {
        await showSnapshot(paper.revisions.find(r=>r.current));
      } else {
        syncModeControls(); updateRoute(writeView); notifyContext();
      }
    } catch (_) { historyHint.textContent='操作未确认，请刷新后核对。'; }
    finally { busy=false; syncTimeline(); }
  }

  let historySeq=0;
  const historyCache=new Map();
  async function showSnapshot(target,base=null,view=base?'compare':'read') {
    if (!selectedPaper || !target || authoring) return;
    const seq=++historySeq, paper=selectedPaper;
    const key=paper.paper_id+':'+target.id+':'+target.revision;
    historyHint.textContent='';
    let doc=target===selectedRevision ? verifiedManuscript : historyCache.get(key);
    if (!doc) {
      historyHint.textContent='正在读取…';
      try {
        doc=(await get({draft:paper.paper_id,revision:target.id})).manuscript;
        if (seq!==historySeq) return;
        if (doc?.state!=='verified_snapshot' || doc.revision_id!==target.id ||
            doc.revision!==target.revision || typeof doc.text!=='string' ||
            !/^[a-f0-9]{64}$/.test(doc.manuscript_sha256||'') ||
            (target.current && doc.manuscript_sha256!==paper.manuscript?.manuscript_sha256))
          throw new Error();
        if (historyCache.size>=8) historyCache.delete(historyCache.keys().next().value);
        historyCache.set(key,doc);
      } catch (_) {
        if (seq===historySeq) { historyHint.textContent='暂时无法读取，请重新选择。'; pop.hidden=false; historyButton.setAttribute('aria-expanded','true'); syncTimeline(); }
        return;
      }
    }
    if (seq!==historySeq || authoring || selectedPaper!==paper) return;
    historyHint.textContent='';
    const saved=position(), same=target===selectedRevision && verifiedManuscript;
    const atTop=mode!=='compare' && title.getBoundingClientRect().top>=0;
    if (mode!=='compare') readingPosition=saved;
    baselineId=base?.id||null;
    onlyNumeric.checked=false; onlyChanges.checked=true;
    if (same) {
      if (view!==mode) await setMode(view,false,saved);
      else if (view!=='read') {
        lastComparison=null; syncModeControls(); updateRoute(writeView); notifyContext();
        await requestComparison(saved);
      }
    } else {
      mode=view;
      const keepLog=!review.hidden && !logBody.hidden;
      await openDraft(paper,target,false,false,{doc,saved});
      if(keepLog && selectedRevision===target && saved) openLog(saved);
    }
    if (atTop && view==='read' && target===selectedRevision) window.scrollTo(0,0);
  }
  returnButton.onclick=()=>showSnapshot(revisionItems(selectedPaper).find(v=>v.current));

  function syncTimeline() {
    const paper=selectedPaper;
    if (paper?.source_kind==='local_draft') {
      const actions=root.querySelector('.reader-review-actions');
      if (historyButton.parentNode!==actions) actions.append(historyButton);
      historyButton.setAttribute('aria-haspopup','dialog');
      historyButton.setAttribute('aria-controls','paper-shared-dialog');
      historyButton.removeAttribute('aria-expanded');
      historyButton.textContent='章节修订';
      return;
    }
    if (historyButton.parentNode!==historyPanel) {
      historyPanel.prepend(historyButton);
      historyButton.removeAttribute('aria-haspopup');
      historyButton.setAttribute('aria-controls',pop.id);
      historyButton.setAttribute('aria-expanded','false');
    }
    const group=paper && manuscriptGroups(paper).find(g=>g.entries.includes(selectedRevision));
    if (!group) {historyPanel.hidden=true;return;}
    const all=manuscriptGroups(paper,true).find(g=>g.id===group.id).entries;
    const deleted=all.filter(v=>isDeleted(paper,v));
    const entries=group.entries;
    historyPanel.hidden=all.length<2;
    historyButton.textContent='管理修订';
    if (pop.hidden) return;
    const live=historyControl('修订记录 '+(entries.length-1),()=>displayHistory());
    const bin=historyControl('回收站 '+deleted.length,()=>displayHistory(true));
    live.setAttribute('aria-pressed',String(!trashMode)); bin.setAttribute('aria-pressed',String(trashMode));
    const dismiss=historyControl('关闭',()=>{closeHistory();historyButton.focus();},'history-close');
    tabs.replaceChildren(live,bin,dismiss);
    const top=historyList.scrollTop;
    historyList.replaceChildren(...(trashMode?deleted:entries).map(v=>{
      const item=make('li');
      const label=shortRevision(v,group);
      const isHead=v===group.head;
      const open=fn=>()=>{ closeHistory(); fn(); };
      const read=trashMode?make('strong',label):historyControl(label,open(()=>showSnapshot(v)),'history-read');
      const row=make('div',null,'history-row'); row.append(read);
      if (!trashMode) {
        if (v===selectedRevision) item.setAttribute('aria-current','true');
        if (isHead) read.append(make('small',v.current?'最新':'定稿'));
        if (!isHead || entries.length>1) {
          const diff=historyControl(isHead?'看改动':'对照',open(()=>isHead?
            showSnapshot(v,entries[1],'revision'):showSnapshot(group.head,v)));
          diff.setAttribute('aria-label',label+(isHead?' · 查看最近改动':' · 与最新稿对照'));
          row.append(diff);
        }
      }
      if (!isHead && trashReady && pending!==v) {
        const act=historyControl(trashMode?'恢复':'删除',()=>{
          if (trashMode) return changeTrash(v,true);
          pending=v; historyHint.textContent=''; syncTimeline();
          historyList.querySelector('.trash-cancel')?.focus();
        },trashMode?'':'trash-delete');
        act.setAttribute('aria-label',(trashMode?'恢复':'删除')+' · '+label);
        row.append(act);
      }
      item.append(row);
      if (pending===v) {
        const warning=make('div',null,'trash-confirm');
        warning.append(make('span','移入工作台回收站？可恢复，批注保留。'),
          historyControl('取消',()=>{pending=null;syncTimeline();},'trash-cancel'),
          historyControl('确认删除',()=>changeTrash(v,false),'trash-delete'));
        item.append(warning);
      } else if(v.summary) {
        const summary=make('p',v.summary); summary.title=v.summary; item.append(summary);
      }
      return item;
    }));
    if (trashMode && !deleted.length) historyList.append(make('li','回收站为空。'));
    if (!trashReady) historyHint.textContent='回收站暂不可用，请刷新重试。';
    for(const b of pop.querySelectorAll('button')) b.disabled=busy && b!==dismiss;
    historyList.scrollTop=top;
  }

  function updateVersionPicker(paper,selected) {
    const groups=manuscriptGroups(paper);
    const group=groups.find(g=>g.entries.includes(selected));
    selectRevision.replaceChildren(...groups.map(g=>{
      const named=g.head.version_id && g.head.version_id!==g.head.id;
      const name=(named || g.entries.length>1) ? g.id : g.head.label;
      const option=make('option',name||'当前稿件'); option.value=g.head.id||''; return option;
    }));
    selectRevision.value=group.head.id||'';
    selectRevision.disabled=groups.length<2;
    returnButton.hidden=!!selected.current;
    return group;
  }

  // Reuse the notes rail so neither the manuscript nor the notes editor needs a second sidebar.
  const review=byId('paper-review-notes'), notesBody=byId('paper-review-notes-content');
  const logBody=make('section',null,'chapter-log');
  logBody.hidden=true; logBody.id='paper-chapter-log';
  const reviewTabs=make('div',null,'chapter-tabs');
  reviewTabs.setAttribute('role','group');
  reviewTabs.setAttribute('aria-label','审阅侧栏');
  const notesTab=historyControl('批注',()=>selectReview('notes'));
  const logTab=historyControl('修改日志',()=>selectedPaper?.source_kind==='local_draft'?
    openSharedSection('history',focusedWhere||position()):openLog(focusedWhere||position()));
  reviewTabs.append(notesTab,logTab);
  review.querySelector('.reader-evidence-head h2').replaceWith(reviewTabs);
  const reviewBody=make('div',null,'paper-review-scroll');
  const purposeCard=make('p','点击正文段落查看用途。','paper-purpose-line');
  purposeCard.id='paper-purpose-card';
  purposeCard.setAttribute('aria-label','段落用途');
  const purposeFooter=make('div',null,'paper-purpose-footer');
  const purposeEdit=historyControl('✎',()=>beginPurposeEdit());
  purposeEdit.setAttribute('aria-label','编辑段落用途');
  purposeEdit.title='编辑段落用途';
  purposeEdit.classList.add('paper-purpose-edit');
  const purposeForm=make('form',null,'paper-purpose-form');
  purposeForm.hidden=true;
  purposeForm.setAttribute('aria-label','编辑段落用途');
  const purposeInput=make('input');
  purposeInput.type='text'; purposeInput.maxLength=120;
  purposeInput.setAttribute('aria-label','段落用途');
  purposeInput.placeholder='用一句话说明这段的作用';
  const purposeSave=make('button','保存');
  purposeSave.type='submit';
  purposeSave.title='留空保存可恢复默认用途';
  const purposeCancel=historyControl('取消',()=>endPurposeEdit(true));
  const purposeError=make('p',null,'paper-purpose-feedback');
  purposeError.setAttribute('role','status'); purposeError.hidden=true;
  purposeForm.append(purposeInput,purposeSave,purposeCancel,purposeError);
  purposeFooter.append(purposeCard,purposeEdit,purposeForm);
  const purposeNote=historyControl('＋ 批注本段',()=>activePara?.node.nextElementSibling?.click());
  purposeNote.classList.add('paper-purpose-note');
  purposeNote.hidden=true;
  byId('paper-notes-toggle').textContent='批注与日志';
  root.dataset.paperReadingRail='true';
  let reviewView='notes', paraNodes=[], activePara=null, focusedWhere=null;
  let editingPurposeKey=null;
  const purposeStorage='memoryvla:paper-purpose:v1:';

  let sectionClaimNodes=[];
  const reviewFooter=make('div',null,'revision-footer');
  reviewFooter.hidden=true;
  reviewFooter.append(returnButton,historyPanel);
  reviewBody.append(purposeNote,notesBody,logBody,reviewFooter);
  review.append(reviewBody,purposeFooter);
  byId('close-paper-notes').setAttribute('aria-label','关闭侧栏');
  review.setAttribute('aria-label','批注与修改日志');
  const pairJobs=new Map();
  let logKey='', logSeq=0;
  function selectReview(view) {
    const changed=reviewView!==view;
    reviewView=view;
    notesBody.hidden=view!=='notes'; logBody.hidden=view!=='log';
    reviewFooter.hidden=view!=='log';
    if (view!=='log') { closeHistory(); ++logSeq; logKey=''; }
    logTab.setAttribute('aria-pressed',String(view==='log'));
    notesTab.setAttribute('aria-pressed',String(view==='notes'));
    if (changed) reviewBody.scrollTop=0;
    showPurpose();
  }
  // Store each override independently under the exact frozen draft, ancestry,
  // and source text, separate from manuscript, revision history and handoff.
  function purposeKey() {
    const draft=verifiedManuscript, source=activePara?.node.dataset.paperSource;
    if (!source || !draft?.manuscript_sha256 || !draft.revision || !selectedPaper?.paper_id) return null;
    const path=activePara.path;
    const duplicate=paraNodes.filter(row=>row.path===path && row.node.dataset.paperSource===source).length>1;
    return purposeStorage+JSON.stringify([selectedPaper.paper_id,draft.revision,draft.manuscript_sha256,
      path,source,duplicate?activePara.node.id:null]);
  }
  function readPurpose(key) {
    try {
      const value=key && localStorage.getItem(key);
      return value && value.length<=purposeInput.maxLength ? value : '';
    } catch (_) { return ''; }
  }
  function showPurpose() {
    const key=purposeKey();
    const canEdit=!!key && !!selectedRevision?.current && mode==='read' && !authoring && !working;
    if (editingPurposeKey && (!canEdit || editingPurposeKey!==key)) editingPurposeKey=null;
    purposeForm.hidden=!editingPurposeKey;
    purposeCard.hidden=!!editingPurposeKey;
    purposeEdit.hidden=!canEdit || !!editingPurposeKey;
    purposeCard.textContent=readPurpose(key) || activePara?.purpose || (activePara?'此段暂未标注。':'点击正文段落查看用途。');
    purposeNote.hidden=reviewView!=='notes'||mode!=='read'||!activePara?.node.nextElementSibling?.hasAttribute('data-paper-add-note');
  }
  function beginPurposeEdit() {
    const key=purposeKey();
    if (!key || !selectedRevision?.current || mode!=='read') return;
    editingPurposeKey=key;
    purposeInput.value=readPurpose(key) || activePara?.purpose || '';
    purposeError.textContent=''; purposeError.hidden=true;
    showPurpose();
    purposeInput.focus({preventScroll:true});
    purposeInput.select();
  }
  function endPurposeEdit(restoreFocus=false) {
    editingPurposeKey=null;
    purposeError.textContent=''; purposeError.hidden=true;
    showPurpose();
    if (restoreFocus && !purposeEdit.hidden) purposeEdit.focus({preventScroll:true});
  }
  purposeForm.addEventListener('submit',event=>{
    event.preventDefault();
    const key=editingPurposeKey;
    if (!key || key!==purposeKey() || !selectedRevision?.current || mode!=='read') return;
    const sentence=purposeInput.value.trim().slice(0,purposeInput.maxLength);
    try {
      if (sentence) localStorage.setItem(key,sentence);
      else localStorage.removeItem(key);
    } catch (_) {
      purposeError.textContent='无法保存，浏览器存储不可用。'; purposeError.hidden=false; return;
    }
    endPurposeEdit(true);
  });
  purposeForm.addEventListener('keydown',event=>{
    if (event.key!=='Escape' || event.isComposing) return;
    event.preventDefault();
    event.stopPropagation();
    endPurposeEdit(true);
  });
  window.addEventListener('storage',event=>{
    if (!editingPurposeKey && event.key && event.key===purposeKey()) showPurpose();
  });
  selectReview('notes');
  document.addEventListener('paper:show-comments',()=>selectReview('notes'));
  function syncReviewPresence(){
    if (!verifiedManuscript || !paneVisible() || railOwner) return;
    if (wide.matches && review.hidden) window.PaperReviewNotes?.open(false,true);
    showPurpose();
  }
  function openLog(where) {
    if (!verifiedManuscript) return;
    window.PaperReviewNotes?.open(false,true);
    if (review.hidden) return;
    selectReview('log');
    refreshLog(where || position());
  }
  function holdContext() {
    return review.contains(document.activeElement) &&
      !!document.activeElement.closest('textarea,input,select,[contenteditable=true]');
  }
  function focusParagraph(choice) {
    if (activePara===choice) return;
    if (editingPurposeKey) {
      purposeError.textContent='先保存或取消当前这句。'; purposeError.hidden=false;
      purposeInput.focus({preventScroll:true}); return;
    }
    activePara?.node.removeAttribute('data-paper-purpose-active');
    activePara=choice;
    choice.node.dataset.paperPurposeActive='1';
    const heading=readingChapters.find(x=>x.dataset.paperPath===choice.path);
    focusedWhere=heading ? {section:heading.dataset.paperSection,path:choice.path,id:heading.id} : null;
    showPurpose();
    if (focusedWhere) void refreshLog(focusedWhere);
  }
  article.addEventListener('click',event=>{
    if (mode==='compare' || event.target.closest('a,button,summary,input,select,textarea') ||
        !window.getSelection()?.isCollapsed) return;
    const node=event.target.closest('[data-paper-note-text],[data-paper-block]');
    const legacyList=node?.closest('ol[data-paper-block],ul[data-paper-block]');
    const choice=paraNodes.find(x=>x.node===node)||paraNodes.find(x=>x.node===legacyList);
    if (choice) focusParagraph(choice);
  });
  function chapterPair(paper,from,to) {
    const key=[paper.paper_id,from.id,to.id].join(':');
    if (pairJobs.has(key)) return pairJobs.get(key);
    const job=(async()=>{
      const result=compareCache.get(key) || (await get({view:'compare',paper:paper.paper_id,from:from.id,to:to.id})).comparison;
      if (result?.state!=='ready' || result.from?.revision_id!==from.id || result.to?.revision_id!==to.id ||
          result.from.revision!==from.revision || result.to.revision!==to.revision ||
          !Array.isArray(result.sections) || !Array.isArray(result.rows)) throw new Error('无法核对修订');
      compareCache.set(key,result);
      return result;
    })().finally(()=>pairJobs.delete(key));
    pairJobs.set(key,job); return job;
  }
  function logDetails(entry,box) {
    const {from,to,group,result,rows,adjacent,sections}=entry;
    box.replaceChildren();
    const note=make('div',null,'chapter-record');
    const changed=result.sections.filter(s=>s.state!=='unchanged');
    const sectionOnly=changed.every(s=>sections.includes(s)) && !result.summary?.source_truncated;
    const summary=adjacent && sectionOnly && to.summary ? to.summary : '';
    if (summary) note.append(make('p',summary,'chapter-description'));
    else note.append(make('p','本次修改涉及本节'+(rows.length?' '+rows.length+' 处变动。':'。'),'chapter-description'));
    if (!adjacent) note.append(make('p','已合并中间移入回收站的修订。','chapter-hint'));
    const complete=!(result.next_offset || result.summary?.source_truncated);
    const counts=rows.reduce((acc,r)=>{acc[r.state]=(acc[r.state]||0)+1;return acc;},{});
    const chips=make('div',null,'chapter-counts');
    if (complete) {
      for (const [name,n] of [['改写',(counts.changed||0)+(counts.ambiguous||0)],['新增',counts.added],['删除',counts.removed]]) {
        if(n) chips.append(make('span',name+' '+n));
      }
      if(chips.childElementCount) note.append(chips);
    }
    const changes=make('details',null,'chapter-originals');
    changes.append(make('summary','查看修改前后原文'));
    if (!complete || !rows.length) changes.append(make('p','使用并排对照查看完整差异。','chapter-hint'));
    if (rows.some(r=>r.state==='ambiguous')) changes.append(make('p','大幅改写的段落可能无法逐句对应。','chapter-hint'));
    rows.forEach(r=>{
      const row=make('div',null,'chapter-diff-entry');
      const heading=r.state==='ambiguous'?'改写':diffLabels[r.state]||'变动';
      row.append(make('strong',heading));
      for (const [value,other,tag,name] of [[r.before,r.after,'del','修改前'],[r.after,r.before,'ins','修改后']]) {
        if(!value) continue;
        const p=make('p');
        if(r.state==='changed' && !r.partial_excerpt) contrastText(p,value,other,tag);
        else p.textContent=value;
        row.append(make('span',name+(r.partial_excerpt?'（节选）':''),'chapter-hint'),p);
      }
      changes.append(row);
    });
    const actions=make('div',null,'chapter-actions');
    actions.append(historyControl('正文标记',()=>showSnapshot(to,from,'revision')),
      historyControl('并排对照',()=>showSnapshot(to,from,'compare')));
    note.append(changes,actions);
    box.append(note);
  }
  async function refreshLog(where=focusedWhere||readingPosition) {
    if (review.hidden || logBody.hidden || !where?.section || !verifiedManuscript || holdContext()) return;
    const paper=selectedPaper;
    const group=manuscriptGroups(paper).find(g=>g.entries.includes(selectedRevision));
    if (!group) return;
    const entries=group.entries;
    const path=JSON.parse(where.path||'null')||[where.section];
    const key=JSON.stringify([paper.paper_id,selectedRevision.id,path,entries.map(v=>v.id)]);
    if (key===logKey) return;
    logKey=key;
    const seq=++logSeq;
    reviewBody.scrollTop=0;
    const message=make('p','正在核对本节改动…','chapter-hint');
    message.setAttribute('role','status');
    logBody.replaceChildren(make('h3',where.section),message);
    if(entries.length<2) {
      message.textContent='当前稿为起点，暂无修改记录。';
      return;
    }
    const pairs=[],all=manuscriptGroups(paper,true).find(g=>g.id===group.id).entries;
    let errors=0;
    for(let i=0;i+1<entries.length;i++){
      const to=entries[i], from=entries[i+1];
      try {
        const result=await chapterPair(paper,from,to);
        if(seq!==logSeq)return;
        const inSection=(parts,name)=>{
          const normalized=JSON.parse(sectionKey(parts,name));
          return path.every((part,j)=>norm(part)===norm(normalized[j]));
        };
        const sections=result.sections.filter(s=>s.state!=='unchanged' && inSection(s.path,s.title));
        const rows=result.rows.filter(r=>inSection(r.section_path,r.section));
        if (sections.length || rows.length) pairs.push({to,from,group,result,sections,rows,adjacent:all[all.indexOf(to)+1]===from});
        else if (result.summary?.source_truncated) errors++;
      } catch (_) {errors++;}
      if(seq!==logSeq)return;
    }
    message.textContent=errors?'部分记录暂时无法核对。':pairs.length?'本节有 '+pairs.length+' 次修改':'本节暂无修改记录。';
    if(errors) message.append(historyControl('重试',()=>{logKey='';refreshLog(where);}));
    if(!pairs.length)return;
    const picker=make('select'), box=make('div');
    picker.setAttribute('aria-label','选择本节修改记录');
    pairs.forEach(({to},i)=>{
      const option=make('option',(i===0?'最近 · ':'')+shortRevision(to,group));
      option.value=String(i); picker.append(option);
    });
    const shown=pairs.findIndex(p=>p.to===selectedRevision && (!selectedRevision.current || p.from.id===baselineId));
    picker.selectedIndex=shown<0?0:shown;
    picker.onchange=()=>logDetails(pairs[picker.selectedIndex],box);
    logBody.append(picker,box); picker.onchange();
  }

  function activeChapter(id) {
    for (const a of tocList.querySelectorAll('a')) {
      if (a.getAttribute('href')==='#'+id) a.setAttribute('aria-current','location');
      else a.removeAttribute('aria-current');
    }
  }


function paperInlineDiff(before, after) {
  if (typeof before !== 'string' || typeof after !== 'string') throw new TypeError('Expected two source strings');
  const out = [];
  const put = (kind, text) => {
    if (!text) return;
    if (out.at(-1)?.kind === kind) out.at(-1).text += text;
    else out.push({kind, text});
  };
  const coarse = () => { put('removed', before); put('added', after); return out; };
  if (before === after) { put('same', before); return out; }
  if (Math.max(before.length, after.length) > 16000) return coarse();
  const segmenter = typeof Intl.Segmenter === 'function' ? new Intl.Segmenter(undefined, {granularity:'grapheme'}) : null;
  const cjk = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u;
  const word = /^[\p{L}\p{N}\p{M}_]+$/u;
  const space = /^[^\S\r\n]+$/u;
  const tokens = (source) => {
    const parts = [];
    let last = '';
    const units = segmenter ? segmenter.segment(source) :
      (source.match(/\r\n|\p{Regional_Indicator}{1,2}|[^\r\n](?:\p{Mark}|\p{Emoji_Modifier})*(?:\u200d[^\r\n](?:\p{Mark}|\p{Emoji_Modifier})*)*|[\r\n]/gu) || []);
    for (const unit of units) {
      const text = typeof unit === 'string' ? unit : unit.segment;
      const type = space.test(text) ? 'space' : word.test(text) && !cjk.test(text) ? 'word' : '';
      if (type && type === last) parts[parts.length - 1] += text;
      else parts.push(text);
      if (parts.length > 4096) return null;
      last = type;
    }
    return parts;
  };
  const a = tokens(before), b = tokens(after);
  if (!a || !b) return coarse();
  let start = 0, tail = 0;
  while (start < a.length && start < b.length && a[start] === b[start]) start++;
  while (tail < a.length - start && tail < b.length - start && a[a.length - 1 - tail] === b[b.length - 1 - tail]) tail++;
  const n = a.length - start - tail, m = b.length - start - tail, stride = m + 1;
  put('same', a.slice(0, start).join(''));
  if (n && m && (n + 1) * stride <= 350000) {
    // Bounded longest common subsequence. A tie always consumes the old token first.
    const grid = new Uint16Array((n + 1) * stride);
    for (let i = n - 1; i >= 0; --i) for (let j = m - 1; j >= 0; --j) {
      const k = i * stride + j;
      grid[k] = a[start + i] === b[start + j] ? 1 + grid[k + stride + 1] :
        Math.max(grid[k + stride], grid[k + 1]);
    }
    let i = 0, j = 0, cutA = 0, cutB = 0;
    const flush = () => {
      put('removed', a.slice(start + cutA, start + i).join(''));
      put('added', b.slice(start + cutB, start + j).join(''));
    };
    while (i < n && j < m) {
      if (a[start + i] === b[start + j]) {
        flush();
        put('same', a[start + i]);
        cutA = ++i; cutB = ++j;
      } else {
        const k = i * stride + j;
        if (grid[k + stride] >= grid[k + 1]) i++;
        else j++;
      }
    }
    i = n; j = m; flush();
  } else {
    put('removed', a.slice(start, start + n).join(''));
    put('added', b.slice(start, start + m).join(''));
  }
  put('same', a.slice(a.length - tail).join(''));
  return out;
}

  const inlineStatus=byId('paper-inline-status');
  const sourceButton=byId('paper-source-open');
  let working=null;
  function localStatus(message='点击正文直接改 · 仅保存到此浏览器') {
    inlineStatus.textContent=message;
  }
  function paintDirect(row) {
    const p=row.node;
    p.replaceChildren();
    if (working.view==='diff' && row.base!=null && row.raw!==row.base) {
      for (const h of paperInlineDiff(row.base,row.raw)) {
        if (!h.text) continue;
        if (h.kind==='same') inline(p,h.text,working.url);
        else {
          const mark=make(h.kind==='removed'?'del':'ins');
          mark.setAttribute('contenteditable','false');
          if (h.kind==='removed') mark.setAttribute('aria-label','删除：'+h.text);
          inline(mark,h.text,working.url);
          p.append(mark);
        }
      }
    } else inline(p,row.raw,working.url);
    markFillIns(p,row.section==='I. 引言');
  }
  function exactProse(block) {
    return block?.kind==='paragraph' && !/^!\[/.test(block.raw) && !/参考文献|^References$/i.test(block.section);
  }
  function directInput(row) {
    if (!working || working.active!==row || row.composing) return false;
    const from=working.source, previous=from.slice(row.start,row.end);
    const value=(row.node.textContent||'');
    if (value===previous.replace(/\r\n?/g,'\n')) {if(row.invalid) localStatus();row.invalid=false;return true;}
    const editedBlocks=manuscriptBlocks(value);
    if (!value.trim() || editedBlocks.length!==1 || !exactProse(editedBlocks[0])) {
      row.invalid=true;
      localStatus('请保留一个正文段落；Enter 结束编辑，Esc 撤销这次输入。');
      return false;
    }
    const replacement=window.paperAuthoring.applyEdit(previous,value);
    const next=from.slice(0,row.start)+replacement+from.slice(row.end);
    // Also check the surrounding source: it must still parse at this exact
    // interval, rather than becoming a heading, table, citation, or a new block.
    const shape=manuscriptBlocks(next).find(b=>b.sourceStart===row.start);
    if (!exactProse(shape) || shape.sourceEnd!==row.start+replacement.length) {
      row.invalid=true;localStatus('这一改动改变了段落结构，请用源码工具处理。');return false;
    }
    const result=author?.applyInline({before:from,after:next,scope:working.scope});
    if (!result?.ok) {
      row.invalid=true;
      localStatus(result?.message||'草稿没有保存，输入仍留在本段。');
      return false;
    }
    const oldEnd=row.end, shift=replacement.length-(oldEnd-row.start);
    row.end+=shift;
    for (const later of working.rows) if (later!==row && later.start>=oldEnd) {later.start+=shift;later.end+=shift;}
    working.source=next;
    row.raw=shape.raw;
    row.invalid=false;working.changed=next!==verifiedManuscript.text;
    if (result.message) localStatus(result.message);
    return true;
  }
  function directFinish() {
    if (!working?.active) return true;
    const row=working.active;
    if (row.composing || !directInput(row)) return false;
    working.active=null;paintDirect(row);
    return true;
  }
  function directEditor(node,row) {
    node.dataset.paperInline='1';
    node.contentEditable='plaintext-only';
    node.spellcheck=false;
    node.setAttribute('aria-label','正文段落，可编辑');
    node.addEventListener('pointerdown',event=>{
      row.caret=null;
      if (working?.active===row) return;
      const hit=document.caretRangeFromPoint?.(event.clientX,event.clientY);
      if (!hit || !node.contains(hit.startContainer)) return;
      const prefix=document.createRange();
      prefix.selectNodeContents(node); prefix.setEnd(hit.startContainer,hit.startOffset);
      const draftPrefix=prefix.cloneContents(), draftAll=node.cloneNode(true);
      for (const partial of [draftPrefix,draftAll]) partial.querySelectorAll('del').forEach(mark=>mark.remove());
      const before=draftPrefix.textContent||'';
      if (draftAll.textContent===row.raw) row.caret=before.length;
      else {
        // Source may have markup not present in the rendered prose. Use an
        // exact unique neighborhood where possible, not a guessed offset.
        const neighborhood=before.slice(-12), at=row.raw.indexOf(neighborhood);
        if (neighborhood && at!==-1 && at===row.raw.lastIndexOf(neighborhood)) row.caret=at+neighborhood.length;
        else if (!before.length) row.caret=0;
      }
      if (event.target.closest('[contenteditable=false]')) {
        event.preventDefault();node.focus({preventScroll:true});
      }
    });
    node.addEventListener('focus',()=>{
      if (!working || working.active===row) return;
      if (!directFinish()) {
        working.active?.node.focus({preventScroll:true});return;
      }
      working.active=row;
      const source=working.source.slice(row.start,row.end).replace(/\r\n?/g,'\n');
      node.textContent=source;
      const at=Math.min(row.caret??source.length,source.length);
      const range=document.createRange();
      range.setStart(node.firstChild||node,at);range.collapse(true);
      const selection=window.getSelection();selection?.removeAllRanges();selection?.addRange(range);
      row.caret=null;
    });
    node.addEventListener('compositionstart',()=>{row.composing=true;});
    node.addEventListener('compositionend',()=>{row.composing=false;directInput(row);});
    node.addEventListener('input',event=>{if(!event.isComposing) directInput(row);});
    node.addEventListener('beforeinput',event=>{
      if (event.inputType==='insertParagraph'||event.inputType==='insertLineBreak') {
        if (!event.isComposing) {event.preventDefault(); if (directFinish()) node.blur();}
      }
    });
    node.addEventListener('keydown',event=>{
      if (event.key==='Escape' && working?.active===row && !row.composing && !event.isComposing) {
        event.preventDefault();event.stopPropagation();
        row.invalid=false;working.active=null;paintDirect(row);node.blur();localStatus();
      }
    });
    node.addEventListener('paste',event=>{
      event.preventDefault();
      if (working?.active!==row || row.composing) return;
      const selection=window.getSelection(), range=selection?.rangeCount?selection.getRangeAt(0):null;
      if (!range || !node.contains(range.startContainer) || !node.contains(range.endContainer)) return;
      const plain=event.clipboardData?.getData('text/plain').replace(/\r\n?|\n/g,' ');
      if (!plain) return;
      range.deleteContents();
      const stamp=document.createTextNode(plain);range.insertNode(stamp);
      range.setStartAfter(stamp);range.collapse(true);
      selection.removeAllRanges();selection.addRange(range);
      directInput(row);
    });
    node.addEventListener('drop',event=>event.preventDefault());
    node.addEventListener('blur',()=>{
      if (working?.active===row) directFinish();
    });
  }
  function startDirect(view) {
    if (!selectedRevision?.current) { if (view==='diff') void setMode('revision'); return; }
    if (working) {
      if (!directFinish()) return;
      working.view=view;
      for (const row of working.rows) paintDirect(row);
      syncModeControls();
      return;
    }
    const saved=position(), scroll=window.scrollY;
    if (authoring || mode!=='read') void setMode('read',false,saved);
    const ctx=context(saved), scope=window.paperAuthoring.identity(ctx), source=author?.inlineText();
    if (!scope || typeof source!=='string') return;
    const frozen=document.createDocumentFragment();
    frozen.append(...article.childNodes);
    working={view,source,scope,frozen,rows:[],headings:[],active:null,saved,
      changed:source!==verifiedManuscript.text,url:verifiedManuscript.url};
    const base=manuscriptBlocks(verifiedManuscript.text), draft=manuscriptBlocks(source);
    // Revision marks are shown only where the old and working block structures
    // line up exactly. Existing structural changes remain available in source tools.
    const comparable=base.length===draft.length && draft.every((b,i)=>
      b.kind===base[i].kind && b.section===base[i].section &&
      (exactProse(b)&&exactProse(base[i]) || b.raw===base[i].raw));
    const ancestry=[];
    draft.forEach((block,index)=>{
      if (block.kind==='heading' && block.level===1) return;
      if (block.kind==='heading') {
        while (ancestry.length && ancestry.at(-1).level>=block.level) ancestry.pop();
        ancestry.push(block);
      }
      const figure=block.section==='I. 引言' && block.kind==='paragraph' && introductionFigure(block.raw);
      const node=figure?.figure || contentNode(block,working.url);
      if (block.kind==='heading') {
        const path=JSON.stringify(ancestry.map(x=>x.raw));
        const exact=readingChapters.filter(h=>h.dataset.paperPath===path);
        if (exact.length===1) node.id=exact[0].id;
        node.dataset.paperSection=block.raw;
        working.headings.push({path,node});
      }
      if (exactProse(block) && !figure) {
        const row={node,start:block.sourceStart,end:block.sourceEnd,raw:block.raw,
          base:comparable?base[index].raw:null,section:block.section,composing:false,invalid:false};
        working.rows.push(row);paintDirect(row);directEditor(node,row);
      }
      article.append(node);
    });
    syncModeControls();notifyContext();
    localStatus(!comparable && view==='diff'?'草稿结构已变化；段落仍可编辑，完整差异请看源码工具。':undefined);
    window.scrollTo(0,scroll);
  }
  function leaveDirect({force=false}={}) {
    if (!working) return true;
    if (!directFinish() && !force) return false;
    const old=working, scroll=window.scrollY;
    working=null;
    article.replaceChildren(old.frozen);
    readingPosition=old.saved||readingPosition;
    syncModeControls();notifyContext();
    if (paneVisible()) window.scrollTo(0,scroll);
    return true;
  }
  function directChapter(saved) {
    if (!working) return false;
    if (!directFinish()) return true;
    const matches=working.headings.filter(x=>x.path===saved.path);
    if (matches.length!==1) {localStatus('这节在本地草稿里未能唯一定位。');return true;}
    working.saved=readingPosition=pinnedSection=saved;
    matches[0].node.focus?.({preventScroll:true});
    matches[0].node.scrollIntoView({block:'start'});
    activeChapter(saved.id);
    updateRoute(next=>{next.hash=saved.id;});
    return true;
  }

  const authorSlot=byId('paper-authoring');
  const authorTrigger=byId('paper-author-open');

  function editorialTarget(saved) {
    let path=[];
    try { path=JSON.parse(saved?.path||'[]'); } catch (_) { /* older navigation state */ }
    return path.length ? {path,heading:saved?.section||path.at(-1)} : {path:[],whole:true};
  }

  function putAuthorSlot(info) {
    authorScope=info;
    for (const el of article.querySelectorAll('[data-paper-author-replaced]')) el.removeAttribute('data-paper-author-replaced');
    article.removeAttribute('data-paper-author-replaced');
    if (!authoring || !info || info.whole || !Array.isArray(info.path)) {
      if (article.previousElementSibling!==authorSlot) article.before(authorSlot);
      if (authoring) article.setAttribute('data-paper-author-replaced','');
      return;
    }
    const path=JSON.stringify(info.path);
    const matches=readingChapters.filter(x=>x.dataset.paperPath===path);
    if (matches.length!==1) {
      // If the working copy changed a heading, leave the frozen text untouched.
      if (article.previousElementSibling!==authorSlot) article.before(authorSlot);
      return;
    }
    const heading=matches[0], level=Number(heading.tagName.slice(1));
    if (heading.nextElementSibling!==authorSlot) heading.after(authorSlot);
    for (let node=authorSlot.nextElementSibling;node;node=node.nextElementSibling) {
      if (/^H[2-6]$/.test(node.tagName) && Number(node.tagName.slice(1))<=level) break;
      node.setAttribute('data-paper-author-replaced','');
    }
    activeChapter(heading.id);
  }

  function scrollToEditor() {
    requestAnimationFrame(()=>{
      if (!authoring || !paneVisible()) return;
      const heading=authorSlot.previousElementSibling;
      (heading?.matches('[data-paper-section]')?heading:authorSlot).scrollIntoView({block:'start'});
    });
  }
  function placeAtSection(saved) {
    if (!authoring) return false;
    const accepted=author?.openSection(editorialTarget(saved),{focus:false,view:authorView});
    if (!accepted) return false;
    authorReturn=readingPosition=pinnedSection=saved;
    if (saved.id) updateRoute(next=>{next.hash=saved.id;});
    scrollToEditor();
    return true;
  }

  async function openLocalMode(view) {
    if (!selectedRevision?.current) {
      if (view==='diff') void setMode('revision');
      return;
    }
    const saved=authoring ? authorReturn : position();
    if (!authoring && mode!=='read') await setMode('read',false,saved);
    if (authoring) {
      author?.setView(view,{focus:false});
      return;
    }
    authorReturn=saved;
    if (!author?.openSection(editorialTarget(saved),{focus:false,view})) {
      // A locally renamed heading will not match the frozen directory.
      // Open the same working copy as a clearly labelled whole draft instead.
      if (!author?.openSection({path:[],whole:true},{focus:false,view})) {
        authorReturn=null;
        return;
      }
    }
    scrollToEditor();
  }

  function syncModeControls() {
    const possible = selectedPaper && revisionItems(selectedPaper).filter(v=>v.id).length>1;
    const editSurface=authoring || !!working;
    const viewingLocalDiff=working?.view==='diff' || (authoring && authorView==='diff');
    sourceButton.hidden=!working;
    inlineStatus.hidden=!working;
    byId('paper-review-bar').hidden = !selectedPaper;
    root.querySelector('.reader-modes').hidden = !verifiedManuscript;
    byId('paper-baseline-label').hidden = authoring || mode==='read' || !possible;
    root.querySelector('.reader-control-caption').textContent='稿件版本';
    const shared=selectedPaper?.source_kind==='local_draft';
    historyButton.disabled=authoring || !verifiedManuscript;
    returnButton.disabled=authoring;
    for (const button of modeButtons) {
      const choice=button.dataset.readerMode;
      const active=choice==='read' ? !editSurface && mode==='read'
        : viewingLocalDiff || (!editSurface && ['revision','compare'].includes(mode));
      button.setAttribute('aria-pressed',String(active));
      button.disabled=choice!=='read' && (shared || (!selectedRevision?.current && !possible));
      if (button.disabled) button.title=shared?'共享工作稿的前后对照见「章节修订」':'这份历史稿没有可用对照';
      else button.removeAttribute('title');
    }
    if (authorTrigger) {
      authorTrigger.setAttribute('aria-pressed',String(editSurface&&!viewingLocalDiff));
      authorTrigger.setAttribute('aria-expanded',String(authoring));
      authorTrigger.disabled=!verifiedManuscript || !selectedRevision?.current;
      authorTrigger.textContent=shared?'编辑此节':'改稿';
    }
    const alternatives=revisionItems(selectedPaper||{}).filter(v=>v.id && v.id!==selectedRevision?.id);
    if (!alternatives.some(v=>v.id===baselineId)) baselineId=alternatives[0]?.id || null;
    baseline.replaceChildren(...alternatives.map(v=>{
      const option=make('option',v.label || '已登记稿件');
      option.value=v.id;
      return option;
    }));
    baseline.value=baselineId||'';
    syncTimeline();
    article.hidden=!authoring && mode==='compare';
    compare.hidden=authoring || mode!=='compare';
    revisionStatus.hidden=authoring || mode!=='revision' || !revisionStatus.childElementCount;
    layout.classList.toggle('with-authoring',authoring);
    root.toggleAttribute('data-paper-authoring',editSurface);
    root.toggleAttribute('data-paper-inline-editing',Boolean(working));
    root.dataset.localPaperView=working?.view || (authoring?authorView:'');
    showPurpose();
  }

  function context(locationState=readingPosition) {
    if (!selectedPaper || !verifiedManuscript) return null;
    const selectedBase = revisionItems(selectedPaper).find(v=>v.id===baselineId);
    const viewed=viewedPairs.get(selectedPaper.paper_id+':'+selectedRevision.id);
    const comparison=viewed && (mode==='read' || viewed.baselineRevisionId===selectedBase?.id)?viewed:null;
    const block = readingChapters.find(node=>node.dataset.paperPath===locationState?.path);
    const sourceUrl = verifiedManuscript.url;
    const sourcePath = safeLink(sourceUrl)?.pathname.match(/\/blob\/[a-f0-9]{40}\/(paper\/drafts\/[^?#]+\.md)$/)?.[1];
    return {
      paperId:selectedPaper.paper_id, revisionId:selectedRevision.id, sourceKind:selectedPaper.source_kind,
      revisionSha:verifiedManuscript.revision || selectedRevision.revision,
      planPaperRevision:verifiedManuscript.planPaperRevision || verifiedManuscript.revision || selectedRevision.revision,
      sourceUrl, sourcePath, headingId:block?.id||null, heading:locationState?.section||'',
      sectionPath:block?JSON.parse(block.dataset.paperPath):[],
      excerpt:locationState?.excerpt||'', mode:authoring||working?'authoring':mode, current:Boolean(selectedRevision.current),
      manuscript:verifiedManuscript.text, content:article,
      sourceExcerpt, renderedExcerpts,
      manuscriptSha256:verifiedManuscript.manuscript_sha256,
      planManuscriptSha256:verifiedManuscript.planManuscriptSha256 || verifiedManuscript.manuscript_sha256,
      revisionLabel:selectedRevision.label||'已登记稿件',
      knownRevisions:(selectedPaper.revisions || revisionItems(selectedPaper)).map(v=>({id:v.id,revision:v.revision})),
      comparison,
    };
  }

  function openSharedSection(focus,locationState=position()) {
    const reader=context(locationState);
    if (!reader) return;
    document.dispatchEvent(new CustomEvent('paper:open-shared',{
      detail:{paperId:reader.paperId,path:reader.sectionPath,focus},
    }));
  }

  // Nothing is fetched or dispatched merely by viewing a manuscript. The plan
  // surface has its own retryable asset loader so a plan outage does not break reading.
  const planTrigger=byId('paper-plan-toggle'), planDialog=byId('paper-plan-dialog');
  const planFeedback=byId('paper-plan-feedback');
  let planEpoch=0, planAsset=null, planStyle=null, planReaderScope='';
  function loadPlanScript(){
    if (window.PaperPlanReview) return Promise.resolve();
    if (planAsset) return planAsset;
    planAsset=new Promise((resolve,reject)=>{
      const script=document.createElement('script'); script.src='/paper_plan_review.js?ui=5';
      script.onload=()=>{if (window.PaperPlanReview) resolve(); else {script.remove();planAsset=null;reject(new Error('plan module unavailable'));}};
      script.onerror=()=>{script.remove();planAsset=null;reject(new Error('plan module unavailable'));};
      document.head.append(script);
    }); return planAsset;
  }
  function ensurePlanStyle(){
    if (planStyle) return;
    planStyle=document.createElement('link');planStyle.rel='stylesheet';planStyle.href='/paper_plan_review.css?ui=5';
    planStyle.onerror=()=>{planStyle?.remove();planStyle=null;};
    document.head.append(planStyle);
  }
  function planIdentity(ctx){
    return ctx ? {paper_revision:ctx.planPaperRevision || ctx.revisionSha,
      manuscript_sha256:ctx.planManuscriptSha256 || ctx.manuscriptSha256} : null;
  }
  function syncPlan(ctx){
    const identity=planIdentity(ctx);
    planTrigger.disabled=!ctx?.current || !identity?.manuscript_sha256;
    planTrigger.title=ctx && !ctx.current?'历史稿只读；切到当前稿查看关联计划。':'';
    const scope=ctx ? JSON.stringify([ctx.paperId,ctx.revisionId,identity.paper_revision,identity.manuscript_sha256]) : '';
    if (planReaderScope!==scope || planTrigger.disabled) {
      planReaderScope=scope;
      ++planEpoch; window.PaperPlanReview?.clear(); planFeedback.hidden=true;
      if (planDialog.open) planDialog.close();
    }
  }
  async function openPlan(){
    const ctx=window.paperReaderContext(), identity=planIdentity(ctx), ticket=++planEpoch;
    if (!ctx?.current || planTrigger.disabled || !paneVisible()) return;
    if (!planDialog.open) planDialog.showModal();
    planFeedback.hidden=false;planFeedback.textContent='正在打开这版稿件的计划…';
    ensurePlanStyle();
    const fresh=()=>{const now=window.paperReaderContext(), next=planIdentity(now);return ticket===planEpoch && planDialog.open && now?.current && now.paperId===ctx.paperId &&
      now.revisionId===ctx.revisionId && next?.paper_revision===identity.paper_revision && next?.manuscript_sha256===identity.manuscript_sha256;};
    try {
      await loadPlanScript(); if (!fresh()) return;
      planFeedback.hidden=true;
      window.PaperPlanReview.setChapter({claimText:Object.fromEntries(sectionClaimNodes)});
      await window.PaperPlanReview.open({paper_id:ctx.paperId,revision_id:ctx.revisionId,
        paper_revision:identity.paper_revision,manuscript_sha256:identity.manuscript_sha256});
    } catch (_) {
      if (!fresh()) return;
      const retry=make('button','重试'); retry.type='button';retry.onclick=openPlan;
      planFeedback.hidden=false;planFeedback.replaceChildren('暂时打不开研究计划。 ',retry);
    }
  }
  planTrigger.onclick=openPlan;
  byId('paper-plan-close').onclick=()=>planDialog.close();
  planDialog.addEventListener('close',()=>{
    if (planDialog.open) return;
    ++planEpoch; window.PaperPlanReview?.clear(); planFeedback.hidden=true;
  });
  function jumpPlanClaim(event){
    const r=event.detail||{}, ctx=window.paperReaderContext(), identity=planIdentity(ctx);
    if (!planDialog.open || !ctx?.current || ctx.paperId!==r.paper_id || ctx.revisionId!==r.revision_id ||
        identity?.paper_revision!==r.paper_revision || identity?.manuscript_sha256!==r.manuscript_sha256 ||
        typeof r.claim_id!=='string' || !/^[A-Za-z0-9_-]{1,128}$/.test(r.claim_id)) return;
    const match=[...article.querySelectorAll('details[data-claim]')].filter(node=>node.dataset.claim===r.claim_id);
    if (match.length!==1) {
      planFeedback.hidden=false;planFeedback.textContent='这项主张在当前稿中没有唯一的原文位置。';return;
    }
    planDialog.close();
    if (!wide.matches) window.PaperReviewNotes?.close(false);
    if (mode!=='read') void setMode('read');
    updateRoute(next=>{next.hash='paper-claim-'+r.claim_id;});focusClaimFromHash();
    match[0].querySelector('summary')?.focus({preventScroll:true});
  }
  window.addEventListener('paper:plan-claim',jumpPlanClaim);
  function notifyContext() {
    syncPlan(context());
    void refreshLog();
    document.dispatchEvent(new CustomEvent('paper:context',{detail:context()}));
    syncReviewPresence();
  }

  function position() {
    if (working?.saved) return working.saved;
    if (pinnedSection) return pinnedSection;
    if (!paneVisible() || authoring || layout.hidden || !readingChapters.length) return readingPosition;
    const threshold=(headerNode?.getBoundingClientRect().bottom||0)+45;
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
    const blocks=[...article.querySelectorAll('[data-paper-block], [data-revision-item]')];
    let aligned=0;
    for (const row of result.rows||[]) {
      if (!['changed','added','ambiguous'].includes(row.state) || !row.after || row.partial_excerpt) continue;
      const path=sectionKey(row.section_path,row.section);
      const matches=blocks.filter(node=>!node.querySelector('[data-revision-item]') && node.dataset.paperPath===path &&
        norm(node.dataset.paperSource)===norm(row.after));
      // Only the target is located. Do not claim that a candidate source is aligned.
      if (matches.length!==1) continue;
      const node=matches[0];
      node.classList.add('revision-mark'); node.dataset.revisionState=row.state; aligned++;
      if (row.before) {
        const note=make('details',null,'revision-note revision-old');
        const copy=make('p'); copy.append(make('del',row.before));
        note.append(make('summary',row.state==='ambiguous'?'改写 · 查看基准版候选段落（对应关系待核对）':'修改 · 查看基准版原句'),copy);
        if (node.matches('li')) node.append(note); else node.after(note);
      } else {
        const badge=make('div',row.state==='added'?'新增':'变动 · 对应关系待核对','revision-note');
        if (node.matches('li')) node.append(badge); else node.after(badge);
      }
    }
    revisionStatus.hidden=authoring;
    revisionStatus.replaceChildren(make('span',aligned?
      '已标出 '+aligned+' 处能定位到正文的修订。删除及无法准确定位的段落请看「两版对照」。'
      :'没有能准确定位到本稿正文的修订标记。可在「两版对照」核查两稿内容。'));
    const link=make('button','打开并排对照');
    link.type='button'; link.onclick=()=>void setMode('compare');
    if (aligned) {
      const jump=make('button','下一处修订'); jump.type='button';
      let index=0;
      jump.onclick=()=>{const marks=article.querySelectorAll('.revision-mark');
        marks[index++ % marks.length]?.scrollIntoView({block:'center'});};
      revisionStatus.append('　',jump);
    }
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
    if (!leaveDirect()) return;
    author?.close({focus:false});
    if (!['read','revision','compare'].includes(next) || next===mode || !selectedPaper ||
        next!=='read' && revisionItems(selectedPaper).filter(v=>v.id).length<2) return;
    ++historySeq; historyHint.textContent='';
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

  // Editorial marginalia for this verified manuscript only. The exact source
  // identity is checked before matching unique prefixes; ordinal positions are
  // never used for identity, and these strings are not part of manuscript export.
  const purposeRows = [
    ["移动双臂机器人的底盘、躯干和双臂可形成不同构型以", "概述研究问题与方法。"],
    ["A mobile bimanual robot ", "用英文概述研究。"],
    ["开门取物、搬运和装配等连续操作要求机器人在移动过", "交代移动双臂的研究背景。"],
    ["以拉开柜门为例，机器人既可以在较远处伸臂握住把手", "用开门说明构型影响余量。"],
    ["在动作生成阶段，策略可以显式表示末端位姿未能确定", "回顾生成与执行两类方法。"],
    ["然而，仅在动作表示中保留冗余，并不能保证训练时的", "指出手位与构型耦合的难点。"],
    ["为此，本文提出 PACE（暂用名），将运动学任务", "引出本文的 PACE 方法。"],
    ["我们在 [两台] 移动双臂机器人上开展 [N] ", "预留实机验证结果。"],
    ["本文的主要贡献如下：", "引出本文的贡献。"],
    ["1. 建立全身动作块到双手轨迹的运动学映射，刻画", "归纳本文的主要贡献。"],
    ["**冗余表示与操作策略。** 冗余感知动作空间在", "回顾冗余动作表示。"],
    ["**运动学任务优先级。** 冗余控制以主任务雅可", "回顾运动学任务优先级。"],
    ["**多目标梯度更新。** 通用梯度冲突方法 PC", "区分本文与通用梯度投影。"],
    ["给定图像、语言指令和当前本体状态 $q_0$，具", "说明动作如何解码成构型。"],
    ["以世界坐标系中的双手位置 $p(q)=[p_L(", "定义整段双手位置。"],
    ["若 $z_i$ 为第 $i$ 帧的有效动作坐标，", "解释前后动作的耦合。"],
    ["设 $A^*$ 为归一化的专家动作块，$\\eps", "定义基线流匹配目标。"],
    ["在同一物理动作语义下分别解码 $\\widehat", "定义双手位置误差。"],
    ["分母中的因子 $2$ 使两手等权。基准学习目标 ", "界定位置监督的范围。"],
    ["设独立驱动速度为 $u$，驱动映射 $\\dot ", "设定驱动速度边界。"],
    ["给定示教双手速度 $v^*$，定义达到该速度所需", "定义方向速度占用。"],
    ["$u$ 可正可负。若方向可达且 $v^*\\ne0", "解释速度占用指标。"],
    ["在有效窗口集合 $\\mathcal D$ 上，用", "用未来动作评价当前构型。"],
    ["速度参考由同一示教的连续实测本体状态经 FK 差", "交代示教速度的来源。"],
    ["在基准目标 $L_0$ 外加入 $\\lambda", "引出保手位的构型更新。"],
    ["**命题 1（局部位置保持与速度代价下降）。**", "陈述局部一阶结论。"],
    ["**证明。** 由于 $\\Pi$ 是到 $\\ke", "证明手位保持与代价下降。"],
    ["这一结果分离了“移动双手”和“改变构型”两种更新", "区分保持手位和纠偏。"],
    ["即使 $Bd_v=0$，更新仍可能越过一条关节边", "把关节边界纳入更新。"],
    ["在合法的线性化起点，零方向可行；比较 $d^*$", "说明如何检查有限步更新。"],
    ["令 $s=\\Pi g_v$，采用受限问题时令 $", "说明如何接入网络训练。"],
    ["代理项定义的是回传向量，其值不应解释为速度代价。", "区分输出与参数更新。"],
    ["既有加权策略在 BEHAVIOR-1K [11]", "说明旧实验只提供动机。"],
    ["构型能力与闭环操作准确性是不同的证据层次。本文证", "界定闭环验证范围。"],
    ["移动双臂的全身冗余使当前定位与后续运动能力可以在", "总结方法和适用边界。"]
  ];
  function purposeNotes(manuscript) {
    if (manuscript.manuscript_sha256!=="2dd7872a42240dbc9205d39b45c7ecd5e9d978d7e2481cf31ca3729fc7a08038" ||
        manuscript.revision!=="f70398876c9aa55a1573a55e3a9f78f87cda7a83") return ()=>null;
    const blocks=manuscriptBlocks(manuscript.text).filter(b=>b.kind==='paragraph'||b.kind==='list');
    const exact=new Map();
    for (const [prefix,sentence] of purposeRows) {
      const matches=blocks.filter(b=>b.raw.startsWith(prefix));
      if (matches.length===1) exact.set(matches[0].raw,sentence);
    }
    return raw=>exact.get(raw)||null;
  }

  function renderDraft(paper, revision, manuscript, saved) {
    if (working) {
      directFinish();
      const frozen=working.frozen; working=null;
      article.replaceChildren(frozen);
    }
    const previous=verifiedManuscript?.revision===manuscript.revision &&
        verifiedManuscript?.manuscript_sha256===manuscript.manuscript_sha256 && activePara
      ? [activePara.path,activePara.node.dataset.paperSource] : null;
    verifiedManuscript=manuscript;
    renderMath=window.paperMath?.createRenderer?.() || null;
    const blocks = manuscriptBlocks(manuscript.text);
    const top = blocks.find(b=>b.kind==='heading' && b.level===1);
    const other = blocks.filter(b=>b.kind==='heading' && b.level===1)[1];
    title.textContent = top?.raw || paper.title;
    subtitle.textContent = other?.raw || '';
    subtitle.hidden = !other;
    const group=updateVersionPicker(paper,revision);
    byId('paper-kicker').textContent = group.entries.length>1
      ? (revision.current ? group.id : group.id+' · 历史只读 · '+shortRevision(revision,group))
      : revision.label || manuscript.label || paper.title;
    changeBox.querySelector('summary').textContent=revision.current?'最近改动':'本次改动';
    changeBox.open = false;
    changeBox.hidden = true;
    byId('paper-change-summary').textContent = '';
    const base = safeLink(manuscript.url);
    original.hidden = !base;
    if (base) original.href = base.href;

    observer?.disconnect();
    unmountRail(); activeDisclosure=null;
    tocList.replaceChildren();
    if (authorSlot.parentElement===article) article.before(authorSlot);
    article.replaceChildren();
    paraNodes=[]; activePara=null; focusedWhere=null; sectionClaimNodes=[]; editingPurposeKey=null;
    const lookup=purposeNotes(manuscript);
    const mobile = matchMedia('(max-width:730px)');
    const mapping = anchors(blocks, paper, revision);
    const chapters = [], ancestry=[];
    let currentHeading=null, blockNumber=0;
    for (const block of blocks) {
      if (block===top || block===other) continue;
      const inIntroduction=block.section==='I. 引言';
      const introductionPicture=inIntroduction && block.kind==='paragraph' ? introductionFigure(block.raw) : null;
      const node=introductionPicture?.figure || contentNode(block,base?.href);
      markFillIns(node,inIntroduction);
      if (block.kind==='heading') {
        node.id='chapter-'+(chapters.length+1); node.tabIndex=-1;
        while (ancestry.length && ancestry.at(-1).level>=block.level) ancestry.pop();
        ancestry.push(block);
        node.dataset.paperSection=block.raw;
        node.dataset.paperPath=JSON.stringify(ancestry.map(v=>v.raw));
        currentHeading=node;
        node.title='定位本节';
        node.addEventListener('click',()=>{
          const saved={section:node.dataset.paperSection,path:node.dataset.paperPath,id:node.id};
          if (authoring) { placeAtSection(saved); return; }
          readingPosition=pinnedSection=saved;
          activeChapter(node.id); notifyContext();
          node.scrollIntoView({block:'start'});
          updateRoute(next=>{next.hash=node.id;});
        });
        chapters.push(node);
        const li = make('li',null,block.level>2?'toc-sub':null);
        const a = make('a',block.raw); a.href='#'+node.id;
        a.onclick = event => {
          event.preventDefault();
          if (mobile.matches) tocToggle.setAttribute('aria-expanded','false');
          const saved={section:node.dataset.paperSection,path:node.dataset.paperPath,id:node.id};
          if (directChapter(saved)) return;
          if (authoring) { placeAtSection(saved); return; }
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
        // A figure's caption paragraph keeps the same source block identity so
        // selection, comments, document navigation and source matching still work.
        const anchor=introductionPicture?.paragraph || node;
        anchor.id='paper-block-'+(++blockNumber);
        anchor.dataset.paperBlock='1';
        anchor.dataset.paperSource=block.raw;
        anchor.dataset.paperHeadingId=currentHeading?.id||'';
        anchor.dataset.paperSection=currentHeading?.dataset.paperSection||top?.raw||'';
        anchor.dataset.paperPath=currentHeading?.dataset.paperPath||JSON.stringify(top?[top.raw]:[]);
        if (block.kind==='paragraph' && !introductionPicture && !/^!\[/.test(block.raw) &&
            !/参考文献|^References$/i.test(currentHeading?.dataset.paperSection||'')) {
          paraNodes.push({node:anchor,path:anchor.dataset.paperPath,purpose:lookup(block.raw)});
        }
        const blockPurpose=lookup(block.raw);
        const legacyList=block.kind==='list' && paper.source_kind!=='local_draft' && Boolean(blockPurpose);
        if (block.kind==='list') {
          if (legacyList) paraNodes.push({node:anchor,path:anchor.dataset.paperPath,purpose:blockPurpose});
          for (const item of node.querySelectorAll('[data-revision-item]')) {
            item.dataset.paperPath=anchor.dataset.paperPath;
          }
        }
        const noteTargets=block.kind==='list' ? node.querySelectorAll('.paper-list-item-text') :
          block.kind==='quote' ? node.querySelectorAll(':scope > p') : [];
        for (const [index,target] of [...noteTargets].entries()) {
          target.id=anchor.id+'-item-'+(index+1);
          target.dataset.paperNoteText='';
          target.dataset.paperSection=anchor.dataset.paperSection;
          target.dataset.paperHeadingId=anchor.dataset.paperHeadingId;
          target.dataset.paperPath=anchor.dataset.paperPath;
          const source=target.closest('[data-revision-item]')?.dataset.paperSource||
            inlineSources.get(target)?.source||target.textContent;
          target.dataset.paperSource=source;
          if (!legacyList && !/参考文献|^References$/i.test(target.dataset.paperSection)) {
            paraNodes.push({node:target,path:target.dataset.paperPath,purpose:lookup(source)||blockPurpose});
          }
        }
      }
      article.append(node);
      for (const exp of mapping.get(block)?.values() || []) {
        article.append(evidenceDisclosure(paper, revision, exp));
        const source=exp.anchors?.find(a=>a.quote && norm(block.raw).includes(norm(a.quote)))?.quote || block.raw;
        sectionClaimNodes.push([exp.claim_id,
          source.length>145 ? source.slice(0,144)+'…' : source]);
      }
    }
    // Count prose in the source, independent of comments, math rendering and revision mode.
    const counts=new Map(), stack=[];
    for (const b of blocks) {
      if (b.kind==='heading') {
        while (stack.length && stack.at(-1).level>=b.level) stack.pop();
        stack.push(b); counts.set(b, [0,0]); continue;
      }
      if (!['paragraph','list','quote'].includes(b.kind) || b.raw.startsWith('![')) continue;
      const prose=b.raw.replace(/\$[^$\n]*\$/g,' ').replace(/\[([^\]]+)\]\([^)]+\)/g,'$1')
        .replace(/\[[\d,\s–-]+\]/g,' ').replace(/^\s*\d+[.)]\s+/gm,'');
      const zh=(prose.match(/\p{Script=Han}/gu)||[]).length;
      const en=(prose.match(/[A-Za-z]+(?:[-'’][A-Za-z]+)*/g)||[]).length;
      for (const h of stack) { const pair=counts.get(h); pair[0]+=zh; pair[1]+=en; }
    }
    const labels=[...counts].filter(([h])=>h!==top && h!==other);
    Array.from(tocList.querySelectorAll('a')).forEach((a,i)=>{
      const [heading,[zh,en]]=labels[i];
      if (/参考文献|^References$/i.test(heading.raw) || !(zh+en)) return;
      const counter=make('small','  '+[zh&&zh+' 字',en&&en+' 词'].filter(Boolean).join(' · '),'paper-section-count');
      counter.title='正文汉字数 · 英文词数，含下级小节及文字占位，不含标题、独立公式、表格、图片和引用编号';
      counter.style.opacity='0.78'; a.append(counter);
    });
    readingChapters=chapters;
    if (previous) {
      const matches=paraNodes.filter(row=>row.path===previous[0] && row.node.dataset.paperSource===previous[1]);
      if (matches.length===1) focusParagraph(matches[0]);
    }
    showPurpose();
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

  async function readSharedManuscript(paperId) {
    const path=paperId?'/api/paper-manuscripts/content?'+new URLSearchParams({paper_id:paperId}):'/api/paper-manuscripts';
    const response=await fetch(path,{cache:'no-store'});
    if(!response.ok) throw new Error('Shared manuscript unavailable');
    return response.json();
  }

  async function openDraft(paper, revision, resetHash=false, fromRoute=false, prepared=null) {
    ++historySeq; historyHint.textContent='';
    const saved=resetHash || fromRoute ? null : (prepared?.saved || position());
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
    historyButton.disabled=true;
    updateVersionPicker(paper,revision);
    if (!prepared) { layout.hidden=true; setStatus('正在打开稿件…'); }
    original.hidden=true; changeBox.open=false;
    const params={draft:paper.paper_id};
    if (revision.id) params.revision=revision.id;
    try {
      const shared=paper.source_kind==='local_draft';
      const draft=shared?await readSharedManuscript(paper.paper_id):null;
      const manuscript=shared?{...draft,revision:draft.manuscript_sha256,
        manuscript_sha256:draft.working_sha256,planPaperRevision:draft.paper_revision,
        planManuscriptSha256:draft.manuscript_sha256}:prepared?.doc || (await get(params)).manuscript;
      if (seq!==generation) return;
      const invalidShared=shared && (draft.source_kind!=='local_draft' ||
        draft.paper_id!==paper.paper_id || draft.revision_id!==revision.id ||
        draft.manuscript_sha256!==revision.revision || typeof draft.text!=='string' ||
        !/^[a-f0-9]{64}$/.test(draft.working_sha256||''));
      if (invalidShared || (!shared && (manuscript?.state!=='verified_snapshot' || typeof manuscript.text!=='string' ||
          (revision.id && manuscript.revision_id!==revision.id) || manuscript.revision!==revision.revision ||
          !/^[a-f0-9]{64}$/.test(manuscript.manuscript_sha256||'') ||
          (revision.current && paper.manuscript?.manuscript_sha256 &&
            paper.manuscript.manuscript_sha256!==manuscript.manuscript_sha256)))) {
        setStatus('该稿件在工作台暂不可读。',()=>openDraft(paper,revision));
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
        const latest=revision.current && manuscriptGroups(paper).some(g=>g.head===revision && g.entries.length>1);
        if (revision.id && !latest) next.searchParams.set('revision',revision.id);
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
    void openDraft(paper,selected,resetHash,fromRoute);
  }

  async function start() {
    try {
      const [data, shared]=await Promise.all([get({view:'reader'}),
        readSharedManuscript().catch(()=>null),readTrash()]);
      const drafts=(shared?.papers||[]).filter(p=>p.source_kind==='local_draft');
      const frozen=data.papers||[];
      papers=[...drafts.map(p=>({...p,revisions:[{
        id:p.manuscript.revision_id,version_id:p.version_id,current:true,
        label:'共享工作稿',revision:p.manuscript.manuscript_sha256,
      }]})),...frozen.filter(p=>!drafts.some(d=>d.paper_id===p.paper_id))];
      if (!papers.length) {
        controls.hidden=true; layout.hidden=true; original.hidden=true;
        byId('paper-review-bar').hidden=true;
        setStatus(shared?'当前暂无已登记论文稿件。':'暂时读不到共享工作稿目录。',shared?null:start);
        return;
      }
      selectPaper.replaceChildren(...papers.map(p=>{
        const el=make('option',p.title); el.value=p.paper_id; return el;
      }));
      selectPaper.disabled=papers.length<2;
      controls.hidden=false;
      readLocation();
    } catch (_) { setStatus('暂时读不到稿件目录。',start); }
  }

  function dismissPaperDialogs() {
    closeHistory();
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
      const removed=paper?.revisions?.some(v=>v.id===revId && isDeleted(paper,v));
      setStatus(removed?'此修订已移入回收站。打开当前稿后，可在右栏「修改日志」的全稿修订管理中恢复。':paper?'链接中的冻结版本未登记。':'链接中的论文未登记。',()=>{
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

  for (const button of modeButtons) button.onclick=()=>{
    if (button.dataset.readerMode==='revision') startDirect('diff');
    else void setMode('read');
  };
  baseline.onchange=()=>{
    ++historySeq; historyHint.textContent='';
    const saved=position(); baselineId=baseline.value; lastComparison=null; syncTimeline();
    updateRoute(writeView); notifyContext();
    if (mode!=='read') void requestComparison(saved);
  };
  onlyChanges.onchange=onCompareFilter; onlyNumeric.onchange=onCompareFilter;
  window.paperReaderContext=()=>paneVisible()?context(position()):null;
  author=window.paperAuthoring?.mount({
    slot:byId('paper-authoring'),trigger:sourceButton,
    getContext:window.paperReaderContext,compareLines:lineDifferences,
    onInlineStatus:result=>{if (working && result.scope===working.scope && result.message && !working.active?.invalid) localStatus(result.message);},
    onReviewDraft:window.paperReviewCandidate ? value=>candidateReview?.openDraft(value) : undefined,
    renderMarkdown:(target,source,sourceUrl)=>target.replaceChildren(
      ...manuscriptBlocks(source).map(block=>contentNode(block,safeLink(sourceUrl)?.href))),
    onScope:info=>{
      authorScope=info;
      if (authoring) putAuthorSlot(info);
    },
    onView:view=>{
      authorView=view;
      if (authoring) syncModeControls();
    },
    onToggle:open=>{
      const saved=authorReturn||readingPosition;
      authoring=Boolean(open);
      if (open) {
        closeRail(false);
        if (!wide.matches) window.PaperReviewNotes?.close(false);
        putAuthorSlot(authorScope || author?.currentSection());
      } else {
        putAuthorSlot(null);
        authorView='edit'; authorReturn=null;
      }
      syncModeControls();
      notifyContext();
      if (!open && paneVisible()) restorePosition(saved,true);
    }
  });
  authorTrigger.onclick=()=>selectedPaper?.source_kind==='local_draft'?openSharedSection('edit'):startDirect('edit');
  let refreshSharedOnClose=false;
  document.addEventListener('paper:shared-manuscript-updated',event=>{
    if (selectedPaper?.source_kind==='local_draft' && event.detail?.paper_id===selectedPaper.paper_id) {
      if (byId('paper-shared-dialog').open) refreshSharedOnClose=true;
      else if (paneVisible()) void openDraft(selectedPaper,selectedRevision);
    }
  });
  byId('paper-shared-dialog')?.addEventListener('close',()=>{
    if (!refreshSharedOnClose) return;
    refreshSharedOnClose=false;
    if (paneVisible() && selectedPaper?.source_kind==='local_draft') void openDraft(selectedPaper,selectedRevision);
  });
  sourceButton.onclick=()=>{if (leaveDirect()) void openLocalMode('edit');};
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
    if (working || authoring || mode!=='read') void setMode('read');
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
    if (!wide.matches) { unmountRail(); window.PaperReviewNotes?.close(false); }
    else if (activeDisclosure?.detail.open) openRail(activeDisclosure);
    else syncReviewPresence();
  });
  document.addEventListener('keydown',event=>{
    if (paneVisible() && event.key==='Escape' && railOwner && !document.querySelector('dialog[open]')) { event.preventDefault(); closeRail(true); }
  });
  function releasePinned(event) {
    if (paneVisible() && !authoring && !event.target.closest?.('.reader-evidence-rail,dialog,select,input,textarea')) {
      pinnedSection=null;
    }
  }
  document.addEventListener('wheel',releasePinned,{passive:true});
  document.addEventListener('touchmove',releasePinned,{passive:true});
  document.addEventListener('keydown',event=>{
    if (['PageUp','PageDown','Home','End','ArrowUp','ArrowDown'].includes(event.key) &&
        !event.target.closest?.('button,[role=tab],a,summary')) releasePinned(event);
  });
  tocToggle.onclick=()=>tocToggle.setAttribute('aria-expanded',String(tocToggle.getAttribute('aria-expanded')!=='true'));
  // Previously shared option links may still contain private text. Retire them
  // without reading, importing or clearing any saved browser data.
  function stripRetiredIntroFragment() {
    const prefix='#intro-pack=';
    if(!onPaperRoute() || !location.hash.startsWith(prefix))return;
    const loc=new URL(location.href);loc.hash='';
    let state=history.state;
    if(typeof state?.workbenchPaper==='string'){
      try{
        const saved=new URL(state.workbenchPaper,location.origin);
        if(saved.origin===location.origin && saved.hash.startsWith(prefix)){
          saved.hash='';state={...state,workbenchPaper:saved.pathname+saved.search};
        }
      }catch(_){/* unrelated navigation state */}
    }
    history.replaceState(state,'',loc);
    if(embedded)window.dispatchEvent(new Event('workbench:paper-routechange'));
  }
  window.addEventListener('hashchange',stripRetiredIntroFragment,{capture:true});
  stripRetiredIntroFragment();
  void start();
})();
