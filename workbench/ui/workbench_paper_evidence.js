/* On-demand, read-only evidence reference inside an exact evaluation inspector. */
(() => {
  'use strict';
  const INDEX = '/api/workbench/paper-evidence-link';
  const TOKEN = /^[A-Za-z0-9_-]{1,128}$/;
  const SHA = /^[0-9a-f]{64}$/;
  const SCHEMA = 'workbench-paper-evidence-link-v1';
  const states = new Set(['paper_linked','reference_ready','ineligible','unavailable','registry_conflict','archived']);
  const hosts = new WeakMap();
  const open = new Map();

  function element(tag, value, className) {
    const item = document.createElement(tag);
    if (value !== undefined) item.textContent = value;
    if (className) item.className = className;
    return item;
  }

  function action(text, name) {
    const node = element('button', text, 'paper-bridge-action');
    node.type = 'button';
    node.setAttribute('data-paper-evidence-' + name, '');
    return node;
  }

  function sameSite(value) {
    if (typeof value !== 'string' || value[0] !== '/' || value[1] === '/') return null;
    try {
      const url = new URL(value, window.location.origin);
      return url.origin === window.location.origin ? url : null;
    } catch (_) { return null; }
  }

  function validateReference(reference, expectedId) {
    const result = reference?.measurement;
    const dest = sameSite(reference?.url);
    if (reference?.evaluation_id !== expectedId || !TOKEN.test(reference?.run_id || '') ||
        !SHA.test(reference?.checkpoint_sha256 || '') ||
        !Number.isSafeInteger(result?.successes) || !Number.isSafeInteger(result?.effective_n) ||
        !Number.isSafeInteger(result?.planned_n) || result.effective_n <= 0 ||
        result.effective_n !== result.planned_n || result.successes < 0 || result.successes > result.effective_n ||
        typeof reference.label !== 'string' || typeof reference.markdown !== 'string' ||
        !reference.markdown.length || reference.markdown.length > 16000 ||
        dest?.pathname !== '/workbench' || dest.searchParams.get('benchmark') !== 'b1k2026' ||
        dest.searchParams.has('section')) return null;
    try {
      const id = JSON.parse(dest.searchParams.get('node'));
      if (!Array.isArray(id) || id.length!==3 || id[0]!=='eval' || id[1]!=='b1k2026' || id[2]!==expectedId) return null;
    } catch (_) { return null; }
    // The verified relative route is made portable before a user copies it into
    // GitHub Markdown or exports it. Never trust a payload-provided host.
    const expectedLink = '(' + reference.url + ')';
    if (!reference.markdown.includes(expectedLink)) return null;
    return {...reference,markdown:reference.markdown.replace(expectedLink,'(' + dest.href + ')')};
  }

  function paperLink(row) {
    const dest = sameSite(row?.url);
    if (!dest || dest.pathname !== '/workbench' || dest.searchParams.get('section') !== 'paper' ||
        !TOKEN.test(row?.paper_id || '') || dest.searchParams.get('paper') !== row.paper_id ||
        !TOKEN.test(row?.revision_id || '') || dest.searchParams.get('revision') !== row.revision_id ||
        !TOKEN.test(row?.claim_id || '') || (dest.hash && dest.hash !== '#paper-claim-' + row.claim_id) ||
        typeof row.title !== 'string' || typeof row.revision_label !== 'string') return null;
    const link = element('a', row.title + ' · ' + row.revision_label + ' · ' + row.claim_id);
    link.href = dest.pathname + dest.search + dest.hash;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.setAttribute('data-paper-evidence-paper-link', '');
    return link;
  }

  function download(reference) {
    const file = URL.createObjectURL(new Blob([reference.markdown], {type:'text/markdown;charset=utf-8'}));
    const link = element('a');
    link.href = file;
    link.download = 'eval-' + reference.evaluation_id + '-论文引用.md';
    document.body.append(link);
    try { link.click(); }
    finally { link.remove(); setTimeout(() => URL.revokeObjectURL(file), 15000); }
  }

  function paint(content, payload, evaluationId) {
    if (payload?.schema !== SCHEMA || !states.has(payload.state) ||
        typeof payload.message !== 'string' || !Array.isArray(payload.links)) throw new Error('bad response');
    content.replaceChildren(element('p', payload.message, 'paper-bridge-note'));
    if (['paper_linked','registry_conflict','archived'].includes(payload.state)) {
      const list = element('ul', undefined, 'paper-bridge-links');
      for (const row of payload.links.slice(0, 30)) {
        const anchor = paperLink(row);
        if (!anchor) continue;
        const li = element('li');
        li.append(anchor);
        if (typeof row.question === 'string') li.append(element('span', row.question));
        list.append(li);
      }
      if (list.childElementCount) content.append(list);
    }
    if (!['paper_linked','reference_ready'].includes(payload.state)) return;
    const reference = validateReference(payload.reference, evaluationId);
    if (!reference) throw new Error('inexact reference');
    content.append(element('p', reference.label, 'paper-bridge-score'));
    if (reference.budget_steps == null) {
      content.append(element('p','此引用未核实步数上限，不能用它确认两组预算相同。','paper-bridge-note'));
    }
    const actions = element('div', undefined, 'paper-bridge-actions');
    const copy = action('复制引用', 'copy');
    const save = action('下载 Markdown', 'download');
    const status = element('p', undefined, 'paper-bridge-note');
    status.setAttribute('role', 'status');
    const manual = element('textarea', undefined, 'paper-bridge-manual');
    manual.setAttribute('aria-label', '论文实验引用 Markdown');
    manual.value = reference.markdown;
    manual.readOnly = true;
    manual.hidden = true;
    copy.onclick = async () => {
      try {
        await navigator.clipboard.writeText(reference.markdown);
        status.textContent = '已复制引用；未关联论文。';
      } catch (_) {
        manual.hidden = false;
        manual.focus();
        manual.select();
        status.textContent = '浏览器未允许写入剪贴板，请手动复制或下载。';
      }
    };
    save.onclick = () => download(reference);
    actions.append(copy, save);
    content.append(actions, status, manual);
  }

  function mount(host, {evaluationId} = {}) {
    if (!host || hosts.get(host)?.id === evaluationId) return;
    if (!TOKEN.test(evaluationId || '')) {
      hosts.delete(host);
      host.replaceChildren();
      return;
    }
    const state = {id:evaluationId, busy:false, shown:false};
    hosts.set(host,state);
    const block = element('details', undefined, 'paper-bridge');
    block.setAttribute('data-paper-evidence-lookup', '');
    const trigger = element('summary','论文证据');
    const content = element('div', undefined, 'paper-bridge-content');
    content.setAttribute('aria-live','polite');
    block.append(trigger, content);
    host.replaceChildren(block);
    async function load(force=false) {
      if (state.busy || (state.shown && !force) || !block.open || !block.isConnected) return;
      state.busy = true;
      content.replaceChildren(element('p', '正在核对原始评估与论文登记…', 'paper-bridge-note'));
      const owner = () => hosts.get(host) === state && host.isConnected && block.isConnected;
      try {
        const url = INDEX + '?' + new URLSearchParams({evaluation:evaluationId});
        const response = await fetch(url, {cache:'no-store', credentials:'same-origin',
                                           mode:'same-origin', redirect:'error'});
        if (!response.ok) throw new Error('unavailable');
        const payload = await response.json();
        if (!owner()) return;
        paint(content, payload, evaluationId);
        state.shown = true;
        const retry = action('重新核对','retry');
        retry.onclick = () => void load(true);
        if (['unavailable','registry_conflict','archived'].includes(payload.state)) content.append(retry);
      } catch (_) {
        if (!owner()) return;
        const retry = action('重试', 'retry');
        retry.onclick = () => void load(true);
        content.replaceChildren(element('p','暂时无法核对论文依据。','paper-bridge-note'),retry);
      } finally { state.busy = false; }
    }
    block.addEventListener('toggle', () => {
      open.delete(evaluationId);
      if (block.open) {
        open.set(evaluationId,true);
        if (open.size>32) open.delete(open.keys().next().value);
        void load();
      }
    });
    if (open.has(evaluationId)) block.open = true;
  }

  window.WorkbenchPaperEvidence = Object.freeze({mount});
})();
