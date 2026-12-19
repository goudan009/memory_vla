'use strict';

const assert = require('assert').strict;
const fs = require('fs');
const path = require('path');

const HTML_PATH = path.resolve(__dirname, '../workbench/ui/unified_workbench.html');
const html = fs.readFileSync(HTML_PATH, 'utf8');

// 1. Validate inline CSS/JS presence and script load order.
assert.ok(html.includes('<style id="wb-ux-helpers-css">'), 'missing inline UX CSS block');
assert.ok(html.includes('</style>'), 'unclosed style block');
const helperStart = html.indexOf('<script id="wb-ux-helpers-js">');
const helperEnd = html.indexOf('</script>', helperStart);
const uwScriptIdx = html.indexOf('<script src="/unified_workbench.js?ui=35"></script>');
assert.ok(helperStart > 0 && helperEnd > helperStart, 'missing inline UX JS block');
assert.ok(uwScriptIdx > helperEnd, 'UX helpers must load before unified_workbench.js');

const scriptBody = html.slice(helperStart + '<script id="wb-ux-helpers-js">'.length, helperEnd);
// Syntax check via Function constructor (compatible with Node 12+).
new Function(scriptBody);

function loadPureApi() {
  const mod = { exports: {} };
  const fn = new Function('module', 'exports', 'window', 'document', scriptBody);
  fn(mod, mod.exports, undefined, undefined);
  return mod.exports;
}

const api = loadPureApi();

// 2. splitAutoQueueNote parity with workbench/api/health_drift.py.
assert.deepEqual(api.splitAutoQueueNote('auto-97ab5b95002cebde5d67a990744892b4'), {
  queue_trace_id: 'auto-97ab5b95002cebde5d67a990744892b4',
  human_notes: null,
});
assert.deepEqual(api.splitAutoQueueNote('auto-97ab5b95 | 关门补测'), {
  queue_trace_id: 'auto-97ab5b95',
  human_notes: '关门补测',
});
assert.deepEqual(api.splitAutoQueueNote('auto-abcdef12; 复核种子 42'), {
  queue_trace_id: 'auto-abcdef12',
  human_notes: '复核种子 42',
});
assert.deepEqual(api.splitAutoQueueNote('auto-abcdef12 人工备注'), {
  queue_trace_id: 'auto-abcdef12',
  human_notes: '人工备注',
});
assert.deepEqual(api.splitAutoQueueNote('auto-1234 | 太短不拆分'), {
  queue_trace_id: null,
  human_notes: 'auto-1234 | 太短不拆分',
});
assert.deepEqual(api.splitAutoQueueNote('手动复核种子 42'), {
  queue_trace_id: null,
  human_notes: '手动复核种子 42',
});
assert.deepEqual(api.splitAutoQueueNote('   '), { queue_trace_id: null, human_notes: null });
assert.deepEqual(api.splitAutoQueueNote(null), { queue_trace_id: null, human_notes: null });

// 3. partitionEvaluationRecords parity.
const rawEvals = [
  { id: 'c247732528c6', evaluation_category: 'complete', notes: 'auto-13c7b75f8a0a38c07b601fa89b737fcc' },
  { id: 'c9b8a385e076', evaluation_category: 'no_valid_result', valid_episodes: null, notes: 'auto-b991fa154a8e45aea6b4a585070d59db | 相对导入失败' },
  { id: 'bad-row', notes: 'manual' },
  null,
  'ignored',
];
const partEval = api.partitionEvaluationRecords(rawEvals);
assert.equal(partEval.primary.length, 2);
assert.equal(partEval.no_valid_result.length, 1);
assert.equal(partEval.primary[0].queue_trace_id, 'auto-13c7b75f8a0a38c07b601fa89b737fcc');
assert.equal(partEval.primary[0].human_notes, null);
assert.equal(partEval.no_valid_result[0].queue_trace_id, 'auto-b991fa154a8e45aea6b4a585070d59db');
assert.equal(partEval.no_valid_result[0].human_notes, '相对导入失败');
assert.equal(Object.prototype.hasOwnProperty.call(rawEvals[0], 'queue_trace_id'), false, 'must not mutate input');

// 4. partitionInferenceRecords parity.
const partInf = api.partitionInferenceRecords([
  { id: '1', active: true, state: 'ready', lifecycle: 'temporary' },
  { id: '2', active: false, state: 'stopped', lifecycle: 'temporary' },
  { id: '3', active: false, state: 'STOPPED', lifecycle: 'TEMPORARY' },
  { id: '4', active: false, state: 'stopped', lifecycle: 'persistent' },
  { id: '5', active: true, state: 'stopped', lifecycle: 'temporary' },
  null,
]);
assert.equal(partInf.visible.length, 3);
assert.equal(partInf.folded_stopped_temp.length, 2);

// 5. extractFailureSummary & XSS escaping.
const realEval008Log = [
  '[env01/evaluator.log; exit=None]',
  '',
  'Traceback (most recent call last):',
  '  File "/nvme3/projects/memory_vla/benchmarks/b1k2026/evaluation/runner.py", line 487, in <module>',
  '    raise SystemExit(main())',
  '  File "/nvme3/projects/memory_vla/benchmarks/b1k2026/evaluation/runner.py", line 304, in main',
  '    from .full_scene_protocol import validate_paired_instance_seeds',
  '\u001b[31mImportError: attempted relative import with no known parent package\u001b[0m',
].join('\n');
assert.equal(
  api.extractFailureSummary(realEval008Log, null),
  'ImportError: attempted relative import with no known parent package'
);
assert.equal(
  api.extractFailureSummary('Traceback (most recent call last):\n  File "a.py", line 1\n  boom_line\n\n[env02]', null),
  'boom_line'
);
assert.equal(api.extractFailureSummary('RuntimeError: <img src=x onerror=alert(1)>', null), 'RuntimeError: <img src=x onerror=alert(1)>');
assert.equal(api.extractFailureSummary('', 'fallback reason'), 'fallback reason');
assert.equal(api.extractFailureSummary('', ''), null);
assert.ok(api.extractFailureSummary('ValueError: ' + 'a'.repeat(400), null).length <= 240);
assert.equal(api.escapeHtml('<img src="x" onerror=\'y\'>&'), '&lt;img src=&quot;x&quot; onerror=&#39;y&#39;&gt;&amp;');
assert.equal(api.isFailedEvalMeta({ state: 'complete', evaluation_category: 'complete' }, '已完成'), false);
assert.equal(api.isFailedEvalMeta({ state: 'failed', evaluation_category: 'no_valid_result' }, '无有效结果 / 异常'), true);

function toKebab(key) {
  return String(key).replace(/[A-Z]/g, function (m) { return '-' + m.toLowerCase(); });
}

// 6. Minimal DOM harness verifying real DOM enhancement & idempotency.
class MockElement {
  constructor(tag, attrs) {
    const el = this;
    this.tagName = tag.toUpperCase();
    this.attributes = Object.assign({}, attrs || {});
    this.children = [];
    this.parentNode = null;
    this.dataset = new Proxy({}, {
      get: function (_, prop) {
        if (typeof prop !== 'string') return undefined;
        const val = el.getAttribute('data-' + toKebab(prop));
        return val === null ? undefined : val;
      },
      set: function (_, prop, value) {
        if (typeof prop === 'string') {
          el.setAttribute('data-' + toKebab(prop), String(value));
        }
        return true;
      },
      has: function (_, prop) {
        return typeof prop === 'string' && el.hasAttribute('data-' + toKebab(prop));
      },
      deleteProperty: function (_, prop) {
        if (typeof prop === 'string') {
          delete el.attributes['data-' + toKebab(prop)];
        }
        return true;
      },
    });
    this._text = '';
    this.open = false;
    this.hidden = false;
  }
  get className() { return this.attributes.class || ''; }
  set className(v) { this.attributes.class = v; }
  get classList() {
    const self = this;
    const list = function () { return (self.attributes.class || '').split(/\s+/).filter(Boolean); };
    return {
      contains: function (c) { return list().includes(c); },
      add: function (c) { const s = new Set(list()); s.add(c); self.attributes.class = Array.from(s).join(' '); },
    };
  }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attributes, k) ? this.attributes[k] : null; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attributes, k); }
  appendChild(child) {
    if (child.parentNode) {
      child.parentNode.children = child.parentNode.children.filter(function (c) { return c !== child; });
    }
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  insertBefore(node, ref) {
    if (node.parentNode) {
      node.parentNode.children = node.parentNode.children.filter(function (c) { return c !== node; });
    }
    node.parentNode = this;
    if (!ref) { this.children.push(node); return node; }
    const idx = this.children.indexOf(ref);
    if (idx < 0) this.children.push(node);
    else this.children.splice(idx, 0, node);
    return node;
  }
  replaceChild(next, old) {
    const idx = this.children.indexOf(old);
    if (idx >= 0) {
      old.parentNode = null;
      next.parentNode = this;
      this.children[idx] = next;
    }
  }
  replaceChildren() {
    const nodes = Array.prototype.slice.call(arguments);
    for (let i = 0; i < this.children.length; i += 1) this.children[i].parentNode = null;
    this.children = [];
    this._text = '';
    for (let i = 0; i < nodes.length; i += 1) this.appendChild(nodes[i]);
  }
  cloneNode(deep) {
    const copy = new MockElement(this.tagName, this.attributes);
    copy._text = this._text;
    if (deep) {
      for (let i = 0; i < this.children.length; i += 1) copy.appendChild(this.children[i].cloneNode(true));
    }
    return copy;
  }
  get nextElementSibling() {
    if (!this.parentNode) return null;
    const idx = this.parentNode.children.indexOf(this);
    return idx >= 0 && idx + 1 < this.parentNode.children.length ? this.parentNode.children[idx + 1] : null;
  }
  get nextSibling() { return this.nextElementSibling; }
  get textContent() {
    return this.children.length ? this.children.map(function (c) { return c.textContent; }).join('') : this._text;
  }
  set textContent(v) { this.children = []; this._text = String(v == null ? '' : v); }
  matches(sel) {
    const parts = sel.match(/^([a-z0-9-]+)?((?:\.[a-z0-9_-]+)*)((?:\[[^\]]+\])*)$/i);
    if (!parts) return false;
    if (parts[1] && this.tagName !== parts[1].toUpperCase()) return false;
    if (parts[2]) {
      const classes = parts[2].split('.').filter(Boolean);
      for (let i = 0; i < classes.length; i += 1) {
        if (!this.classList.contains(classes[i])) return false;
      }
    }
    if (parts[3]) {
      const attrRe = /\[([a-z0-9_-]+)(?:="([^"]*)")?\]/gi;
      let m;
      while ((m = attrRe.exec(parts[3]))) {
        if (!this.hasAttribute(m[1])) return false;
        if (m[2] !== undefined && this.getAttribute(m[1]) !== m[2]) return false;
      }
    }
    return true;
  }
  querySelectorAll(sel) {
    if (sel.includes(' ')) {
      const tokens = sel.trim().split(/\s+/);
      const first = tokens[0];
      const sub = tokens.slice(1).join(' ');
      const hits = [];
      const outer = this.querySelectorAll(first);
      for (let i = 0; i < outer.length; i += 1) {
        hits.push.apply(hits, outer[i].querySelectorAll(sub));
      }
      return hits;
    }
    const out = [];
    const walk = function (el) {
      for (let i = 0; i < el.children.length; i += 1) {
        const c = el.children[i];
        if (c.matches(sel)) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}

function makeDoc() {
  const byId = {};
  return {
    byId,
    readyState: 'complete',
    body: new MockElement('body'),
    createElement: function (tag) { return new MockElement(tag); },
    getElementById: function (id) { return byId[id] || null; },
    querySelectorAll: function () { return []; },
    addEventListener: function () {},
  };
}

function addKv(dl, k, v) {
  const dt = new MockElement('dt'); dt.textContent = k;
  const dd = new MockElement('dd'); dd.textContent = v;
  dl.appendChild(dt); dl.appendChild(dd);
  return dd;
}

const doc = makeDoc();
const enh = api.createEnhancer(doc, { Promise, URLSearchParams, Map, Set });
enh.recordLaunchPayload({
  jobs: [
    {
      id: 'c9b8a385e076',
      state: 'failed',
      evaluation_category: 'no_valid_result',
      log_tail: realEval008Log,
      notes: 'auto-b991fa154a8e45aea6b4a585070d59db | <img src=x onerror=alert(1)>',
    },
    {
      id: 'c247732528c6',
      state: 'complete',
      evaluation_category: 'complete',
      log_tail: "AttributeError: 'omni.ui._ui.AbstractItem' object has no attribute 'path'",
      notes: 'auto-13c7b75f8a0a38c07b601fa89b737fcc',
    },
  ],
});
enh.recordInferencePayload({
  jobs: [
    { id: '1313998:1597393749', pid: 1313998, start_ticks: 1597393749, active: false, state: 'stopped', lifecycle: 'temporary' },
  ],
});

// Inspector: failed eval c9b8a385e076
const insp = new MockElement('div');
const dl = new MockElement('dl', { class: 'kv' });
addKv(dl, '完整作业 ID', 'c9b8a385e076');
addKv(dl, '评估状态', '无有效结果 / 异常');
const noteDd = addKv(dl, '运行备注', 'auto-b991fa154a8e45aea6b4a585070d59db | <img src=x onerror=alert(1)>');
insp.appendChild(dl);
doc.byId.inspector = insp;

// Train overview: no_valid_result row with null valid_episodes
const ov = new MockElement('section');
const h3 = new MockElement('h3'); h3.textContent = '已产生结果';
const sc = new MockElement('div', { class: 'ov-scroll' });
const tbl = new MockElement('table');
const tb = new MockElement('tbody');
const trBad = new MockElement('tr');
const tdBad1 = new MockElement('td');
const lnkBad = new MockElement('button', { class: 'ov-link', 'data-node': JSON.stringify(['eval', 'b1k2026', 'c9b8a385e076']) });
lnkBad.textContent = 'eval008';
tdBad1.appendChild(lnkBad);
const tdBad2 = new MockElement('td');
const stBad = new MockElement('span', { class: 'ov-state bad' }); stBad.textContent = '无有效结果 / 异常';
tdBad2.appendChild(stBad);
trBad.appendChild(tdBad1); trBad.appendChild(tdBad2);
tb.appendChild(trBad);
tbl.appendChild(tb); sc.appendChild(tbl);
ov.appendChild(h3); ov.appendChild(sc);
doc.byId['train-overview'] = ov;

// Folder list: one valid eval + one no_valid_result eval
const content = new MockElement('div');
const fl = new MockElement('div', { class: 'folder-list' });
const okEntry = new MockElement('button', { class: 'folder-entry', 'data-kind': 'eval', 'data-node': JSON.stringify(['eval', 'b1k2026', 'c247732528c6']) });
const okState = new MockElement('span', { class: 'entry-state' }); okState.textContent = '已完成'; okEntry.appendChild(okState);
const badEntry = new MockElement('button', { class: 'folder-entry', 'data-kind': 'eval', 'data-node': JSON.stringify(['eval', 'b1k2026', 'c9b8a385e076']) });
const badState = new MockElement('span', { class: 'entry-state' }); badState.textContent = '无有效结果 / 异常'; badEntry.appendChild(badState);
fl.appendChild(okEntry); fl.appendChild(badEntry); content.appendChild(fl);
doc.byId.content = content;

// Inference list: one active/persistent + one stopped temporary
const inf = new MockElement('div');
const activeInf = new MockElement('div', { 'data-state': 'ready', 'data-lifecycle': 'temporary', 'data-active': 'true' });
const stoppedTempInf = new MockElement('a', { href: '/?lineage_target=' + encodeURIComponent(JSON.stringify({ type: 'launch-service', pid: 1313998, start_ticks: 1597393749 })) });
inf.appendChild(activeInf); inf.appendChild(stoppedTempInf);
doc.byId['wb-inference-jobs'] = inf;

enh.enhanceAll();
enh.enhanceAll(); // idempotency check

// Verify inspector note separation + XSS safety
assert.equal(noteDd.querySelector('.wb-human-note').textContent, '<img src=x onerror=alert(1)>');
assert.equal(noteDd.querySelector('img'), null, 'must never create HTML element from note text');
assert.equal(noteDd.querySelector('details.wb-trace-fold').open, false);
assert.equal(noteDd.querySelector('details.wb-trace-fold code').textContent, 'auto-b991fa154a8e45aea6b4a585070d59db');

// Verify inspector failure summary (exactly once, synced via dataset Proxy)
const summaries = insp.querySelectorAll('dd.wb-failure-summary');
assert.equal(summaries.length, 1);
assert.equal(summaries[0].getAttribute('data-wb-failure-summary'), '1');
assert.equal(summaries[0].textContent, 'ImportError: attempted relative import with no known parent package');
assert.equal(noteDd.getAttribute('data-wb-note-enhanced'), '1');

// Verify complete eval never gets a failure summary even if OmniGibson shutdown log mentions AttributeError
const inspOk = new MockElement('div');
const dlOk = new MockElement('dl', { class: 'kv' });
addKv(dlOk, '完整作业 ID', 'c247732528c6');
addKv(dlOk, '评估状态', '已完成');
const okNoteDd = addKv(dlOk, '运行备注', 'auto-13c7b75f8a0a38c07b601fa89b737fcc');
inspOk.appendChild(dlOk);
doc.byId.inspector = inspOk;
enh.enhanceAll();
assert.equal(inspOk.querySelectorAll('dd.wb-failure-summary').length, 0);
assert.equal(okNoteDd.querySelector('.wb-human-note').textContent, '无人工备注');
assert.equal(okNoteDd.querySelector('details.wb-trace-fold code').textContent, 'auto-13c7b75f8a0a38c07b601fa89b737fcc');

// Verify overview fold moved row and replaced empty table
const ovFold = ov.querySelector('details.ov-fold');
assert.ok(ovFold && ovFold.open === false);
assert.equal(ovFold.querySelector('summary').textContent, '工程记录 / 无有效结果（1组）');
assert.equal(ovFold.querySelectorAll('tr').length, 1);
assert.ok(ov.textContent.includes('尚无有效结果。'));

// Verify folder-list fold
const flFold = fl.querySelector('details.ux-eval-fold');
assert.ok(flFold && flFold.open === false);
assert.equal(flFold.querySelector('summary').textContent, '无有效结果 / 失败评估（1 项）');
assert.equal(fl.children.filter(function (c) { return c.classList.contains('folder-entry'); }).length, 1);
assert.equal(flFold.children.filter(function (c) { return c.classList.contains('folder-entry'); }).length, 1);

// Verify inference list fold
const infFold = inf.querySelector('details.wb-inference-fold');
assert.ok(infFold && infFold.open === false);
assert.equal(infFold.querySelector('summary').textContent, '已停止的临时推理记录（1 条）');
assert.equal(inf.children.includes(activeInf), true);
assert.equal(infFold.children.includes(stoppedTempInf), true);

console.log('PASS: unified_workbench UX helpers (syntax, parity, XSS, failure summary, folds, idempotency)');
