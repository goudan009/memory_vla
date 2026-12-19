/* Portable review handoff. Only the explicitly confirmed share action may submit selected metadata. */
((host, factory) => {
  'use strict';
  const api = Object.freeze(factory());
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (host) host.paperReviewHandoff = api;
})(typeof window === 'undefined' ? null : window, () => {
  'use strict';
  const HANDOFF_SCHEMA = 'memoryvla.paper-review.handoff.v1';
  const RECEIPT_SCHEMA = 'memoryvla.paper-review.receipts.v1';
  const API_ROOT = '/api/paper-review-handoff/';
  const TOKEN = /^[A-Za-z0-9_-]{20,160}$/;
  const FIGURE = /^(?:图|Fig\.) [1-9]\d{0,3}[a-z]?$/;
  const TARGETS = new Set(['paragraph', 'table_row', 'table_cell', 'figure_caption']);
  const MAX_ROWS = 100;
  const MAX_BYTES = 1024 * 1024;
  const SAFE_ID = /^[A-Za-z0-9_-]{1,128}$/;
  const SHA = /^[a-f0-9]{40}$/;
  const CLOCK = /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,3})?(?:Z|[+-]\d\d:\d\d)$/;
  const CONTROL = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/;
  const resolutions = Object.freeze({
    applied: '报告已执行',
    partial: '报告部分执行',
    rejected: '报告未采纳',
    needs_confirm: '待作者确认'
  });

  function object(value, label) {
    if (!value || typeof value !== 'object' || Array.isArray(value)) throw Error(label + '格式无效');
    return value;
  }
  function exact(value, pattern, label) {
    if (typeof value !== 'string' || !pattern.test(value)) throw Error(label + '格式无效');
    return value;
  }
  function bounded(value, limit, label, allowEmpty = false) {
    if (typeof value !== 'string' || value.length > limit || CONTROL.test(value) || (!allowEmpty && !value.trim())) {
      throw Error(label + '为空、超长或含无效字符');
    }
    return value;
  }
  const id = (value, label) => exact(value, SAFE_ID, label);
  const sha = (value, label) => exact(value, SHA, label);
  function timestamp(value) {
    if (typeof value !== 'string' || !CLOCK.test(value) || !Number.isFinite(Date.parse(value))) {
      throw Error('批注保存时间无效');
    }
    return value;
  }
  function list(value, cap, label, required = false) {
    if (!Array.isArray(value) || value.length > cap || (required && !value.length)) {
      throw Error(label + '为空或数量超限');
    }
    return value;
  }
  function version(value, label) {
    const rev = object(value, label);
    return {id: id(rev.id, label + '编号'), sha: sha(rev.sha ?? rev.revision, label + '提交')};
  }
  function sameRevision(a, b) {
    return a.id === b.id && a.sha === b.sha;
  }
  function scope(ctx) {
    object(ctx, '稿件');
    return {paperId: id(ctx.paperId, '论文编号'), base: version({id: ctx.revisionId, sha: ctx.revisionSha}, '基准稿')};
  }
  function sourceLink(value, rev) {
    if (value == null || value === '') return null;
    const match = /^https:\/\/github\.com\/goudan009\/memory_vla\/blob\/([a-f0-9]{40})\/paper\/drafts\/(?:[A-Za-z0-9_-]+\/)*[A-Za-z0-9_-]+\.md$/.exec(value);
    if (!match || match[1] !== rev.sha) throw Error('原稿链接与冻结版本不符');
    return value;
  }
  function notesById(notes) {
    const index = new Map();
    for (const entry of list(notes, 2500, '当前批注记录')) {
      const note = object(entry, '批注');
      const key = id(note.id, '批注编号');
      if (index.has(key)) throw Error('存在重复批注编号：' + key);
      index.set(key, note);
    }
    return index;
  }
  function matchingNote(index, key, baseScope) {
    const note = index.get(key);
    if (!note) throw Error('找不到批注：' + key);
    if (note.paperId !== baseScope.paperId || !sameRevision({id: note.revisionId, sha: note.revisionSha}, baseScope.base)) {
      throw Error('批注不属于当前冻结稿件：' + key);
    }
    return note;
  }
  function coordinate(value, label) {
    if (!Number.isSafeInteger(value) || value < 1 || value > 10000) throw Error(label + '无效');
    return value;
  }
  function targetCoordinates(note, kind) {
    if (kind === 'table_row' || kind === 'table_cell') {
      if (note.figureId != null || (kind === 'table_row' && note.tableColumn != null)) throw Error('批注的表格坐标相互冲突');
      return {
        table_row: coordinate(note.tableRow, '表格行'),
        ...(kind === 'table_cell' ? {table_column: coordinate(note.tableColumn, '表格列')} : {}),
        ...(note.tableHeader == null ? {} : {table_header: bounded(note.tableHeader, 600, '表格原始表头')}),
        ...(note.tableRowLabel == null ? {} : {table_row_label: bounded(note.tableRowLabel, 200, '表格原始行标题', true)})
      };
    }
    if (note.tableRow != null || note.tableColumn != null || note.tableHeader != null || note.tableRowLabel != null) {
      throw Error('批注类型不接受表格坐标');
    }
    if (kind === 'figure_caption') return {figure_id: exact(note.figureId, FIGURE, '图号')};
    if (note.figureId != null) throw Error('段落批注不能指定图号');
    return {};
  }
  function portableNote(note, key) {
    if (note.status !== 'pending' || note.anchorState === 'needs_review') throw Error('不能交接非待处理或需核对的批注：' + key);
    if (note.anchorState !== undefined && note.anchorState !== 'exact') throw Error('批注定位状态无效：' + key);
    const quote = bounded(note.quote, 768, '原文');
    const start = note.start, end = note.end;
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end > 360000 || end - start !== quote.length) {
      throw Error('批注原文区间无效：' + key);
    }
    const target = note.targetType ?? 'paragraph';
    if (!TARGETS.has(target)) throw Error('批注位置类型不受支持：' + key);
    return {
      comment_id: key,
      note_updated_at: timestamp(note.updatedAt ?? note.createdAt),
      target_type: target,
      anchor: {
        heading_id: id(note.headingId, '章节编号'),
        heading: bounded(note.heading, 240, '章节'),
        paragraph_id: id(note.paragraphId, '段落编号'),
        quote, prefix: bounded(note.prefix ?? '', 180, '原文前文', true),
        suffix: bounded(note.suffix ?? '', 180, '原文后文', true), start, end,
        ...targetCoordinates(note, target)
      },
      body: bounded(note.body, 4000, '批注正文')
    };
  }
  function optionalComparison(value, base) {
    if (value == null) return null;
    const pair = object(value, '对照');
    const from = version(pair.from ?? {id: pair.baselineRevisionId, sha: pair.baselineRevisionSha}, '对照旧稿');
    const to = version(pair.to ?? {id: pair.targetRevisionId, sha: pair.targetRevisionSha}, '对照新稿');
    if (from.sha === to.sha || (from.id === to.id) || !sameRevision(to, base)) {
      throw Error('对照目标必须是本次交接的冻结稿件');
    }
    return {from, to};
  }
  const literalBlock = text => text.split(/\r\n?|\n/).map(line => '    ' + line).join('\n');
  const singleLine = text => text.replace(/\s+/g, ' ').trim();
  function targetLabel(note) {
    const a = note.anchor;
    if (note.target_type === 'table_cell') return '表格第 ' + a.table_row + ' 行、第 ' + a.table_column + ' 列';
    if (note.target_type === 'table_row') return '表格第 ' + a.table_row + ' 行';
    if (note.target_type === 'figure_caption') return a.figure_id + ' 图注';
    return '正文段落';
  }
  function toMarkdown(packet) {
    const name = `${packet.paper_id} / ${packet.base_revision.id}`;
    const base = packet.base_revision;
    const lines = [
      '# MemoryVLA 论文批注交接',
      '',
      `论文与稿件：${name}`,
      `基准提交：${base.sha}`,
      ...(base.source_url ? [`冻结原稿：${base.source_url}`] : []),
      ...(packet.comparison ? [`当前对照：${packet.comparison.from.id}（${packet.comparison.from.sha}）→ ${packet.comparison.to.id}（${packet.comparison.to.sha}）`] : []),
      '',
      '只按作者明确指定的批注范围工作。先核对基准稿件与原句；位置找不到或有歧义时标为待确认，不猜。若获准改稿，生成新版本，不覆盖历史稿、不修改实验或引用数值；逐条返回变更摘要和处理回执。导出或导入回执本身都不会改稿。',
      '',
      `回执 JSON 使用 \`${RECEIPT_SCHEMA}\`，保留 paper_id、base_revision、comment_id 和 note_updated_at。使用 applied / partial / rejected / needs_confirm；applied 或 partial 必须声明新版本的 id 和完整 40 位提交；不捏造版本。`,
      ''
    ];
    for (const note of packet.comments) {
      const {anchor} = note;
      lines.push(`## ${note.comment_id}`, '', `章节：${singleLine(anchor.heading)} · ${targetLabel(note)} · ${anchor.paragraph_id}`,
        `段内位置：[${anchor.start}, ${anchor.end})（UTF-16）`, `批注保存时间：${note.note_updated_at}`,
        '', '选中原文：', '', literalBlock(anchor.quote), '');
      for (const [label, context] of [['前文', anchor.prefix], ['后文', anchor.suffix], ['原表头', anchor.table_header], ['原行标题', anchor.table_row_label]]) {
        if (context) lines.push(label + '：', '', literalBlock(context), '');
      }
      lines.push('作者批注：', '', literalBlock(note.body), '');
    }
    return lines.join('\n');
  }
  function sizeGuard(text) {
    if (text.length > MAX_BYTES || new TextEncoder().encode(text).byteLength > MAX_BYTES) throw Error('交接文件超过大小限制');
  }
  function buildHandoff(ctx, notes, options = {}) {
    const scoped = scope(ctx);
    const index = notesById(notes);
    const selected = list(options.selectedIds, MAX_ROWS, '选中的待处理批注', true).map(key => id(key, '批注编号'));
    if (new Set(selected).size !== selected.length) throw Error('选中的批注有重复编号');
    const compare = optionalComparison(options.comparison, scoped.base);
    const packet = {
      schema: HANDOFF_SCHEMA, paper_id: scoped.paperId,
      base_revision: {...scoped.base, source_url: sourceLink(ctx.sourceUrl, scoped.base)},
      ...(compare ? {comparison: compare} : {}),
      comments: selected.map(key => portableNote(matchingNote(index, key, scoped), key))
    };
    sizeGuard(JSON.stringify(packet));
    return {packet, markdown: toMarkdown(packet)};
  }

  function normalizeKnown(knownRevisions) {
    const index = new Map();
    const bySha = new Map();
    for (const item of list(knownRevisions ?? [], 128, '登记版本')) {
      const rev = version(item, '登记版本');
      if ((index.has(rev.id) && index.get(rev.id) !== rev.sha) || (bySha.has(rev.sha) && bySha.get(rev.sha) !== rev.id)) {
        throw Error('存在相互冲突的登记版本');
      }
      index.set(rev.id, rev.sha);
      bySha.set(rev.sha, rev.id);
    }
    return {index, bySha};
  }
  function parseReceipts(input, ctx, notes, knownRevisions = []) {
    const scoped = scope(ctx);
    if (typeof input === 'string') {
      sizeGuard(input);
      try { input = JSON.parse(input); } catch (_) { throw Error('回执不是有效 JSON'); }
    }
    object(input, '回执');
    if (input.schema !== RECEIPT_SCHEMA) throw Error('不支持此回执格式');
    if (input.paper_id !== scoped.paperId || !sameRevision(version(input.base_revision, '回执基准稿'), scoped.base)) {
      throw Error('回执与当前冻结稿件不匹配');
    }
    const index = notesById(notes);
    const known = normalizeKnown(knownRevisions);
    const seen = new Set();
    return {
      receipts: list(input.receipts, MAX_ROWS, '回执记录', true).map(item => {
        const row = object(item, '回执记录');
        const key = id(row.comment_id, '批注编号');
        if (seen.has(key)) throw Error('同一回执文件不能重复报告一条批注：' + key);
        seen.add(key);
        const note = matchingNote(index, key, scoped);
        if (note.anchorState === 'needs_review') throw Error('当前批注位置需要核对：' + key);
        const when = timestamp(row.note_updated_at);
        if (when !== timestamp(note.updatedAt ?? note.createdAt)) throw Error('这条批注在交接后已变动：' + key);
        if (!Object.prototype.hasOwnProperty.call(resolutions, row.resolution)) throw Error('回执处理状态无效');
        const why = bounded(row.why, 4000, '处理说明');
        const revision = (row.result_revision == null ? null : version(row.result_revision, '结果版本'));
        if (!revision && (row.resolution === 'applied' || row.resolution === 'partial')) {
          throw Error('声称改动正文时必须记录新版本：' + key);
        }
        if (revision && (revision.id === scoped.base.id || revision.sha === scoped.base.sha)) {
          throw Error('结果不能覆写基准稿版本：' + key);
        }
        if (revision && ((known.index.has(revision.id) && known.index.get(revision.id) !== revision.sha) ||
                         (known.bySha.has(revision.sha) && known.bySha.get(revision.sha) !== revision.id))) {
          throw Error('回执中的结果版本与登记信息冲突：' + key);
        }
        const revisionVerification = revision ? (known.index.get(revision.id) === revision.sha ? 'registered' : 'unregistered') : 'not_applicable';
        return {
          id: key + '@' + when,
          commentId: key, noteUpdatedAt: when, resolution: row.resolution, why,
          resultRevision: revision, revisionVerification, source: 'imported_ai_receipt'
        };
      })
    };
  }
  function receiptLabel(receipt) {
    if (!receipt || !Object.prototype.hasOwnProperty.call(resolutions, receipt.resolution)) return '回执待核对';
    const result = resolutions[receipt.resolution];
    const qualification = receipt.revisionVerification === 'registered' ? '结果版本已登记，未核对改稿' :
      receipt.revisionVerification === 'unregistered' ? '所指版本尚未登记，未核对改稿' : '未经作者确认';
    return `AI 回执：${result}（${qualification}）`;
  }
  function download(filename, payload) {
    if (!/^[A-Za-z0-9_-]{1,100}\.(?:json|md)$/.test(filename)) throw Error('交接文件名无效');
    if (typeof document === 'undefined') throw Error('只能从浏览器下载交接文件');
    const json = filename.endsWith('.json');
    const text = json ? (typeof payload === 'string' ? payload : JSON.stringify(payload, null, 2)) : payload;
    if (typeof text !== 'string') throw Error('交接文件内容无效');
    sizeGuard(text);
    const href = URL.createObjectURL(new Blob([text], {type: json ? 'application/json;charset=utf-8' : 'text/markdown;charset=utf-8'}));
    const link = document.createElement('a');
    link.href = href;
    link.download = filename;
    document.body.append(link);
    try { link.click(); }
    finally { link.remove(); setTimeout(() => URL.revokeObjectURL(href), 30_000); }
  }

  // These commands are separate from downloads and receipt parsing. Nothing is
  // issued while drawing the dialog. Only a clicked confirm can POST a packet.
  function buildSharePacket(ctx, notes, options) {
    if (ctx?.current !== true) throw Error('请选择当前冻结稿件');
    const chosen = list(options?.selectedIds, 24, '共享的已保存批注', true);
    const keys = new Set(chosen);
    const mapped = notesById(notes);
    for (const key of keys) {
      if (mapped.get(key)?.anchorState !== 'exact') throw Error('共享前必须核对每条批注的原文位置');
    }
    return buildHandoff(ctx, notes, {
      selectedIds: chosen,
      comparison: options.includeComparison === true ? options.comparison : null
    }).packet;
  }

  function issuedGrant(payload, count, now = Date.now()) {
    const value = object(payload, '交接回执');
    const claim = exact(value.claim_token, TOKEN, '一次性码');
    const revoke = exact(value.revoke_token, TOKEN, '撤销码');
    const expires = Date.parse(value.expires_at);
    if (claim === revoke || count !== value.note_count ||
        !Number.isFinite(expires) || expires <= now || expires > now + 60 * 60_000) {
      throw Error('无法核对已签发的交接回执');
    }
    return {claim, revoke, expires};
  }

  function node(tag, text, css) {
    const el = document.createElement(tag);
    if (text) el.textContent = text;
    if (css) el.style.cssText = css;
    return el;
  }
  function action(text, attribute, primary = false) {
    const el = node('button', text, 'font:inherit;border:1px solid var(--wb-border,#d6dae1);padding:7px 11px;border-radius:6px;cursor:pointer;' +
      (primary ? 'background:var(--wb-accent,#416796);color:white;' : 'background:var(--wb-subtle,#f5f6f9);color:inherit;'));
    el.type = 'button';
    if (attribute) el.setAttribute(attribute, '');
    return el;
  }
  function checkbox(text, attribute, value, checked = false) {
    const label = node('label', null, 'display:flex;gap:8px;align-items:flex-start;cursor:pointer;');
    const input = node('input');
    input.type = 'checkbox';
    input.checked = checked;
    input.value = value;
    input.setAttribute(attribute, value);
    label.append(input, node('span', text));
    return {label, input};
  }
  function clipText(value, count) {
    return value.length > count ? value.slice(0, count - 1) + '…' : value;
  }
  function instruction(code) {
    return [
      '请使用支持 MemoryVLA 论文交接码的只读工具，读取我明确分享的批注和对照范围。',
      '先核对稿件版本与批注位置，不修改正文，不登记版本。若无认领能力，请告诉我，勿转发交接码。',
      '一次性交接码：' + code
    ].join('\n');
  }
  async function requestShare(verb, payload, token = null) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 12_000);
    try {
      const response = await fetch(API_ROOT + verb, {
        method: 'POST', credentials: 'same-origin', cache: 'no-store', referrerPolicy: 'no-referrer',
        redirect: 'error', signal: controller.signal,
        headers: {
          'Content-Type': 'application/json',
          'X-MemoryVLA-Paper-Intent': 'handoff-' + verb,
          ...(token ? {Authorization: 'Bearer ' + token} : {})
        },
        body: JSON.stringify(payload)
      });
      const expect = verb === 'create' ? 201 : 200;
      return {status: response.status, parsed: response.status === expect ? await response.json() : null};
    } finally { clearTimeout(timer); }
  }

  function openDialog(ctx, notes, options = {}) {
    if (typeof document === 'undefined' || !document.body) throw Error('请在论文稿件页里操作');
    const existing = document.getElementById('paper-handoff-dialog');
    if (existing?.open) return existing;
    const scoped = scope(ctx);
    if (ctx.current !== true) throw Error('请在当前冻结稿上选择批注');
    const index = notesById(notes);
    const selectedBefore = new Set(list(options.selectedIds ?? [], 160, '选中的批注'));
    const choices = [];
    for (const [key, note] of index) {
      if (note.anchorState !== 'exact' || note.status !== 'pending' || !sameRevision({id:note.revisionId,sha:note.revisionSha}, scoped.base) ||
          note.paperId !== scoped.paperId) continue;
      choices.push(portableNote(note, key));
    }
    if (!choices.length) throw Error('没有可以共享的已保存、已定位批注');
    const comparison = optionalComparison(options.comparison, scoped.base);
    const previousFocus = document.activeElement;
    const dialog = node('dialog', null, 'width:min(620px,calc(100% - 28px));max-height:calc(100dvh - 28px);box-sizing:border-box;' +
      'padding:20px;border:1px solid var(--wb-border,#d6dae1);border-radius:12px;overflow:auto;color:var(--wb-ink,#1a2638);' +
      'background:var(--wb-surface,white);box-shadow:0 15px 52px #0e274733;font:inherit;');
    dialog.id = 'paper-handoff-dialog';
    dialog.setAttribute('aria-labelledby', 'paper-handoff-title');
    const heading = node('h2', '把选中的批注交给 AI', 'margin:0 0 9px;font-size:19px;');
    heading.id = 'paper-handoff-title';
    const notice = node('p', '确认后，只会把你勾选的批注、所选原句及邻近上下文暂存到工作台；如勾选版本对照，还会共享该对照范围。不会上传其他批注、浏览器里的草稿或整份稿件，也不会自动启动 AI、提交代码或改稿。', 'margin:5px 0 10px;');
    const identity = node('p', '冻结稿：' + scoped.paperId + ' / ' + scoped.base.id + ' (' + scoped.base.sha.slice(0,12) + ')', 'margin:5px 0 11px;color:var(--wb-muted,#566172);');
    const listView = node('fieldset', null, 'margin:0 0 8px;padding:8px 10px;border:1px solid var(--wb-border,#d6dae1);border-radius:8px;max-height:270px;overflow:auto;min-width:0;');
    const legend = node('legend', '选择要共享的待处理批注（最多 24 条）');
    listView.append(legend);
    const controls = [];
    for (const note of choices) {
      const option = checkbox(note.anchor.heading + ' · ' + targetLabel(note), 'data-paper-handoff-option',
        note.comment_id, selectedBefore.has(note.comment_id));
      option.label.style.margin = '5px 0';
      option.label.lastChild.append(node('small', '原句：' + clipText(note.anchor.quote, 100), 'display:block;color:var(--wb-muted,#566172);overflow-wrap:anywhere;'));
      option.label.lastChild.append(node('small', '意见：' + clipText(note.body, 100), 'display:block;overflow-wrap:anywhere;'));
      const preview = node('details', null, 'margin:2px 0 8px 24px;');
      preview.append(node('summary', '查看这条将共享的完整内容', 'font-size:12px;cursor:pointer;color:var(--wb-accent,#416796);'));
      for (const [label, text] of [['原句', note.anchor.quote], ['前文', note.anchor.prefix],
        ['后文', note.anchor.suffix], ['表头', note.anchor.table_header], ['行标题', note.anchor.table_row_label], ['意见', note.body]]) {
        if (text) preview.append(node('p', label + '：' + text, 'white-space:pre-wrap;overflow-wrap:anywhere;margin:5px 0;color:var(--wb-ink,#1a2638);'));
      }
      controls.push(option.input);
      listView.append(option.label, preview);
    }
    const include = comparison && checkbox('同时共享这组对照：' + comparison.from.id + ' → ' + comparison.to.id,
      'data-paper-handoff-include-compare', '', false);
    const close = action('关闭', 'data-paper-handoff-close');
    const submit = action('确认共享并生成交接码', 'data-paper-handoff-submit', true);
    const status = node('p', null, 'margin:9px 0;color:var(--wb-accent,#416796);overflow-wrap:anywhere;');
    status.setAttribute('role','status');
    status.setAttribute('aria-live','polite');
    status.setAttribute('data-paper-handoff-status','');
    const out = node('section');
    const footer = node('div', null, 'display:flex;flex-wrap:wrap;justify-content:flex-end;gap:8px;');
    let busy = false, uncertain = false, currentGrant = null, expireTimer = null;
    const message = text => {status.textContent = text;};
    const selectedIds = () => controls.filter(input => input.checked).map(input => input.value || input.dataset.paperHandoffOption);
    const syncControls = () => {
      const count = selectedIds().length;
      submit.disabled = busy || uncertain || !!currentGrant || count < 1 || count > 24;
      submit.title = count > 24 ? '一次最多选择 24 条' : count < 1 ? '请先勾选要共享的已保存批注' : '';
      close.disabled = busy;
      for (const control of controls) control.disabled = busy || !!currentGrant || uncertain;
      if (include) include.input.disabled = busy || !!currentGrant || uncertain;
    };
    function clearGrant() {
      clearTimeout(expireTimer);
      expireTimer = null;
      currentGrant = null;
      out.replaceChildren();
    }
    function isExpired() {return !currentGrant || currentGrant.expires <= Date.now();}
    function showGrant(grant) {
      const codeLabel = node('label', '一次性交接码', 'display:block;font-weight:650;');
      const code = node('input', null, 'display:block;margin:5px 0 9px;width:100%;box-sizing:border-box;font-family:monospace;padding:6px;');
      code.setAttribute('data-paper-handoff-code', '');
      code.setAttribute('aria-label', '一次性交接码');
      code.readOnly = true;
      code.spellcheck = false;
      code.autocomplete = 'off';
      code.value = grant.claim;
      codeLabel.append(code);
      const expiry = node('p', '到期时间：' + new Date(grant.expires).toLocaleString() + '。此码只能认领一次；只给你信任且可访问该工作台的 AI。关闭会隐藏此码；如需提前失效请先撤销。', 'color:var(--wb-muted,#566172);');
      const copy = action('复制说明与交接码', 'data-paper-handoff-copy', true);
      const revoke = action('撤销交接', 'data-paper-handoff-revoke');
      const row = node('div', null, 'display:flex;flex-wrap:wrap;gap:8px;margin:10px 0;');
      const copyArea = node('textarea', null, 'box-sizing:border-box;width:100%;min-height:104px;margin:5px 0 8px;');
      copyArea.hidden = true;
      copyArea.readOnly = true;
      copyArea.spellcheck = false;
      copyArea.autocomplete = 'off';
      copyArea.setAttribute('aria-label','交接说明及一次性码');
      copy.onclick = async () => {
        if (isExpired()) { clearGrant(); uncertain = true; syncControls(); message('交接码已过期。'); return; }
        const value = instruction(currentGrant.claim);
        try {
          await navigator.clipboard.writeText(value);
          if (dialog.open) message('已复制到剪贴板，没有自动发送。');
        } catch (_) {
          if (!dialog.open || isExpired()) return;
          copyArea.value = value;
          copyArea.hidden = false;
          copyArea.select();
          message('浏览器未允许复制，请手动复制这段说明。');
        }
      };
      revoke.onclick = async () => {
        if (busy) return;
        if (isExpired()) { clearGrant(); uncertain = true; syncControls(); message('交接码已过期。'); return; }
        busy = true;
        copy.disabled = revoke.disabled = true;
        syncControls();
        try {
          const response = await requestShare('revoke', {}, currentGrant.revoke);
          if (response.status === 200 && response.parsed?.state === 'revoked') {
            clearGrant(); uncertain = true; message('交接已撤销。');
          } else if (response.status === 404) {
            clearGrant(); uncertain = true; message('交接已被认领、撤销或过期。');
          } else message('工作台未确认撤销，可稍后重试或等待过期。');
        } catch (_) {
          message('网络未确认撤销，可稍后重试或等待过期。');
        } finally {
          busy = false;
          copy.disabled = revoke.disabled = false;
          syncControls();
        }
      };
      row.append(copy, revoke);
      out.replaceChildren(codeLabel, expiry, row, copyArea);
      expireTimer = setTimeout(() => {
        clearGrant(); uncertain = true; syncControls();
        if (dialog.open) message('交接码已过期。');
      }, grant.expires - Date.now());
      code.focus();
    }
    submit.onclick = async () => {
      if (submit.disabled) return;
      const fresh = typeof window.paperReaderContext === 'function' ? window.paperReaderContext() : ctx;
      let packet;
      try {
        if (fresh?.paperId !== ctx.paperId || fresh?.revisionId !== ctx.revisionId || fresh?.revisionSha !== ctx.revisionSha || fresh?.current !== true) {
          throw Error('稿件已切换。请关闭此窗口并重新选择批注。');
        }
        packet = buildSharePacket(ctx, notes, {selectedIds: selectedIds(), comparison, includeComparison: include?.input.checked});
      } catch (error) {message(error.message); return;}
      busy = true;
      syncControls();
      message('正在创建交接码…');
      try {
        const response = await requestShare('create', packet);
        if (!dialog.open) return;
        if (response.status === 201) {
          currentGrant = issuedGrant(response.parsed, packet.comments.length);
          message('已暂存所选内容，没有启动 AI 或改稿。');
          submit.hidden = true;
          showGrant(currentGrant);
        } else if (response.status === 400) message('共享范围未通过核对。请核对稿件版本和勾选内容。');
        else if (response.status === 403) message('此工作台未授权来自当前页面的交接请求。仍可使用文件导出。');
        else if (response.status === 404) message('当前工作台未开放交接码。仍可使用文件导出。');
        else if (response.status === 429) message('当前交接额度已满，请晚些再试。');
        else {
          uncertain = true;
          message('工作台未确认是否签发。请勿重复提交，可稍后重新打开或使用文件导出。');
        }
      } catch (_) {
        uncertain = true;
        message('没有拿到可核验的交接码；若工作台已签发，会自动过期。请勿重复提交。');
      } finally {
        busy = false;
        syncControls();
      }
    };
    listView.addEventListener('change', syncControls);
    dialog.addEventListener('cancel', event => {if (busy) event.preventDefault();});
    dialog.addEventListener('close', () => {
      clearGrant();
      dialog.remove();
      if (previousFocus?.isConnected) previousFocus.focus();
    }, {once:true});
    close.onclick = () => {if (!busy) dialog.close();};
    footer.append(close, submit);
    dialog.append(heading, notice, identity, listView);
    if (include) dialog.append(include.label);
    dialog.append(status, out, footer);
    document.body.append(dialog);
    try { dialog.showModal(); } catch (error) { dialog.remove(); throw error; }
    syncControls();
    return dialog;
  }

  return {HANDOFF_SCHEMA, RECEIPT_SCHEMA, buildHandoff, parseReceipts, receiptLabel, download, buildSharePacket, issuedGrant, openDialog};
});
