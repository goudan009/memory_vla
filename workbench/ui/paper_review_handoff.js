/* Portable, revision-scoped review handoff. This module never sends, writes or applies edits. */
((host, factory) => {
  'use strict';
  const api = Object.freeze(factory());
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (host) host.paperReviewHandoff = api;
})(typeof window === 'undefined' ? null : window, () => {
  'use strict';
  const HANDOFF_SCHEMA = 'memoryvla.paper-review.handoff.v1';
  const RECEIPT_SCHEMA = 'memoryvla.paper-review.receipts.v1';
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
  function portableNote(note, key) {
    if (note.status !== 'pending' || note.anchorState === 'needs_review') throw Error('不能交接非待处理或需核对的批注：' + key);
    if (note.anchorState !== undefined && note.anchorState !== 'exact') throw Error('批注定位状态无效：' + key);
    const quote = bounded(note.quote, 768, '原文');
    const start = note.start, end = note.end;
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end > 360000 || end - start !== quote.length) {
      throw Error('批注原文区间无效：' + key);
    }
    return {
      comment_id: key,
      note_updated_at: timestamp(note.updatedAt ?? note.createdAt),
      target_type: 'paragraph',
      anchor: {
        heading_id: id(note.headingId, '章节编号'),
        heading: bounded(note.heading, 240, '章节'),
        paragraph_id: id(note.paragraphId, '段落编号'),
        quote, prefix: bounded(note.prefix ?? '', 180, '原文前文', true),
        suffix: bounded(note.suffix ?? '', 180, '原文后文', true), start, end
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
      lines.push(`## ${note.comment_id}`, '', `章节：${singleLine(anchor.heading)} · ${anchor.paragraph_id}`,
        `段内位置：[${anchor.start}, ${anchor.end})（UTF-16）`, `批注保存时间：${note.note_updated_at}`,
        '', '选中原文：', '', literalBlock(anchor.quote), '');
      for (const [label, context] of [['前文', anchor.prefix], ['后文', anchor.suffix]]) {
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
    finally { link.remove(); setTimeout(() => URL.revokeObjectURL(href), 500); }
  }

  return {HANDOFF_SCHEMA, RECEIPT_SCHEMA, buildHandoff, parseReceipts, receiptLabel, download};
});
