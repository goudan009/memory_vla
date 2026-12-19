/* Portable paper review handoff tests, with synthetic records only. */
const test = require('node:test');
const assert = require('node:assert/strict');
const handoff = require('../workbench/ui/paper_review_handoff.js');

const revisionSha = 'b'.repeat(40);
const time = '2026-12-19T12:26:12.000+08:00';
const current = {
  paperId: 'paper3', revisionId: 'paper3-v04', revisionSha,
  sourceUrl: `https://github.com/goudan009/memory_vla/blob/${revisionSha}/paper/drafts/paper_3.md`
};
function note(overrides = {}) {
  const quote = '测试原句🌿';
  return {
    id: 'comment-one', paperId: current.paperId, revisionId: current.revisionId, revisionSha,
    headingId: 'paper-h1', heading: '摘要', paragraphId: 'paper-p4',
    quote, prefix: '前文，', suffix: '，后文。', start: 3, end: 3 + quote.length,
    body: '这只是一条合成批注。', status: 'pending', updatedAt: time, anchorState: 'exact',
    ...overrides
  };
}
function receipt(overrides = {}) {
  return {
    schema: handoff.RECEIPT_SCHEMA,
    paper_id: current.paperId,
    base_revision: {id: current.revisionId, sha: revisionSha},
    receipts: [{
      comment_id: 'comment-one', note_updated_at: time, resolution: 'applied',
      why: '合成回执说明，不是论文记录。',
      result_revision: {id: 'paper3-v05', sha: 'c'.repeat(40)}, ...overrides
    }]
  };
}

test('exports only selected pending notes and binds frozen identity exactly', () => {
  const chosen = note();
  const unrelated = note({id: 'comment-two', body: '不应导出'});
  const {packet, markdown} = handoff.buildHandoff(current, [chosen, unrelated], {
    selectedIds: [chosen.id],
    comparison: {from: {id: 'paper3-v03', sha: 'a'.repeat(40)}, to: {id: current.revisionId, sha: revisionSha}}
  });
  assert.equal(packet.schema, handoff.HANDOFF_SCHEMA);
  assert.equal(packet.paper_id, current.paperId);
  assert.deepEqual(packet.base_revision, {id: current.revisionId, sha: revisionSha, source_url: current.sourceUrl});
  assert.equal(packet.comparison.from.id, 'paper3-v03');
  assert.equal(packet.comments.length, 1);
  assert.deepEqual(packet.comments[0].anchor, {
    heading_id: chosen.headingId, heading: chosen.heading, paragraph_id: chosen.paragraphId,
    quote: chosen.quote, prefix: chosen.prefix, suffix: chosen.suffix, start: chosen.start, end: chosen.end
  });
  assert.equal(packet.comments[0].note_updated_at, time);
  assert.match(markdown, /不覆盖历史稿/);
  assert.match(markdown, /基准提交：b{40}/);
  assert.match(markdown, /comment-one/);
  assert.doesNotMatch(markdown, /不应导出|comment-two/);
  assert.equal(chosen.status, 'pending');
});

test('refuses an empty/duplicates selection, non-pending or ambiguous anchors, stale or alien notes', () => {
  const build = (n, ids) => handoff.buildHandoff(current, n, {selectedIds: ids});
  assert.throws(() => build([note()], []), /选中/);
  assert.throws(() => build([note()], ['comment-one', 'comment-one']), /重复/);
  assert.throws(() => build([note()], ['does-not-exist']), /找不到批注/);
  assert.throws(() => build([note({anchorState: 'needs_review'})], ['comment-one']), /需核对/);
  assert.throws(() => build([note({status: 'applied'})], ['comment-one']), /非待处理/);
  assert.throws(() => build([note({start: 2})], ['comment-one']), /区间/);
  assert.throws(() => build([note({revisionSha: 'a'.repeat(40)})], ['comment-one']), /不属于/);
  assert.throws(() => build([note({paperId: 'paper4'})], ['comment-one']), /不属于/);
});

test('allows the exact source only, and compares only toward the selected draft', () => {
  const build = (ctx, comparison) => handoff.buildHandoff(ctx, [note()], {selectedIds: ['comment-one'], comparison});
  assert.throws(() => build({...current, sourceUrl: current.sourceUrl + '?x=/tmp/private'}), /原稿链接/);
  assert.throws(() => build({...current, sourceUrl: 'https://example.com/other.md'}), /原稿链接/);
  const other = {id: 'another', sha: 'a'.repeat(40)};
  assert.throws(() => build(current, {from: current, to: other}), /格式无效|对照目标/);
  assert.throws(() => build(current, {from: other, to: {...other}}), /对照目标/);
});

test('export-to-receipt roundtrip reports unverified new version and never edits review state', () => {
  const n = Object.freeze(note());
  const {packet} = handoff.buildHandoff(current, [n], {selectedIds: [n.id]});
  const packetReceipt = receipt({comment_id: packet.comments[0].comment_id, note_updated_at: packet.comments[0].note_updated_at});
  const parsed = handoff.parseReceipts(JSON.stringify(packetReceipt), current, [n]).receipts[0];
  assert.equal(parsed.commentId, n.id);
  assert.equal(parsed.resultRevision.id, 'paper3-v05');
  assert.equal(parsed.revisionVerification, 'unregistered');
  assert.equal(parsed.source, 'imported_ai_receipt');
  assert.match(handoff.receiptLabel(parsed), /尚未登记，未核对改稿/);
  assert.equal(n.status, 'pending');
  const known = [{id: 'paper3-v05', revision: 'c'.repeat(40)}];
  const given = handoff.parseReceipts(packetReceipt, current, [n], known).receipts[0];
  assert.equal(given.revisionVerification, 'registered');
  assert.match(handoff.receiptLabel(given), /已登记，未核对改稿/);
});

test('checks stale timestamps, bad envelope, unknown IDs, duplicate reports and conflicting versions', () => {
  const parse = p => handoff.parseReceipts(p, current, [note()]);
  const p = receipt();
  assert.throws(() => parse('not JSON'), /有效 JSON/);
  assert.throws(() => parse({...p, schema: 'unexpected'}), /不支持/);
  assert.throws(() => parse({...p, paper_id: 'alien'}), /不匹配/);
  assert.throws(() => parse({...p, base_revision: {...p.base_revision, sha: 'a'.repeat(40)}}), /不匹配/);
  assert.throws(() => parse(receipt({comment_id: 'alien'})), /找不到/);
  assert.throws(() => parse(receipt({note_updated_at: '2026-12-19T12:27:00Z'})), /交接后已变动/);
  assert.throws(() => parse({ ...p, receipts: [p.receipts[0], p.receipts[0]] }), /重复/);
  assert.throws(() => parse(receipt({result_revision: null})), /必须记录新版本/);
  assert.throws(() => parse(receipt({result_revision: {...p.base_revision}})), /不能覆写/);
  assert.throws(() => parse(receipt({resolution: '__proto__'})), /处理状态/);
  assert.throws(() => handoff.parseReceipts(p, current, [note()], [{id: 'paper3-v05', revision: 'd'.repeat(40)}]), /登记信息冲突/);
  assert.throws(() => handoff.parseReceipts(p, current, [note()], [{id: 'another', revision: 'c'.repeat(40)}]), /登记信息冲突/);
  assert.throws(() => parse('x'.repeat(1024 * 1024 + 1)), /大小限制/);
});

test('needs-confirm/rejected can report no result; unrecognized fields cannot carry into output', () => {
  const got = handoff.parseReceipts(receipt({resolution: 'needs_confirm', result_revision: null, arbitrary: '/tmp/private'}), current, [note()]).receipts[0];
  assert.equal(got.resultRevision, null);
  assert.equal(got.revisionVerification, 'not_applicable');
  assert.equal(got.arbitrary, undefined);
  assert.match(handoff.receiptLabel(got), /待作者确认/);
  const rejected = handoff.parseReceipts(receipt({resolution: 'rejected', result_revision: null}), current, [note()]).receipts[0];
  assert.match(handoff.receiptLabel(rejected), /报告未采纳/);
});

test('exports table rows, cells, and figure captions only with exact typed coordinates', () => {
  const synthetic = [
    note({id:'table-cell',targetType:'table_cell',tableRow:1,tableColumn:2,tableHeader:'任务 | 结果',tableRowLabel:'抓袋'}),
    note({id:'table-row',targetType:'table_row',tableRow:2}),
    note({id:'figure-caption',targetType:'figure_caption',figureId:'Fig. 2b'})
  ];
  const {packet,markdown} = handoff.buildHandoff(current, synthetic, {selectedIds:synthetic.map(n=>n.id)});
  assert.equal(packet.comments[0].anchor.table_row, 1);
  assert.equal(packet.comments[0].anchor.table_column, 2);
  assert.equal(packet.comments[0].anchor.table_header, '任务 | 结果');
  assert.equal(packet.comments[0].anchor.table_row_label, '抓袋');
  assert.equal(packet.comments[1].anchor.table_column, undefined);
  assert.equal(packet.comments[2].anchor.figure_id, 'Fig. 2b');
  assert.match(markdown, /表格第 1 行、第 2 列/);
  assert.match(markdown, /Fig\. 2b 图注/);
  const bad = source => handoff.buildHandoff(current, [note(source)], {selectedIds:['comment-one']});
  assert.throws(() => bad({targetType:'table_cell',tableRow:0,tableColumn:2}), /表格行/);
  assert.throws(() => bad({targetType:'table_row',tableRow:2,tableColumn:2}), /冲突/);
  assert.throws(() => bad({targetType:'figure_caption',figureId:'Fig. 0'}), /图号/);
  assert.throws(() => bad({tableRow:1}), /批注类型/);
});

test('one-time share whitelists only checked notes and an explicitly included comparison', () => {
  const ctx = {...current,current:true};
  const rows = [note(),note({id:'secret-other',body:'未选择的批注不得上传'})];
  const pair = {from:{id:'paper3-v03',sha:'a'.repeat(40)},to:{id:current.revisionId,sha:revisionSha}};
  const options = {selectedIds:['comment-one'],comparison:pair};
  assert.deepEqual(handoff.buildSharePacket(ctx,rows,options).comments.map(i=>i.comment_id), ['comment-one']);
  assert.equal(handoff.buildSharePacket(ctx,rows,options).comparison, undefined);
  assert.deepEqual(handoff.buildSharePacket(ctx,rows,{...options,includeComparison:true}).comparison,pair);
  assert.throws(() => handoff.buildSharePacket({...ctx,current:false},rows,options), /当前冻结稿/);
  assert.throws(() => handoff.buildSharePacket(ctx,[note({anchorState:undefined})],options), /必须核对/);
  assert.throws(() => handoff.buildSharePacket(ctx,rows,{...options,selectedIds:[]}), /为空/);
  assert.throws(() => handoff.buildSharePacket(ctx,rows,{...options,selectedIds:Array(25).fill('comment-one')}), /超限/);
});

test('signed-response shape must match count, unexpired lifetime and separate codes', () => {
  const now = Date.parse('2026-12-19T04:43:00Z');
  const payload = {claim_token:'claim_'+'a'.repeat(43),revoke_token:'revoke_'+'b'.repeat(43),
    expires_at:'2026-12-19T04:58:00Z',note_count:1};
  assert.equal(handoff.issuedGrant(payload,1,now).claim,payload.claim_token);
  assert.throws(() => handoff.issuedGrant(payload,2,now), /无法核对/);
  assert.throws(() => handoff.issuedGrant({...payload,claim_token:'x/y'},1,now), /一次性码/);
  assert.throws(() => handoff.issuedGrant({...payload,revoke_token:payload.claim_token},1,now), /无法核对/);
  assert.throws(() => handoff.issuedGrant(payload,1,now+3600_000), /无法核对/);
});
