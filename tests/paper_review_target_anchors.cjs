'use strict';
const assert = require('node:assert/strict');
const {makeAnchor, safeNotes, exactAnchor, figureCaption, validTarget} = require('../workbench/ui/paper_review_notes.js');
const handoff = require('../workbench/ui/paper_review_handoff.js');

const ctx={paperId:'paper3',revisionId:'current',revisionSha:'a'.repeat(40)};
const old={...ctx,revisionId:'old',revisionSha:'b'.repeat(40)};
const date='2026-12-19T01:00:00.000Z';
const row={targetType:'table_row',tableRow:2,tableHeader:'任务 | 当前值 | 旧值',tableRowLabel:'开门'};
const cell={...row,targetType:'table_cell',tableColumn:3};
const caption={targetType:'figure_caption',figureId:'图 9a'};
const make=(txt,meta)=>makeAnchor(ctx,'paper-block-2','chapter-1','结果',txt,0,txt.length,meta);
const makeNote=(id, anchor)=>({...anchor,id,body:'本机验收专用',createdAt:date,updatedAt:date,
  status:'pending',anchorState:'exact'});

assert.equal(figureCaption('图9A：用户标注的图注。').id,'图 9a');
assert.equal(figureCaption('Fig. 2. A caption.').id,'Fig. 2');
assert.equal(figureCaption('Figure 2: A caption.').id,'Fig. 2');
assert.equal(figureCaption('参见图9：这里是正文。'),null);
assert.equal(figureCaption('如 Figure 2: 无独立图注。'),null);
assert.equal(figureCaption('图 2 无冒号的句首提及'),null);
assert.equal(figureCaption('Figure 2.'),null);
assert(validTarget(row));
assert(validTarget(cell));
assert(validTarget(caption));
assert(!validTarget({...row,tableRow:0}));
assert(!validTarget({...row,tableColumn:3}));
assert(!validTarget({...cell,tableColumn:-1}));
assert(!validTarget({...cell,tableHeader:' '}));
assert(!validTarget({...caption,figureId:'未经确认的图件'}));
assert(!validTarget({...caption,tableRow:1}));
const original='63.5 %';
const fragment=make(original,cell);
assert(exactAnchor(original,fragment,'结果'));
assert(!exactAnchor(original,fragment,'讨论'));
assert(!exactAnchor('63.6 %',fragment,'结果'));
assert(!exactAnchor('63.5 % 其他内容',fragment,'结果'));

const rows=[makeNote('legacy',make('此前文本',{})),makeNote('row',make('开门 | 2 | 3',row)),
  makeNote('cell',fragment),makeNote('caption',make('图9A：合成测试图注。',caption))];
assert.equal(safeNotes({notes:rows},ctx).length,4);
assert.equal(safeNotes({notes:rows},old).length,0);
const packet=handoff.buildHandoff(ctx,rows,{selectedIds:['legacy','row','cell','caption']}).packet;
assert.deepEqual(packet.comments.map(c=>c.target_type),['paragraph','table_row','table_cell','figure_caption']);
assert.equal(packet.comments[1].anchor.table_row,2);
assert.equal(packet.comments[2].anchor.table_column,3);
assert.equal(packet.comments[2].anchor.table_header,cell.tableHeader);
assert.equal(packet.comments[3].anchor.figure_id,'图 9a');
assert.throws(()=>handoff.buildHandoff(ctx,[{...rows[2],anchorState:'needs_review'}],{selectedIds:['cell']}));
console.log('PASS backward-compatible paragraph and verified table/caption anchors and AI handoff fields.');
