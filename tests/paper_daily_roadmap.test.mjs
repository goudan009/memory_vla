import assert from 'node:assert/strict';
import test from 'node:test';
import {entryFields, localDay, ordered, timeline, prLink, deleteRequest, daySummary} from '../workbench/ui/paper_daily_roadmap.mjs';

test('date is local calendar day, not UTC', () => {
  const now={getFullYear:()=>2028,getMonth:()=>1,getDate:()=>9};
  assert.equal(localDay(now),'2028-02-09');
});
test('form normalizes PR references and retains distinct experiment identifiers', () => {
  assert.deepEqual(entryFields({date:'2028-02-29',title:'  调研 ',status:'done',prs:'#123，123  #124',
    experiments:'Eval049, T005 Eval049',conclusion:'  已复核  '}),
  {date:'2028-02-29',title:'调研',status:'done',prs:['123','124'],experiments:['Eval049','T005'],conclusion:'已复核'});
});
test('sorts whole groups across years in either order without mutating server results', () => {
  const a={date:'2026-12-30',entries:[1,2]}, b={date:'2027-01-01',entries:[3]};
  const source=Object.freeze([a,b]);
  assert.deepEqual(ordered(source,false),[b,a]); assert.deepEqual(ordered(source,true),[a,b]);
  assert.deepEqual(source,[a,b]);
});

const row={id:'a'.repeat(32),version:3,title:'验收',conclusion:'Paired seeds',prs:['119'],experiments:['Eval049'],status:'done'};
const groups=[{date:'2026-12-30',entries:[row]},{date:'2026-12-31',entries:[{...row,title:'新试验',conclusion:'',prs:[],experiments:[],status:'blocked'}]}];
test('live search covers title, conclusion, PR, experiment; totals do not depend on visibility',()=>{
  for(const term of ['验收','SEEDS','#119','eval049']){
    const hit=timeline(groups,'done',term);
    assert.deepEqual(hit.visible,[groups[0]]);
    assert.deepEqual(hit.counts,{all:2,planned:0,in_progress:0,done:1,blocked:1});
    assert.deepEqual(timeline(groups,'blocked',term).visible,[]);
  }
  assert.deepEqual(timeline(groups).visible,[groups[1],groups[0]]);
  assert.deepEqual(timeline(groups,'all','',true).visible,groups);
});
test('PR badges link only to this repository and numeric pull requests',()=>{
  assert.equal(prLink('#119'),'https://github.com/goudan009/memory_vla/pull/119');
  for(const bad of ['0','1/2','https://github.com','abc',''])assert.equal(prLink(bad),null);
});
test('delete is inert until confirmed and uses displayed row version and scope',()=>{
  const scope={paper_id:'p'};
  assert.equal(deleteRequest(scope,row,false),null);
  assert.equal(deleteRequest(scope,row,undefined),null);
  assert.deepEqual(deleteRequest(scope,row,true),{scope,id:row.id,expected_version:3,action:'delete'});
});

test('day headings identify today, count all statuses, and soften only completed past days',()=>{
  const today='2026-12-31', done={status:'done'};
  assert.deepEqual(daySummary(today,[done,{status:'blocked'},done],today),
    {caption:'今天 · 12-31',today:true,archived:false,summary:'已完成 2 · 受阻 1'});
  assert.deepEqual(daySummary('2026-12-30',[done],today),
    {caption:'12-30',today:false,archived:true,summary:'已完成 1'});
  for(const [date,entries] of [[today,[done]],['2027-01-01',[done]],['2026-12-30',[]],
    ['2026-12-30',[done,{status:'in_progress'}]]])
    assert.equal(daySummary(date,entries,today).archived,false);
});
