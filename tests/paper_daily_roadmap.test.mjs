import assert from 'node:assert/strict';
import test from 'node:test';
import {entryFields, localDay, ordered} from '../workbench/ui/paper_daily_roadmap.mjs';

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
