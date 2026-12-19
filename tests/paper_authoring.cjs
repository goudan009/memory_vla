'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {ranges,applyEdit,identity,repository}=require('../workbench/ui/paper_authoring.js');
const fixture={
  paperId:'paper3',revisionId:'current',revisionSha:'a'.repeat(40),
  manuscriptSha256:'b'.repeat(64),manuscript:'# 标题\n\n## 摘要\n\n结果\n'
};
const base=identity(fixture);
const writer=n=>String(n).padStart(32,'0');
const storage=()=>{
  const map=new Map();
  return {map,get length(){return map.size;},key:i=>[...map.keys()][i],
    getItem:k=>map.get(k)??null,setItem:(k,v)=>map.set(k,v),removeItem:k=>map.delete(k)};
};

test('Chapter index slices source and ignores fake headings inside code/math',()=>{
  const s='# Title\r\n\r\n## A\r\n```sh\r\n## faux\r\n```\r\n$$\r\n## faux\r\n$$\r\n### A1\r\nfoo\r\n## B\r\nlast\r\n';
  const r=ranges(s);
  assert.deepEqual(r.headings.map(h=>h.label),['A','A1','B']);
  assert.deepEqual(r.sections.map(h=>h.label),['标题与前言','A','B']);
  assert.equal(r.sections.map(x=>s.slice(x.start,x.end)).join(''),s);
  assert.equal(s.slice(r.sections[2].start,r.sections[2].end),'## B\r\nlast\r\n');
});
test('Textarea no-op preserves source bytes, and edit touches only altered interval',()=>{
  const s='\uFEFFAlpha\r\nBeta\r\nGamma\r\n';
  assert.equal(applyEdit(s,'\uFEFFAlpha\nBeta\nGamma\n'),s);
  assert.equal(applyEdit(s,'\uFEFFAlpha\nNew\nZeta\nGamma\n'),'\uFEFFAlpha\r\nNew\r\nZeta\r\nGamma\r\n');
  assert.equal(applyEdit('old','new'),'new');
  assert.equal(applyEdit('','new'),'new');
  assert.equal(applyEdit('old',''),'');
  assert.equal(applyEdit('A\r\nB\nC','A\nXX\nB\nC'),'A\r\nXX\r\nB\nC');
});
test('Key includes paper, revision ID, full Git hash, exact source digest',()=>{
  for (const [field,value] of [['paperId','paper4'],['revisionId','older'],['revisionSha','c'.repeat(40)],['manuscriptSha256','d'.repeat(64)]]) {
    assert.notEqual(identity({...fixture,[field]:value}),base);
  }
  assert.equal(identity({...fixture,revisionSha:'abc'}),null);
  assert.equal(identity({...fixture,manuscript:'叠'.repeat(190000)}),null);
});
test('Independent writers and unrelated exact revisions do not overwrite one another',()=>{
  const s=storage(), a=repository(s,base), other=repository(s,identity({...fixture,revisionSha:'c'.repeat(40)}));
  a.save(writer(1),'older',2,1);
  a.save(writer(2),'newer',null,2);
  other.save(writer(1),'different base',0,3);
  assert.deepEqual(a.list().map(r=>r.text),['newer','older']);
  assert.deepEqual(other.list().map(r=>r.text),['different base']);
  a.save(writer(2),'newer updated',1,4);
  assert.equal(a.list()[1].text,'older');
  a.remove(writer(1));
  assert.equal(other.list()[0].text,'different base');
});
test('Corrupt, wrong-scope, mismatched-key and invalid positions are not recovered',()=>{
  const s=storage(),r=repository(s,base);
  r.save(writer(1),'baseline draft',1,1);
  const [[key,value]]=[...s.map];
  s.setItem(key.replace(writer(1),writer(2)),value);
  s.setItem(key.replace(writer(1),writer(3)),'{{');
  s.setItem(key.replace(writer(1),writer(4)),JSON.stringify({...JSON.parse(value),base:'other'}));
  assert.deepEqual(r.list().map(x=>x.writer),[writer(1)]);
  assert.throws(()=>r.save(writer(2),'draft',99,2),/invalid_draft/);
  assert.throws(()=>r.save(writer(2),'draft\0',null,2),/invalid_draft/);
});
test('Eight-copy cap and UTF-8 size fail without erasing recoverable drafts',()=>{
  const s=storage(),r=repository(s,base);
  for (let i=1;i<=8;i++) r.save(writer(i),'draft '+i,null,i);
  assert.throws(()=>r.save(writer(9),'ninth',0,9),/recovery_limit/);
  assert.throws(()=>r.save(writer(4),'宽'.repeat(174763),0,9),/invalid_draft/);
  assert.equal(r.list().length,8);
  r.save(writer(1),'updated',0,10);
  assert.equal(r.list()[0].text,'updated');
  r.remove(writer(2));
  r.save(writer(9),'replacement',0,11);
  assert.equal(r.list()[0].text,'replacement');
});
test('Storage failures and faux writes are never treated as saved',()=>{
  const s=storage(),r=repository(s,base);
  s.setItem=()=>{ throw new Error('quota simulated'); };
  assert.throws(()=>r.save(writer(1),'text',0,1),/quota simulated/);
  s.setItem=()=>{};
  assert.throws(()=>r.save(writer(1),'text',0,1),/storage_readback/);
  assert.deepEqual(r.list(),[]);
});
test('Twelve ordinary exact-base reloads reuse one branch; a stale concurrent editor forks',()=>{
  const s=storage(),r=repository(s,base);
  let snapshot=r.save(writer(1),'original active draft',null,1);
  for (let i=1;i<=12;i++) {
    const restored=repository(s,base).list()[0];
    snapshot=r.reconcile(restored.writer,restored,'continued edit '+i,null,()=>writer(2+i));
    assert.equal(snapshot.writer,writer(1));
    assert.equal(r.list().length,1);
  }
  const stale=snapshot;
  const latest=r.reconcile(snapshot.writer,snapshot,'saved in first tab',0,()=>writer(50));
  assert.equal(latest.writer,writer(1));
  const separate=r.reconcile(stale.writer,stale,'saved from stale second tab',0,()=>writer(51));
  assert.equal(separate.writer,writer(51));
  assert.deepEqual(new Set(r.list().map(x=>x.text)),new Set(['saved in first tab','saved from stale second tab']));
});
test('Joining preserved mixed-newline slices never coalesces logical lines',()=>{
  const value='\n\n\n';
  const result=applyEdit('\n\r',value);
  assert.equal(result.replace(/\r\n?/g,'\n'),value);
  assert.ok(result.startsWith('\n\r'));
});
