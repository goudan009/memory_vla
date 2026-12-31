'use strict';
// Exercise the same directory filters + inspector action handler as the Workbench.
const test=require('node:test'), assert=require('node:assert/strict');
const fs=require('node:fs'), vm=require('node:vm'), path=require('node:path');
const hierarchy=require('../workbench/ui/workbench_experiment_hierarchy.js');
const source=fs.readFileSync(path.join(__dirname,'../workbench/ui/unified_workbench.js'),'utf8');
const slice=(a,b)=>{const i=source.indexOf(a),j=source.indexOf(b,i);assert.ok(i>=0&&j>i);return source.slice(i,j);};
const row=(id,opts={})=>({id,state:'complete',evaluation_category:'complete',
  research_denominator_eligible:true,output:'/mock/'+id,...opts});
const node=raw=>({kind:'eval',benchmark:'b1k2026',raw,run:raw.id,children:[]});
function view(rows,receipt,video=null){
  const calls=[],cache={native:rows};let redraw=0,render=0,message='';
  const context={cache,hierarchy,ancestors:n=>[n],archiveReason:hierarchy.displayArchiveReason,
    rebuild:()=>{redraw++;},drawTree:()=>{},render:()=>{render++;},status:s=>message=s,
    post:async(p,b)=>{calls.push([p,JSON.parse(JSON.stringify(b))]);return receipt(b);},
    document:{querySelectorAll:()=>video?[video]:[]}};
  vm.runInNewContext("let archiveRevision=0, mutationBusy=false, workspaceSection='experiment', benchmark='b1k2026', experimentKind='research';"+
    slice('function nodeZone(n)','function scope(id)')+
    slice('async function changeDisplayArchive','function invalidateDeletion')+
    'this.change=changeDisplayArchive;this.visible=(n,zone)=>{experimentKind=zone;return visibleSelf(n)};',context);
  return {calls,change:context.change,visible:context.visible,byId:id=>node(cache.native.find(r=>r.id===id)),
    get redraw(){return redraw;},get renders(){return render;},get message(){return message;}};
}
test('manual archive keeps full metadata/detail address; archive and all stay selectable; restore reappears', async()=>{
  const original=row('historical'),future=row('new');
  const v=view([original,future],b=>({skipped:{},entries:b.operation==='archive'?{historical:{reason:'旧实验'}}:{}}));
  assert.equal(v.visible(v.byId('historical'),'research'),true);
  await v.change(v.byId('historical'),'archive');
  assert.equal(v.calls.length,1);
  assert.deepEqual(v.calls[0],['/api/workbench/evaluation-display-archive',{operation:'archive',
    job_ids:['historical'],reason:'工作台手动归档，仅影响展示。'}]);
  const archived=v.byId('historical');
  assert.equal(archived.run,original.id);assert.equal(archived.raw.output,original.output);
  assert.equal(archived.raw.evaluation_category,'complete');
  assert.equal(archived.raw.research_denominator_eligible,true);
  assert.equal(v.visible(archived,'research'),false);
  for(const zone of ['archive','all']) assert.equal(v.visible(archived,zone),true);
  assert.equal(v.visible(v.byId('new'),'research'),true);
  assert.equal(hierarchy.manualArchiveAction(archived),'unarchive');
  await v.change(archived,'unarchive');
  assert.deepEqual(v.calls[1][1],{operation:'unarchive',job_ids:['historical']});
  assert.equal(v.visible(v.byId('historical'),'research'),true);
  assert.equal(v.visible(v.byId('historical'),'archive'),false);
  assert.equal(v.byId('historical').raw.display_archive_reason,null);
  assert.equal(v.redraw,2);assert.equal('display_archived' in original,false);
});
test('failed or active writes do not hide jobs or change native automatic classification',async()=>{
  for(const state of ['running','starting','stopping','queued','unknown']) {
    assert.equal(hierarchy.manualArchiveAction(node(row('active',{state}))),null);
    assert.equal(hierarchy.displayArchiveReason(node(row('resumed',{state,display_archived:true}))),null);
  }
  assert.equal(hierarchy.manualArchiveAction(node(row('clash',{identity_ambiguous:true}))),null);
  const v=view([row('old')],()=>({entries:{},skipped:{old:'active'}}));
  await v.change(v.byId('old'),'archive');
  assert.equal(v.visible(v.byId('old'),'research'),true);assert.equal(v.redraw,0);assert.match(v.message,/活跃/);
  const auto=node(row('af0af0af0af0',{state:'failed',device:'local',evaluation_category:'no_valid_result',
    checkpoint_sha256:'a'.repeat(64),valid_episodes:0,metrics:{episodes_valid:0,success_rate:null}}));
  assert.ok(hierarchy.displayArchiveReason(auto));
  assert.equal(hierarchy.displayArchiveReason({...auto,raw:{...auto.raw,display_archived:false}}),hierarchy.displayArchiveReason(auto));
});
test('playing media is not replaced; directory updates before deferred inspector redraw',async()=>{
  let release;const video={paused:false,ended:false,addEventListener:(name,cb)=>{assert.equal(name,'pause');release=cb;}};
  const v=view([row('old')],()=>({entries:{old:{reason:'历史'}},skipped:{}}),video);
  await v.change(v.byId('old'),'archive');
  assert.equal(v.redraw,1);assert.equal(v.renders,0);assert.equal(v.visible(v.byId('old'),'archive'),true);
  release();assert.equal(v.renders,1);
});
