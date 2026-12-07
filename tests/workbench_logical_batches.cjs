const {test}=require('node:test');
const assert=require('node:assert/strict');
const adapter=require('../workbench/ui/workbench_adapters.js').get('b1k2026').results;
function job(id,source){return {id,version:'V_0_1',kind:'b1k2026_websocket',state:'complete',
 folder:`Output/B1k2026/v0/v01/train001/step012000/eval/task040/eval00${id}`,
 checkpoint_sha256:'same',stage_protocol:'diagnostic-stage-v1',
 stage_summary:{protocol:'diagnostic-stage-v1',planned_units:1,recorded_units:1,remaining_units:0,invalid_attempts:0,units:[],stages:[],transitions:[]},
 stage_records:[{unit_id:`ep${source}`,source_episode_id:source,seed:42,valid:true,sequence_success:false,steps:100,stages:[],video_ref:'env01/videos/unit.mp4'}],
 artifacts:[{path:'env01/videos/unit.mp4',url:'/api/launch/artifact?run=eval001&path=env01/videos/unit.mp4'}]};}
test('V0.1 advertised legacy basename is bound to actual owning directory',()=>{
 const j=job('1',8182),r=adapter.normalize(j);
 assert.equal(new URL(r._video_urls[r._episodes[0].video_file],'http://fixture').searchParams.get('run'),j.folder);
});
test('explicit logical group combines episodes, namespaced videos and origin annotation routing',()=>{
 const raw=[job('1',8182),job('2',8188)],records=raw.map(adapter.normalize);
 const rows=adapter.group(records,[{id:'batch',job_ids:['1','2'],planned_valid:2}]);
 assert.equal(rows.length,1);const r=rows[0];
 assert.equal(r._episodes.length,2);assert.equal(r._videos.length,2);
 assert.equal(r.completed_episodes,2);assert.equal(r.successful_episodes,0);assert.equal(r.success_rate,0);
 assert.equal(r._episodes[1]._origin_run,'b1k2026/2');assert.equal(r._episodes[1]._origin_index,1);
 assert.equal(r._logical_batch.id,'batch');assert.equal(r._capabilities.manage,false);
 assert.equal(adapter.group(records,[]).length,2);
 assert.equal(raw[1].stage_records[0].video_ref,'env01/videos/unit.mp4');
 for(const key of ['checkpoint_sha256','protocol','rtc']){
  const changed=structuredClone(raw);changed[1][key]='different';
  assert.equal(adapter.group(changed.map(adapter.normalize),[{id:'batch',job_ids:['1','2'],planned_valid:2}]).length,2);
 }
 const mismatch=[{schema:'b1k2026-logical-stage-batch-v1',logical_batch:'batch',planned_valid:2,
  parts:raw.map(j=>({job_id:j.id,output:j.folder,sources:[9999],seeds:[42],budgets:[100]}))}];
 assert.equal(adapter.group(records,mismatch).length,2,'explicit membership mismatches must never merge');
});
test('historical explicit tenstate summary is read without guessing from notes',async()=>{
 const summary={schema:'b1k2026-logical-evaluation-summary-v1',run_id:'old',checkpoint_step:12000,plan:'v075',planned:2,checkpoint_sha256:'same',
 records:[{job_id:'1'},{job_id:'2'}]};
 const ms=await adapter.batches(async url=>{
  const q=new URL(url,'http://fixture').searchParams;
  if(q.get('path').endsWith('.json'))return {preview:JSON.stringify(summary),truncated:false};
  return {entries:q.get('path').includes('v00')?[{type:'file',name:'tenstate.json',path:'/allowed/tenstate.json'}]:[]};
 });
 assert.equal(ms.length,1);assert.deepEqual(ms[0].job_ids,['1','2']);
});
