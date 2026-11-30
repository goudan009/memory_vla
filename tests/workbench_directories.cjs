const {test}=require('node:test');
const assert=require('node:assert/strict');
const adapters=require('../workbench/ui/workbench_adapters.js');
const raw=(task=40,number=3)=>({id:`job-${task}-${number}`,version:'V_0_0',task_id:task,
 folder:`Output/B1k2026/v0/v00/train001/step006000/eval/task${String(task).padStart(3,'0')}/eval${String(number).padStart(3,'0')}`,
 policy_identity:{training_identity:{complete:true,run_id:'b1k2026__v0__v00__train001',optimizer_step:6000},checkpoint:{path:'/train001/step006000/checkpoint'}}});
test('shared directories follow family/version/train/step/task/eval with real ordinals',()=>{
 const record=adapters.get('b1k2026').results.normalize(raw());
 assert.deepEqual(adapters.display.directory(record).map(n=>n.label),['V_0','V_0_0','train_001','step_006000','task_040','eval_003']);
 assert.equal(adapters.display.evaluations([record]).get(record._folder),'eval_003');
});
test('filtering and deletion never renumber evaluation folders or merge different tasks',()=>{
 const records=[raw(40,3),raw(0,1),raw(40,7)].map(adapters.get('b1k2026').results.normalize);
 assert.deepEqual([...adapters.display.evaluations(records).values()],['eval_003','eval_001','eval_007']);
 assert.equal(adapters.display.evaluations([records[2]]).get(records[2]._folder),'eval_007');
 assert.notEqual(adapters.display.directory(records[0]).at(-2).label,adapters.display.directory(records[1]).at(-2).label);
});
test('official and unlinked history do not fabricate a training identity or evaluation ordinal',()=>{
 const official={version:'V_0_0',official:true,folder:'Output/B1k2026/v0/v00/official/step000000/eval/task000/eval002',task_id:0};
 assert.deepEqual(adapters.display.directory(official).map(n=>n.label),['V_0','V_0_0','official','step_000000','task_000','eval_002']);
 assert.equal(adapters.display.directory({_folder:'legacy-name',version:'V_2_1',task_id:40}).some(n=>n.kind==='train'),false);
 assert.equal(adapters.display.evaluations([{_folder:'legacy-name'}]).get('legacy-name'),'legacy-name');
});
test('training directory stops at the actual run, never uses task as its parent',()=>{
 assert.deepEqual(adapters.display.directory({model_version:'V_0_0',run:'b1k2026__v0__v00__train003'},'train').map(n=>n.label),['V_0','V_0_0','train_003']);
 assert.deepEqual(adapters.display.directory({model_version:'V_2_1',run:'historical-run'},'train').map(n=>n.label),['V_2','V_2_1','historical-run']);
});
test('weight picker and inference services reuse the same directory, stopping at the exact step',()=>{
 const checkpoint={version:'V_0_0',path:'/train001/step006000/checkpoint'};
 assert.deepEqual(adapters.display.directory(checkpoint,'checkpoint').map(n=>n.label),['V_0','V_0_0','train_001','step_006000']);
 assert.deepEqual(adapters.display.directory({version:'V_0_0',checkpoint:checkpoint.path},'checkpoint'),adapters.display.directory(checkpoint,'checkpoint'));
});
