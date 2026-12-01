const {test}=require('node:test');
const assert=require('node:assert/strict');
const adapters=require('../workbench/ui/workbench_adapters.js');

test('additive checkpoint policy and controls survive shared training adaptation',()=>{
  const cap={available:true,gpus:[2,3],gpu_selection:'same-world-size',checkpoint_policies:['interval','steps']};
  const raw={job:{benchmark:'b1k2026',run:'b1k2026__v0__v00__train007__append001',state:'paused',additional_training:cap},
    configuration:{continuation:{parent_checkpoint:'/parent/checkpoint',checkpoint_policy:{mode:'steps',steps:[8100,12000]}},
      optimizer_steps:12000,request:{gpus:[2,3],finetune:{save_steps:2000}}},metrics:[]};
  const adapter=adapters.get('b1k2026').training;
  const detail=adapter.detail(raw);
  assert.deepEqual(detail.training_parameters.values.checkpoint_policy,{mode:'steps',steps:[8100,12000]});
  assert.equal(detail.training_parameters.values.checkpoint_interval,null,'do not mislabel explicit saves as old periodic interval');
  assert.equal(detail.initial_weights.checkpoint,'/parent/checkpoint');
  assert.deepEqual(adapter.job(raw.job,raw).additional_training,cap);
  assert.equal(raw.configuration.request.finetune.save_steps,2000);
  raw.configuration.continuation.checkpoint_policy={mode:'interval',interval:500};
  raw.configuration.request.finetune.save_steps=500;
  assert.equal(adapter.detail(raw).training_parameters.values.checkpoint_interval,500);
});
