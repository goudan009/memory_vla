const {test}=require('node:test');
const assert=require('node:assert/strict');
const {createTrainingReadViews}=require('../workbench/ui/training/dashboard_shared.js');

function views(showSampling){
  const nodes=new Map();
  const el=id=>{
    if(!nodes.has(id))nodes.set(id,{value:'',checked:false,setAttribute(){},querySelectorAll(){return [];}});
    return nodes.get(id);
  };
  const detail={
    training_parameters:{sources:['source.json','source.json'],values:{steps:20000,scheduler_steps:0,checkpoint_policy:{mode:'steps',steps:[15000,20000]},checkpoint_interval:1000,dataset:'<dataset>',observation_stride:2,validation_enabled:false}},
    config:{request:{sampling_mode:'global_random'}},
    initial_weights:{mode:'resume',resume_step:15000,optimizer_restored:false,resume_checkpoint:'/step15000'},
    log_tail:'training line',validation_log_tail:'validation line',
    validation:[{step:0,validation_loss:0},{step:1,validation_loss:NaN}],
    diagnostic_series:{learning_rate:[[0,0],[1,null]]},
  };
  const state={detail,logSource:'training',chosen:{run:'run',arm:'memory_v1'}};
  const calls=[];
  const api=createTrainingReadViews({
    el, getState:()=>state, esc:value=>String(value??'').replaceAll('<','&lt;').replaceAll('>','&gt;'),
    stateName:x=>x, fmt:x=>String(x), showSampling, currentJob:()=>({run:'run'}),
    setLogSource:source=>{state.logSource=source;}, renderRunLog:value=>calls.push(value),
  });
  return {api,el,calls};
}

test('training parameter display retains each dashboard interpretation of the same receipt',()=>{
  for(const showSampling of [false,true]){
    const {api,el}=views(showSampling);
    api.renderRecordedParameters({queue:{name:'research',status:'queued',path:'/queue.json'}});
    const receipt=el('train-recorded-params').innerHTML;
    assert.match(receipt,/&lt;dataset&gt;/);
    assert.match(receipt,/独立验证.*关闭/);
    assert.equal(receipt.includes('样本读取顺序'),showSampling);
    assert.equal(receipt.includes('学习率调度周期'),showSampling);
    assert.match(receipt,showSampling?/15000、20000/:/保存间隔.*1000 步/);
    assert.equal(el('train-params-source').textContent,'记录来源\nsource.json');
    assert.match(el('train-initial-weight-mode').textContent,/15000.*等待确认优化器恢复/);
    assert.match(el('train-detail-info').innerHTML,/research · queued/);
  }
});

test('training views preserve actual zero values and show only the selected log',()=>{
  const {api,el,calls}=views(true);
  assert.deepEqual(api.recordedDiagnostic('validation'),[[0,0]]);
  assert.equal(api.actualTrainingLR(),'0.00e+0');
  assert.equal(api.runLogText(),'training line');
  el('train-log-feedback').textContent='old message';
  api.selectLogSource('validation');
  assert.equal(api.runLogText(),'validation line');
  assert.equal(el('train-log-feedback').textContent,'');
  assert.deepEqual(calls,[true]);
});

test('restoring a draft keeps device and disabled fields while recovering task selection',()=>{
  const {api,el}=views(false);
  el('train-device').value='a100';
  el('notes').value='example';
  el('disabled').disabled=true;
  el('disabled').value='preserved';
  const select=Object.assign(el('tasks'),{tagName:'SELECT',options:[{value:'1',selected:true},{value:'2',selected:false}]});
  api.applyFormValues([['notes',{value:'draft'}],['disabled',{value:'new'}],['tasks',{selected:['2']}]],true);
  assert.equal(el('notes').value,'draft');
  assert.equal(el('disabled').value,'preserved');
  assert.equal(el('train-device').value,'a100');
  assert.deepEqual(select.options.map(x=>x.selected),[false,true]);
});
