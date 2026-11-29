/* LIBERO contributes configuration fields; common pages own navigation, jobs and results. */
(() => {
  const el=id=>document.getElementById(id), esc=benchmarkEscape, work=window.benchmarkWorkbench;
  let options=null, control={busy:false,anyRunning:false};
  const tasks=id=>[...el(id).selectedOptions].map(o=>Number(o.value));
  function choices(id,items,empty=''){
    const select=el(id),prior=select.value;
    select.innerHTML=items.map(([v,t])=>'<option value="'+esc(v)+'">'+esc(t)+'</option>').join('')||'<option value="">'+esc(empty)+'</option>';
    if(items.some(([v])=>String(v)===prior))select.value=prior;
  }
  function evaluationPreset(){
    const full=el('libero-eval-preset').value==='full';
    el('bench-steps').value=full?0:32;el('libero-eval-trials').value=full?50:1;
    updateLaunchAvailability();
  }
  function evaluationMode(){
    const policy=el('libero-eval-kind').value==='libero_eval';
    for(const name of ['checkpoint','preset','trials'])el('libero-eval-'+name+'-field').hidden=!policy;
    el('bench-steps').min=policy?0:1;
    el('bench-steps').max=policy?(options?.libero.horizons[el('bench-suite').value]||520):200;
    if(policy)evaluationPreset();else el('bench-steps').value=20;
    el('libero-steps-help').textContent=policy?'0 表示套件完整时长；缩短时长仅用于调试。':'只验证仿真 reset、相机与 step。';
    el('libero-eval-save-note').textContent=policy?'保存每回合录像、截图与结果':'保存每个任务的起止截图';
    updateLaunchAvailability();
  }
  function chooseCheckpoint(){
    const c=options?.libero.checkpoints.find(c=>c.path===el('libero-eval-checkpoint').value);if(!c)return;
    el('bench-suite').value=c.suite;el('bench-suite').onchange();
    [...el('bench-tasks').options].forEach(o=>o.selected=c.tasks.includes(Number(o.value)));
    updateLaunchAvailability();
  }
  function updateOptions(value){
    options=value;
    const old=el('libero-eval-checkpoint').value;
    choices('libero-eval-checkpoint',value.libero.checkpoints.map(c=>[c.path,c.label]),'暂无 LIBERO 权重，请先训练');
    if(!old&&el('libero-eval-checkpoint').value)chooseCheckpoint();
    updateLaunchAvailability();
  }
  function collectEvaluation(){
    const kind=el('libero-eval-kind').value,payload={kind,suite:el('bench-suite').value,tasks:tasks('bench-tasks'),gpu:Number(el('bench-gpu').value),seed:Number(el('bench-seed').value),notes:el('bench-notes').value};
    if(kind==='libero_eval')Object.assign(payload,{checkpoint:el('libero-eval-checkpoint').value,trials:Number(el('libero-eval-trials').value),max_steps:Number(el('bench-steps').value)});
    else payload.steps=Number(el('bench-steps').value);
    return payload;
  }
  function available(){
    const kind=el('libero-eval-kind').value;
    return !control.busy&&!control.anyRunning&&!!options?.gpus.length&&!!options.catalog.find(c=>c.id===kind)?.available&&
      !!tasks('bench-tasks').length&&(kind!=='libero_eval'||!!el('libero-eval-checkpoint').value);
  }
  function mountLaunch(){
    if(el('launch-libero'))return;
    const fields=document.createElement('fieldset');fields.id='launch-libero';fields.className='launch-fields';
    for(const child of [...el('bench-libero-form').children])if(!child.querySelector('button')&&!child.classList.contains('bench-message'))fields.append(child);
    el('launch-form').prepend(fields);
  }
  async function useCheckpoint(path){
    await work.loadOptions();el('libero-eval-checkpoint').value=path;
    if(el('libero-eval-checkpoint').value!==path)throw Error('当前设备没有此 LIBERO 权重');
    el('libero-eval-kind').value='libero_eval';chooseCheckpoint();evaluationMode();
    selectPage('launch');selectLaunchView('new');el('launch-plan').hidden=true;
  }
  window.liberoWorkflow={collectEvaluation,mountLaunch,useCheckpoint,available,options:updateOptions,buttons:state=>{control=state;updateLaunchAvailability();}};
  el('libero-eval-kind').onchange=evaluationMode;
  el('libero-eval-preset').onchange=evaluationPreset;
  el('libero-eval-checkpoint').onchange=chooseCheckpoint;
  el('bench-suite').addEventListener('change',()=>{if(el('libero-eval-kind').value==='libero_eval')el('bench-steps').max=options?.libero.horizons[el('bench-suite').value]||520;});
  if(work.options())updateOptions(work.options());
  evaluationMode();
})();
