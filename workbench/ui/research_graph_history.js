(function(){
 'use strict';
 const unavailable='暂时无法核对来源；这不代表评估失败，也不计入成绩。';
 const labels={
  schedule_only:'调度记录',archive_reference:'历史档案',unverified:'待核验',unavailable:'未定位原记录'
 };
 function paint(container, data){
  const records=new Map((Array.isArray(data?.members)?data.members:[]).map(row=>[row.record,row]));
  for(const el of container.querySelectorAll('[data-graph-historical-record]')){
   const row=records.get(el.dataset.graphHistoricalRecord);
   if(!row||!labels[row.state]){el.textContent=unavailable;continue;}
   const desc=[labels[row.state],row.source?.label,row.message].filter(Boolean).join(' · ');
   el.textContent=desc;
   if(row.source?.path||row.source?.archive_path) el.title=row.source.path||row.source.archive_path;
  }
  for(const el of container.querySelectorAll('[data-graph-archive-conclusion]')){
   const original=el.querySelector('[data-graph-original-conclusion]');
   const status=el.querySelector('[data-graph-conclusion-message]');
   const showOriginal=data?.archive_conclusion===false;
   if(original)original.hidden=!showOriginal;
   if(status){
    status.hidden=showOriginal;
    status.textContent=data?.archive_conclusion?'此组有尚未核实的历史引用，请以可打开的原生评估为准。':unavailable;
   }
  }
 }
 async function show(container,group){
  if(!container||!container.querySelector('[data-graph-historical-record]'))return;
  const turn=Symbol();
  container._graphHistoryRead=turn;
  const controller=new AbortController();
  const timer=setTimeout(()=>controller.abort(),7000);
  try{
   const response=await fetch('/api/research-graph/history?group='+encodeURIComponent(group),
     {cache:'no-store',signal:controller.signal});
   if(!response.ok)throw new Error('历史来源暂不可用');
   const data=await response.json();
   if(data.group!==group)throw new Error('历史来源范围不符');
   if(container._graphHistoryRead===turn)paint(container,data);
  }catch{
   if(container._graphHistoryRead===turn)paint(container,null);
  }finally{clearTimeout(timer);}
 }
 window.WorkbenchExperimentHistory=Object.freeze({show});
})();
