"""CPU-only JavaScript checks for bounded result hydration and selection readiness."""
import json
from pathlib import Path
import shutil
import subprocess
import pytest

ROOT=Path(__file__).resolve().parents[1]
NODE=shutil.which("node") or "/home/1024201092WYH/.nvm/versions/node/v22.23.1/bin/node"

def run_js(script):
    if not Path(NODE).is_file():
        pytest.skip("Node runtime unavailable")
    result=subprocess.run([NODE],input=script,text=True,capture_output=True,timeout=20)
    assert result.returncode==0,result.stdout+result.stderr

def test_native_metric_reads_are_bounded_deduplicated_and_job_scoped():
    path=json.dumps(str(ROOT/"workbench/ui/workbench_adapters.js"))
    run_js("const api=require("+path+");\n"+r"""
const assert=require('node:assert/strict');
(async()=>{
  let active=0,peak=0;
  const values=await api.mapBounded([1,2,3,4,5],2,async n=>{
    peak=Math.max(peak,++active);await new Promise(r=>setTimeout(r,3));active--;return n*2;
  });
  assert.deepEqual(values,[2,4,6,8,10]);assert.equal(peak,2);
  const enrich=api.get('b1k2026').results.enrich;
  const job={id:'one',folder:'one',native_metrics:[{},{}],native_episode_keys:['a','b'],
    artifacts:[{path:'a',url:'/api/launch/artifact?run=same&path=a'},{path:'b',url:'/api/launch/artifact?run=same&path=b'}]};
  let reads=0;
  const read=async()=>{reads++;await new Promise(r=>setTimeout(r,5));return {time:{simulator_time:5},workbench:{legacy_task_progress:.7}}};
  const [a,b]=await Promise.all([enrich(job,read),enrich(job,read)]);
  assert.equal(reads,2);assert.deepEqual(a,b);assert.equal(a.native_metrics[0].legacy_task_progress,.7);
  await enrich({...job,id:'two',folder:'two'},read);assert.equal(reads,4);
  const retry={...job,id:'retry'};let failed=0;
  await enrich(retry,async()=>{failed++;throw Error('temporary');});
  assert.equal(failed,2);await enrich(retry,read);assert.equal(reads,6);
})().catch(e=>{console.error(e);process.exitCode=1;});
""")

def test_native_selection_waits_only_for_base_and_js_parses():
    source=(ROOT/"workbench/ui/benchmark_workbench.js").read_text()
    run_js("new Function("+json.dumps(source)+");")
    # Isolate actual selection callback with a delayed enrichment promise.
    body=source.split("window.benchmarkWorkbench={showResultMatrix,selectRun:async target=>{",1)[1].split("},restoreFromURL:",1)[0]
    run_js(r"""
const assert=require('node:assert/strict');
let benchmark='b1k2026',page='results',nativeRecords=[],nativeSelected=null,nativeEpisode=9,nativeTab='other',nativeSelectionRevision=0;
let nativeBaseReady,ready,rendered=[];
const els=new Map(),el=id=>{if(!els.has(id))els.set(id,{});return els.get(id);};
const renderNativeResults=()=>rendered.push(nativeSelected),nativePollDue=()=>false;
function refreshNative(){nativeBaseReady=new Promise(r=>ready=r);return new Promise(()=>{});}
const selectRun=async target=>{"""+body+r"""};
(async()=>{
  const selection=selectRun({run:'target'});
  nativeRecords=[{_raw:{id:'target'}}];ready(true);
  await Promise.race([selection,new Promise((_,reject)=>setTimeout(()=>reject(Error('blocked on enrichment')),100))]);
  assert.deepEqual(rendered,['target']);assert.equal(nativeEpisode,0);
  await selectRun({run:'target'});assert.equal(rendered.length,2);
})().catch(e=>{console.error(e);process.exitCode=1;});
""")
