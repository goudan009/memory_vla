"""CPU-only JavaScript checks for bounded result hydration and selection readiness."""
import json
from pathlib import Path
import shutil
import subprocess
import pytest

ROOT=Path(__file__).resolve().parents[1]
CANDIDATES=["/home/1024201092WYH/.nvm/versions/node/v22.23.1/bin/node",shutil.which("node")]
NODE=next((p for p in CANDIDATES if p and Path(p).is_file()),None)

def run_js(script):
    if NODE is None:
        pytest.skip("Node runtime unavailable")
    result=subprocess.run([NODE],input=script,text=True,capture_output=True,timeout=20)
    assert result.returncode==0,result.stdout+result.stderr

def test_native_metric_reads_are_bounded_deduplicated_and_job_scoped():
    source=(ROOT/"workbench/ui/workbench_adapters.js").read_text()
    helpers=source.split("  const nativeMetricCache=new Map();",1)[1].split("  function groupNativeResults",1)[0]
    # Run the exact new functions even on the isolated legacy Node runtime.
    run_js("const nativeMetricCache=new Map();"+helpers+r"""
const assert=require('assert').strict;
(async()=>{
  let active=0,peak=0;
  const values=await mapBounded([1,2,3,4,5],2,async n=>{
    peak=Math.max(peak,++active);await new Promise(r=>setTimeout(r,3));active--;return n*2;
  });
  assert.deepEqual(values,[2,4,6,8,10]);assert.equal(peak,2);
  let reads=0;
  const read=async()=>{reads++;await new Promise(r=>setTimeout(r,5));return {value:reads};};
  const [a,b]=await Promise.all([cachedNativeMetric('one',read),cachedNativeMetric('one',read)]);
  assert.equal(reads,1);assert.deepEqual(a,b);
  await cachedNativeMetric('two',read);assert.equal(reads,2);
  let failed=0;
  try{await cachedNativeMetric('retry',async()=>{failed++;throw Error('temporary');});}catch(e){}
  assert.equal(failed,1);await cachedNativeMetric('retry',read);assert.equal(reads,3);
  nativeMetricCache.get('one').at=0;await cachedNativeMetric('one',read);assert.equal(reads,4);
  for(let i=0;i<140;i++)await cachedNativeMetric('item'+i,async()=>i);
  assert.equal(nativeMetricCache.size,128);assert.equal(nativeMetricPending.size,0);
})().catch(e=>{console.error(e);process.exitCode=1;});
""")
    assert "JSON.stringify([job.id,job.folder,job.checkpoint_sha256,url.href])" in source
    assert "mapBounded(job.native_metrics||[],2," in source

def test_native_selection_waits_only_for_base():
    source=(ROOT/"workbench/ui/benchmark_workbench.js").read_text()
    body=source.split("window.benchmarkWorkbench={showResultMatrix,selectRun:async target=>{",1)[1].split("},restoreFromURL:",1)[0]
    run_js(r"""
const assert=require('assert').strict;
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

def test_modern_runtime_checks_full_frontend_when_available():
    if NODE is None:
        pytest.skip("Node runtime unavailable")
    version=subprocess.check_output([NODE,"--version"],text=True).strip()
    if int(version.lstrip("v").split(".")[0])<18:
        pytest.skip("Full frontend syntax requires Node >=18; isolated functions tested separately")
    for path in ("workbench/ui/benchmark_workbench.js","workbench/ui/workbench_adapters.js"):
        run_js("new Function("+json.dumps((ROOT/path).read_text())+");")


def test_diagnostic_profile_switch_during_initial_read():
    source=(ROOT/"workbench/ui/result_viewer.html").read_text()
    helpers=source.split("  function diagProfile(selection)",1)[1].split("  function renderEpisodeDiagnostic",1)[0]
    loader=source.split("  async function loadEpisodeDiagnostic(refresh=false)",1)[1].split("  function renderEpisodeSelection",1)[0]
    # Modern syntax in this isolated function is limited to object spread.
    run_js(r"""
const assert=require('assert').strict;
let diagnosticSelection={key:'a',target:{run:'a'},tab:'behavior',loaded:false,pending:false};
let diagnosticGeneration=1,diagnosticAbort=null,diagEpisodeCache=new Map();
const calls=[],pending=[];
const fetch=async(url)=>{calls.push(url);return new Promise(resolve=>pending.push(resolve));};
const AbortController=class{constructor(){this.signal={}}abort(){}};
const URLSearchParams=class{constructor(o){this.o=o}toString(){return 'profile='+this.o.profile}};
const status={textContent:'',replaceChildren(){}},$=()=>status;
const diagAwaitingNative=()=>false,diagnosticNode=()=>({});
const renderEpisodeDiagnostic=(data,s)=>{s.data=data};
function diagProfile(selection)"""+helpers+"async function loadEpisodeDiagnostic(refresh=false)"+loader+r"""
(async()=>{
  const first=loadEpisodeDiagnostic();
  diagnosticSelection.tab='visual';
  await loadEpisodeDiagnostic();
  assert.equal(calls.length,1);
  pending.shift()({ok:true,json:async()=>({available:true,diagnostic_profile:'behavior'})});
  await first;
  assert.equal(calls.length,2);assert(calls[1].endsWith('profile=full'));
  pending.shift()({ok:true,json:async()=>({available:true,native_capture:{}})});
  await new Promise(r=>setTimeout(r,0));
  assert.equal(diagnosticSelection.loadedProfile,'full');
  diagnosticSelection.tab='behavior';await loadEpisodeDiagnostic();
  assert.equal(calls.length,2);
})().catch(e=>{console.error(e);process.exitCode=1;});
""")
