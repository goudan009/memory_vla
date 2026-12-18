import ast
import json
import os
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def test_live_stage_progress(tmp_path):
    source=(ROOT/'evaluation/scripts/groot_web_launch.py').read_text()
    tree=ast.parse(source)
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_live_stage_progress')
    node.decorator_list=[]
    ns=dict(Path=Path,os=os,time=time,json=json)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<progress>','exec'),ns)
    progress=ns['_live_stage_progress']
    for env in ('env01','env02'):
        (tmp_path/env).mkdir()
    a=tmp_path/'env01'/'evaluator.log'
    a.write_text('STAGE_PROGRESS {"tick":120,"elapsed_s":44,"mean_seconds":{"infer":0.2}}\n')
    b=tmp_path/'env02'/'evaluator.log'
    b.write_text('STAGE_PROGRESS {"tick":3000}\nSTAGE_MILESTONE {"event":"unit_start","tick":0}\n')
    rows=progress(tmp_path)
    assert rows[0]['tick']==120 and rows[0]['phase']=='executing'
    assert rows[1]['tick']==0 and rows[1]['phase']=='restoring'
    a.write_text('STAGE_MILESTONE {"event":"unit_stop","tick":3000}\n')
    assert progress(tmp_path)[0]['phase']=='between_units'

    (tmp_path/'env01'/'runner.json').write_text(json.dumps({'state':'complete','evaluator_returncode':0}))
    rows=progress(tmp_path)
    assert rows[0]['phase']=='complete' and rows[0]['returncode']==0
    assert rows[1]['phase']=='restoring'


def test_trace_progress_uses_actual_unit_and_stops(tmp_path):
    source=(ROOT/'evaluation/scripts/groot_web_launch.py').read_text()
    tree=ast.parse(source)
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_trace_unit_progress')
    node.decorator_list=[]
    ns=dict(Path=Path,os=os,time=time,json=json)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<trace>', 'exec'),ns)
    progress=ns['_trace_unit_progress']
    folder=tmp_path/'progress';folder.mkdir()
    trace=folder/'unit2.jsonl'
    trace.write_text(json.dumps({'event':'unit_start','unit_id':'unit2','control_tick':0})+'\n'+json.dumps({'event':'step','control_tick':701})+'\n')
    assert progress(tmp_path)['unit_id']=='unit2'
    assert progress(tmp_path)['tick']==701
    with trace.open('a') as f:f.write(json.dumps({'event':'unit_stop','control_tick':701})+'\n')
    assert progress(tmp_path) is None


def test_attach_live_progress_preserves_verified_segments(tmp_path):
    source=(ROOT/'evaluation/scripts/groot_web_launch.py').read_text()
    tree=ast.parse(source)
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_attach_live_stage_progress')
    ns={}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<attach>','exec'),ns)
    from types import SimpleNamespace
    envs=[{'environment':'env01','segments':[{'unit_id':'u1','state':'running','tick':12,'budget':3000}]}]
    manager=SimpleNamespace(_live_stage_progress=lambda *args:envs)
    row={}
    plan={'units':[{'unit_id':'u1','seed':42},{'unit_id':'u2','seed':43}]}
    ns['_attach_live_stage_progress'](manager,row,tmp_path,plan)
    assert row['live_stage_progress']==envs
    assert row['episode_segments'][0]['tick']==12
    assert row['episode_segments'][1]=={'unit_id':'u2','seed':43,'state':'unknown'}
    def fail(*args):
        raise ValueError('missing telemetry')
    manager._live_stage_progress=fail
    row={'stage_summary':{'recorded_units':1}}
    ns['_attach_live_stage_progress'](manager,row,tmp_path,plan)
    assert row['stage_summary']=={'recorded_units':1}
    assert row['live_stage_progress_error']=='ValueError'


def test_compact_frontend_aggregate_fallback():
    import subprocess
    import shutil
    import pytest
    node=shutil.which('node')
    if node is None:
        pytest.skip('node runtime unavailable')
    version_probe=subprocess.run([node,'-e','const x={}; if ((x?.a ?? 1)!==1) process.exit(1)'],capture_output=True,text=True,timeout=10)
    if version_probe.returncode!=0:
        pytest.skip('Node runtime does not support the existing browser JavaScript syntax')
    source=(ROOT/'workbench/ui/workbench_shell.js').read_text()
    def section(start,end):
        return source[source.index(start):source.index(end,source.index(start))]
    js=(
        "const assert=require('node:assert/strict');\n"
        +"const number=v=>v!==null&&v!==undefined&&v!==''&&Number.isFinite(Number(v))?Number(v):null;\n"
        +"const kinds={training:'训练'};\n"
        +section('  function jobIdentity(j){','  function evalPurpose(j){')
        +section('  function evaluationStats(j){','  function pendingPlans(')
        +section('  function episodeSegments(j){','  function compactEvaluation(')
        +"""
        assert.equal(jobIdentity({_kind:'training',id:'b1k2026__act__task40__engineering004'}),'ACT · Train004');
        const old={stage_protocol:'diagnostic-stage-v1',valid_episodes:6,planned_episodes:10,
            stage_summary:{units:[{valid:6,success:2}]},native_metrics:[]};
        const s=episodeSegments(old);
        assert.equal(s.length,10);
        assert.equal(s.filter(x=>x.state==='success').length,2);
        assert.equal(s.filter(x=>x.state==='failure').length,4);
        assert.equal(s.filter(x=>x.state==='unknown').length,4);
        assert(s.every(x=>x.aggregate));
        assert(episodeSegments({planned_episodes:10,stage_protocol:'diagnostic-stage-v1',
            valid_episodes:6,native_metrics:[]}).every(x=>x.state==='unknown'));
        const live=Array.from({length:10},()=>({state:'waiting'}));
        live[3]={state:'running',tick:100,budget:3000};
        assert.equal(episodeSegments({...old,episode_segments:live})[3].tick,100);
        const evidence=evaluationStats({valid_episodes:9,metrics:{episodes_valid:9,episodes_successful:7},
            native_metrics:[{valid:true,success:true},{valid:true,success:false},{success:true}]});
        assert.deepEqual(evidence,{valid:2,success:1,planned:null},'known episode evidence wins over stale aggregates');
        assert.deepEqual(evaluationStats({native_metrics:[{valid:false,success:false}]}),
            {valid:0,success:null,planned:null},'no valid outcomes is not a zero-success score');
        """
    )
    result=subprocess.run([node,'-e',js],capture_output=True,text=True,timeout=10)
    assert result.returncode==0, result.stdout+'\n'+result.stderr
