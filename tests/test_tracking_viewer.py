"""Viewer wiring and historical mapping regression."""
import json
import re
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch
import pytest
from workbench.artifacts.r1pro_control_pose import attach, NAMES, GROUPED_NAMES

def data(audit=None):
    return dict(available=True,scope="full_task",identity={"motion_sha256":"x"},summary={},
        curves={"applied_physical_action":[[0.]*23]*2,"joint_positions":[[0.]*28]*2},
        failure_timeline={"joint_mapping_audit":audit})

def test_supported_historical_layout_joins_quality_and_pose():
    sample=data({"status":"candidate_supported","candidate_layout":"grouped"})
    fake={"joints":[{"name":"right_arm_joint1","index":NAMES.index("right_arm_joint1")}]}
    with patch("workbench.artifacts.r1pro_control_pose._pose_model",return_value=fake),patch(
            "workbench.artifacts.r1pro_control_pose.ASSET",Path(__file__)):
        view=attach(sample,{})["r1pro_control"]
    assert view["state_available"]
    assert view["provenance"]=="historical_layout_candidate"
    assert view["controls"][15]["state_indices"]==[GROUPED_NAMES.index("right_arm_joint1")]
    assert view["pose_model"]["joints"][0]["index"]==GROUPED_NAMES.index("right_arm_joint1")
    assert fake["joints"][0]["index"]==NAMES.index("right_arm_joint1")
    assert not attach(data({"status":"unverified","candidate_layout":"interleaved"}),{})["r1pro_control"]["state_available"]
    assert not attach(data(),{})["r1pro_control"]["state_available"]

def test_runtime_name_order_can_be_bound():
    sample=data()
    sample["summary"]["joint_mapping"]=[dict(name=n) for n in GROUPED_NAMES]
    view=attach(sample,{})["r1pro_control"]
    assert view["state_available"] and view["provenance"]=="runtime_joint_names"
    assert view["controls"][15]["state_indices"]==[GROUPED_NAMES.index("right_arm_joint1")]

def test_viewer_inline_scripts_and_event_seek():
    node=shutil.which("node") or shutil.which("nodejs")
    if not node:pytest.skip("node unavailable in registered service runtime")
    probe=subprocess.run([node,"--check"],input="const x={}; x?.value ?? 0;",text=True,capture_output=True)
    if probe.returncode!=0:pytest.skip("registered Node lacks modern browser JavaScript syntax; run this regression with a modern Node")
    html=(Path(__file__).resolve().parents[1]/"workbench/ui/result_viewer.html").read_text()
    scripts=re.findall(r"<script\b[^>]*>(.*?)</script>",html,re.S|re.I)
    assert scripts
    for script in scripts:
        if script.strip():
            p=subprocess.run([node,"--check"],input=script,text=True,capture_output=True)
            assert p.returncode==0,p.stderr
    a=html.index("  const trackingKinds=")
    b=html.index("  function diagFailureTimeline",a)
    c=html.index("  function diagR1Comparison(")
    d=html.index("  function diagR1Quality(",c)
    js=html[a:b]+html[c:d]+r"""
const assert=require('node:assert/strict');
const diagFinite=Number.isFinite;
const diagR1Clip=(v,lo,hi)=>Math.min(hi,Math.max(lo,v));
const diagnosticVideo=()=>({pause(){}});
let seekTick=null,drawn=0,plot=null;
const diagnosticSeekVideo=(s,t)=>{seekTick=t};
const m={id:'right_arm_joint1',group:'right_arm',index:15,state_indices:[11],kind:'angle',lower:-255,upper:75,label:'J1'};
let a1=Array(23).fill(0),a2=a1.slice(),a3=a1.slice(),q1=Array(28).fill(0),q2=q1.slice(),q3=q1.slice();
a1[15]=-.2;a2[15]=-.4;a3[15]=-.6;q1[11]=-.1;q2[11]=-.3;q3[11]=-.5;
const e={kind:'tracking_resistance',start_tick:10,end_tick:20,evidence:{joint:m.id,peak_tick:15,window_start_tick:10,window_end_tick:20}};
const s={data:{r1pro_control:{controls:[m],state_available:true},summary:{control_steps:200},curves:{action_control_tick:[10,15,20],control_tick:[10,16,20],applied_physical_action:[a1,a2,a3],joint_positions:[q1,q2,q3]},failure_timeline:{events:[e]}},draw(){drawn++}};
let diagnosticSelection=s;
diagTrackingSeek(s,e,true);
assert.equal(s.r1id,m.id);assert.equal(s.behaviorView,'quality');assert.equal(s.qualityMetric,'compare');assert.equal(seekTick,15);assert.equal(drawn,1);
const diagnosticNode=()=>({append(){},style:{}});
const body={append(){}};
const diagEmpty=()=>{throw Error('unexpected empty')};
const diagExplain=()=>{};
const diagFocusFacts=()=>{};
const diagFocusPlot=(parent,title,ticks,series,selection,draw,opts)=>{plot={ticks,series,opts}};
diagR1Comparison(body,s.data,s,s.draw,m,false);
assert.deepEqual(plot.ticks,[10,20]); // no false pairing at 15 vs 16
assert.equal(plot.series.length,2);
assert.equal(plot.opts.bands.length,1);
diagR1Comparison(body,s.data,s,s.draw,m,true);
assert.equal(plot.series.length,1);
assert.ok(Math.abs(plot.series[0].values[0]+.1*180/Math.PI)<1e-9);
"""
    p=subprocess.run([node],input=js,text=True,capture_output=True)
    assert p.returncode==0,p.stderr
