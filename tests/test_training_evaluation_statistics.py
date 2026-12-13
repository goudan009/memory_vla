"""Regression checks for training-scoped evaluation statistics (no GPU)."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_training_statistics():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js unavailable")
    source = ROOT / "workbench/ui/result_viewer.html"
    script = r"""
const assert = require('assert').strict;
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
for (const m of html.matchAll(/<script>([\s\S]*?)<\/script>/g)) new vm.Script(m[1]);
const start = html.indexOf("  let resultStatTrain=");
const end = html.indexOf("  window.workbenchComparisonData=",start);
assert(start >= 0 && end > start);
const prelude = '
const window={workbenchBenchmarks:{display:{directory:r=>r.directory}}};
const resultRaw=r=>r._raw, resultIdentity=r=>r.policy_identity||{};
const resultLabels=()=>new Map(), resultPurpose=()=> "抓袋", taskLabel=()=> "Task40";
const resultControl=()=> "chunk", resultNatureOf=()=> "research";
const resultType=()=>({id:"stage-independent",label:"独立阶段诊断"});
const resultIsStage=()=>true,resultStageName=()=> "抓袋",resultExecution=()=> "independent";
const stageRate=v=>String(v),esc=v=>String(v);
const elements=new Map();
const $=id=>{if(!elements.has(id))elements.set(id,{querySelectorAll:()=>[]});return elements.get(id);};
const visibleRuns=()=>runs.slice(0,1);
function make(v,train,step,planned,valid,condition,status="complete"){
 const version="V_"+v,run="b1k2026__v0__v"+v+"__train"+train;
 return {_benchmark:"b1k2026",_folder:run+"_"+step+"_"+planned,version,status,
 directory:[{kind:"family",label:"V_0"},{kind:"version",label:version},{kind:"train",label:"train_02"},{kind:"step",label:step}],
 _raw:{output:"/Output/B1k2026/v0/v"+v+"/train"+train+"/"+step,planned_episodes:planned,valid_episodes:valid,evaluation_condition:condition,evaluation_budget_steps:3000},
 _stage_summary:{stages:[{stage_id:"s",success:valid,attempted:valid,invalid:0,attempted_success_rate:1,not_reached:0}]}};
}
const a=make("00","009","10k",4,4,"open"),b=make("00","009","20k",10,10,null),c=make("02","002","20k",10,10,null),d=make("02","002","10k",4,2,"closed","running");
const runs=[a,b,c,d];
'.replace(/^/,'');
const checks = '
assert.equal(resultStatTrainIdentity(a).key,resultStatTrainIdentity(b).key);
assert.notEqual(resultStatTrainIdentity(a).key,resultStatTrainIdentity(c).key);
const rows=statisticRows(runs);
assert.equal(rows[0].values[15],4);
assert.equal(rows[0].values[17],"门打开");
assert.match(rows[1].group,/10 回合/);
assert.match(rows[3].group,/未完成/);
openTrainStatistics(a);
assert.match($("result-compare-content").innerHTML,/所选训练全部 2 条/);
assert.equal($("result-stat-train").value,resultStatTrainIdentity(a).key);
$("result-stat-peer").onchange({target:{value:resultStatTrainIdentity(c).key}});
assert.match($("result-compare-content").innerHTML,/所选训练全部 4 条/);
assert.match($("result-compare-content").innerHTML,/vs/);
';
vm.runInNewContext(prelude+html.slice(start,end)+checks,{assert});
"""
    # The test harness uses JS template literals for multiline stubs.
    script = script.replace("const prelude = '\n", "const prelude = " + chr(96) + "\n").replace("\n'.replace(/^/,'');", "\n" + chr(96) + ";").replace("const checks = '\n", "const checks = " + chr(96) + "\n").replace("\n';\nvm.run", "\n" + chr(96) + ";\nvm.run")
    version = subprocess.check_output([node, "--version"], text=True).strip()
    if int(version.lstrip("v").split(".")[0]) < 18:
        pytest.skip("Full workbench JavaScript requires modern Node.js (18+); found " + version)
    result = subprocess.run([node, "-e", script, str(source)], text=True, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr
