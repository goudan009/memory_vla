"""Regression checks for stable, human-readable experiment directory identities."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "workbench/ui/unified_workbench.js"


def test_experiment_directory_labels():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js 18+ is required for directory label checks")
    major = int(subprocess.check_output([node, "--version"], text=True).strip().lstrip("v").split(".")[0])
    if major < 18:
        pytest.skip(f"Node.js {major} is too old for the existing workbench frontend; use Node.js 18+")
    subprocess.run([node, "--check", str(SOURCE)], check=True)
    src = SOURCE.read_text(encoding="utf-8")
    helpers = src[src.index("function evaluationPresentation("):src.index("function rebuild(")]
    helpers += src[src.index("const shortTrainPurposes="):src.index("function pendingEvaluationRows(")]
    setup = """
const assert=require('node:assert/strict');
const window={workbenchBenchmarks:{get:()=>null}};
const stateLabel=s=>({paused:'已暂停',failed:'异常',running:'运行中',complete:'已完成'})[s]||s;
const esc=s=>String(s);
const cache={evaluationCoverage:[]};
const checkpointByTraining=new Map();
const descendants=()=>[];
const getTrain=()=>null;
"""
    checks = r"""
const stage={kind:'eval',benchmark:'b1k2026',title:'Eval003',run:'13f3722320b6',folder:'foo/eval004',raw:{
 state:'running',evaluation_category:'running',evaluation_purpose:'抓袋 · 门打开干预',evaluation_budget_steps:4000,
 valid_episodes:0,planned_episodes:4,display_evaluation_name:'Eval003',physical_evaluation_name:'eval004',
 stage_protocol:'diagnostic-stage-v1',stage_summary:{units:[]}}};
stage.evaluationPresentation=evaluationPresentation(stage);
assert.equal(evalIdentityLabel(stage),'Eval003（暂定）');
assert.match(treeRowLabel(stage),/目录 eval004 · ID 13f37223/);
assert.match(treeRowLabel(stage),/抓袋 · 门打开干预/);
assert.equal(evaluationScore(stage.evaluationPresentation),null);
stage.raw={...stage.raw,state:'paused',evaluation_category:'partial',valid_episodes:2,stage_summary:{units:[{valid:2,success:1}]}};
stage.evaluationPresentation=evaluationPresentation(stage);
assert.equal(evalIdentityLabel(stage),'Eval003');
assert.equal(stage.evaluationPresentation.status,'部分完成 / 已暂停');
assert.equal(evaluationScore(stage.evaluationPresentation),'成功 1/2');
assert.match(treeRowLabel(stage),/2 \/ 4 回合/);
const bad={...stage,engineeringEvaluation:true,raw:{...stage.raw,state:'failed',evaluation_category:'no_valid_result',valid_episodes:0,stage_summary:{units:[]}}};
bad.evaluationPresentation=evaluationPresentation(bad);
assert.equal(evalIdentityLabel(bad),'工程记录 13f37223');
assert.equal(evaluationScore(bad.evaluationPresentation),null);
const full={kind:'eval',benchmark:'b1k2026',title:'Eval001',run:'full',raw:{state:'complete',evaluation_category:'complete',valid_episodes:2,planned_episodes:2,native_metrics:[{valid:true,success:true},{valid:true,success:false},{valid:false,success:true}]}};
full.evaluationPresentation=evaluationPresentation(full);
assert.equal(evaluationScore(full.evaluationPresentation),'成功 1/2');
const tr={kind:'train',benchmark:'b1k2026',title:'train_005',run:'b1k2026__v0__v00__train012',raw:{state:'complete',step:20000}};
assert.equal(stableTrainLabel(tr),'Train012');
assert.match(treeRowLabel(tr),/实测关节标签修复/);
assert.equal(checkpointLabel({raw:{step:10000,execution_run:'b1k2026__v0__v00__train009__correction001'}}),'10K 步 · 修正001');
"""
    subprocess.run([node, "-e", setup + helpers + checks], check=True)
