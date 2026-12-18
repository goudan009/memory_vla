import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]

def test_matrix_contract():
    node = shutil.which("node")
    if not node or int(subprocess.check_output([node, "-p", "process.versions.node"], text=True).split(".")[0]) < 18:
        pytest.skip("Dashboard contract tests require Node 18+ (modern browser syntax)")
    path = ROOT / "workbench/ui/training/dashboard.js"
    js = r"""
const assert = require('node:assert/strict');
const {matrixIdentity,matrixRows,matrixCell,matrixProtocolKey}=require(process.argv[1]);
const train='b1k2026__v0__v02__train001';
const stage='task040_1967bff4ce71';
const job=(id, valid, success, requested, state='complete',condition=null)=>({
 id,state,display_evaluation_name:id,checkpoint:'/nvme3/projects/memory_vla/Output/B1k2026/v0/v02/train001/step010000/checkpoint',
 stage_protocol:'diagnostic-stage-v1',stage_plan:{selection:{stage_ids:[stage],execution:'independent',language:'task'},door_condition:condition,stage_budget_steps:3000,bundle_job:'capture'},
 stage_summary:{stages:[{stage_id:stage,execution:'independent',valid,success}]},planned_episodes:requested,
 valid_episodes:valid,seed:42,control_mode:'temporal_ensemble',stage_records:Array.from({length:valid},(_,i)=>({valid:true,drift_detected:i===0,joint_limit_violation:false}))
});
assert.deepEqual(matrixIdentity(job('a',10,1,10)),{run:train,step:10000});
assert.equal(matrixIdentity({checkpoint:'/x/train001/step010000'}),null);
assert.deepEqual(matrixIdentity({checkpoint:'/x/Output/B1k2026/v0/v00/train012/continuations/append001/step020000/checkpoint'}),{run:'b1k2026__v0__v00__train012__append001',step:20000});
const jobs=[job('old',4,4,4),job('formal',10,2,10),job('door-closed',10,1,10,'complete','closed'),job('paused',0,0,10,'paused'),{...job('engineering',10,10,10),engineering_smoke:true}];
const coverage=[{run:train,step:15000,scope:'stage',stage_ids:[stage],queue_state:'waiting_resources',requested:10,valid:0},{run:train,step:20000,scope:'full',queue_state:'waiting_resources',requested:10,valid:0}];
const rows=matrixRows({jobs,evaluation_coverage:coverage});
assert.equal(rows.length,6);
const cells=matrixCell(rows,[train],10000,stage);
assert.equal(cells.length,4);
assert.equal(cells[0].requested,10);
assert.equal(cells[0].valid,10);
assert.equal(cells[0].drift,1);
assert.equal(cells[0].limits,0);
assert.notEqual(matrixProtocolKey(rows.find(r=>r.id==='formal')),matrixProtocolKey(rows.find(r=>r.id==='door-closed')));
assert.equal(matrixProtocolKey({...rows.find(r=>r.id==='formal'),seed:null}),null);
assert.equal(matrixCell(rows,[train],15000,stage)[0].state,'waiting_resources');
assert.equal(matrixCell(rows,[train],20000,'full')[0].success,null);
assert.equal(matrixCell(rows,['other'],10000,stage).length,0);
const short=matrixRows({jobs:[job('short',3,2,3)]});
assert.equal(short.length,1);assert.equal(matrixCell(short,[train],10000,stage)[0].valid,3);
const full=matrixRows({jobs:[{id:'full',state:'complete',checkpoint:jobs[0].checkpoint,planned_episodes:3,valid_episodes:2,successful_episodes:1,native_metrics:[{success:true},{success:false},{valid:false,success:true}]}]})[0];
assert.equal(full.stage,'full');assert.equal(full.success,1);assert.equal(full.valid,2);assert.equal(full.drift,null);
const realShape=matrixRows({jobs:[{id:'live-shape',state:'complete',task_id:'make_microwave_popcorn',checkpoint:jobs[0].checkpoint,evaluation_stage_ids:[stage],valid_episodes:10,planned_episodes:10,metrics:{episodes_valid:10,episodes_successful:1,protocol:'diagnostic-stage-v1'},episodes:Array.from({length:10},(_,i)=>({seed:42+i,valid:true,sequence_success:i===0,steps:3000}))}]})[0];
assert.equal(realShape.success,1);assert.equal(realShape.valid,10);assert.equal(realShape.drift,null);
"""
    subprocess.run([node, "-e", js, str(path)], check=True, cwd=ROOT)
