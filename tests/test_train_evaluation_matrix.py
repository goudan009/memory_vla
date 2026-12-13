import pathlib
import shutil
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]

def test_matrix_contract():
    node = shutil.which("node")
    assert node, "Node runtime required for dashboard tests"
    path = ROOT / "workbench/ui/training/dashboard.js"
    js = r"""
const assert = require('node:assert/strict');
const {matrixIdentity,matrixRows,matrixCell}=require(process.argv[1]);
const train='b1k2026__v0__v02__train001';
const stage='task040_1967bff4ce71';
const job=(id, valid, success, requested, state='complete',condition=null)=>({
 id,state,display_evaluation_name:id,checkpoint:'/nvme3/projects/memory_vla/Output/B1k2026/v0/v02/train001/step010000/checkpoint',
 stage_protocol:'diagnostic-stage-v1',stage_plan:{selection:{stage_ids:[stage],execution:'independent',language:'task'},door_condition:condition,stage_budget_steps:3000},
 stage_summary:{stages:[{stage_id:stage,execution:'independent',valid,success}]},planned_episodes:requested,
 valid_episodes:valid,seed:42,stage_records:Array.from({length:valid},(_,i)=>({valid:true,drift_detected:i===0,joint_limit_violation:false}))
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
assert.equal(matrixCell(rows,[train],15000,stage)[0].state,'waiting_resources');
assert.equal(matrixCell(rows,[train],20000,'full')[0].success,null);
assert.equal(matrixCell(rows,['other'],10000,stage).length,0);
const full=matrixRows({jobs:[{id:'full',state:'complete',checkpoint:jobs[0].checkpoint,planned_episodes:10,valid_episodes:2,native_metrics:[{success:true},{success:false},{valid:false,success:true}]}]})[0];
assert.equal(full.stage,'full');assert.equal(full.success,1);assert.equal(full.valid,2);assert.equal(full.drift,null);
"""
    subprocess.run([node, "-e", js, str(path)], check=True, cwd=ROOT)
