
import shutil
import subprocess
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
def test_training_evaluation_overview():
    node=shutil.which("node")
    if not node or int(subprocess.check_output([node,"--version"],text=True).lstrip("v").split(".")[0])<18:
        pytest.skip("Node 18+ required")
    src=(ROOT/"workbench/ui/unified_workbench.js").read_text()
    subprocess.run([node,"--check",str(ROOT/"workbench/ui/unified_workbench.js")],check=True)
    helpers=src[src.index("const overviewStages="):src.index("function renderTrainingOverview(")]
    checks=r"""
const assert=require('node:assert/strict');
const weight={path:'/new',raw:{step:10000,sha:'new'}};
const make=(id,sha,count,category)=>({id,run:id,weight,raw:{checkpoint_sha256:sha,state:'complete',evaluation_category:category,evaluation_stage_ids:['task040_1967bff4ce71']},evaluationPresentation:{stage:true,count,total:4,success:0}});
const model=overviewModel([weight],[make('a','new',4,'complete'),make('a','new',4,'complete'),make('b','old',10,'complete'),make('c','new',0,'no_valid_result'),make('e','new',3,'engineering')],[{run:'run',step:10000,job_id:'a',queue_state:'complete'},{run:'run',step:20000,scope:'full',queue_state:'waiting_checkpoint',requested:4}],['run']);
assert.equal(model.valid,4);assert.equal(model.archived.length,1);assert.equal(model.rows.length,3);
const missing={...make('historic','old',10,'complete'),weight:{path:'/old',raw:{step:2000,recordedReference:true}}};
const verified=overviewModel([weight],[missing,make('a','new',4,'complete')],[],['run'],null,true);
assert.equal(verified.valid,4);assert.equal(verified.archived.length,1);
assert.equal(model.queues.length,1);assert.equal(model.pending.length,1);assert.deepEqual(model.steps,[10000,20000]);
"""
    subprocess.run([node,"-e",helpers+checks],check=True)
def test_overview_mount_and_queue_configuration():
    html=(ROOT/"workbench/ui/unified_workbench.html").read_text()
    assert 'id="train-overview"' in html
    from workbench.experiments.evaluation_ledger import coverage
    row=coverage([], [dict(id='p',run='r',config=dict(scope='full',episodes=4,diagnostic_mode='video',seed=42,inference_gpus=[0]),items={'10000':dict(step=10000,state='waiting_resources')})])[0]
    assert row['diagnostic_mode']=='video' and row['requested']==4 and row['inference_gpus']==[0] and row['seed']==42
