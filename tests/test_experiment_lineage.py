"""CPU-only experiment identity tests."""
import copy
from benchmarks.b1k2026.training.experiment_lineage import continuation_lineage
from benchmarks.b1k2026.identity import allocate_train_number

def sample():
    parent = dict(run_id='b1k2026__v0__v00__train007', recipe_sha256='parent',
        optimizer_steps=6000, batch=dict(world_size=2, microbatch=8, accumulation=4,effective=64),
        request=dict(finetune=dict(learning_rate=1e-4,max_steps=6000,save_steps=2000),
                     training=dict(lr_scheduler_type='constant',save_total_limit=2),
                     notes='parent',gpus=[0,1]))
    child = copy.deepcopy(parent)
    child.update(optimizer_steps=12000, continuation=dict(parent_recipe_sha256='parent',
        parent_step=6000,parent_checkpoint='/fixture/step006000/checkpoint'))
    child['request']['finetune']['max_steps']=12000
    child['request']['notes']='append'
    child['request']['gpus']=[2,3]
    child['request']['training']['save_total_limit']=0
    return parent,child

def test_identical_parameters_merge():
    parent,child=sample()
    assert continuation_lineage(child,parent)['same_parameters'] is True

def test_changed_parameters_split():
    parent,child=sample()
    child['request']['finetune']['learning_rate']=5e-5
    assert continuation_lineage(child,parent)['changed_parameters']==['request.finetune.learning_rate']
    child['batch']['world_size']=1
    assert 'batch.world_size' in continuation_lineage(child,parent)['changed_parameters']

def test_missing_identity_is_not_merged():
    parent,child=sample()
    assert continuation_lineage(child,None)['same_parameters'] is None
    parent['recipe_sha256']='different'
    assert continuation_lineage(child,parent)['same_parameters'] is None

def test_new_experiment_number_is_reserved(tmp_path):
    root=tmp_path/'train001'
    phase=root/'continuations'/'append001'
    phase.mkdir(parents=True)
    (phase/'job.json').write_text('{"experiment_training_number":2}')
    assert allocate_train_number(tmp_path)==3
