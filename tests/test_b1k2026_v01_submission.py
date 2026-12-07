import copy
import json
from pathlib import Path
from unittest.mock import patch
import pytest
from benchmarks.b1k2026.training.geometry_submission import validate_recipe,read_verified
from benchmarks.b1k2026.identity import run_id,parse_checkpoint_id,checkpoint_id
from benchmarks.b1k2026.artifact_paths import run_directory,artifact_root_from_output
from train.run_identity import validate_run_identity


def recipe():
    return dict(version='V_0_1',run_id=run_id(1,'v01'),gpus=[2,3],microbatch=8,effective_batch=64,
        seed=42,observation_stride=1,sampling_phase=0,video_backend='torchcodec',
        decode_only_used_frames=True,gradient_checkpointing=True,checkpoint_steps=[4000,6000,12000,20000],
        engineering_only=False,finetune=dict(tune_llm=False,tune_visual=False,tune_projector=True,
        tune_diffusion_model=True,state_dropout_prob=.2,global_batch_size=16,gradient_accumulation_steps=4,
        dataloader_num_workers=0,learning_rate=1e-5,weight_decay=1e-5,warmup_ratio=0,max_steps=20000,
        save_steps=2000,shard_size=1024,episode_sampling_rate=.1,num_shards_per_epoch=100000),
        training=dict(optim='adamw_torch_fused',lr_scheduler_type='constant',max_grad_norm=1,
        bf16=True,tf32=True,fp16=False,logging_steps=10,save_total_limit=0,save_only_model=False,
        eval_strategy='no',use_ddp=True))


def test_version_identity_path_checkpoint_isolation():
    run=run_id(1,'v01')
    assert validate_run_identity(run,'V_0_1')['model_version']=='V_0_1'
    assert parse_checkpoint_id(checkpoint_id(run,4000))['model_version']=='v01'
    assert run_directory('/tmp/project',run)==Path('/tmp/project/Output/B1k2026/v0/v01/train001')
    assert artifact_root_from_output(run_directory('/tmp/project',run)).name=='v01'
    assert run_directory('/tmp/project',run_id(1)).parent.name=='v00'
    with pytest.raises(ValueError): validate_run_identity(run,'V_0_0')


def test_approved_recipe_exact_and_bounded_engineering():
    r=recipe(); validate_recipe(r)
    for section,key,value in [('finetune','state_dropout_prob',0),('finetune','learning_rate',1e-4),
                              ('training','lr_scheduler_type','cosine')]:
        bad=copy.deepcopy(r);bad[section][key]=value
        with pytest.raises(ValueError):validate_recipe(bad)
    for key,value in [('gpus',[0,1]),('effective_batch',128),('checkpoint_steps',[4000,20000])]:
        with pytest.raises(ValueError):validate_recipe(dict(r,**{key:value}))
    validate_recipe(dict(r,engineering_only=True,preflight_only=True,stop_after_steps=4,pause_after_steps=2))


def test_receipt_hash_is_verified_not_a_boolean(tmp_path):
    p=tmp_path/'receipt.json';p.write_text('{"passed":true}')
    with pytest.raises(ValueError,match='SHA256'):
        read_verified(dict(path=str(p),sha256='0'*64))


def test_formal_start_checks_scientific_gate_before_creating_job(tmp_path):
    from benchmarks.b1k2026.training.workbench import V12TrainingManager
    import threading
    from contextlib import nullcontext
    m=V12TrainingManager.__new__(V12TrainingManager);m.lock=threading.RLock()
    m._dispatch_lock=lambda:nullcontext()
    m.prepare=lambda _:dict(version='V_0_1',output=str(tmp_path/'not-created'))
    with patch('benchmarks.b1k2026.training.geometry_submission.verify_geometry',
               side_effect=ValueError('historical_K_scientific_decision_required')):
        with pytest.raises(ValueError,match='historical_K'):
            m.start({})
    assert not (tmp_path/'not-created').exists()
