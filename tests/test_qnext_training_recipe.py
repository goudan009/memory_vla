import pytest
from benchmarks.b1k2026.training.quantile_baseline import QNEXT_RECIPE, BASE, BASE_SHA, validate_recipe, selected
from benchmarks.b1k2026.data.realized_a100 import MANIFEST,PARENT

def request():
    return dict(version='V_0_0',run_id='b1k2026__v0__v00__train024',engineering_only=False,formal_training_number=24,
        paired_baseline=QNEXT_RECIPE,data_manifest=str(MANIFEST),base_checkpoint=BASE,base_sha256=BASE_SHA,
        enqueue=True,depends_on=['b1k2026__v0__v00__train011'],gpus=[0],microbatch=32,effective_batch=64,minimum_free_mib=44000,
        seed=42,gradient_checkpointing=True,sampling_mode='global_random',observation_stride=1,sampling_phase=0,
        video_backend='torchcodec',decode_only_used_frames=True,data_preparation_workers=2,data_prefetch_shards=3,
        checkpoint_steps=[2000,5000,10000,15000,20000],stop_after_steps=20000,
        finetune=dict(tune_llm=False,tune_visual=False,tune_projector=True,tune_diffusion_model=True,state_dropout_prob=.2,
          global_batch_size=32,gradient_accumulation_steps=2,dataloader_num_workers=0,learning_rate=1e-4,
          weight_decay=1e-5,warmup_ratio=.05,max_steps=20000,save_steps=2000,shard_size=1024,episode_sampling_rate=.1,num_shards_per_epoch=100000),
        training=dict(optim='adamw_torch_fused',lr_scheduler_type='cosine',max_grad_norm=1.,bf16=True,tf32=True,fp16=False,logging_steps=10,
          save_total_limit=5,save_only_model=False,eval_strategy='no',use_ddp=False))

def test_recipe():
    q=request()
    assert selected(q)
    validate_recipe(q)
    with pytest.raises(ValueError):validate_recipe(dict(q,data_manifest=str(PARENT)))
    with pytest.raises(ValueError):validate_recipe(dict(q,finetune=dict(q['finetune'],state_dropout_prob=.5)))
    with pytest.raises(ValueError):validate_recipe(dict(q,whole_body_fk=True))
