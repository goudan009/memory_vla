"""The explicitly approved V0.0 control for the immutable V0.1 Train001 recipe.

No geometry module is loaded. The ordinary V0.0 preflight/stage gates remain
mandatory; a reference recipe is a comparison constraint, never acceptance.
"""
import hashlib
import json
from pathlib import Path

RECIPE = 'v01-train001-20k-v096'
REFERENCE = Path('/nvme3/projects/memory_vla/Output/B1k2026/v0/v01/train001/job.json')
REFERENCE_SHA = 'd92984efeb1abb58992ac7e2dfa01e4490eb0393ceb4bad42a4c9ee0ba416783'
MANIFEST_SHA = '2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786'
BINDING_SHA = '9fc5d858c1c807883dbffa2dc0ea7e4769dff7648ff50ff66aba50013959598c'
SOURCE = 'benchmarks/b1k2026/training/paired_baseline.py'
SELECTION = dict(stage_ids=['task040_1967bff4ce71'], execution='continuous', language='task',
                 registry_sha256='ec1889eff59196f4f94e28e3511ec864f1ffc49fbfc88b0e1bd3db4d9a6879f0')


def selected(request):
    return request.get('paired_baseline') == RECIPE


def validate_recipe(request):
    from benchmarks.b1k2026.identity import parse_run_id
    identity = parse_run_id(request.get('run_id', ''))
    if (not selected(request) or request.get('version') != 'V_0_0'
            or identity['model_version_id'] != 'V_0_0'
            or any(k in request for k in ('kinematic_geometry', 'geometry_acceptance', 'calibration_decision'))):
        raise ValueError('explicit V0.0 paired baseline without geometry required')
    ft = dict(tune_llm=False, tune_visual=False, tune_projector=True, tune_diffusion_model=True,
              state_dropout_prob=.2, global_batch_size=16, gradient_accumulation_steps=4,
              dataloader_num_workers=0, learning_rate=1e-5, weight_decay=1e-5, warmup_ratio=0,
              max_steps=20000, save_steps=2000, shard_size=1024,
              episode_sampling_rate=.1, num_shards_per_epoch=100000)
    tr = dict(optim='adamw_torch_fused', lr_scheduler_type='constant', max_grad_norm=1,
              bf16=True, tf32=True, fp16=False, logging_steps=10, save_total_limit=0,
              save_only_model=False, eval_strategy='no', use_ddp=True)
    if request.get('finetune') != ft or request.get('training') != tr:
        raise ValueError('paired baseline must retain exact constant1e-5 warmup0 20k native recipe')
    if (request.get('gpus') not in ([0, 1], [2, 3]) or request.get('microbatch') != 8
            or request.get('effective_batch') != 64 or request.get('seed') != 42
            or request.get('gradient_checkpointing') is not True
            or request.get('observation_stride') != 1 or request.get('sampling_phase', 0) != 0
            or request.get('sampling_mode', 'native_shards') != 'native_shards'
            or request.get('video_backend') != 'torchcodec' or request.get('decode_only_used_frames') is not True
            or request.get('stage_selection') != SELECTION
            or request.get('checkpoint_steps') != [4000, 6000, 12000, 20000]
            or any(k in request for k in ('performance_only', 'gpu_sharing_group'))
            or request.get('data_preparation_workers', 1) != 1
            or request.get('data_prefetch_shards', 1) != 1
            or request.get('video_decode_threads', 0) != 0):
        raise ValueError('paired baseline requires exact grab-bag sampling seed42 2x8x4 and save4/6/12/20k')
    if request.get('engineering_only') is True:
        if (request.get('preflight_only') is not True or request.get('stop_after_steps') != 4
                or request.get('pause_after_steps') != 2):
            raise ValueError('paired engineering preflight is exactly2->4 steps with strict recovery')
    elif (request.get('engineering_only') is not False or request.get('preflight_only', False) is not False
            or request.get('formal_training_number') != identity['train_number']
            or request.get('pause_after_steps') is not None or request.get('stop_after_steps') is not None
            or request.get('supersedes_run') is not None):
        raise ValueError('paired formal baseline needs independent canonical identity and full20k budget')


def verify_reference(plan):
    validate_recipe(plan['request'])
    if REFERENCE.resolve() != REFERENCE or hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise ValueError('immutable paired V0.1 reference job changed')
    reference = json.loads(REFERENCE.read_text())
    fields = ('base_checkpoint', 'base_sha256', 'data_manifest', 'finetune', 'training', 'microbatch',
              'effective_batch', 'seed', 'gradient_checkpointing', 'video_backend', 'decode_only_used_frames',
              'observation_stride', 'checkpoint_steps', 'stage_selection')
    if any(plan['request'].get(k) != reference['request'].get(k) for k in fields):
        raise ValueError('paired V0.0 differs from frozen V0.1 training recipe')
    if (plan['data_manifest_sha256'] != MANIFEST_SHA or reference['data_manifest_sha256'] != MANIFEST_SHA
            or plan.get('stage_binding') != reference.get('stage_binding')
            or plan['stage_binding']['binding_sha256'] != BINDING_SHA):
        raise ValueError('paired baseline data/split/stage binding differs from frozen V0.1')
    return dict(recipe=RECIPE, reference_job=str(REFERENCE), reference_sha256=REFERENCE_SHA,
                data_manifest_sha256=MANIFEST_SHA, stage_binding_sha256=BINDING_SHA,
                scientific_difference='V0.1 geometry/adapter removed; native model and all other recipe fields retained')
