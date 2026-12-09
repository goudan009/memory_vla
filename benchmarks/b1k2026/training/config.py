"""Explicit N1.7 A100 recipes and evidence gate for the Workbench route."""
import hashlib
import json
from pathlib import Path
from benchmarks.b1k2026.artifact_paths import artifact_root_from_output


def validate_four_gpu(request, *, stage_preflight=False):
    if request.get('effective_batch') == 64:
        return validate_two_gpu(request, world_size=4, stage_preflight=stage_preflight)
    ft, training = request['finetune'], request.get('training', {})
    locked = dict(tune_llm=False, tune_visual=False, tune_projector=True,
                  tune_diffusion_model=True, state_dropout_prob=0.2,
                  learning_rate=1e-4, weight_decay=1e-5, warmup_ratio=0.05,
                  max_steps=6000, save_steps=2000, dataloader_num_workers=0,
                  shard_size=1024, episode_sampling_rate=0.1, num_shards_per_epoch=100000)
    if any(ft.get(k) != v for k, v in locked.items()):
        raise ValueError('four-A100 Task40 recipe differs from the approved native values')
    native = dict(optim='adamw_torch', lr_scheduler_type='cosine', max_grad_norm=1.0,
                  bf16=True, tf32=True, fp16=False, logging_steps=10,
                  save_total_limit=5, save_only_model=False, eval_strategy='no', use_ddp=True)
    if training != native:
        raise ValueError('explicit native optimizer/precision/DDP/full-state configuration required: '+str(native))
    if (request.get('video_backend') != 'torchcodec' or request.get('decode_only_used_frames') is not True
            or request.get('seed') != 42 or request.get('gradient_checkpointing') is not True):
        raise ValueError('torchcodec, used-frame decoding, seed42 and gradient checkpointing required')
    micro = request.get('microbatch')
    if (type(micro) is not int or micro < 1 or ft['global_batch_size'] != 4 * micro
            or request.get('effective_batch') != 128
            or ft['global_batch_size'] * ft['gradient_accumulation_steps'] != 128):
        raise ValueError('batch equation must be 4 × microbatch × accumulation = 128')
    if request['engineering_only']:
        if not request.get('preflight_only') or not 2 < request.get('stop_after_steps', 0) <= 100:
            raise ValueError('four-rank engineering acceptance needs an explicit <=100-step stop')
    elif request.get('formal_training_number') != 1 or request.get('stop_after_steps') is not None:
        raise ValueError('first formal training must complete the approved 6000-step budget')


def validate_single_gpu(request, *, stage_preflight=False):
    """Approved Stride8 or isolated-stage Batch64; keep native checks."""
    if "action_representation" in request:
        from .absolute_joint import validate_recipe
        return validate_recipe(request, 1)
    if isinstance(request.get('stage_selection'), dict):
        if (request.get('observation_stride') != 1 or request.get('sampling_phase', 0) != 0
                or request.get('microbatch') != 8
                or request.get('gradient_checkpointing') is not True
                or request.get('finetune', {}).get('learning_rate') != 1e-4):
            raise ValueError('single-A100 stage recipe requires stride1 micro8 GC and baseline LR1e-4')
        validate_two_gpu(request, world_size=1, stage_preflight=stage_preflight)
        return
    if (request.get('observation_stride') != 8 or request.get('sampling_phase') != 0
            or request.get('microbatch') != 64 or request.get('gradient_checkpointing') is not True
            or request.get('data_preparation_workers') != 2 or request.get('data_prefetch_shards') != 2
            or request.get('video_decode_threads') != 1
            or request.get('finetune', {}).get('learning_rate') != 1e-4):
        raise ValueError('single-A100 formal recipe requires approved Stride8 micro64 GC and pipeline2/2/1')
    validate_two_gpu(request, world_size=1)


def validate_two_gpu(request, *, world_size=2, stage_preflight=False):
    """Batch64 baseline/control; optionally place it on four A100 ranks."""
    if "action_representation" in request:
        from .absolute_joint import validate_recipe
        return validate_recipe(request, world_size)
    if 'paired_baseline' in request:
        from .paired_baseline import validate_recipe
        if world_size != 2:
            raise ValueError('explicit paired baseline requires exactly two A100 ranks')
        return validate_recipe(request)
    ft, training = request['finetune'], request.get('training', {})
    stride = request.get('observation_stride', 1)
    phase = request.get('sampling_phase', 0)
    if type(stride) is not int or stride not in (1, 2, 4, 8) or type(phase) is not int or phase != 0:
        raise ValueError('observation_stride must be 1/2/4/8 with sampling_phase=0')
    # Explicitly approved independent Train009 experiment, not a global relaxation.
    run = request.get('run_id', '').split('__preflight')[0]
    global_random = request.get('sampling_mode', 'native_shards') == 'global_random'
    approved_long = run == 'b1k2026__v0__v00__train009' and global_random
    if request.get('sampling_mode', 'native_shards') not in ('native_shards', 'global_random'):
        raise ValueError('unknown sampling mode')
    if global_random and (not approved_long or world_size != 2 or stride != 1 or request.get('stage_selection')):
        raise ValueError('global random is currently approved only for two-A100 full Task40 Train009')
    max_steps, save_steps = (20000, 5000) if approved_long else (6000, 2000)
    locked = dict(tune_llm=False, tune_visual=False, tune_projector=True,
                  tune_diffusion_model=True, state_dropout_prob=0.2,
                  weight_decay=1e-5, warmup_ratio=0.05,
                  save_steps=save_steps, dataloader_num_workers=0,
                  shard_size=1024, episode_sampling_rate=0.1, num_shards_per_epoch=100000)
    if any(ft.get(k) != v for k, v in locked.items()):
        raise ValueError('two-A100 Task40 recipe differs from the approved native values')
    if ft.get('learning_rate') not in (1e-4, 1e-5, 3e-5):
        raise ValueError('two-A100 learning rate must use the baseline or approved LR bracket controls')
    if ft.get('max_steps') != max_steps:
        raise ValueError(f'preflight and formal training must share the approved {max_steps}-step scheduler horizon')
    native = dict(optim='adamw_torch_fused', lr_scheduler_type='cosine', max_grad_norm=1.0,
                  bf16=True, tf32=True, fp16=False, logging_steps=10,
                  save_total_limit=5, save_only_model=False, eval_strategy='no', use_ddp=world_size > 1)
    scheduler = training.get('lr_scheduler_type')
    if scheduler == 'constant_with_warmup' and ft['learning_rate'] == 1e-5:
        native['lr_scheduler_type'] = scheduler
    elif scheduler != 'cosine':
        raise ValueError('scheduler must be cosine or the approved LR1e-5 constant_with_warmup control')
    if training != native:
        raise ValueError('explicit native fused AdamW/precision/DDP/full-state configuration required: '+str(native))
    if (request.get('video_backend') != 'torchcodec' or request.get('decode_only_used_frames') is not True
            or request.get('seed') != 42 or type(request.get('gradient_checkpointing')) is not bool):
        raise ValueError('torchcodec, used-frame decoding, seed42 and gradient checkpointing required')
    micro = request.get('microbatch')
    if (type(micro) is not int or micro < 1 or ft.get('global_batch_size') != world_size * micro
            or request.get('effective_batch') != 64
            or ft.get('global_batch_size') * ft.get('gradient_accumulation_steps') != 64):
        raise ValueError(f'batch equation must be {world_size} × microbatch × accumulation = 64')
    if request['engineering_only']:
        if stage_preflight:
            stop, pause = request.get('stop_after_steps'), request.get('pause_after_steps')
            if (not request.get('preflight_only') or not isinstance(request.get('stage_selection'), dict)
                    or type(stop) is not int or not 2 < stop <= 100
                    or type(pause) is not int or not 0 < pause < stop):
                raise ValueError('stage engineering needs an explicit <=100-step budget and interior pause')
        elif (not request.get('preflight_only') or not 2 < request.get('stop_after_steps', 0) <= 100
                or request.get('pause_after_steps') != 50):
            raise ValueError('two-rank engineering acceptance needs a 50-step pause and <=100-step stop')
    else:
        from benchmarks.b1k2026.identity import parse_run_id
        number = parse_run_id(request['run_id'])['train_number']
        if request.get('formal_training_number') != number or request.get('stop_after_steps') is not None:
            raise ValueError(f'formal ordinal must match the canonical train identity and complete {max_steps} steps')
        if number == 1 and request.get('supersedes_run') != 'v0_0__test04__exp01__run002':
            raise ValueError('first formal run must explicitly supersede the discarded paused run002')
        if number > 1 and request.get('supersedes_run') is not None:
            raise ValueError('independent control does not supersede an existing training')


def fingerprint(plan):
    request = dict(plan['request'])
    for name in ('run_id','initiator','notes','engineering_only','preflight_only','accept_preflight',
                 'formal_training_number','pause_after_steps','stop_after_steps','supersedes_run',
                 'enqueue','depends_on','auto_resume_preflight','cleanup_preflight'):
        request.pop(name, None)
    if plan.get('version')=='V_0_1':
        request.pop('calibration_decision',None)
    value = dict(request=request, data_manifest_sha256=plan['data_manifest_sha256'],
                 source_revision=plan['source_revision'], adapter_source_sha256=plan['adapter_source_sha256'])
    if plan.get('stage_binding') is not None:
        value.update(stage_binding_sha256=plan['stage_binding']['binding_sha256'],
                     training_protocol=plan.get('training_protocol'))
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def require_preflight(plan, training, verify_weights=True):
    from benchmarks.b1k2026.contracts import inspect_training_checkpoint
    run = plan['request'].get('accept_preflight')
    if not isinstance(run,str) or '/' in run or '__preflight' not in run:
        raise ValueError('formal training requires the exact verified four-rank preflight ID')
    training = Path(training)
    artifact_root = (artifact_root_from_output(plan['output']) if plan.get('output') else
                     training.parent / 'Output/B1k2026/v0/v00')
    candidates = [marker.parent for marker in artifact_root.glob('train*/preflight*/job.json')
                  if json.loads(marker.read_text()).get('run_id') == run] if artifact_root.is_dir() else []
    legacy = training / run
    if legacy.is_dir():
        candidates.append(legacy)
    if len(candidates) != 1:
        raise ValueError('exactly one matching preflight run directory is required')
    root = candidates[0]
    previous = json.loads((root / 'job.json').read_text())
    status = json.loads((root / 'status.json').read_text())
    if fingerprint(previous) != fingerprint(plan) or status.get('state') != 'complete':
        raise ValueError('preflight is incomplete or its recipe/source/data differs')
    index = json.loads((root / 'checkpoint_index.json').read_text())
    identity = (inspect_training_checkpoint(index['checkpoint']) if verify_weights else
                json.loads((Path(index['checkpoint'])/'b1k2026_training.json').read_text()))
    if plan.get('stage_binding') is not None and (identity.get('stage_binding_sha256') != plan['stage_binding']['binding_sha256']
            or identity.get('training_protocol') != plan.get('training_protocol')):
        raise ValueError('stage checkpoint binding differs from preflight')
    if identity.get('complete') is not True or identity.get('parameter_update_verified') is not True:
        raise ValueError('preflight checkpoint evidence is incomplete')
    world_size = len(plan['request'].get('gpus', []))
    expected_ranks = list(range(world_size))
    if identity.get('world_size') != world_size or identity.get('rank_update_verified') != expected_ranks:
        raise ValueError(f'{world_size}-rank update and checkpoint evidence required')
    events = [json.loads(s) for s in (root / 'resume_events.jsonl').read_text().splitlines()]
    if not events or set(e['rank'] for e in events) != set(expected_ranks) or any(
            e['step'] >= status['step'] or e['optimizer_max_step'] != e['step'] for e in events):
        raise ValueError('strict resume did not demonstrably continue on every rank')
    return dict(run_id=run, optimizer_step=status['step'], fingerprint=fingerprint(plan))
