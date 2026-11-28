"""Explicit four-A100 recipe and evidence gate for the N1.7 Workbench route."""
import hashlib
import json
from pathlib import Path


def validate_four_gpu(request):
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


def fingerprint(plan):
    request = dict(plan['request'])
    for name in ('run_id','initiator','notes','engineering_only','preflight_only','accept_preflight',
                 'formal_training_number','pause_after_steps','stop_after_steps'):
        request.pop(name, None)
    value = dict(request=request, data_manifest_sha256=plan['data_manifest_sha256'],
                 source_revision=plan['source_revision'], adapter_source_sha256=plan['adapter_source_sha256'])
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def require_preflight(plan, training):
    from v1_2_groot_baseline.contracts import inspect_training_checkpoint
    run = plan['request'].get('accept_preflight')
    if not isinstance(run,str) or '/' in run or '__preflight' not in run:
        raise ValueError('formal training requires the exact verified four-rank preflight ID')
    root = Path(training) / run
    previous = json.loads((root / 'job.json').read_text())
    status = json.loads((root / 'status.json').read_text())
    if fingerprint(previous) != fingerprint(plan) or status.get('state') != 'complete':
        raise ValueError('preflight is incomplete or its recipe/source/data differs')
    index = json.loads((root / 'checkpoint_index.json').read_text())
    identity = inspect_training_checkpoint(index['checkpoint'])
    if identity.get('world_size') != 4 or identity.get('rank_update_verified') != [0,1,2,3]:
        raise ValueError('four-rank update and checkpoint evidence required')
    events = [json.loads(s) for s in (root / 'resume_events.jsonl').read_text().splitlines()]
    if not events or set(e['rank'] for e in events) != {0,1,2,3} or any(
            e['step'] >= status['step'] or e['optimizer_max_step'] != e['step'] for e in events):
        raise ValueError('strict resume did not demonstrably continue on every rank')
    return dict(run_id=run, optimizer_step=status['step'], fingerprint=fingerprint(plan))
