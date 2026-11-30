"""Explicit additive phases. The parent's recipe, metrics and checkpoints are immutable."""
import copy
import hashlib
import json
import math
import re
import os
import subprocess
from pathlib import Path


def job_id(plan):
    return plan.get('workbench_job_id', plan['run_id'])


def split_job_id(value):
    match = re.fullmatch(r'(b1k2026__v0__v00__train\d{3,})(?:__append(\d{3}))?', value or '')
    if match and match[2]:
        return match[1], 'append' + match[2]
    return value, None


def phase_scheduler(optimizer, phase):
    """Reset only LR schedule, retaining optimizer moments and update counters."""
    from transformers import get_scheduler
    for group in optimizer.param_groups:
        group['lr'] = group['initial_lr'] = phase['learning_rate']
    return get_scheduler(phase['scheduler'], optimizer,
        num_warmup_steps=math.ceil(phase['additional_steps'] * phase['warmup_ratio']),
        num_training_steps=phase['additional_steps'])


def prepare(manager, request):
    from benchmarks.b1k2026.contracts import inspect_training_checkpoint
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.training.workbench import ADAPTER_FILES
    allowed = {'run','run_id','arm','mode','expected_checkpoint','additional_steps',
               'learning_rate','scheduler','warmup_ratio','notes','preview','enqueue'}
    if set(request) - allowed:
        raise ValueError('unsupported additive training fields; parent recipe is retained')
    if type(request.get('preview', False)) is not bool:
        raise ValueError('preview must be boolean')
    parent, original = manager._job(request)
    if original.get('continuation') or not original.get('formal_training'):
        raise ValueError('additive training starts from a completed formal training record')
    row = next(r for r in manager.snapshot()['jobs'] if r['run'] == job_id(original))
    if row['state'] != 'complete' or row['worker_alive']:
        raise ValueError('additive training requires a completed, exited parent')
    index = json.loads((parent/'checkpoint_index.json').read_text())
    checkpoint = Path(index['checkpoint']).resolve(strict=True)
    if request.get('expected_checkpoint') != str(checkpoint):
        raise ValueError('select the exact completed parent checkpoint')
    identity = inspect_training_checkpoint(checkpoint)
    if (identity['optimizer_step'] != original['optimizer_steps']
            or identity['run_id'] != original['run_id']
            or identity['recipe_sha256'] != original['recipe_sha256']
            or identity['data_manifest_sha256'] != original['data_manifest_sha256']):
        raise ValueError('completed checkpoint lineage differs from its parent recipe')
    additional, lr, scheduler, warmup = (request.get(k) for k in
        ('additional_steps','learning_rate','scheduler','warmup_ratio'))
    if type(additional) is not int or additional < 1:
        raise ValueError('additional_steps must be explicit and positive')
    if type(lr) not in (float,int) or not math.isfinite(lr) or lr <= 0:
        raise ValueError('choose an explicit positive continuation learning rate')
    if scheduler not in ('constant','constant_with_warmup','cosine'):
        raise ValueError('choose constant, constant_with_warmup or cosine for the new phase')
    if type(warmup) not in (float,int) or not math.isfinite(warmup) or not 0 <= warmup < 1:
        raise ValueError('choose an explicit phase warmup_ratio')
    if scheduler == 'constant' and warmup != 0:
        raise ValueError('constant scheduler requires warmup_ratio=0')
    if request.get('enqueue'):
        raise ValueError('additive phase currently requires immediately available parent GPUs')
    subprocess.check_call([str(manager.python), '-c',
        'import sys;from benchmarks.b1k2026.data.manifest import verify_manifest;verify_manifest(sys.argv[1])',
        original['request']['data_manifest']], env={**os.environ,
        'PYTHONPATH':os.pathsep.join((str(manager.root),str(manager.root/'src')))}, timeout=120)
    if digest(original['request']['data_manifest']) != original['data_manifest_sha256']:
        raise ValueError('parent data manifest changed')
    phases = parent/'continuations'
    if any((p/'job.json').is_file() for p in phases.glob('append*')):
        raise ValueError('a continuation already exists; inspect/resume that phase first')
    phase = dict(parent_checkpoint=str(checkpoint), parent_checkpoint_sha256=identity['checkpoint_sha256'],
        parent_recipe_sha256=original['recipe_sha256'], parent_step=identity['optimizer_step'],
        training_state_sha256=identity['training_state_sha256'],
        additional_steps=additional, learning_rate=lr, scheduler=scheduler, warmup_ratio=warmup,
        optimizer='retain', rng='retain', dataset_cursor='retain', scheduler_policy='explicit-new-phase')
    plan = copy.deepcopy(original)
    plan.update(continuation=phase, workbench_job_id=original['run_id']+'__append001',
        output=str(phases/'append001'), adapter_root=str(manager.root),
        adapter_source_sha256={name:digest(manager.root/name) for name in ADAPTER_FILES},
        optimizer_steps=identity['optimizer_step']+additional, formal_training=False,
        stop_control='optimizer-step-v1')
    config = plan['request']
    config['finetune'].update(learning_rate=lr, warmup_ratio=warmup, max_steps=plan['optimizer_steps'])
    config['training']['lr_scheduler_type'] = scheduler
    for name in ('accept_preflight','pause_after_steps','stop_after_steps','auto_resume_preflight','cleanup_preflight','depends_on'):
        config.pop(name, None)
    config['enqueue'] = False
    config['notes'] = request.get('notes') or f"V0.0 / N1.7：追加训练 {identity['optimizer_step']}→{plan['optimizer_steps']}，保留优化器与采样进度"
    if not isinstance(config['notes'], str) or not 1 <= len(config['notes']) <= 200:
        raise ValueError('notes length must be 1–200')
    plan['artifact_path'] = original['artifact_path'] + '/continuations/append001'
    plan['recipe_sha256'] = hashlib.sha256(json.dumps(dict(request=config, continuation=phase), sort_keys=True).encode()).hexdigest()
    manager._capacity(config)
    return plan


def start(manager, request):
    from benchmarks.b1k2026.training.workbench import atomic
    plan = prepare(manager, request)
    directory = Path(plan['output'])
    directory.mkdir(parents=True, exist_ok=False)
    atomic(directory/'job.json', plan)
    atomic(directory/'continuation.json', plan['continuation'])
    atomic(directory/'run.json', dict(schema='b1k2026-additive-phase-v1', benchmark='b1k2026',
        version=plan['version'], run_id=plan['run_id'], source_revision=plan['source_revision'],
        adapter_source_sha256=plan['adapter_source_sha256'], data_manifest_sha256=plan['data_manifest_sha256'],
        workbench_job_id=job_id(plan), config_sha256=plan['recipe_sha256'],
        parent=plan['continuation'], output=str(directory)))
    atomic(directory/'data_manifest.json', json.loads(Path(plan['request']['data_manifest']).read_text()))
    return manager._spawn(directory, plan, Path(plan['continuation']['parent_checkpoint']))
