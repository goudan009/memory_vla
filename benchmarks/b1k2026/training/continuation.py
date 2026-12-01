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


def phase_gpus(parent_request, selected):
    if (not isinstance(selected, list) or len(selected) not in (1, 2, 4)
            or any(type(gpu) is not int or gpu < 0 for gpu in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError('追加训练只能选择 1、2 或 4 张不同的非负 GPU')
    return list(selected)


def phase_batch(parent_request, gpus, microbatch=None, accumulation=None, effective=None):
    """Resolve the explicit per-rank batch for the new distributed phase."""
    parent_ft = parent_request['finetune']
    parent_gpus = parent_request.get('gpus', [parent_request.get('gpu_index')])
    parent_microbatch = parent_request.get('microbatch', parent_ft['global_batch_size'] // len(parent_gpus))
    microbatch = parent_microbatch if microbatch is None else microbatch
    accumulation = parent_ft['gradient_accumulation_steps'] if accumulation is None else accumulation
    if (type(microbatch) is not int or microbatch < 1
            or type(accumulation) is not int or accumulation < 1):
        raise ValueError('microbatch 和梯度累积必须是正整数')
    calculated = len(gpus) * microbatch * accumulation
    if effective is None:
        effective = calculated
    if type(effective) is not int or effective < 1 or effective != calculated:
        raise ValueError('有效 Batch 必须等于 GPU 数 × Microbatch / GPU × 梯度累积')
    return dict(world_size=len(gpus), microbatch=microbatch, accumulation=accumulation,
                effective=effective)


def elastic_cursor_type(cursor_type, parent_world):
    """Keep every original rank stream when a phase changes physical GPU count.

    Shrinking interleaves original streams. Expanding partitions each original
    stream by sample position. Saved lane cursors and pending skips make a phase
    checkpoint resumable without replaying or discarding an original stream.
    """
    class ElasticCursor(cursor_type):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._lanes = []
            self._next_lane = 0

        def _lane(self, state, skip, stride):
            lane = cursor_type.__new__(cursor_type)
            lane.__dict__ = self.__dict__.copy()
            lane.rank, lane.world_size = state['rank'], state['world_size']
            lane.cursor = copy.deepcopy(self.cursor)
            import numpy as np
            lane.cursor_rng = np.random.default_rng(self.seed)
            lane._prefetch_pool, lane._prefetch_futures = None, {}
            lane.load_state_dict(state)
            return dict(dataset=lane, skip=skip, stride=stride)

        def load_parent_checkpoint(self, checkpoint):
            states = [json.loads((Path(checkpoint) / (
                f'dataset_state_rank{r}.json' if parent_world > 1 else 'dataset_state.json')).read_text())
                for r in range(parent_world)]
            if self.world_size <= parent_world:
                self._lanes = [self._lane(states[r], 0, 1)
                    for r in range(self.rank, parent_world, self.world_size)]
            else:
                self._lanes = [self._lane(states[self.rank % parent_world],
                    self.rank // parent_world, self.world_size // parent_world)]
            total = sum(s['cursor']['samples'] for s in states)
            self.cursor = dict(copy.deepcopy(states[self.rank % parent_world]['cursor']),
                samples=total // self.world_size + (self.rank < total % self.world_size))
            self._next_lane = 0
            self._update_topology()

        def _update_topology(self):
            self.cursor['topology'] = dict(parent_world=parent_world, lanes=[dict(
                rank=x['dataset'].rank, **{key:x['dataset'].cursor[key]
                    for key in ('epoch','shard','offset')}) for x in self._lanes])

        def state_dict(self):
            if not self._lanes:
                return super().state_dict()
            return dict(schema='b1k2026-elastic-cursor-v1', rank=self.rank, world_size=self.world_size,
                seed=self.seed, parent_world=parent_world, cursor=copy.deepcopy(self.cursor),
                next_lane=self._next_lane, lanes=[dict(state=x['dataset'].state_dict(),
                    skip=x['skip'], stride=x['stride']) for x in self._lanes])

        def load_state_dict(self, state):
            if (state.get('schema'), state.get('rank'), state.get('world_size'), state.get('seed'),
                    state.get('parent_world')) != ('b1k2026-elastic-cursor-v1', self.rank,
                    self.world_size, self.seed, parent_world):
                raise ValueError('elastic phase sampler identity changed')
            self.close()
            self._lanes = [self._lane(x['state'], x['skip'], x['stride']) for x in state['lanes']]
            self._next_lane = state['next_lane']
            self.cursor = copy.deepcopy(state['cursor'])

        def __iter__(self):
            if not self._lanes:
                raise ValueError('elastic phase requires all original rank cursors')
            streams = [iter(x['dataset']) for x in self._lanes]
            while True:
                index = self._next_lane
                lane = self._lanes[index]
                for _ in range(lane['skip']):
                    next(streams[index])
                value = next(streams[index])
                lane['skip'] = lane['stride'] - 1
                self._next_lane = (index + 1) % len(self._lanes)
                self.cursor.update(samples=self.cursor['samples'] + 1,
                    epoch=min(x['dataset'].cursor['epoch'] for x in self._lanes),
                    shard=min(x['dataset'].cursor['shard'] for x in self._lanes), offset=0, order=None)
                self._update_topology()
                yield value

        def close(self):
            for lane in self._lanes:
                lane['dataset'].close()
            super().close()

    return ElasticCursor


def restore_phase_rng(checkpoint, parent_world, rank):
    """Map model RNG deterministically; changing topology is not bitwise replay."""
    import random
    import numpy as np
    import torch
    source_rank = rank % parent_world
    filename = f'rng_state_{source_rank}.pth' if parent_world > 1 else 'rng_state.pth'
    state = torch.load(Path(checkpoint) / filename, map_location='cpu', weights_only=False)
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.random.set_rng_state(state['cpu'])
    if torch.cuda.is_available():
        cuda = state['cuda'] if parent_world > 1 else state['cuda'][0]
        torch.cuda.random.set_rng_state(cuda)


def phase_resume_view(job, checkpoint, microbatch):
    """Override Trainer's inherited batch size without editing the parent."""
    from benchmarks.b1k2026.training.workbench import atomic
    view = Path(job) / 'phase_resume'
    view.mkdir(exist_ok=True)
    for item in Path(checkpoint).iterdir():
        if item.name == 'trainer_state.json':
            continue
        target = view / item.name
        if not target.exists() and not target.is_symlink():
            target.symlink_to(item.resolve(), target_is_directory=item.is_dir())
    state = json.loads((Path(checkpoint) / 'trainer_state.json').read_text())
    state['train_batch_size'] = microbatch
    atomic(view / 'trainer_state.json', state)
    return view


def checkpoint_policy(request, parent_step, target, default_interval):
    if 'checkpoint_interval' in request and 'checkpoint_steps' in request:
        raise ValueError('choose checkpoint_interval or checkpoint_steps, not both')
    if 'checkpoint_steps' in request:
        steps = request['checkpoint_steps']
        if (not isinstance(steps, list) or any(type(s) is not int or not parent_step < s <= target for s in steps)
                or len(set(steps)) != len(steps)):
            raise ValueError('checkpoint_steps must be distinct cumulative integer steps within the new phase')
        return dict(mode='steps', steps=sorted(set(steps + [target])))
    interval = request.get('checkpoint_interval', default_interval)
    if type(interval) is not int or interval < 1:
        raise ValueError('checkpoint_interval must be a positive integer')
    return dict(mode='interval', interval=interval)


def checkpoint_due(phase, step):
    """Cumulative schedule, independent of the parent's restored TrainerState."""
    policy = phase['checkpoint_policy']
    if step >= phase['parent_step'] + phase['additional_steps']:
        return True
    if policy['mode'] == 'steps':
        return step in policy['steps']
    return step % policy['interval'] == 0


def phase_request(parent_request, phase, notes):
    """Only the explicit phase controls change; every scientific field stays inherited."""
    config = copy.deepcopy(parent_request)
    config['gpus'] = phase_gpus(parent_request, phase['gpus'])
    batch = phase.get('batch') or phase_batch(parent_request, config['gpus'])
    config['microbatch'] = batch['microbatch']
    config['effective_batch'] = batch['effective']
    if 'gpu_index' in config:
        config['gpu_index'] = config['gpus'][0]
    config['finetune'].update(global_batch_size=len(config['gpus']) * batch['microbatch'],
                             gradient_accumulation_steps=batch['accumulation'],
                             learning_rate=phase['learning_rate'], warmup_ratio=phase['warmup_ratio'],
                             max_steps=phase['parent_step'] + phase['additional_steps'])
    if phase['checkpoint_policy']['mode'] == 'interval':
        config['finetune']['save_steps'] = phase['checkpoint_policy']['interval']
    config['training']['lr_scheduler_type'] = phase['scheduler']
    config['training']['use_ddp'] = len(config['gpus']) > 1
    # Every explicitly selected full save must stay published. Upstream rotation
    # must not prune these checkpoints (or try deleting their canonical symlinks).
    config['training']['save_total_limit'] = 0
    for name in ('accept_preflight','pause_after_steps','stop_after_steps','auto_resume_preflight','cleanup_preflight','depends_on'):
        config.pop(name, None)
    config['enqueue'] = False
    config['notes'] = notes
    return config


def validate_stage_continuation(plan, manifest):
    """Reuse the actual parent's stage proof, never match a changed LR to an old recipe."""
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.training.stage_submission import validate_stage_training_plan
    phase = plan['continuation']
    parent_path = Path(phase['parent_checkpoint']).parents[1] / 'job.json'
    if digest(parent_path) != phase.get('parent_job_sha256'):
        raise ValueError('additive stage parent execution record changed')
    parent = json.loads(parent_path.read_text())
    if parent.get('continuation') or parent.get('formal_training') is not True:
        raise ValueError('additive stage requires its accepted formal parent')
    validate_stage_training_plan(parent, manifest)
    for name in ('run_id', 'version', 'training_protocol', 'stage_binding',
                 'stage_acceptance', 'data_manifest_sha256', 'source_revision'):
        if plan.get(name) != parent.get(name):
            raise ValueError('additive stage parent identity changed: ' + name)
    if (phase['parent_recipe_sha256'] != parent['recipe_sha256']
            or phase['parent_step'] != parent['optimizer_steps']
            or plan['batch'] != (phase.get('batch') or parent['batch'])
            or plan['request'] != phase_request(parent['request'], phase, plan['request']['notes'])
            or plan['optimizer_steps'] != phase['parent_step'] + phase['additional_steps']):
        raise ValueError('additive stage recipe differs from its accepted parent')


def prepare(manager, request):
    from benchmarks.b1k2026.contracts import inspect_training_checkpoint
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.training.workbench import ADAPTER_FILES
    allowed = {'run','run_id','arm','mode','expected_checkpoint','additional_steps',
               'learning_rate','scheduler','warmup_ratio','notes','preview','enqueue',
               'gpus','microbatch','gradient_accumulation_steps','effective_batch',
               'checkpoint_interval','checkpoint_steps'}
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
    stage = original.get('stage_binding') is not None or 'stage_selection' in original['request']
    if stage:
        from benchmarks.b1k2026.training.stage_submission import validate_stage_training_plan
        validate_stage_training_plan(original, json.loads(Path(original['request']['data_manifest']).read_text()))
        if (identity.get('training_protocol') != original['training_protocol']
                or identity.get('stage_binding_sha256') != original['stage_binding']['binding_sha256']):
            raise ValueError('completed checkpoint stage binding differs from its parent')
    gpus = phase_gpus(original['request'], request.get('gpus', original['request'].get(
        'gpus', [original['request'].get('gpu_index')])))
    batch = phase_batch(original['request'], gpus, request.get('microbatch'),
                        request.get('gradient_accumulation_steps'), request.get('effective_batch'))
    if identity['world_size'] != len(original['request'].get('gpus', [original['request'].get('gpu_index')])):
        raise ValueError('GPU world size differs from the completed parent checkpoint')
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
    policy = checkpoint_policy(request, identity['optimizer_step'], identity['optimizer_step'] + additional,
                               original['request']['finetune']['save_steps'])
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
        optimizer='retain', rng='retain', dataset_cursor='retain', scheduler_policy='explicit-new-phase',
        gpus=gpus, parent_gpus=original['request'].get('gpus', [original['request'].get('gpu_index')]),
        batch=batch, parent_batch=dict(original.get('batch') or phase_batch(original['request'],
            original['request'].get('gpus', [original['request'].get('gpu_index')]))),
        checkpoint_policy=policy)
    if len(gpus) != identity['world_size']:
        phase.update(rng='parent-rank-modulo', dataset_cursor='merge-or-partition-original-streams',
                     topology_policy='elastic-cursor-v1')
    source_files = list(ADAPTER_FILES)
    if stage:
        from benchmarks.b1k2026.training.stage_submission import STAGE_SOURCE_FILES
        source_files = list(dict.fromkeys(source_files + list(STAGE_SOURCE_FILES)))
        phase['parent_job_sha256'] = digest(parent / 'job.json')
    plan = copy.deepcopy(original)
    plan.update(continuation=phase, workbench_job_id=original['run_id']+'__append001',
        output=str(phases/'append001'), adapter_root=str(manager.root),
        adapter_source_sha256={name:digest(manager.root/name) for name in source_files},
        gpus=gpus, gpu=gpus[0], batch=batch,
        optimizer_steps=identity['optimizer_step']+additional, formal_training=False,
        stop_control='optimizer-step-v1')
    config = phase_request(original['request'], phase, request.get('notes') or
        f"V0.0 / N1.7：追加训练 {identity['optimizer_step']}→{plan['optimizer_steps']}，保留优化器与采样进度")
    plan['request'] = config
    if not isinstance(config['notes'], str) or not 1 <= len(config['notes']) <= 200:
        raise ValueError('notes length must be 1–200')
    plan['artifact_path'] = original['artifact_path'] + '/continuations/append001'
    plan['recipe_sha256'] = hashlib.sha256(json.dumps(dict(request=config, continuation=phase), sort_keys=True).encode()).hexdigest()
    if stage:
        validate_stage_training_plan(plan, json.loads(Path(config['data_manifest']).read_text()))
    if hasattr(manager, '_check_gpu_reservations'):
        manager._check_gpu_reservations(config)
    manager._capacity(config)
    return plan


def start(manager, request):
    from benchmarks.b1k2026.training.workbench import atomic
    plan = prepare(manager, request)
    directory = Path(plan['output'])
    from benchmarks.b1k2026.training.experiment_lineage import recorded_lineage
    from benchmarks.b1k2026.identity import allocate_train_number
    lineage = recorded_lineage(plan, directory)
    if lineage['same_parameters'] is False:
        plan['experiment_training_number'] = allocate_train_number(
            manager.experiment_root / 'Output/B1k2026/v0/v00')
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
