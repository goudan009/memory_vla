"""In-place additive training; preserve prior recipes and checkpoints as evidence."""
import copy
import hashlib
import json
import math
import re
import os
import subprocess
import time
from pathlib import Path


def job_id(plan):
    return plan.get('workbench_job_id', plan['run_id'])


def split_job_id(value):
    match = re.fullmatch(r'(b1k2026__v0__v00__train\d{3,})(?:__(append|correction)(\d{3}))?', value or '')
    if match and match[2]:
        return match[1], match[2] + match[3]
    return value, None


def in_place(plan):
    return plan.get('continuation', {}).get('storage') == 'in-place-v1'


def prior_plan_path(job, step):
    if type(step) is not int or step < 1:
        raise ValueError('invalid prior training step')
    return Path(job) / f'job-before-step{step:06d}.json'


def continuation_job_files(parent):
    phases = Path(parent) / 'continuations'
    return sorted((*phases.glob('append*/job.json'), *phases.glob('correction*/job.json')))


def checkpoint_recipe(plan, checkpoint):
    """First attempt of a new phase can still point to the previous recipe."""
    phase = plan.get('continuation') or {}
    return (phase['parent_recipe_sha256']
            if phase and str(Path(checkpoint).resolve()) == phase['parent_checkpoint']
            else plan['recipe_sha256'])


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
        cuda = state['cuda']
        if isinstance(cuda, (list, tuple)):
            cuda = cuda[source_rank]
        torch.cuda.random.set_rng_state(cuda)


def phase_resume_view(job, checkpoint, microbatch):
    """Override Trainer's inherited batch size without editing the parent."""
    from benchmarks.b1k2026.training.workbench import atomic
    view = Path(job) / 'phase_resume'
    if view.is_symlink():
        raise ValueError('unsafe phase resume view')
    view.mkdir(exist_ok=True)
    # The scratch view is reused across phases. Never retain links to the
    # previous parent; never remove actual checkpoint files.
    for item in view.iterdir():
        if item.is_symlink() or (item.name == 'trainer_state.json' and item.is_file()):
            item.unlink()
        else:
            raise ValueError('unexpected file in phase resume view')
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
    root = Path(phase['parent_checkpoint']).parents[1]
    parent_path = Path(phase.get('parent_job_path')) if phase.get('parent_job_path') else (
        prior_plan_path(root, phase['parent_step']) if in_place(plan) else root / 'job.json')
    # Preview is read-only: before committing, the previous recipe is still
    # the current job.json. Once archived, require the exact immutable bytes.
    if in_place(plan) and not parent_path.exists():
        parent_path = root / 'job.json'
    if parent_path.is_symlink() or digest(parent_path) != phase.get('parent_job_sha256'):
        raise ValueError('additive stage parent execution record changed')
    parent = json.loads(parent_path.read_text())
    if parent.get('formal_training') is not True or (parent.get('continuation') and not in_place(parent)):
        raise ValueError('additive stage requires its accepted formal parent')
    if parent.get('optimizer_steps', 0) >= plan['optimizer_steps']:
        raise ValueError('additive stage parent step must precede target')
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
               'checkpoint_interval','checkpoint_steps','correction_id','correction_parent_step'}
    if set(request) - allowed:
        raise ValueError('unsupported additive training fields; parent recipe is retained')
    if type(request.get('preview', False)) is not bool:
        raise ValueError('preview must be boolean')
    correction_id = request.get('correction_id')
    if correction_id is not None and (not isinstance(correction_id, str)
            or correction_id != 'inplace'
            and re.fullmatch(r'(?:append|correction)\d{3}', correction_id) is None):
        raise ValueError('correction_id must be inplace or an explicit appendNNN/correctionNNN attempt')
    # A correction is an explicit, audited takeover.  It never treats a
    # paused bad phase as the parent: the immutable pre-phase record and its
    # exact checkpoint are the only accepted source.
    lookup = dict(request)
    if correction_id and correction_id != 'inplace':
        base, _ = split_job_id(request.get('run', request.get('run_id')))
        lookup['run'] = base
    parent, current = manager._job(lookup)
    original = current
    archived_parent = None
    if correction_id and correction_id != 'inplace':
        parent_step = request.get('correction_parent_step')
        if type(parent_step) is not int or parent_step < 1:
            raise ValueError('correction_parent_step must identify the immutable parent')
        current_status = json.loads((parent/'status.json').read_text())
        if current_status.get('state') not in ('paused','failed','complete') or current_status.get('worker_alive'):
            raise ValueError('correction requires the prior attempt to be paused and exited')
        archived_parent = prior_plan_path(parent, parent_step)
        if archived_parent.is_symlink():
            raise ValueError('correction parent record must not be a symlink')
        if archived_parent.is_file():
            original = json.loads(archived_parent.read_text())
        elif (current.get('continuation') is None
              and current.get('optimizer_steps') == parent_step
              and current_status.get('state') == 'complete'
              and not (parent/'job.json').is_symlink()):
            # Legacy independent attempts (appendNNN) left the base job.json
            # unchanged. It is the exact parent record when no in-place
            # correction snapshot exists; pin its hash for the later start.
            original = current
        else:
            raise ValueError('correction requires an archived original parent record')
        target = parent/'continuations'/correction_id
        if target.exists():
            raise ValueError('correction attempt already exists; inspect the existing attempt')
    if not original.get('formal_training') or (original.get('continuation') and not in_place(original)):
        raise ValueError('additive training starts from a completed formal training record')
    row = next(r for r in manager.snapshot()['jobs'] if r['run'] == job_id(current))
    if correction_id and correction_id != 'inplace':
        if row['state'] not in ('paused','failed','complete') or row['worker_alive']:
            raise ValueError('correction requires a completed, exited prior attempt')
    elif row['state'] != 'complete' or row['worker_alive']:
        raise ValueError('additive training requires a completed, exited parent')
    index = json.loads((parent/'checkpoint_index.json').read_text())
    checkpoint = Path(index['checkpoint']).resolve(strict=True)
    if correction_id and correction_id != 'inplace':
        expected = Path(request.get('expected_checkpoint','')).resolve()
        if expected != (parent / f'step{original.get("optimizer_steps", 0):06d}' / 'checkpoint').resolve():
            raise ValueError('correction must explicitly select the immutable original checkpoint')
        checkpoint = expected
    if checkpoint.parent.parent != parent.resolve() or checkpoint.name != 'checkpoint':
        raise ValueError('completed checkpoint must belong to this Train directory')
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
    prior_attempts = continuation_job_files(parent)
    if not correction_id and prior_attempts:
        raise ValueError('a continuation already exists; inspect/resume that phase first')
    if correction_id:
        for attempt in prior_attempts:
            status_file = attempt.parent/'status.json'
            try:
                legacy_status = json.loads(status_file.read_text())
            except (OSError, ValueError, TypeError) as error:
                raise ValueError('prior continuation must be paused and exited before correction') from error
            if legacy_status.get('state') not in ('paused','failed','complete') or legacy_status.get('worker_alive'):
                raise ValueError('prior continuation must be paused and exited before correction')
    phase = dict(storage='in-place-v1' if correction_id in (None, 'inplace') else 'correction-v1', parent_checkpoint=str(checkpoint), parent_checkpoint_sha256=identity['checkpoint_sha256'],
        parent_recipe_sha256=original['recipe_sha256'], parent_step=identity['optimizer_step'],
        training_state_sha256=identity['training_state_sha256'],
        additional_steps=additional, learning_rate=lr, scheduler=scheduler, warmup_ratio=warmup,
        optimizer='retain', rng='retain', dataset_cursor='retain', scheduler_policy='explicit-new-phase',
        gpus=gpus, parent_gpus=original['request'].get('gpus', [original['request'].get('gpu_index')]),
        batch=batch, parent_batch=dict(original.get('batch') or phase_batch(original['request'],
            original['request'].get('gpus', [original['request'].get('gpu_index')]))),
        checkpoint_policy=policy)
    previous_phase = original.get('continuation') or {}
    cursor_parent_world = previous_phase.get('cursor_parent_world')
    if cursor_parent_world is not None and len(gpus) != identity['world_size']:
        raise ValueError('已有弹性采样游标，后续追加暂须保持 GPU 数量，避免破坏游标')
    if cursor_parent_world is not None:
        phase['cursor_parent_world'] = cursor_parent_world
    if len(gpus) != identity['world_size']:
        phase['cursor_parent_world'] = identity['world_size']
        phase.update(rng='parent-rank-modulo', dataset_cursor='merge-or-partition-original-streams',
                     topology_policy='elastic-cursor-v1')
    source_files = list(ADAPTER_FILES)
    from benchmarks.b1k2026.training.absolute_joint import selected, SOURCE
    if selected(original['request']) and SOURCE not in source_files:
        source_files.append(SOURCE)
    if stage:
        from benchmarks.b1k2026.training.stage_submission import STAGE_SOURCE_FILES
        source_files = list(dict.fromkeys(source_files + list(STAGE_SOURCE_FILES)))
    parent_record = archived_parent if archived_parent and archived_parent.is_file() else parent / 'job.json'
    phase['parent_job_sha256'] = digest(parent_record)
    if correction_id and correction_id != 'inplace':
        phase['parent_job_path'] = str(parent_record)
        phase['correction_id'] = correction_id
    plan = copy.deepcopy(original)
    correction_output = parent/'continuations'/correction_id if correction_id and correction_id != 'inplace' else parent
    correction_job_id = (original['run_id'] + '__' + correction_id) if correction_id and correction_id != 'inplace' else original['run_id']
    plan.update(continuation=phase, workbench_job_id=correction_job_id,
        output=str(correction_output), adapter_root=str(manager.root),
        adapter_source_sha256={name:digest(manager.root/name) for name in source_files},
        gpus=gpus, gpu=gpus[0], batch=batch,
        optimizer_steps=identity['optimizer_step']+additional, formal_training=True,
        stop_control='optimizer-step-v1')
    phase['notes'] = request.get('notes') or f"追加训练 {identity['optimizer_step']}→{plan['optimizer_steps']}"
    if not isinstance(phase['notes'], str) or not 1 <= len(phase['notes']) <= 200:
        raise ValueError('notes length must be 1–200')
    config = phase_request(original['request'], phase, original['request']['notes'])
    plan['request'] = config
    if not isinstance(config['notes'], str) or not 1 <= len(config['notes']) <= 200:
        raise ValueError('notes length must be 1–200')
    plan['artifact_path'] = original['artifact_path']
    plan.pop('experiment_training_number', None)
    plan['recipe_sha256'] = hashlib.sha256(json.dumps(dict(request=config, continuation=phase), sort_keys=True).encode()).hexdigest()
    if stage:
        validate_stage_training_plan(plan, json.loads(Path(config['data_manifest']).read_text()))
    # The original train number, source tag and research identity never change.
    plan['formal_training_number'] = original.get('formal_training_number') or config.get('formal_training_number')
    if hasattr(manager, '_check_gpu_reservations'):
        manager._check_gpu_reservations(config)
    manager._capacity(config)
    return plan


def start(manager, request):
    from benchmarks.b1k2026.training.workbench import atomic
    plan = prepare(manager, request)
    directory = Path(plan['output'])
    phase = plan['continuation']
    if phase.get('storage') == 'correction-v1':
        directory.mkdir(parents=True, exist_ok=False)
        parent_record = Path(phase['parent_job_path'])
        if hashlib.sha256(parent_record.read_bytes()).hexdigest() != phase['parent_job_sha256']:
            raise ValueError('immutable correction parent changed after preview')
        manifest_path = Path(plan['request']['data_manifest']).resolve(strict=True)
        atomic(directory / 'data_manifest.json', json.loads(manifest_path.read_text()))
        atomic(directory / 'job.json', plan)
        atomic(directory / 'run.json', dict(schema='b1k2026-run-v1', benchmark='b1k2026',
            run_id=plan['run_id'], version=plan['version'], method_family=plan['method_family'],
            tasks=plan['tasks'], workbench_job_id=plan['workbench_job_id'], output=str(directory),
            source_revision=plan['source_revision'], config_sha256=plan['recipe_sha256'],
            data_manifest='data_manifest.json', data_manifest_sha256=plan['data_manifest_sha256'],
            data_manifest_source=str(manifest_path), formal_training=True,
            formal_training_number=plan.get('formal_training_number'), notes=plan['request']['notes']))
        return manager._spawn(directory, plan, Path(phase['parent_checkpoint']))
    current = directory / 'job.json'
    before = current.read_bytes()
    if hashlib.sha256(before).hexdigest() != phase['parent_job_sha256']:
        raise ValueError('parent recipe changed after preview')
    archived = prior_plan_path(directory, phase['parent_step'])
    if archived.is_symlink() or (archived.exists() and archived.read_bytes() != before):
        raise ValueError('conflicting archived parent recipe')
    if not archived.exists():
        # Archive exact original bytes, not a re-serialized approximation.
        temporary = archived.with_suffix('.pending')
        with temporary.open('wb') as stream:
            stream.write(before)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(archived)
    status = json.loads((directory/'status.json').read_text())
    run_file = directory/'run.json'
    run_record = json.loads(run_file.read_text()) if run_file.is_file() else {}
    with (directory/'additional_events.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(recorded_at=time.time(), run_id=plan['run_id'],
            previous_status=status, previous_run=run_record, previous_job=archived.name,
            previous_recipe_sha256=phase['parent_recipe_sha256'],
            recipe_sha256=plan['recipe_sha256'], continuation=phase), ensure_ascii=False)+'\n')
        stream.flush()
        os.fsync(stream.fileno())
    pause = directory/'pause.request'
    if pause.exists():
        pause.rename(directory/f'pause-event-{time.time_ns()}.json')
    # If dispatch fails before the worker starts, the retained parent checkpoint
    # remains a valid recovery point for the new recipe. No new Train is created.
    atomic(directory/'job.json', plan)
    atomic(directory/'status.json', dict(state='failed', step=phase['parent_step'],
        error='additional training committed; worker dispatch not yet confirmed'))
    if run_file.is_file():
        atomic(run_file, dict(run_record, config_sha256=plan['recipe_sha256'],
            adapter_source_sha256=plan['adapter_source_sha256'], workbench_job_id=plan['run_id']))
    return manager._spawn(directory, plan, Path(phase['parent_checkpoint']))
