#!/usr/bin/env python3
"""Workbench worker for native GR00T N1.7 B1K-2026 training."""
import argparse
import csv
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'src'))


def write_json(path, value):
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def publish_checkpoint_files(job, checkpoint, identity, manifest):
    """Publish all scientific metadata before making a checkpoint discoverable.

    The native directory stays intact until both identity and manifest exist.
    A failed alias/index write is distinguishable from a failed native save.
    Never overwrite another checkpoint, including a dangling symlink.
    """
    step = identity['optimizer_step']
    canonical = job / f'step{step:06d}' / 'checkpoint'
    if canonical.is_symlink():
        raise ValueError('canonical checkpoint must not be a symlink')
    if canonical.exists() and canonical.resolve() != checkpoint.resolve():
        raise ValueError('canonical checkpoint already belongs to another output')
    if not checkpoint.is_dir():
        raise ValueError('native checkpoint directory missing')
    if manifest.get('optimizer_step') != step or manifest.get('checkpoint_sha256') != identity.get('checkpoint_sha256'):
        raise ValueError('checkpoint manifest identity mismatch')
    # Both files are created while the directory is still undiscoverable.
    write_json(checkpoint / 'checkpoint_manifest.json', manifest)
    write_json(checkpoint / 'b1k2026_training.json', identity)
    canonical.parent.mkdir(exist_ok=True)
    if not canonical.exists():
        checkpoint.rename(canonical)
    # The canonical directory now contains both complete identity documents.
    write_json(job / 'checkpoint_index.json', dict(checkpoint=str(canonical), **identity))
    if checkpoint != canonical and not checkpoint.is_symlink():
        checkpoint.symlink_to(os.path.relpath(canonical, checkpoint.parent), target_is_directory=True)
    return canonical


def checkpoint_publication_failure(job, step, error):
    """Record exact failed publication phase without asserting recoverability."""
    native = job / 'native' / f'checkpoint-{step}'
    canonical = job / f'step{step:06d}' / 'checkpoint'
    record = dict(schema='b1k2026-publication-failure-v1', step=step,
                  error_type=type(error).__name__, error=str(error),
                  native_directory_present=native.is_dir(),
                  canonical_directory_present=canonical.is_dir(),
                  canonical_manifest_present=(canonical/'checkpoint_manifest.json').is_file(),
                  canonical_identity_present=(canonical/'b1k2026_training.json').is_file(),
                  recovery_verified=False, recorded_at=time.time())
    # Never mask the original failure if the disk is itself unavailable.
    try:
        write_json(job / f'publication-failure-step{step:06d}.json', record)
    except OSError:
        traceback.print_exc()
    return record


def symmetric_publication_receipt(job, checkpoint, request, frozen_stats):
    from benchmarks.b1k2026.training.default_off_baselines import (
        SYMMETRIC_MODE, verify_symmetric_saved_processor, verify_symmetric_statistics)
    from benchmarks.b1k2026.training.quantile_baseline import reference_statistics

    reference = reference_statistics(request)
    saved_stats = json.loads((checkpoint / 'statistics.json').read_text())
    bounds = verify_symmetric_statistics(saved_stats, reference)
    processor = verify_symmetric_saved_processor(checkpoint, reference)
    train_processor = json.loads((job / 'symmetric_zero_quantile_processor.json').read_text())
    if train_processor != processor or bounds != frozen_stats['effective_bounds_sha256']:
        raise ValueError('symmetric processor changed between train and publication')
    return dict(mode=SYMMETRIC_MODE, reference_sha256=frozen_stats['reference_sha256'],
                effective_bounds_sha256=bounds, processor=processor)


ACTION_GROUPS = {'base': (0, 3), 'torso': (3, 7), 'left_arm': (7, 14),
                 'left_gripper': (14, 15), 'right_arm': (15, 22), 'right_gripper': (22, 23)}


def detached_flow_statistics(action_loss, action_mask):
    """Read native *already masked* velocity MSE; no forward/RNG/autograd changes."""
    import torch
    loss, mask = action_loss.detach().float(), action_mask.detach().float()
    if loss.shape != mask.shape or loss.shape[-1] < 23:
        raise ValueError('native R1Pro loss/mask layout changed')
    slices = [(0, loss.shape[-1]), *ACTION_GROUPS.values()]
    return torch.stack([torch.stack((loss[..., start:end].sum(), mask[..., start:end].sum()))
                        for start, end in slices])


def parameter_module(name):
    name = name.removeprefix('module.')
    if 'action_head.' in name:
        return 'action_head.' + name.split('action_head.', 1)[1].split('.')[0]
    return name.split('.')[0]


def archive_training_metrics(job, rows):
    """Rebuilt from cumulative evidence after resume; never invent missing legacy fields."""
    groups = ['total', *ACTION_GROUPS]
    windows = []
    for start in sorted({((row['step'] - 1) // 1000) * 1000 + 1 for row in rows}):
        selected = [r for r in rows if start <= r['step'] < start + 1000]
        means = {}
        for group in groups:
            values = [r.get('flow_loss', {}).get(group) for r in selected]
            present = [v for v in values if v is not None]
            means[group] = sum(present) / len(present) if present else None
        windows.append(dict(first_step=start, last_step=max(r['step'] for r in selected),
            recorded_steps=len(selected), complete=len(selected) == 1000, mean_flow_loss=means))
    write_json(job / 'loss_windows_1000.json', dict(
        definition='Arithmetic mean of per-optimizer-step global masked velocity MSE; partial windows labelled.',
        windows=windows))
    fields = ['step', 'lr_used', 'lr', 'global_gradient_norm', 'step_seconds', 'samples_per_second', 'cuda_peak_bytes', *groups]
    with (job / 'training_curves.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{key: row.get(key) for key in fields if key not in groups},
                             **{group: row.get('flow_loss', {}).get(group) for group in groups}})
    series = []
    colors = ['#111827', '#2563eb', '#16a34a', '#ea580c', '#9333ea', '#0891b2', '#db2777']
    for index, group in enumerate(groups):
        points = [(r['step'], r.get('flow_loss', {}).get(group)) for r in rows]
        points = [(x, y) for x, y in points if y is not None]
        if points:
            series.append((group, colors[index], points))
    if series:
        xmax = max(x for _, _, points in series for x, _ in points)
        ymax = max(y for _, _, points in series for _, y in points) or 1
        svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="520" viewBox="0 0 1000 520">',
               '<rect width="1000" height="520" fill="white"/>',
               '<text x="40" y="24">Global masked flow velocity MSE (not action error / task success)</text>']
        for i, (group, color, points) in enumerate(series):
            coords = ' '.join(f'{40+x/max(xmax,1)*920:.2f},{450-y/ymax*390:.2f}' for x, y in points)
            svg += [f'<polyline fill="none" stroke="{color}" stroke-width="1" points="{coords}"/>',
                    f'<text x="{40+i*135}" y="490" fill="{color}">{group}</text>']
        svg += [f'<text x="40" y="470">step 0 to {xmax}; MSE 0 to {ymax:.6g}</text>', '</svg>']
        (job / 'flow_loss_curves.svg').write_text('\n'.join(svg))


def archive_training_metrics_safely(job, rows):
    """Derived plots/reports are regenerable; raw metrics and saves remain authoritative."""
    try:
        archive_training_metrics(job, rows)
    except Exception as error:
        traceback.print_exc()
        # Failure to write a diagnostic must not mask successful optimizer or
        # checkpoint progress. Raw metrics/status writes still fail closed.
        try:
            write_json(job / 'metrics_archive_warning.json', dict(
                step=rows[-1]['step'] if rows else 0,
                error_type=type(error).__name__, error=str(error),
                raw_metrics_preserved=True, recorded_at=time.time()))
        except OSError:
            traceback.print_exc()
        return False
    warning = job / 'metrics_archive_warning.json'
    if warning.is_file():
        try:
            warning.unlink()
        except OSError:
            traceback.print_exc()
    return True


@contextmanager
def single_gpu_unwrap():
    """Avoid importing the unused DeepSpeed engine in this single-GPU worker.

    Accelerate probes installed DeepSpeed while unwrapping any model; that
    optional import requires nvcc even though this recipe uses plain AdamW.
    Restrict the change to this worker and restore the helper afterwards.
    """
    import accelerate.utils.other as other
    original = other.is_deepspeed_available
    other.is_deepspeed_available = lambda: False
    try:
        yield
    finally:
        other.is_deepspeed_available = original


def resume_target(native_flag, checkpoint):
    """Keep upstream's typed flag boolean and bind the exact path at Trainer."""
    return str(checkpoint) if checkpoint is not None else native_flag


def pause_requested(job, step):
    path = job / 'pause.request'
    if not path.is_file():
        return False
    return step >= json.loads(path.read_text()).get('stop_after_step', 0)


def prepare_geometry_source(source, overlay, reference, *, training):
    """Use only a separately materialized, verified pinned native package.

    Called before any GR00T module import. The canonical source and live
    deployments are never modified. This helper is also used by the isolated
    real-sample acceptance entry, which cannot start a training job.
    """
    from benchmarks.b1k2026.contracts import inspect_upstream
    from benchmarks.b1k2026.kinematic_geometry_overlay import verify_materialized
    from benchmarks.b1k2026.kinematic_geometry_inputs import load_reference
    inspect_upstream(source)
    root = verify_materialized(source, overlay)
    provider = load_reference(reference)
    for name,module in tuple(sys.modules.items()):
        if name == 'gr00t' or name.startswith('gr00t.'):
            file = getattr(module,'__file__',None)
            if file and root not in Path(file).resolve().parents:
                raise ValueError('native package imported before isolated geometry setup: '+name)
    if str(root) in sys.path:
        sys.path.remove(str(root))
    sys.path.insert(0,str(root))
    if training:
        os.environ['R1PRO_GEOMETRY_DATASET'] = 'verified-v1'
    else:
        os.environ.pop('R1PRO_GEOMETRY_DATASET',None)
    return root,provider


def prepare_geometry_worker(plan):
    """Explicit new-method request only; never change V0.0 or its resume."""
    request = plan['request']
    geometry = request.get('kinematic_geometry')
    if geometry is None:
        return Path(plan['upstream']),None
    if plan.get('version') != 'V_0_1':
        raise ValueError('geometry input may not be enabled on an existing method/run')
    if not isinstance(geometry,dict) or set(geometry) != {'reference','overlay'}:
        raise ValueError('geometry request needs verified reference and isolated overlay')
    return prepare_geometry_source(plan['upstream'],geometry['overlay'],
                                   geometry['reference'],training=True)


def native_config(job, plan, manifest, resume_checkpoint=None):
    """Build the pinned upstream configuration without loading model/GPU state."""
    upstream, geometry = prepare_geometry_worker(plan)
    if plan.get('version') == 'V_0_2':
        from benchmarks.b1k2026.training.v02_fk_submission import prepare_worker
        upstream = prepare_worker(job, plan)
    if plan.get('version') == 'V_0_4':
        from benchmarks.b1k2026.training.v04_lookahead_submission import prepare_worker
        upstream = prepare_worker(job, plan, resuming=bool(resume_checkpoint))
    if plan.get('version') == 'V_0_3':
        from benchmarks.b1k2026.training.v03_visual_submission import prepare_worker
        upstream = prepare_worker(job, plan)
    request = plan['request']
    sys.path.insert(0, str(upstream))
    from gr00t.configs.base_config import get_default_config
    from gr00t.configs.finetune_config import FinetuneConfig
    from gr00t.eval.eval_b1k_wrapper import load_modality_config
    ft = FinetuneConfig(**request['finetune'], base_model_path=request['base_checkpoint'],
        dataset_path=manifest['views']['train']['path'], embodiment_tag='NEW_EMBODIMENT',
        output_dir=str(job / 'native'), experiment_name=None, num_gpus=len(request.get('gpus', [0])),
        save_only_model=False, skip_weight_loading=False, resume_from_checkpoint=bool(resume_checkpoint))
    load_modality_config(str(upstream / 'examples/b1k/r1pro.py'))
    config = get_default_config().load_dict({'data': {'download_cache': False, 'datasets': [dict(
        dataset_paths=[ft.dataset_path], mix_ratio=1.0, embodiment_tag='new_embodiment')]}})
    config.load_config_path = None
    for key in ('tune_llm', 'tune_visual', 'tune_projector', 'tune_diffusion_model', 'state_dropout_prob',
                'random_rotation_angle', 'color_jitter_params'):
        setattr(config.model, key, getattr(ft, key))
    if request.get('symmetric_zero_quantile') is True:
        from benchmarks.b1k2026.training.default_off_baselines import (
            install_symmetric_processor, verify_symmetric_plan)
        verify_symmetric_plan(plan, manifest)
        config.data.override_pretraining_statistics = True
        install_symmetric_processor()
    flow_schedule = request.get('flow_time_schedule')
    if flow_schedule is not None:
        from benchmarks.b1k2026.training.default_off_baselines import (
            install_logit_normal, validate_flow_time_schedule)
        flow_schedule = validate_flow_time_schedule(flow_schedule)
        from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
        install_logit_normal(Gr00tN1d7ActionHead, flow_schedule)
        config.training.flow_time_schedule = flow_schedule
    config.model.load_bf16 = False
    config.model.reproject_vision = False
    config.model.backbone_trainable_params_fp32 = True
    config.model.use_relative_action = True
    from benchmarks.b1k2026.training.quantile_baseline import selected as quantile_selected
    if quantile_selected(request):
        from benchmarks.b1k2026.training.quantile_baseline import install_processor, verify_plan
        verify_plan(plan)
        config.data.override_pretraining_statistics = True
        if request.get('symmetric_zero_quantile') is not True:
            install_processor()
    if plan.get('version') == 'V_0_3':
        from benchmarks.b1k2026.training.quantile_baseline import install_processor
        config.data.override_pretraining_statistics = True
        install_processor()
        config.model.kinematic_visual_geometry_spec = request['kinematic_visual']['geometry_reference']
        # Leave the model spec unset until the official weights are loaded.
        # The overlay attaches the zero-output adapter after that load.
    if 'action_representation' in request:
        from benchmarks.b1k2026.training.absolute_joint import configure, validate_recipe, validate_continuation
        if plan.get('continuation'):
            validate_continuation(plan, len(request['gpus']), resume_checkpoint)
        else:
            validate_recipe(request, len(request['gpus']))
        configure(config.data)
    if geometry is not None:
        config.model.kinematic_spatial_config = geometry.model_spec()
        config.model.kinematic_geometry_spec = request['kinematic_geometry']['reference']
    for key in ('global_batch_size', 'gradient_accumulation_steps', 'dataloader_num_workers',
                'learning_rate', 'weight_decay', 'warmup_ratio', 'max_steps', 'save_steps'):
        setattr(config.training, key, getattr(ft, key))
    config.training.start_from_checkpoint = ft.base_model_path
    config.training.optim = 'adamw_torch'
    config.training.output_dir = str(job / 'native')
    config.training.experiment_name = None
    config.training.num_gpus = len(request.get('gpus', [0]))
    config.training.use_wandb = False
    config.training.logging_steps = 1
    config.training.save_steps = ft.save_steps
    config.training.save_total_limit = ft.max_steps + 1
    config.training.save_only_model = False
    config.training.resume_from_checkpoint = bool(resume_checkpoint)
    config.data.seed = request['seed']
    for key, value in request.get('training', {}).items():
        setattr(config.training, key, value)
    config.data.video_backend = request.get('video_backend', 'opencv')
    config.data.decode_only_used_frames = request.get('decode_only_used_frames', True)
    for key in ('shard_size', 'episode_sampling_rate', 'num_shards_per_epoch'):
        setattr(config.data, key, getattr(ft, key))
    config.training.gradient_checkpointing = request['gradient_checkpointing']
    if plan.get('hardware_resume'):
        from benchmarks.b1k2026.training.resume import hardware_resume_options
        hardware = hardware_resume_options(plan, plan['hardware_resume'])
        config.training.global_batch_size = hardware['microbatch']
        config.training.gradient_accumulation_steps = hardware['gradient_accumulation_steps']
    return config, ft


def train(job, resume_checkpoint=None):
    geometry_plan=json.loads((job/'job.json').read_text())
    if geometry_plan.get('version')=='V_0_1':
        from benchmarks.b1k2026.training.geometry_submission import verify_geometry
        verify_geometry(geometry_plan,starting=True)
    from benchmarks.b1k2026.data.manifest import digest, verify_manifest
    from benchmarks.b1k2026.training.resume import resumable_type, preparation_options
    from benchmarks.b1k2026.contracts import (inspect_upstream, inspect_checkpoint, checkpoint_digest,
        inspect_training_checkpoint, TRAINING_STATE_FILES, file_sha256)

    plan = json.loads((job / 'job.json').read_text())
    request = plan['request']
    from benchmarks.b1k2026.training.resume import runtime_stop_step
    stop_step = runtime_stop_step(plan)
    from benchmarks.b1k2026.training.performance import validate_performance, GPUMonitor, wait_for_pair
    performance = validate_performance(request)
    if performance and resume_checkpoint:
        raise ValueError('performance-only runs have no resumable checkpoint')
    for name, expected in plan['adapter_source_sha256'].items():
        if digest(PROJECT_ROOT / name) != expected:
            raise ValueError('adapter source changed since preview: ' + name)
    upstream = Path(plan['upstream'])
    inspect_upstream(upstream)
    if plan.get('version') in ('V_0_2','V_0_4'):
        from benchmarks.b1k2026.training.v02_fk_submission import verify_parent
        verify_parent(request, verify_weights=False)
    else:
        inspect_checkpoint(request['base_checkpoint'], role='generic')
    if checkpoint_digest(request['base_checkpoint']) != request['base_sha256']:
        raise ValueError('base checkpoint changed since preview')
    manifest = verify_manifest(request['data_manifest'])
    if digest(request['data_manifest']) != plan['data_manifest_sha256']:
        raise ValueError('training data manifest changed')
    starting_phase = False
    if resume_checkpoint:
        identity = inspect_training_checkpoint(resume_checkpoint)
        phase = plan.get('continuation')
        starting_phase = bool(phase and str(resume_checkpoint.resolve()) == phase['parent_checkpoint'])
        expected_recipe = phase['parent_recipe_sha256'] if starting_phase else plan['recipe_sha256']
        if (identity['recipe_sha256'] != expected_recipe or identity['run_id'] != request['run_id']
                or identity['data_manifest_sha256'] != plan['data_manifest_sha256']):
            raise ValueError('resume training lineage changed')
        if starting_phase and (identity['optimizer_step'] != phase['parent_step']
                or identity['checkpoint_sha256'] != phase['parent_checkpoint_sha256']
                or identity['training_state_sha256'] != phase['training_state_sha256']):
            raise ValueError('additive phase parent state changed')
    config, ft = native_config(job, plan, manifest, resume_checkpoint)
    if plan.get('schedule_resume'):
        if not resume_checkpoint:
            raise ValueError('original-schedule continuation requires a full checkpoint')
        config.training.save_total_limit = 0
    import torch
    import torch.distributed as dist
    rank = int(os.environ.get('RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    def gather(value):
        if world == 1:
            return [value]
        result = [None] * world
        dist.all_gather_object(result, value)
        return result
    def barrier():
        if world > 1:
            dist.barrier()
    from transformers import TrainerCallback
    from gr00t.experiment import experiment
    from gr00t.data.dataset import factory
    from functools import partial
    from benchmarks.b1k2026.training.sampling import ObservationStrideDataset, validate_sampling
    from benchmarks.b1k2026.training.video import decode_threads
    stride, phase = validate_sampling(request)
    factory.ShardedSingleStepDataset = partial(ObservationStrideDataset,
        observation_stride=stride, sampling_phase=phase, video_decode_threads=decode_threads(request),
        **({'sampling_mode': request['sampling_mode']} if request.get('sampling_mode') == 'global_random' else {}))
    factory.ShardedMixtureDataset = resumable_type(factory.ShardedMixtureDataset, prefetch=True,
        **preparation_options({**request, **plan.get('hardware_resume', {})}))
    continuation = plan.get('continuation', {})
    previous_world = len(continuation.get('parent_gpus', request.get('gpus', [0])))
    parent_world = continuation.get('cursor_parent_world', previous_world)
    elastic = bool(continuation and parent_world != world)
    topology_change = bool(continuation and previous_world != world)
    if elastic:
        from benchmarks.b1k2026.training.continuation import elastic_cursor_type
        factory.ShardedMixtureDataset = elastic_cursor_type(factory.ShardedMixtureDataset, parent_world)
    if rank == 0:
        write_json(job / 'runtime_environment.json', dict(python=sys.version, executable=sys.executable, world_size=world,
        torch=torch.__version__, cuda=torch.version.cuda,
        packages={name:importlib.metadata.version(name) for name in
                  ('transformers','accelerate','albumentations','pyarrow')},
        upstream_revision=plan['source_revision'], adapter_source_sha256=plan['adapter_source_sha256']))

    holder = {}
    loader_clock = {'wait_seconds': 0.0, 'batches': 0}
    metrics = []
    snapshots = {}
    flow_batches = []
    lr_used = None
    paused = False
    started = time.time()
    previous = dict(time=started, samples=0, data_wait_seconds=0.0, batches=0)
    if (job / 'metrics.jsonl').is_file():
        metrics = [json.loads(line) for line in (job / 'metrics.jsonl').read_text().splitlines()]

    # In-place additions append cumulative metrics, including elapsed time.
    elapsed_offset = metrics[-1].get('elapsed_seconds', 0) if metrics else 0
    phase_start = continuation.get('parent_step', 0)

    class Observer(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
            if request.get('action_representation'):
                from benchmarks.b1k2026.training.absolute_joint import verify_processor
                evidence = verify_processor(holder['trainer'].train_dataset.processor)
                if rank == 0:
                    write_json(job / 'absolute_joint_processor.json', evidence)
            from benchmarks.b1k2026.training.quantile_baseline import selected, verify_processor as verify_quantile
            if selected(request) and request.get('symmetric_zero_quantile') is not True:
                evidence = verify_quantile(holder['trainer'].train_dataset.processor, request)
                if rank == 0:
                    write_json(job / 'relative_quantile_processor.json', evidence)
            if plan.get('version') == 'V_0_3':
                evidence = verify_quantile(holder['trainer'].train_dataset.processor, request)
                if not any('action_head.kinematic_visual.' in n and p.requires_grad for n,p in model.named_parameters()):
                    raise RuntimeError('V0.3 adapter missing from trainable model')
                if rank == 0:
                    write_json(job / 'relative_quantile_processor.json', evidence)
            if plan.get('version') == 'V_0_2':
                from benchmarks.b1k2026.v02_fk_runtime import verify_actual_processor
                verify_actual_processor(holder['trainer'].train_dataset.processor)
            if plan.get('version') == 'V_0_4':
                from benchmarks.b1k2026.v02_fk_runtime import verify_actual_processor, QNEXT_FK
                verify_actual_processor(holder['trainer'].train_dataset.processor, spec={'recipe':QNEXT_FK})
                from benchmarks.b1k2026.training.v04_lookahead_submission import HINGE_RECIPE
                if request['velocity_lookahead']['recipe'] == HINGE_RECIPE and not resume_checkpoint:
                    from benchmarks.b1k2026.v04_lookahead_runtime import calibrate_before_update
                    calibrate_before_update(holder['trainer'], model, request['seed'])
            if request.get('symmetric_zero_quantile') is True:
                from benchmarks.b1k2026.training.default_off_baselines import verify_symmetric_processor
                from benchmarks.b1k2026.training.quantile_baseline import reference_statistics
                evidence = verify_symmetric_processor(
                    holder['trainer'].train_dataset.processor, reference_statistics(request))
                if rank == 0:
                    write_json(job / 'symmetric_zero_quantile_processor.json', evidence)
            sampling = [d.sampling_summary() for d in holder['trainer'].train_dataset.datasets]
            holder['effective_anchors'] = sum(d['effective_anchors'] for d in sampling)
            if rank == 0:
                write_json(job / 'sampling_summary.json', dict(datasets=sampling,
                    effective_anchors=holder['effective_anchors']))
            expected = {name: p for name, p in model.named_parameters() if p.requires_grad}
            actual = {id(p) for group in optimizer.param_groups for p in group['params']}
            if not expected or any(id(p) not in actual for p in expected.values()):
                raise RuntimeError('trainable parameters missing from optimizer')
            if rank == 0:
                write_json(job / 'trainable_parameters.json', {name: list(p.shape) for name, p in expected.items()})
                modules = {}
                for name, p in model.named_parameters():
                    entry = modules.setdefault(parameter_module(name), dict(trainable_parameters=0, frozen_parameters=0))
                    entry['trainable_parameters' if p.requires_grad else 'frozen_parameters'] += p.numel()
                write_json(job / 'parameter_modules.json', modules)
            if resume_checkpoint:
                if not optimizer.state:
                    raise RuntimeError('resume did not restore optimizer state')
                steps = [float(value['step']) for value in optimizer.state.values() if 'step' in value]
                if not steps or max(steps) != state.global_step:
                    raise RuntimeError('restored optimizer steps differ from trainer step')
                events = gather(dict(checkpoint=str(resume_checkpoint),step=state.global_step,rank=rank,
                        optimizer_entries=len(optimizer.state),optimizer_max_step=max(steps),
                        scheduler=holder['trainer'].lr_scheduler.state_dict(),
                        dataset_cursor=holder['trainer'].train_dataset.cursor,
                        training_state_sha256=identity['training_state_sha256']))
                if rank == 0:
                    with (job / 'resume_events.jsonl').open('a') as stream:
                        for event in events:
                            stream.write(json.dumps(event)+'\n')

        def on_step_begin(self, args, state, control, optimizer=None, **kwargs):
            nonlocal lr_used
            if performance and state.global_step == 20:
                if request.get('gpu_sharing_group'):
                    wait_for_pair(job, request['gpu_sharing_group'])
                previous['time'] = time.time()
            lr_used = optimizer.param_groups[0]['lr']

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            snapshots.clear()
            observed_modules = set()
            for name, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    if not torch.isfinite(p.grad).all():
                        raise RuntimeError('nonfinite gradient: ' + name)
                    module = parameter_module(name)
                    if module not in observed_modules and p.grad.float().norm().item() > 0:
                        position = p.grad.detach().flatten().abs().argmax().item()
                        snapshots[name] = (p, position, p.detach().flatten()[position].float().cpu().clone(),
                                           p.grad.detach().float().norm().item())
                        observed_modules.add(module)
            if not snapshots:
                raise RuntimeError('no nonzero trainable gradient')
            if plan.get('version') == 'V_0_3' and not any(
                    'action_head.kinematic_visual.' in name for name in snapshots):
                raise RuntimeError('V0.3 adapter received no nonzero gradient')

        def on_step_end(self, args, state, control, **kwargs):
            nonlocal paused
            delta = {name: (p.detach().flatten()[position].float().cpu() - before).abs().item()
                     for name, (p, position, before, _) in snapshots.items()}
            now = time.time()
            samples = holder['trainer'].train_dataset.cursor['samples']
            row = dict(step=state.global_step, rank=rank, elapsed_seconds=elapsed_offset + now - started,
                lr_used=lr_used,
                lr=holder['trainer'].get_learning_rates()[0] if hasattr(holder['trainer'], 'get_learning_rates')
                   else holder['trainer'].optimizer.param_groups[0]['lr'],
                gradient_norms={name: g for name, (_, _, _, g) in snapshots.items()}, parameter_delta=delta,
                samples=samples, step_seconds=now-previous['time'],
                data_wait_seconds=loader_clock['wait_seconds']-previous['data_wait_seconds'],
                batches=loader_clock['batches']-previous['batches'],
                samples_per_second=(samples-previous['samples'])/(now-previous['time']),
                cuda_peak_bytes=torch.cuda.max_memory_allocated())
            if performance:
                row.update(wall_time=now, step_started_at=previous['time'])
            row.update(cuda_allocated_bytes=torch.cuda.memory_allocated(),
                       cuda_reserved_bytes=torch.cuda.memory_reserved(),
                       cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                       observation_stride=stride, effective_anchors=holder['effective_anchors'])
            # Include all microbatches, including DDP-local masks, without
            # additional model calls or random draws.
            packed = torch.stack(flow_batches).sum(0).cpu().tolist() if flow_batches else None
            flow_batches.clear()
            row['flow_statistics'] = packed
            row['module_update_samples'] = {parameter_module(name): dict(parameter=name,
                gradient_norm=snapshots[name][3], scalar_abs_delta=change)
                for name, change in delta.items()}
            row['dataset_cursor'] = {k: v for k, v in holder['trainer'].train_dataset.cursor.items() if k != 'order'}
            if hasattr(holder['trainer'], 'current_gradient_norm'):
                row['global_gradient_norm'] = holder['trainer'].current_gradient_norm
            previous.update(time=now, samples=samples,
                            data_wait_seconds=loader_clock['wait_seconds'], batches=loader_clock['batches'])
            row['compute_seconds'] = max(0.0, row['step_seconds'] - row['data_wait_seconds'])
            ranks = gather(row)
            row = dict(row, rank_metrics=ranks, samples=sum(r['samples'] for r in ranks),
                       samples_per_second=sum(r['samples_per_second'] for r in ranks),
                       data_wait_seconds=max(r['data_wait_seconds'] for r in ranks),
                       compute_seconds=max(r['compute_seconds'] for r in ranks),
                       batches=sum(r['batches'] for r in ranks),
                       cuda_peak_bytes=max(r['cuda_peak_bytes'] for r in ranks))
            row['sampling_equivalent_epoch'] = row['samples'] / holder['effective_anchors']
            if row.get('global_gradient_norm') is not None:
                row['gradient_clipped'] = row['global_gradient_norm'] > args.max_grad_norm
                recorded = [r['gradient_clipped'] for r in metrics if 'gradient_clipped' in r]
                row['gradient_clipping_ratio'] = (sum(recorded) + row['gradient_clipped']) / (len(recorded) + 1)
            if all(r.get('flow_statistics') is not None for r in ranks):
                row['flow_loss'] = {}
                for i, group in enumerate(['total', *ACTION_GROUPS]):
                    numerator = sum(r['flow_statistics'][i][0] for r in ranks)
                    denominator = sum(r['flow_statistics'][i][1] for r in ranks)
                    row['flow_loss'][group] = numerator / denominator if denominator else None
            metrics.append(row)
            if rank == 0:
                with (job / 'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                write_json(job / 'status.json', dict(state='running', step=state.global_step, pid=os.getpid()))
                if state.global_step % 1000 == 0:
                    archive_training_metrics_safely(job, metrics)
            if plan.get('continuation', {}).get('checkpoint_policy'):
                from benchmarks.b1k2026.training.continuation import checkpoint_due
                control.should_save = checkpoint_due(plan['continuation'], state.global_step)
            if (plan.get('version') in ('V_0_1','V_0_2','V_0_3','V_0_4') or request.get('paired_baseline')) and request.get('checkpoint_steps'):
                control.should_save = state.global_step in request['checkpoint_steps']
            if plan.get('schedule_resume'):
                control.should_save = state.global_step in plan['schedule_resume']['checkpoint_steps']
            pause = pause_requested(job, state.global_step) or (not resume_checkpoint and request.get('pause_after_steps') == state.global_step)
            if any(gather(pause)):
                paused = True
                control.should_save = control.should_training_stop = True
            if state.global_step >= stop_step:
                control.should_save = control.should_training_stop = True
            if state.global_step >= ft.max_steps:
                control.should_save = True
            if performance:
                control.should_save = False

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and 'loss' in logs:
                if not math.isfinite(logs['loss']):
                    raise RuntimeError('nonfinite logged loss')
                if rank == 0:
                    with (job / 'loss.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(step=state.global_step, **logs)) + '\n')

    original_trainer = experiment.Gr00tTrainer

    class CursorTrainer(original_trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            holder['trainer'] = self
            original_clip = self.accelerator.clip_grad_norm_
            def measured_clip(*clip_args, **clip_kwargs):
                norm = original_clip(*clip_args, **clip_kwargs)
                self.current_gradient_norm = float(norm.detach().cpu()) if hasattr(norm, 'detach') else float(norm)
                return norm
            self.accelerator.clip_grad_norm_ = measured_clip
            self.add_callback(Observer())

        def _save_checkpoint(self, *args, **kwargs):
            if not performance:
                return super()._save_checkpoint(*args, **kwargs)

        def save_model(self, *args, **kwargs):
            if not performance:
                return super().save_model(*args, **kwargs)

        def create_scheduler(self, num_training_steps, optimizer=None):
            if plan.get('continuation'):
                from benchmarks.b1k2026.training.continuation import phase_scheduler
                if self.lr_scheduler is None:
                    self.lr_scheduler = phase_scheduler(optimizer or self.optimizer, plan['continuation'])
                    self._created_lr_scheduler = True
                return self.lr_scheduler
            return super().create_scheduler(num_training_steps, optimizer)

        def _load_optimizer_and_scheduler(self, checkpoint):
            super()._load_optimizer_and_scheduler(checkpoint)
            phase = plan.get('continuation')
            if phase and starting_phase:
                from benchmarks.b1k2026.training.continuation import phase_scheduler
                # Parent moments/step counters remain loaded. Its exhausted
                # scheduler is replaced only at the explicit phase boundary.
                self.lr_scheduler = phase_scheduler(self.optimizer, phase)

        def _load_rng_state(self, checkpoint):
            if topology_change and starting_phase:
                from benchmarks.b1k2026.training.continuation import restore_phase_rng
                restore_phase_rng(checkpoint, parent_world, rank)
                return
            return super()._load_rng_state(checkpoint)

        def train(self, resume_from_checkpoint=None, **kwargs):
            checkpoint = resume_checkpoint
            if (plan.get('continuation') and starting_phase) or (resume_checkpoint and plan.get('hardware_resume')):
                from benchmarks.b1k2026.training.continuation import phase_resume_view
                if rank == 0:
                    phase_resume_view(job, resume_checkpoint, plan['batch']['microbatch'])
                barrier()
                checkpoint = job / 'phase_resume'
            return super().train(resume_from_checkpoint=resume_target(resume_from_checkpoint,checkpoint), **kwargs)

        def get_train_dataloader(self):
            # Exact cursor restore replaces the upstream reseed-on-resume path.
            self.args.ignore_data_skip = True
            if resume_checkpoint:
                if topology_change and starting_phase:
                    self.train_dataset.load_parent_checkpoint(resume_checkpoint)
                else:
                    name = f'dataset_state_rank{rank}.json' if world > 1 else 'dataset_state.json'
                    self.train_dataset.load_state_dict(json.loads((resume_checkpoint / name).read_text()))
                previous['samples'] = self.train_dataset.cursor['samples']
            generator = torch.Generator().manual_seed(request['seed'])
            dataloader = torch.utils.data.DataLoader(self.train_dataset, batch_size=self._train_batch_size,
                collate_fn=self.data_collator, num_workers=0, generator=generator)

            class TimedIterator:
                def __init__(self, iterator):
                    self.iterator = iterator
                def __iter__(self):
                    return self
                def __next__(self):
                    before = time.perf_counter()
                    value = next(self.iterator)
                    loader_clock['wait_seconds'] += time.perf_counter() - before
                    loader_clock['batches'] += 1
                    return value

            class TimedDataLoader:
                def __init__(self, wrapped):
                    self.wrapped = wrapped
                def __iter__(self):
                    return TimedIterator(iter(self.wrapped))
                def __len__(self):
                    return len(self.wrapped)
                def __getattr__(self, name):
                    return getattr(self.wrapped, name)

            return TimedDataLoader(dataloader)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss, outputs = super().compute_loss(model, inputs, return_outputs=True,
                                                 num_items_in_batch=num_items_in_batch)
            if not torch.isfinite(loss).all():
                raise RuntimeError('nonfinite actual training loss')
            if model.training:
                flow_batches.append(detached_flow_statistics(outputs['action_loss'], outputs['action_mask']))
            return (loss, outputs) if return_outputs else loss

    original_format = experiment.CheckpointFormatCallback

    class PublishCheckpoint(original_format):
        def on_save(self, args, state, control, **kwargs):
            super().on_save(args, state, control, **kwargs)
            checkpoint = Path(args.output_dir) / f'checkpoint-{state.global_step}'
            barrier()
            name = f'dataset_state_rank{rank}.json' if world > 1 else 'dataset_state.json'
            write_json(checkpoint / name, holder['trainer'].train_dataset.state_dict())
            updates = gather(any(any(v > 0 for v in r['parameter_delta'].values()) for r in metrics if r['step'] > phase_start))
            barrier()
            publication_error = None
            if rank == 0:
                try:
                    self._publish_rank_zero(checkpoint, state, updates)
                except Exception as error:
                    checkpoint_publication_failure(job, state.global_step, error)
                    publication_error = f'{type(error).__name__}: {error}'
                    traceback.print_exc()
            # All ranks observe the same publication result before continuing.
            failures = gather(publication_error)
            if any(failures):
                raise RuntimeError('checkpoint publication failed: ' + next(e for e in failures if e))

        def _publish_rank_zero(self, checkpoint, state, updates):
            states = (list(TRAINING_STATE_FILES) if world == 1 else
                ['optimizer.pt','scheduler.pt','trainer_state.json'] +
                [f'{stem}{r}{ext}' for r in range(world)
                 for stem,ext in [('rng_state_','.pth'),('dataset_state_rank','.json')]])
            required = states + ['processor_config.json', 'statistics.json']
            if any(not (checkpoint / name).is_file() for name in required):
                raise RuntimeError('native checkpoint is missing complete training state')
            quantile_receipt = None
            from benchmarks.b1k2026.training.quantile_baseline import selected, verify_saved
            if ((selected(request) and request.get('symmetric_zero_quantile') is not True)
                    or plan.get('version') == 'V_0_3'):
                quantile_receipt = verify_saved(checkpoint, request)
            if plan.get('version') == 'V_0_3':
                from benchmarks.b1k2026.training.v03_visual_submission import verify_saved_visual
                verify_saved_visual(checkpoint, plan['kinematic_visual'])
            symmetric_receipt = None
            if request.get('symmetric_zero_quantile') is True:
                symmetric_receipt = symmetric_publication_receipt(
                    job, checkpoint, request, plan['symmetric_zero_quantile'])
            flow_receipt = None
            if request.get('flow_time_schedule') is not None:
                from benchmarks.b1k2026.training.default_off_baselines import flow_time_receipt
                flow_receipt = flow_time_receipt(request['flow_time_schedule'])
            if plan.get('version') in ('V_0_2','V_0_4'):
                from benchmarks.b1k2026.training.v02_fk_submission import (
                    certify_qnext_statistics, quantile_recipe, qnext_recipe,
                    verify_saved_qnext_processor, STAT_REFERENCE)
                if quantile_recipe(request):
                    from benchmarks.b1k2026.relative_quantile import verify_effective, MODE
                    saved = json.loads((checkpoint/'statistics.json').read_text())
                    if qnext_recipe(request):
                        quantile_receipt = certify_qnext_statistics(
                            plan['data_manifest_sha256'], saved)
                        quantile_receipt["processor"] = verify_saved_qnext_processor(
                            json.loads((checkpoint/'processor_config.json').read_text()))
                    else:
                        raw_stats = json.loads((Path(STAT_REFERENCE)/'statistics.json').read_text())
                        quantile_receipt = dict(mode=MODE, effective_bounds_sha256=verify_effective(saved, raw_stats))
            identity = dict(benchmark='b1k2026', version=plan['version'], display_version=plan['display_version'],
                method_family=plan['method_family'], run_id=request['run_id'],
                test_id=plan['test_id'], experiment_id=plan['experiment_id'], artifact_path=plan['artifact_path'],
                optimizer_step=state.global_step, tasks=manifest['views']['train']['tasks'],
                source_revision=plan['source_revision'], base_sha256=request['base_sha256'],
                adapter_source_sha256=plan['adapter_source_sha256'],
                data_manifest_sha256=plan['data_manifest_sha256'], recipe_sha256=plan['recipe_sha256'],
                language_mode=manifest['language_mode'], task_prompts=manifest['views']['train']['task_prompts'],
                training_state_sha256={name:file_sha256(checkpoint / name) for name in states},
                checkpoint_sha256=checkpoint_digest(checkpoint), complete=True,
                world_size=world, batch=plan['batch'], rank_update_verified=[r for r,v in enumerate(updates) if v],
                parameter_update_verified=all(updates))
            if request.get('action_representation'):
                from benchmarks.b1k2026.training.absolute_joint import verify_saved_processor
                verify_saved_processor(json.loads((checkpoint/'processor_config.json').read_text())['processor_kwargs'])
                identity['action_representation'] = request['action_representation']
            if plan.get('continuation'):
                identity['continuation'] = plan['continuation']
            if plan.get('version') == 'V_0_2':
                from benchmarks.b1k2026.training.v02_fk_submission import initialization
                identity['weight_initialization'] = dict(initialization(request),
                    fk_calibration=json.loads((job/'v02_fk_calibration.json').read_text()))
            if plan.get('version') == 'V_0_4':
                from benchmarks.b1k2026.training.v04_lookahead_submission import checkpoint_method_receipt
                identity['velocity_lookahead'] = checkpoint_method_receipt(job,plan)
                identity['weight_initialization'] = plan['weight_initialization']
            if plan.get('version') == 'V_0_3':
                identity['kinematic_visual'] = plan['kinematic_visual']
            if quantile_receipt is not None:
                identity['action_normalization'] = quantile_receipt
            if symmetric_receipt is not None:
                identity['symmetric_zero_quantile'] = symmetric_receipt
            if flow_receipt is not None:
                identity['flow_time_schedule'] = flow_receipt
            if plan.get('hardware_resume'):
                identity['hardware_resume'] = plan['hardware_resume']
            if plan.get('schedule_resume'):
                identity['schedule_resume'] = plan['schedule_resume']
            if plan.get('continuation') and state.global_step <= phase_start:
                raise ValueError('additional training must not publish a parent checkpoint')
            publication_manifest = dict(
                schema='b1k2026-checkpoint-v1', benchmark='b1k2026',
                run_id=request['run_id'],
                checkpoint_id=f"{request['run_id']}__step{state.global_step:06d}",
                optimizer_step=state.global_step, tasks=manifest['views']['train']['tasks'],
                checkpoint_sha256=identity['checkpoint_sha256'],
                data_manifest_sha256=plan['data_manifest_sha256'],
                source_revision=plan['source_revision'], full_training_state=True,
                training_state_sha256=identity['training_state_sha256'],
                workbench_job_id=plan.get('workbench_job_id',request['run_id']))
            publish_checkpoint_files(job, checkpoint, identity, publication_manifest)
            archive_training_metrics_safely(job, metrics)

    experiment.Gr00tTrainer = CursorTrainer
    experiment.CheckpointFormatCallback = PublishCheckpoint
    if rank == 0:
        from benchmarks.b1k2026.training.default_off_baselines import save_effective_config
        save_effective_config(config, job / 'effective_config.yaml', request.get('flow_time_schedule'))
    monitor = GPUMonitor(job, request['gpus'][0]) if performance else None
    if monitor:
        monitor.start()
    try:
        with single_gpu_unwrap():
            experiment.run(config)
    finally:
        trainer = holder.get('trainer')
        if trainer is not None:
            trainer.train_dataset.close()
        if monitor:
            monitor.close()
    barrier()
    if rank != 0:
        return
    if performance:
        if (len(metrics) != 120 or metrics[-1]['step'] != 120
                or not any(any(value > 0 for value in row['parameter_delta'].values()) for row in metrics)):
            raise RuntimeError('performance run did not complete its 120 real updates')
        write_json(job / 'status.json', dict(state='complete', step=120, pid=os.getpid(),
            checkpoint=None, performance_only=True, checkpoint_saved=False))
        return
    index = json.loads((job / 'checkpoint_index.json').read_text())
    if plan.get('continuation') and (index['optimizer_step'] <= phase_start or index['recipe_sha256'] != plan['recipe_sha256']):
        raise RuntimeError('additional training did not publish a new checkpoint')
    if not paused and index['optimizer_step'] < stop_step:
        raise RuntimeError('training ended before its approved budget')
    if not index['parameter_update_verified']:
        raise RuntimeError('no measured parameter update; training is not accepted')
    write_json(job / 'status.json', dict(state='paused' if paused else 'complete',
        step=index['optimizer_step'], checkpoint=index['checkpoint'], pid=os.getpid()))
    archive_training_metrics_safely(job, metrics)
    category = ('formal training with additional steps' if plan.get('continuation', {}).get('storage') == 'in-place-v1' else
        'additive training phase' if plan.get('continuation') else
        'engineering test' if request['engineering_only'] else f"formal training #{request['formal_training_number']}")
    (job / 'training_report.md').write_text(
        f"# B1K-2026 {category}\n\nRun: {request['run_id']}\n\n"
        f"Optimizer steps: {index['optimizer_step']}\n\nState: {'paused' if paused else 'complete'}\n\n"
        f"Checkpoint: {index['checkpoint']}\n\nParameter update measured: true. "
        "Model reload, strict-resume comparison and simulation task success require their separate acceptance.\n\n"
        f"Scheduler: {request.get('training', {}).get('lr_scheduler_type')}\n\n"
        "Actual full parameters: job.json / effective_config.yaml; source/environment: runtime_environment.json.\n\n"
        "Metrics: training_curves.csv, flow_loss_curves.svg, loss_windows_1000.json, metrics.jsonl, loss.jsonl, "
        "parameter_modules.json. Group flow loss is velocity MSE, not physical action error. "
        "Module deltas sample one nonzero-gradient scalar per module, not every parameter. "
        "Dataset cursors record consumed samples/shards, not a count of unique episodes.\n\n"
        "Fixed validation and matched closed-loop results: pending separate Workbench jobs; "
        "do not infer task capability from training loss.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True, type=Path)
    parser.add_argument('--resume-checkpoint', type=Path)
    args = parser.parse_args()
    try:
        train(args.job, args.resume_checkpoint)
    except Exception as error:
        traceback.print_exc()
        metrics = args.job / 'metrics.jsonl'
        step = max((json.loads(line)['step'] for line in metrics.read_text().splitlines()),default=0) if metrics.is_file() else 0
        if int(os.environ.get('RANK','0')) == 0:
            publication = args.job / f'publication-failure-step{step:06d}.json'
            failure = dict(state='failed', step=step, error=str(error), pid=os.getpid())
            if str(error).startswith('checkpoint publication failed:') and publication.is_file():
                failure.update(failure_phase='checkpoint_publication', publication_receipt=publication.name)
            write_json(args.job / 'status.json', failure)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
