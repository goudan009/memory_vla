"""CPU-only native data profiling, independent of training runs and checkpoints.

Loads processor configuration (never model weights), uses registered existing
resources, and emits JSON evidence on stdout. No dataset/statistics writes.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import pickle
import resource
import random
import sys
import time


@contextmanager
def timed_methods(targets, totals):
    originals = []
    for obj, name, label in targets:
        original = getattr(obj, name)
        def measured(*args, _original=original, _label=label, **kwargs):
            started = time.monotonic()
            try:
                return _original(*args, **kwargs)
            finally:
                entry = totals.setdefault(_label, dict(seconds=0.0, calls=0))
                entry['seconds'] += time.monotonic() - started
                entry['calls'] += 1
        originals.append((obj, name, name in obj.__dict__, original))
        setattr(obj, name, measured)
    try:
        yield
    finally:
        for obj, name, owned, original in originals:
            if owned:
                setattr(obj, name, original)
            else:
                delattr(obj, name)


def build_data(request, upstream, *, prefetch=False, **options):
    sys.path.insert(0, str(upstream))
    from benchmarks.b1k2026.training.worker import native_config
    from benchmarks.b1k2026.training.sampling import ObservationStrideDataset, validate_sampling
    from benchmarks.b1k2026.training.resume import resumable_type
    from benchmarks.b1k2026.training.video import decode_threads
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
    manifest = json.loads(Path(request['data_manifest']).read_text())
    config, _ = native_config(Path('/unused-cpu-profile'),
        dict(request=request, upstream=str(upstream)), manifest)
    # Match every processor override in pinned setup._create_dataset; loading
    # checkpoint defaults alone would profile a different augmentation recipe.
    overrides = {name: getattr(config.model, source) for name, source in dict(
        use_percentiles='use_percentiles', image_crop_size='image_crop_size',
        image_target_size='image_target_size', random_rotation_angle='random_rotation_angle',
        color_jitter_params='color_jitter_params', model_name='model_name',
        model_type='backbone_model_type', formalize_language='formalize_language',
        apply_sincos_state_encoding='apply_sincos_state_encoding', max_action_horizon='action_horizon',
        use_albumentations='use_albumentations_transforms', extra_augmentation_config='extra_augmentation_config',
        shortest_image_edge='shortest_image_edge', crop_fraction='crop_fraction',
        use_alternate_vl_dit='use_alternate_vl_dit', use_relative_action='use_relative_action',
        exclude_state='exclude_state', state_dropout_prob='state_dropout_prob', use_mean_std='use_mean_std').items()}
    processor = Gr00tN1d7Processor.from_pretrained(request['base_checkpoint'],
        modality_configs=config.data.modality_configs, **overrides,
        transformers_loading_kwargs={'trust_remote_code': True, 'local_files_only': True})
    processor.train()
    stride, phase = validate_sampling(request)
    dataset = ObservationStrideDataset(dataset_path=manifest['views']['train']['path'],
        embodiment_tag='new_embodiment', modality_configs=config.data.modality_configs['new_embodiment'],
        video_backend=config.data.video_backend, shard_size=config.data.shard_size,
        episode_sampling_rate=config.data.episode_sampling_rate, seed=config.data.seed,
        allow_padding=config.data.allow_padding, decode_only_used_frames=config.data.decode_only_used_frames,
        observation_stride=stride, sampling_phase=phase, video_decode_threads=decode_threads(request))
    # Use the native enum required by merge_statistics, without invoking the
    # factory's statistics generation against the read-only training data.
    from gr00t.data.embodiment_tags import EmbodimentTag
    dataset.embodiment_tag = EmbodimentTag('new_embodiment')
    return resumable_type(ShardedMixtureDataset, prefetch=prefetch, **options)(
        datasets=[dataset], weights=[1.0], processor=processor, seed=request['seed'],
        num_shards_per_epoch=config.data.num_shards_per_epoch)


def benchmark(request, upstream, shards, workers):
    """Drain actual native shards. This measures CPU supply, not GPU throughput."""
    import numpy as np
    import torch
    from benchmarks.b1k2026.training.check_prefetch import sample_digest
    data = build_data(request, upstream, prefetch=True,
        preparation_workers=workers, prefetch_shards=workers)
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
    hashes, counts, waits = [], [], []
    started = time.monotonic()
    resume_state = None
    try:
        stream = iter(data)
        for position in range(shards):
            shard_hashes = []
            tick = time.monotonic()
            item = next(stream)
            boundary_wait = time.monotonic() - tick
            count = len(data.cursor['order']) if data.cursor['order'] else 1
            shard_hashes.append(sample_digest(item))
            for offset in range(1, count):
                if position == shards - 2 and offset == count - 3:
                    resume_state = data.state_dict()
                shard_hashes.append(sample_digest(next(stream)))
            hashes.extend(shard_hashes)
            counts.append(count); waits.append(boundary_wait)
            print(json.dumps(dict(kind='pipeline_shard', workers=workers, position=position,
                samples=count, boundary_wait_seconds=boundary_wait,
                elapsed_seconds=time.monotonic()-started,
                sample_sha256=hashlib.sha256(''.join(shard_hashes).encode()).hexdigest())), flush=True)
        elapsed = time.monotonic() - started
        cursor = data.state_dict()
        assert random.getstate() == rng[0]
        assert np.array_equal(np.random.get_state()[1], rng[1][1])
        assert torch.equal(torch.get_rng_state(), rng[2])
        result = dict(kind='pipeline_summary', workers=workers, prefetch_shards=workers,
            video_decode_threads=request.get('video_decode_threads', 0),
            shards=shards, samples=len(hashes), seconds=elapsed, decisions_per_second=len(hashes)/elapsed,
            boundary_wait_seconds=waits, sample_sha256=hashlib.sha256(''.join(hashes).encode()).hexdigest(),
            cursor_sha256=sample_digest(cursor), training_rng_unchanged=True,
            parent_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print(json.dumps(result), flush=True)
        return result, (hashes, counts, resume_state)
    finally:
        data.close()


def check_resume(request, upstream, workers, evidence):
    from benchmarks.b1k2026.training.check_prefetch import sample_digest
    hashes, counts, state = evidence
    data = build_data(request, upstream, prefetch=True,
        preparation_workers=workers, prefetch_shards=workers)
    try:
        data.load_state_dict(state)
        stream = iter(data)
        expected = hashes[sum(counts[:-1])-3:sum(counts[:-1])+29]
        assert [sample_digest(next(stream)) for _ in range(32)] == expected
        print(json.dumps(dict(kind='pipeline_resume', workers=workers, samples=32,
            crossed_shard_boundary=True, samples_exact=True)), flush=True)
    finally:
        data.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request-json', required=True)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--shards', type=int, default=2)
    parser.add_argument('--mode', choices=['profile', 'benchmark'], default='profile')
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--check-resume', action='store_true')
    args = parser.parse_args()
    request = json.loads(args.request_json)
    if args.mode == 'benchmark':
        expected = None
        for workers in args.workers:
            result, evidence = benchmark(request, args.upstream, args.shards, workers)
            identity = (result['sample_sha256'], result['cursor_sha256'])
            if expected is None:
                expected = identity
            assert identity == expected, 'parallel preparation changed real samples or cursor'
            if args.check_resume and workers > 1:
                check_resume(request, args.upstream, workers, evidence)
        print(json.dumps(dict(kind='pipeline_acceptance', samples_and_cursor_exact=True,
            workers=args.workers, shards=args.shards)), flush=True)
        return
    data = build_data(request, args.upstream)
    dataset = data.datasets[0]
    from benchmarks.b1k2026.training.resume import preprocessing_rng
    from benchmarks.b1k2026.training.check_prefetch import sample_digest
    try:
        for position in range(args.shards):
            _, index, seed = data._shard_seed(position)
            totals = {}
            targets = [(dataset.episode_loader, '_load_parquet_data', 'parquet_and_columns'),
                (dataset.episode_loader, '_load_video_data', 'video_decode'),
                (dataset, 'get_datapoint', 'extract_and_process')]
            started = time.monotonic()
            with timed_methods(targets, totals), preprocessing_rng(seed):
                shard = dataset.get_shard(index)
            prepared = time.monotonic() - started
            started = time.monotonic()
            payload = pickle.dumps(shard, protocol=pickle.HIGHEST_PROTOCOL)
            serialized = time.monotonic() - started
            started = time.monotonic()
            restored = pickle.loads(payload)
            deserialized = time.monotonic() - started
            fingerprint = hashlib.sha256(''.join(sample_digest(x) for x in shard).encode()).hexdigest()
            assert fingerprint == hashlib.sha256(''.join(sample_digest(x) for x in restored).encode()).hexdigest()
            print(json.dumps(dict(kind='shard_profile', position=position, shard=index, samples=len(shard),
                preparation_seconds=prepared, methods=totals, serialize_seconds=serialized,
                deserialize_seconds=deserialized, payload_bytes=len(payload), sample_sha256=fingerprint,
                peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)), flush=True)
            del shard, restored, payload
    finally:
        data.close()


if __name__ == '__main__':
    main()
