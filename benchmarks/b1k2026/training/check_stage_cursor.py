"""Read real stage batches and compare CPU cursor/resume/spawn prefetch.

Uses the pinned native processor without loading model weights. This is a
bounded data-path check, not a GPU optimizer/full-checkpoint acceptance receipt.
The small shard size is explicit in the report; production sharding is checked
separately by check_stage_sampling with the unchanged recipe.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random


def verify(args):
    from benchmarks.b1k2026.training.worker import native_config
    from benchmarks.b1k2026.data.manifest import verify_manifest, digest
    from benchmarks.b1k2026.contracts import inspect_upstream
    inspect_upstream(args.upstream)
    import numpy as np
    import torch
    from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    from benchmarks.b1k2026.stages import StageRegistry
    from .stage_sampling import StageFilteredDataset
    from .stage_resume import stage_resumable_type
    from .check_prefetch import sample_digest
    torch.set_num_threads(2)
    manifest = verify_manifest(args.manifest)
    registry = StageRegistry.load(args.registry)
    request = json.loads(args.recipe.read_text())
    config, _ = native_config(Path('.'), dict(upstream=str(args.upstream), request=request), manifest)
    selection = registry.select(args.stage or [registry.ids[-1]])
    processor = Gr00tN1d7Processor.from_pretrained(args.processor,
        model_name=str(args.processor_model), modality_configs=config.data.modality_configs,
        transformers_loading_kwargs={'trust_remote_code': True, 'local_files_only': True})
    processor.train()
    rows = []
    for split in ('train', 'validation'):
        dataset = StageFilteredDataset(dataset_path=manifest['views'][split]['path'],
            embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
            modality_configs=config.data.modality_configs['new_embodiment'],
            video_backend=config.data.video_backend, shard_size=args.shard_size,
            episode_sampling_rate=config.data.episode_sampling_rate, seed=config.data.seed,
            allow_padding=config.data.allow_padding, decode_only_used_frames=True,
            stage_registry=registry, stage_selection=selection)
        for rank in range(args.world_size):
            def build(prefetch):
                # Each comparison models a fresh worker process. Native decoder
                # handles must not survive a previous spawn/pickle lifecycle.
                dataset.episode_loader._video_pool.clear()
                mixture = stage_resumable_type(ShardedMixtureDataset, prefetch=prefetch)(
                    [dataset], [1.0], processor, seed=config.data.seed,
                    num_shards_per_epoch=config.data.num_shards_per_epoch)
                mixture.rank, mixture.world_size = rank, args.world_size
                return mixture
            baseline = build(False)
            try:
                stream = iter(baseline)
                next(stream)
                checkpoint = baseline.state_dict()
                # Cross an actual native shard boundary, including its shuffle.
                count = len(checkpoint['cursor']['order']) - checkpoint['cursor']['offset'] + 2
                expected = [sample_digest(next(stream)) for _ in range(count)]
                terminal = baseline.state_dict()
            finally:
                baseline.close()
            for prefetch in (False, True):
                resumed = build(prefetch)
                try:
                    resumed.load_state_dict(checkpoint)
                    rng = (random.getstate(), sample_digest(np.random.get_state()), torch.get_rng_state().clone())
                    stream = iter(resumed)
                    actual = [sample_digest(next(stream)) for _ in range(count)]
                    if actual != expected or resumed.state_dict() != terminal:
                        raise ValueError('stage batch/order/cursor changed across resume/prefetch')
                    if (random.getstate() != rng[0] or sample_digest(np.random.get_state()) != rng[1]
                            or not torch.equal(torch.get_rng_state(), rng[2])):
                        raise ValueError('stage preprocessing changed training RNG')
                    rows.append(dict(split=split, rank=rank, prefetch=prefetch,
                        samples=count, sample_sha256=hashlib.sha256(''.join(actual).encode()).hexdigest(),
                        cursor_samples=terminal['cursor']['samples']))
                finally:
                    resumed.close()
    return dict(schema_version=1, registry_sha256=registry.sha256,
        data_manifest_sha256=digest(args.manifest), stage_ids=list(selection.stage_ids),
        world_size=args.world_size, check_shard_size=args.shard_size,
        production_shard_size=config.data.shard_size, results=rows,
        processor_config_sha256=digest(args.processor / 'processor_config.json'),
        processor_model=str(args.processor_model),
        samples_and_cursor_exact=True, training_rng_unchanged=True,
        cpu_only=True, execution_verified=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('registry', 'manifest', 'upstream', 'recipe', 'processor', 'processor-model', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--stage', action='append')
    p.add_argument('--world-size', type=int, choices=(1, 2, 4), default=2)
    p.add_argument('--shard-size', type=int, choices=(4, 8, 16, 32), default=4)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('use a new output path; evidence cannot be overwritten')
    report = verify(args)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
