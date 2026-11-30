"""CPU-only audit of the real native shards and two-rank consumed schedule."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import numpy as np


def audit(manifest_path, upstream):
    from benchmarks.b1k2026.training.sampling import ObservationStrideDataset
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
    from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
    from gr00t.data.types import EmbodimentTag
    manifest = json.loads(Path(manifest_path).read_text())
    modality = runpy.run_path(str(Path(upstream)/'examples/b1k/r1pro.py'))['b1k_r1pro_config']
    modality = {k:v for k,v in modality.items() if k in ('video','state','action','language')}
    kwargs = dict(dataset_path=manifest['views']['train']['path'],
        embodiment_tag=EmbodimentTag('new_embodiment'), modality_configs=modality,
        video_backend='torchcodec', shard_size=1024, episode_sampling_rate=.1,
        seed=42, allow_padding=False, decode_only_used_frames=True)
    native = ShardedSingleStepDataset(**kwargs)
    result = dict(protocol='native-shards-cpu-audit-v1', optimizer_steps=6000,
                  data_manifest_sha256=hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
                  upstream_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=upstream,text=True).strip(),
                  source_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ('sampling.py','audit_sampling.py')},
                  effective_batch=64, stage_coverage=None,
                  stage_coverage_reason='No verified time-aligned manipulation-stage labels in the training manifest.')
    for stride in (1, 2, 4, 8):
        dataset = ObservationStrideDataset(**kwargs, observation_stride=stride)
        summary = dataset.sampling_summary()
        if stride == 1:
            assert len(native.sharded_episodes) == len(dataset.sharded_episodes)
            assert all(len(left) == len(right) for left,right in zip(native.sharded_episodes,dataset.sharded_episodes))
            assert all(a == b and np.array_equal(x, y)
                for left, right in zip(native.sharded_episodes, dataset.sharded_episodes)
                for (a,x),(b,y) in zip(left,right))
            assert np.array_equal(native.shard_lengths, dataset.shard_lengths)
            summary['stride1_native_exact_match'] = True
        anchors = [[(int(ep), int(frame)) for ep, indices in shard for frame in indices]
                   for shard in dataset.sharded_episodes]
        flat = [anchor for shard in anchors for anchor in shard]
        assert len(set(flat)) == len(flat) == summary['effective_anchors']
        assert all(frame % stride == 0 and frame + 15 < dataset.episode_loader.get_episode_length(ep)
                   for ep, frame in flat)
        mixture = ShardedMixtureDataset.__new__(ShardedMixtureDataset)
        mixture.datasets, mixture.weights, mixture.seed = [dataset], [1.], 42
        mixture.epoch, mixture.training, mixture.num_shards_per_epoch = 0, True, 100000
        schedule = mixture.generate_shard_sampling_schedule()
        n = len(dataset)
        assert sorted(shard for _, shard in schedule[:n]) == list(range(n))
        rank_schedules = [schedule[rank::2] for rank in range(2)]
        rank_first = [{s for _, s in schedule[:n][rank::2]} for rank in range(2)]
        assert not rank_first[0] & rank_first[1]
        counts, cycle_counts, ranks = Counter(), Counter(), []
        for rank, assigned in enumerate(rank_schedules):
            rng, consumed, selected = np.random.default_rng(42), 0, []
            transitions = 0
            for position, (_, shard) in enumerate(assigned):
                order = rng.permutation(len(anchors[shard]))
                take = min(len(order), 6000*32-consumed)
                cycle = (position*2+rank)//n
                for idx in order[:take]:
                    anchor = anchors[shard][idx]
                    counts[anchor] += 1
                    cycle_counts[(cycle, anchor)] += 1
                selected.append(shard)
                consumed += take
                if take == len(order): transitions += 1
                if consumed == 6000*32: break
            ranks.append(dict(rank=rank, decisions=consumed, complete_shards=transitions,
                              first_cycle_shards=sorted(rank_first[rank]),
                              first_10_shards=selected[:10]))
        summary.update(first_cycle_unique_coverage=1.,
            first_cycle_cross_rank_duplicate_shards=0,
            same_cycle_duplicate_consumptions=sum(v-1 for v in cycle_counts.values() if v>1),
            budget_decisions=sum(counts.values()), budget_unique_anchors=len(counts),
            budget_unique_coverage=len(counts)/len(flat),
            expected_equivalent_epochs=384000/len(flat),
            consumption_histogram=dict(sorted(Counter(counts.get(a,0) for a in flat).items())),
            ranks=ranks, schedule_size=len(schedule),
            shard_capacity=dict(min=int(min(dataset.shard_lengths)), max=int(max(dataset.shard_lengths)),
                                mean=float(np.mean(dataset.shard_lengths)), std=float(np.std(dataset.shard_lengths))))
        result[f'stride{stride}'] = summary
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--upstream', required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.manifest, args.upstream)))
