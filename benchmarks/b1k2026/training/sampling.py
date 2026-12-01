"""Observation anchors around pinned native sharding; action indices stay native."""
import numpy as np
from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset


def global_anchor_shards(lengths, stride, shard_size, seed):
    """Shuffle all valid (episode, anchor) pairs before creating I/O shards.

    Each anchor occurs exactly once in the fixed seeded partition. Native
    cursor then shuffles shard order and members, preserving strict resume.
    Group within a shard only for video I/O; this is not episode-local sharding.
    """
    anchors = [np.arange(0, int(n), stride, dtype=np.int64) for n in lengths]
    counts = np.array([len(a) for a in anchors], dtype=np.int64)
    total = int(counts.sum())
    if total <= 0 or shard_size <= 0:
        raise ValueError('global sampling requires nonempty anchors and positive shard size')
    episode = np.repeat(np.arange(len(anchors), dtype=np.int64), counts)
    step = np.concatenate(anchors)
    order = np.random.default_rng(seed).permutation(total)
    shards, sizes = [], []
    for indices in np.array_split(order, (total + shard_size - 1) // shard_size):
        e, t = episode[indices], step[indices]
        shards.append([(int(i), t[e == i]) for i in np.unique(e)])
        sizes.append(len(indices))
    return shards, np.asarray(sizes, dtype=np.int64)


def validate_sampling(request):
    stride, phase = request.get('observation_stride', 1), request.get('sampling_phase', 0)
    if type(stride) is not int or stride not in (1, 2, 4, 8):
        raise ValueError('observation_stride must be 1, 2, 4 or 8')
    if type(phase) is not int or phase != 0:
        raise ValueError('sampling_phase must be 0')
    return stride, phase


class ObservationStrideDataset(ShardedSingleStepDataset):
    """Let upstream shuffle/split/balance logical anchors, then map to raw frames.

    Top-level class remains spawn-pickleable for the CPU prefetch process.
    Stride1 calls the upstream implementation with exactly its original lengths,
    random draws and arrays. Only the training factory installs this class.
    """
    def __init__(self, *args, observation_stride=1, sampling_phase=0, video_decode_threads=0,
                 sampling_mode='native_shards', **kwargs):
        if sampling_mode not in ('native_shards', 'global_random'):
            raise ValueError('unknown sampling mode')
        self.sampling_mode = sampling_mode
        self.observation_stride, self.sampling_phase = validate_sampling(dict(
            observation_stride=observation_stride, sampling_phase=sampling_phase))
        self._building_anchors = False
        super().__init__(*args, **kwargs)
        from benchmarks.b1k2026.training.video import decode_threads, ThreadLimitedVideoReaderPool
        threads = decode_threads(dict(video_decode_threads=video_decode_threads))
        if threads:
            self.episode_loader._video_pool = ThreadLimitedVideoReaderPool(
                self.episode_loader._video_pool, threads)

    def get_effective_episode_length(self, episode_index):
        length = super().get_effective_episode_length(episode_index)
        if self._building_anchors:
            return (length + self.observation_stride - 1) // self.observation_stride
        return length

    def shard_dataset(self):
        if self.sampling_mode == 'global_random':
            lengths = [super(ObservationStrideDataset, self).get_effective_episode_length(i)
                       for i in range(len(self.episode_loader.episode_lengths))]
            self.sharded_episodes, self.shard_lengths = global_anchor_shards(
                lengths, self.observation_stride, self.shard_size, self.seed)
            return
        self._building_anchors = True
        try:
            super().shard_dataset()
        finally:
            self._building_anchors = False
        if self.observation_stride != 1:
            self.sharded_episodes = [[(episode, indices * self.observation_stride)
                for episode, indices in shard] for shard in self.sharded_episodes]

    def sampling_summary(self):
        lengths = [self.episode_loader.get_episode_length(i)
                   for i in range(len(self.episode_loader.episode_lengths))]
        valid = [self.get_effective_episode_length(i) for i in range(len(lengths))]
        counts = [(n + self.observation_stride - 1) // self.observation_stride for n in valid]
        return dict(observation_stride=self.observation_stride, sampling_phase=self.sampling_phase,
            sampling_mode=self.sampling_mode,
            raw_frames=sum(lengths), stride1_anchors=sum(valid), effective_anchors=sum(counts),
            episodes=[dict(episode=i, source_episode_id=int(self.episode_loader.episodes_metadata[i]['episode_index']),
                           raw_frames=n, valid_length=v, anchors=c)
                      for i, (n, v, c) in enumerate(zip(lengths, valid, counts))],
            shard_count=len(self.shard_lengths), shard_lengths=[int(n) for n in self.shard_lengths],
            action_delta_indices=list(self.modality_configs['action'].delta_indices))
