"""Observation anchors around pinned native sharding; action indices stay native."""
import numpy as np
from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset


from .global_sampling import global_anchor_shards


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
            self.set_global_epoch(0, 0, 1)
            return
        self._building_anchors = True
        try:
            super().shard_dataset()
        finally:
            self._building_anchors = False
        if self.observation_stride != 1:
            self.sharded_episodes = [[(episode, indices * self.observation_stride)
                for episode, indices in shard] for shard in self.sharded_episodes]

    def set_global_epoch(self, epoch, rank, world):
        lengths = [super(ObservationStrideDataset, self).get_effective_episode_length(i)
                   for i in range(len(self.episode_loader.episode_lengths))]
        self.sharded_episodes, self.shard_lengths, self._restore_order = global_anchor_shards(
            lengths, self.observation_stride, self.shard_size, self.seed,
            epoch=epoch, rank=rank, world=world)

    def get_shard(self, idx):
        samples = super().get_shard(idx)
        if self.sampling_mode == 'global_random':
            return [samples[int(i)] for i in self._restore_order[idx]]
        return samples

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
