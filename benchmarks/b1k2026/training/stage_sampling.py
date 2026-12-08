"""Optional B1K-2026 stage-filtered native dataset.

Opt-in adapter only: no modification of the active factory or old run snapshots.
Use the exact native split episode IDs and verified stage request. The initial
implementation retains native task language and native statistics.
"""
import hashlib
import struct

import numpy as np
from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
from benchmarks.b1k2026.stages import training_anchors
from .sampling import ObservationStrideDataset


class StageFilteredDataset(ObservationStrideDataset):
    """Native shuffle/split/balance over a compact eligible-anchor domain.

    The pinned upstream sharder creates arange(0, effective_length) for each
    episode. Supply the filtered count during sharding, then map the shuffled
    logical indices back to original source-frame anchors. No sample is removed
    after sharding; native shard lengths and resume cursor remain meaningful.
    """
    def __init__(self, *args, stage_registry, stage_selection, **kwargs):
        if stage_selection is None or stage_selection.language != "task":
            raise ValueError("stage filtering requires a partial task-language selection")
        self.stage_registry = stage_registry
        self.stage_selection = stage_registry.select(
            stage_selection.stage_ids, execution=stage_selection.execution,
            language=stage_selection.language)
        if self.stage_selection.execution != "continuous":
            raise ValueError("invalid training selection execution")
        if self.stage_selection.stage_ids == stage_registry.ids:
            raise ValueError("full task must use unmodified ObservationStrideDataset")
        self._stage_building = False
        self._stage_anchors = {}
        self._stage_counts_stride1 = {}
        super().__init__(*args, **kwargs)

    def _source_id(self, episode_index):
        return int(self.episode_loader.episodes_metadata[episode_index]["episode_index"])

    def get_effective_episode_length(self, episode_index):
        if self._stage_building:
            return len(self._stage_anchors[int(episode_index)])
        return super().get_effective_episode_length(episode_index)

    def shard_dataset(self):
        offsets = tuple(int(v) for v in self.modality_configs["action"].delta_indices)
        if not offsets:
            raise ValueError("native action offsets missing")
        anchors, stride1 = {}, {}
        seen = set()
        for i in range(len(self.episode_loader.episode_lengths)):
            eid = self._source_id(i)
            if eid in seen:
                raise ValueError("duplicate native source episode ID")
            seen.add(eid)
            raw = int(self.episode_loader.get_episode_length(i))
            if self.stage_registry.lengths.get(eid) != raw:
                raise ValueError(f"registry/native episode length mismatch: {eid}")
            valid = int(super().get_effective_episode_length(i))
            kwargs = dict(valid_length=valid, action_offsets=offsets)
            base = training_anchors(self.stage_registry, self.stage_selection, eid, **kwargs)
            stride1[i] = len(base)
            selected = training_anchors(
                self.stage_registry, self.stage_selection, eid, **kwargs,
                stride=self.observation_stride, phase=self.sampling_phase)
            anchors[i] = np.asarray(selected, dtype=np.int64)
        if not sum(map(len, anchors.values())):
            raise ValueError("selected stages have no valid native action windows")
        self._stage_anchors = anchors
        self._stage_counts_stride1 = stride1
        if self.sampling_mode == 'global_random':
            self.set_global_epoch(0, 0, 1)
            return
        self._stage_building = True
        try:
            # Deliberately skip the stride subclass remap. The same native
            # sharder operates over logical filtered indices, not raw frames.
            ShardedSingleStepDataset.shard_dataset(self)
        finally:
            self._stage_building = False
        self.sharded_episodes = [
            [(episode, anchors[int(episode)][indices]) for episode, indices in shard]
            for shard in self.sharded_episodes
        ]
        if sum(int(n) for n in self.shard_lengths) != sum(map(len, anchors.values())):
            raise RuntimeError("native shard coverage differs from filtered anchor domain")

    def set_global_epoch(self, epoch, rank, world):
        if self.sampling_mode != 'global_random':
            raise ValueError("stage global epoch requires explicit global_random")
        from .global_sampling import global_anchor_shards
        lengths = [len(self._stage_anchors[i]) for i in range(len(self._stage_anchors))]
        # Shuffle compact eligible indices, then map to original frame IDs.
        # Stride is already applied when constructing _stage_anchors.
        shards, sizes, restore = global_anchor_shards(
            lengths, 1, self.shard_size, self.seed,
            epoch=epoch, rank=rank, world=world)
        self.sharded_episodes = [
            [(episode, self._stage_anchors[int(episode)][indices])
             for episode, indices in shard] for shard in shards
        ]
        self.shard_lengths, self._restore_order = sizes, restore

    def sampling_summary(self):
        episodes = []
        digest = hashlib.sha256()
        for i, anchors in sorted(self._stage_anchors.items()):
            eid = self._source_id(i)
            digest.update(struct.pack("<QQ", eid, len(anchors)))
            digest.update(anchors.astype("<i8", copy=False).tobytes())
            episodes.append(dict(episode=i, source_episode_id=eid,
                raw_frames=int(self.episode_loader.get_episode_length(i)),
                valid_length=int(super().get_effective_episode_length(i)),
                stage_stride1_anchors=self._stage_counts_stride1[i],
                anchors=len(anchors)))
        return dict(
            observation_stride=self.observation_stride, sampling_phase=self.sampling_phase,
            raw_frames=sum(e["raw_frames"] for e in episodes),
            stride1_anchors=sum(e["stage_stride1_anchors"] for e in episodes),
            effective_anchors=sum(e["anchors"] for e in episodes),
            episodes=episodes, shard_count=len(self.shard_lengths),
            shard_lengths=[int(n) for n in self.shard_lengths],
            action_delta_indices=[int(v) for v in self.modality_configs["action"].delta_indices],
            stage_selection=dict(stage_ids=list(self.stage_selection.stage_ids),
                                 execution=self.stage_selection.execution,
                                 language=self.stage_selection.language,
                                 registry_sha256=self.stage_registry.sha256),
            stage_anchor_sha256=digest.hexdigest(),
            sampling_mode=self.sampling_mode,
        )
