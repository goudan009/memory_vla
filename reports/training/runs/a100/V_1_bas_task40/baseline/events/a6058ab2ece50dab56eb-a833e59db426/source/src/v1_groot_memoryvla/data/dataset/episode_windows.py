"""Chronological 32-decision windows with independent Episode lifecycles."""

from collections import defaultdict
import numpy as np

from .history_dataset import HistoryDataset


class EpisodeWindows(HistoryDataset):
    def __init__(self, dataset, processor, episode_ids, seed=42):
        super().__init__([dataset], processor, group_size=32, history_stride=8, seed=seed)
        selected = set(episode_ids)
        self.groups = [g for g in self.groups if g[1] in selected]
        self.by_episode = defaultdict(list)
        for i, (_, eid, _) in enumerate(self.groups):
            self.by_episode[eid].append(i)
        assert set(self.by_episode) == selected
        self.position = {i: p for indices in self.by_episode.values() for p, i in enumerate(indices)}
        self.parquet_cache = {}

    def __getitem__(self, index):
        key = self.groups[index][:2]
        if key not in self.parquet_cache:
            self.parquet_cache[key] = self.loaders[key[0]]._load_parquet_data(key[1])
        self._cached_episode, self._cached_low_dim = key, self.parquet_cache[key]
        result = super().__getitem__(index)
        eid = self.groups[index][1]
        result.update(episode=eid, window=self.position[index],
            episode_start=self.position[index] == 0,
            episode_end=self.position[index] == len(self.by_episode[eid])-1)
        return result

    def order(self, seed):
        """Round-robin windows, fixed shuffled Episode order, never shuffle time."""
        ids = np.array(sorted(self.by_episode))
        np.random.default_rng(seed).shuffle(ids)
        return [self.by_episode[int(e)][w]
                for w in range(max(map(len, self.by_episode.values())))
                for e in ids if w < len(self.by_episode[int(e)])]
