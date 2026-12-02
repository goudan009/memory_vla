"""Deterministic global no-replacement anchors; equal-length DDP rank streams."""
import numpy as np


def global_anchor_shards(lengths, stride, shard_size, seed, *, epoch=0, rank=0, world=1):
    if not 0 <= rank < world or stride < 1 or shard_size < 1:
        raise ValueError("invalid rank or sampling parameters")
    anchors = [np.arange(0, int(n), stride, dtype=np.int64) for n in lengths]
    counts = np.array([len(a) for a in anchors], dtype=np.int64)
    total = int(counts.sum())
    usable = total - total % world
    if not usable:
        raise ValueError("global sampling has fewer anchors than ranks")
    episode = np.repeat(np.arange(len(anchors), dtype=np.int64), counts)
    step = np.concatenate(anchors)
    # Drop at most world-1 randomly selected anchors, not a fixed episode tail.
    # Equal rank lengths prevent overlapping streams and epoch-boundary DDP skew.
    order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(total)[:usable]
    order = order[rank::world]
    shards, sizes, restore = [], [], []
    for indices in np.array_split(order, (len(order) + shard_size - 1) // shard_size):
        e, t = episode[indices], step[indices]
        positions = [np.flatnonzero(e == i) for i in np.unique(e)]
        shards.append([(int(e[p[0]]), t[p]) for p in positions])
        sizes.append(len(indices))
        # Decoder groups by episode; restore the exact randomized consumer order.
        restore.append(np.argsort(np.concatenate(positions)))
    return shards, np.asarray(sizes, dtype=np.int64), restore
