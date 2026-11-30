"""Deterministic prefetch must overlap work without consuming training RNG/cursors."""
import json
from pathlib import Path
import random
import time
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.b1k2026.training.resume import resumable_type


class ShardFixture:
    def __init__(self, marker=None, fail=None, tensors=False):
        self.marker, self.fail, self.tensors = marker, fail, tensors

    def get_shard(self, index):
        if index == self.fail:
            raise ValueError('fixture shard failure')
        rows = [(index, i, random.random(), float(np.random.rand()), float(torch.rand(())))
                for i in range(3)]
        if self.tensors:
            rows = [{'features': torch.rand(2, 4), 'mask': np.array(row[:2]), 'data': row} for row in rows]
        if self.marker:
            Path(self.marker, str(index)).write_text('prepared')
        return rows


class ReaderCacheFixture:
    def __init__(self):
        self.owner = os.getpid()
    def clear(self):
        self.owner = None


class CachedShardFixture(ShardFixture):
    def __init__(self):
        super().__init__()
        self.episode_loader = SimpleNamespace(_video_pool=ReaderCacheFixture())
    def get_shard(self, index):
        assert self.episode_loader._video_pool.owner in (None, os.getpid()), 'decoder belongs to another process'
        return super().get_shard(index)


class OutOfOrderShardFixture(ShardFixture):
    def get_shard(self, index):
        # Shard 1 must finish before shard 0, proving actual parallel work.
        if index == 0:
            deadline = time.monotonic() + 15
            while not Path(self.marker, '1').exists() and time.monotonic() < deadline:
                time.sleep(.01)
            assert Path(self.marker, '1').exists(), 'second preparer did not run concurrently'
        return super().get_shard(index)


class NativeFixture:
    def __init__(self, dataset, rank=0, world_size=1):
        self.datasets = [dataset]
        self.seed, self.epoch = 13, 0
        self.rank, self.world_size = rank, world_size

    def generate_shard_sampling_schedule(self):
        return [(0, 0), (0, 1), (0, 2)]

    def filter_shard_sample_schedule(self):
        return self.shard_sampling_schedule


def make(prefetch, **kwargs):
    return resumable_type(NativeFixture, prefetch=prefetch)(ShardFixture(**kwargs))


def take(data, count):
    stream = iter(data)
    return [next(stream) for _ in range(count)]


def test_prefetch_prepares_next_shard_without_advancing_consumed_cursor(tmp_path):
    data = make(True, marker=str(tmp_path))
    try:
        next(iter(data))
        deadline = time.monotonic() + 15
        while not (tmp_path / '1').exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert (tmp_path / '1').exists(), 'next shard was not prepared during current shard consumption'
        assert data.cursor['samples'] == 1
        assert data.cursor['shard'] == 0
        assert not (tmp_path / '2').exists(), 'prefetch must stay bounded to one following shard'
    finally:
        data.close()


@pytest.mark.parametrize('cut', [1, 3, 8, 9, 10])
def test_samples_and_cursor_match_synchronous_across_resume_and_epoch(cut):
    sync, before, after = make(False), make(True), make(True)
    try:
        expected = take(sync, 24)
        assert take(before, cut) == expected[:cut]
        state = json.loads(json.dumps(before.state_dict()))
        before.close()
        after.load_state_dict(state)
        assert take(after, 24-cut) == expected[cut:]
        assert after.state_dict() == sync.state_dict()
    finally:
        sync.close(); before.close(); after.close()


def test_prefetch_does_not_advance_any_training_rng():
    data = make(True)
    try:
        py, np_state, th = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
        take(data, 13)
        assert random.getstate() == py
        assert np.array_equal(np.random.get_state()[1], np_state[1])
        assert torch.equal(torch.get_rng_state(), th)
    finally:
        data.close()


@pytest.mark.parametrize('stride', [2, 4, 8])
def test_stride_cursor_restores_prefetch_and_rejects_anchor_identity_changes(stride):
    before, after, full, wrong = make(True), make(True), make(False), make(False)
    for data in (before, after, full):
        data.datasets[0].observation_stride = stride
        data.datasets[0].sampling_phase = 0
    try:
        expected = take(full, 15)
        assert take(before, 4) == expected[:4]
        state = json.loads(json.dumps(before.state_dict()))
        assert state['sampling'] == [dict(observation_stride=stride, sampling_phase=0)]
        after.load_state_dict(state)
        assert take(after, 11) == expected[4:]
        assert after.state_dict() == full.state_dict()
        with pytest.raises(ValueError, match='anchor identity'):
            wrong.load_state_dict(state)
        with pytest.raises(ValueError, match='anchor identity'):
            after.load_state_dict(wrong.state_dict())
    finally:
        before.close(); after.close(); full.close(); wrong.close()


def test_worker_error_surfaces_and_close_reaps_child():
    data = make(True, fail=1)
    stream = iter(data)
    next(stream)
    children = list(data._prefetch_pool._processes.values())
    with pytest.raises(ValueError, match='fixture shard failure'):
        for _ in range(3):
            next(stream)
    data.close()
    assert all(not child.is_alive() for child in children)


def test_load_state_discards_prefetched_work_and_replays_exact_cursor():
    sync, data = make(False), make(True)
    try:
        expected = take(sync, 15)
        take(data, 2)
        state = data.state_dict()
        take(data, 5)
        data.load_state_dict(state)
        assert take(data, 13) == expected[2:]
    finally:
        sync.close(); data.close()


@pytest.mark.parametrize('rank', [0, 1, 2, 3])
def test_each_rank_seed_and_tensor_payload_match_without_shared_storage(rank):
    from benchmarks.b1k2026.training.check_prefetch import sample_digest
    sync, data = make(False, tensors=True), make(True, tensors=True)
    for obj in (sync, data):
        obj.rank, obj.world_size = rank, 4
    try:
        expected = [sample_digest(item) for item in take(sync, 8)]
        assert [sample_digest(item) for item in take(data, 8)] == expected
        assert sync.state_dict() == data.state_dict()
    finally:
        sync.close(); data.close()


def test_spawn_reopens_process_local_video_decoder_cache():
    data = resumable_type(NativeFixture, prefetch=True)(CachedShardFixture())
    try:
        assert len(take(data, 4)) == 4
    finally:
        data.close()


def test_native_sample_digest_compares_pil_pixels_not_object_addresses():
    from PIL import Image
    from benchmarks.b1k2026.training.check_prefetch import sample_digest
    original = Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8))
    assert sample_digest(original) == sample_digest(original.copy())
    changed = original.copy()
    changed.putpixel((0, 0), (1, 2, 3))
    assert sample_digest(changed) != sample_digest(original)


@pytest.mark.parametrize('rank', [0, 1])
def test_parallel_preparation_consumes_in_order_and_restores_exact_cursor(tmp_path, rank):
    from benchmarks.b1k2026.training.check_prefetch import sample_digest
    sync = make(False, tensors=True)
    data = resumable_type(NativeFixture, prefetch=True, preparation_workers=2, prefetch_shards=2)(
        OutOfOrderShardFixture(marker=str(tmp_path), tensors=True))
    restored = resumable_type(NativeFixture, prefetch=True, preparation_workers=2, prefetch_shards=2)(
        ShardFixture(tensors=True))
    for obj in (sync, data, restored):
        obj.rank, obj.world_size = rank, 2
    try:
        expected = [sample_digest(x) for x in take(sync, 24)]
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
        assert [sample_digest(x) for x in take(data, 4)] == expected[:4]
        assert len(data._prefetch_futures) <= 2
        state = json.loads(json.dumps(data.state_dict()))
        children = list(data._prefetch_pool._processes.values())
        data.close()
        assert all(not child.is_alive() for child in children)
        restored.load_state_dict(state)
        assert [sample_digest(x) for x in take(restored, 20)] == expected[4:]
        assert restored.state_dict() == sync.state_dict()
        assert random.getstate() == rng[0]
        assert np.array_equal(np.random.get_state()[1], rng[1][1])
        assert torch.equal(torch.get_rng_state(), rng[2])
    finally:
        sync.close(); data.close(); restored.close()


@pytest.mark.parametrize('workers,depth', [(0, 1), (5, 5), (True, 1), (2, 1), (1, 0)])
def test_preparation_concurrency_must_be_bounded(workers, depth):
    with pytest.raises(ValueError, match='preparation'):
        resumable_type(NativeFixture, prefetch=True, preparation_workers=workers, prefetch_shards=depth)
