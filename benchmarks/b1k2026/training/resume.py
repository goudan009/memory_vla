"""Explicit cursor recovery around the pinned native shard/processor pipeline.

Rank-local consumed cursors support native DDP and exact replay. Optional
one-shard-ahead CPU preprocessing runs in a spawned process, never in a thread
sharing training RNG. Prefetched samples do not advance the checkpoint cursor.
"""
from contextlib import contextmanager
import copy
import hashlib
import json
import random
import multiprocessing
import pickle
from concurrent.futures import ProcessPoolExecutor


_loader_datasets = None


def _initialize_loader(datasets):
    global _loader_datasets
    # Pinned v3.0 loaders cache native decoder handles. Even if a dataset has
    # already been read before spawning, only the child may open its decoders.
    for dataset in datasets:
        pool = getattr(getattr(dataset, 'episode_loader', None), '_video_pool', None)
        if pool is not None:
            pool.clear()
    _loader_datasets = datasets


def _prepare_shard(dataset_index, shard_index, seed):
    with preprocessing_rng(seed):
        shard = _loader_datasets[dataset_index].get_shard(shard_index)
    # Plain bytes avoid thousands of per-tensor shared-memory handles and their
    # lifetime dependence on the producer. This bounded payload stays on CPU.
    return pickle.dumps(shard, protocol=pickle.HIGHEST_PROTOCOL)


@contextmanager
def preprocessing_rng(seed):
    import numpy as np
    import torch
    python_state, numpy_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def resumable_type(native_type, *, prefetch=False):
    import numpy as np

    class CursorMixture(native_type):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.cursor = dict(epoch=0, shard=0, offset=0, samples=0, order=None)
            self.cursor_rng = np.random.default_rng(self.seed)
            self._cursor_shard = None
            self._cursor_schedule = None
            self._prefetch_pool = None
            self._prefetch_future = None
            self._prefetch_position = None

        def _shard_seed(self, position):
            dataset_index, shard_index = map(int, self._schedule()[position])
            values = [self.seed, self.epoch, position, dataset_index, shard_index]
            if self.world_size > 1:
                values.append(self.rank)
            token = json.dumps(values)
            return dataset_index, shard_index, int(hashlib.sha256(token.encode()).hexdigest()[:8], 16)

        def _submit_shard(self, position):
            if self._prefetch_pool is None:
                # Do not fork a live CUDA/DDP process or let data transforms
                # reseed global RNG concurrently with model execution.
                self._prefetch_pool = ProcessPoolExecutor(max_workers=1,
                    mp_context=multiprocessing.get_context('spawn'),
                    initializer=_initialize_loader, initargs=(self.datasets,))
            self._prefetch_future = self._prefetch_pool.submit(_prepare_shard, *self._shard_seed(position))
            self._prefetch_position = (self.epoch, position)

        def _close_prefetch(self):
            if self._prefetch_pool is not None:
                self._prefetch_pool.shutdown(wait=True, cancel_futures=True)
            self._prefetch_pool = None
            self._prefetch_future = None
            self._prefetch_position = None

        def _load_shard(self):
            position = self.cursor['shard']
            if not prefetch:
                dataset_index, shard_index, seed = self._shard_seed(position)
                with preprocessing_rng(seed):
                    return self.datasets[dataset_index].get_shard(shard_index)
            if self._prefetch_future is None:
                self._submit_shard(position)
            if self._prefetch_position != (self.epoch, position):
                raise RuntimeError('prefetch position differs from consumed cursor')
            payload = self._prefetch_future.result()
            self._prefetch_future = None
            self._prefetch_position = None
            # Start the following shard before deserializing/consuming this one.
            if position + 1 < len(self._schedule()):
                self._submit_shard(position + 1)
            return pickle.loads(payload)

        def _schedule(self):
            if self._cursor_schedule is None:
                self.shard_sampling_schedule = self.generate_shard_sampling_schedule()
                self._cursor_schedule = self.filter_shard_sample_schedule()
            return self._cursor_schedule

        def state_dict(self):
            state = dict(schema='b1k2026-cursor-v1', seed=self.seed, rank=self.rank, world_size=self.world_size,
                         cursor=copy.deepcopy(self.cursor), rng=copy.deepcopy(self.cursor_rng.bit_generator.state))
            sampling = [dict(observation_stride=getattr(d, 'observation_stride', 1),
                             sampling_phase=getattr(d, 'sampling_phase', 0)) for d in self.datasets]
            if any(s['observation_stride'] != 1 for s in sampling):
                state['sampling'] = sampling
            return state

        def load_state_dict(self, state):
            if (state['schema'], state['seed'], state['rank'], state['world_size']) != (
                    'b1k2026-cursor-v1', self.seed, self.rank, self.world_size):
                raise ValueError('sampler identity changed on resume')
            current = self.state_dict().get('sampling')
            if state.get('sampling') != current:
                raise ValueError('observation anchor identity changed on resume')
            self._close_prefetch()
            self.cursor = copy.deepcopy(state['cursor'])
            self.epoch = self.cursor['epoch']
            self.cursor_rng.bit_generator.state = state['rng']
            self._cursor_shard = None
            self._cursor_schedule = None

        def __iter__(self):
            from torch.utils.data import get_worker_info
            if get_worker_info() is not None:
                raise ValueError('strict cursor requires dataloader_num_workers=0')
            while True:
                schedule = self._schedule()
                if self.cursor['shard'] >= len(schedule):
                    self.epoch += 1
                    self.cursor.update(epoch=self.epoch, shard=0, offset=0, order=None)
                    self.cursor_rng = np.random.default_rng(self.seed + self.epoch)
                    self._cursor_shard = None
                    self._cursor_schedule = None
                    continue
                if self._cursor_shard is None:
                    self._cursor_shard = self._load_shard()
                    if self.cursor['order'] is None:
                        self.cursor['order'] = self.cursor_rng.permutation(len(self._cursor_shard)).tolist()
                if not self.cursor['order']:
                    raise ValueError('empty native shard')
                item = self._cursor_shard[self.cursor['order'][self.cursor['offset']]]
                self.cursor['offset'] += 1
                self.cursor['samples'] += 1
                if self.cursor['offset'] == len(self.cursor['order']):
                    self.cursor.update(shard=self.cursor['shard'] + 1, offset=0, order=None)
                    self._cursor_shard = None
                yield item

        def close(self):
            self._close_prefetch()
            self._cursor_shard = None
            if hasattr(super(), 'close'):
                super().close()

    return CursorMixture
