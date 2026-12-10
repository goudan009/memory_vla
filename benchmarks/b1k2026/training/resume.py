"""Explicit cursor recovery around the pinned native shard/processor pipeline.

Rank-local consumed cursors support native DDP and exact replay. Optional
bounded CPU preprocessing runs in spawned processes, never in threads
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


def preparation_options(request):
    """Hardware-only controls; absent fields preserve historical one-ahead work."""
    workers = request.get('data_preparation_workers', 1)
    depth = request.get('data_prefetch_shards', workers)
    if (type(workers) is not int or type(depth) is not int
            or not 1 <= workers <= depth <= 4):
        raise ValueError('data preparation requires 1 <= workers <= prefetch shards <= 4')
    return dict(preparation_workers=workers, prefetch_shards=depth)


def resumable_type(native_type, *, prefetch=False, preparation_workers=1, prefetch_shards=1):
    preparation_options(dict(data_preparation_workers=preparation_workers, data_prefetch_shards=prefetch_shards))
    import numpy as np

    class CursorMixture(native_type):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.cursor = dict(epoch=0, shard=0, offset=0, samples=0, order=None)
            self.cursor_rng = np.random.default_rng(self.seed)
            self._cursor_shard = None
            self._cursor_schedule = None
            self._prefetch_pool = None
            self._prefetch_futures = {}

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
                self._prefetch_pool = ProcessPoolExecutor(max_workers=preparation_workers,
                    mp_context=multiprocessing.get_context('spawn'),
                    initializer=_initialize_loader, initargs=(self.datasets,))
            key = (self.epoch, position)
            if key not in self._prefetch_futures:
                self._prefetch_futures[key] = self._prefetch_pool.submit(_prepare_shard, *self._shard_seed(position))

        def _fill_prefetch(self, position):
            # Futures carry explicit positions; completion order never controls
            # consumption, permutation RNG, or the published cursor.
            for index in range(position, min(position + prefetch_shards, len(self._schedule()))):
                self._submit_shard(index)

        def _close_prefetch(self):
            if self._prefetch_pool is not None:
                self._prefetch_pool.shutdown(wait=True, cancel_futures=True)
            self._prefetch_pool = None
            self._prefetch_futures.clear()

        def _load_shard(self):
            position = self.cursor['shard']
            if not prefetch:
                dataset_index, shard_index, seed = self._shard_seed(position)
                with preprocessing_rng(seed):
                    return self.datasets[dataset_index].get_shard(shard_index)
            self._fill_prefetch(position)
            key = (self.epoch, position)
            if any(epoch != self.epoch or index < position for epoch, index in self._prefetch_futures):
                raise RuntimeError('prefetch position differs from consumed cursor')
            payload = self._prefetch_futures.pop(key).result()
            # Replenish the bounded window before deserialization/consumption.
            self._fill_prefetch(position + 1)
            return pickle.loads(payload)

        def _global_mode(self):
            return bool(getattr(self, 'training', True)) and any(getattr(d, 'sampling_mode', None) == 'global_random' for d in self.datasets)

        def _schedule(self):
            if self._cursor_schedule is None:
                if self._global_mode():
                    if len(self.datasets) != 1 or self.datasets[0].sampling_mode != 'global_random':
                        raise ValueError('global random currently requires a single native dataset')
                    self._close_prefetch()
                    dataset = self.datasets[0]
                    dataset.set_global_epoch(self.epoch, self.rank, self.world_size)
                    self._cursor_schedule = [(0, i) for i in range(len(dataset))]
                else:
                    self.shard_sampling_schedule = self.generate_shard_sampling_schedule()
                    self._cursor_schedule = self.filter_shard_sample_schedule()
            return self._cursor_schedule

        def state_dict(self):
            state = dict(schema='b1k2026-cursor-v1', seed=self.seed, rank=self.rank, world_size=self.world_size,
                         cursor=copy.deepcopy(self.cursor), rng=copy.deepcopy(self.cursor_rng.bit_generator.state))
            sampling = [dict(observation_stride=getattr(d, 'observation_stride', 1),
                             sampling_phase=getattr(d, 'sampling_phase', 0)) for d in self.datasets]
            if self._global_mode():
                state['sampling_protocol'] = 'global-permutation-rank-v2'
            if any(s['observation_stride'] != 1 for s in sampling):
                state['sampling'] = sampling
            return state

        def load_state_dict(self, state):
            if (state['schema'], state['seed'], state['rank'], state['world_size']) != (
                    'b1k2026-cursor-v1', self.seed, self.rank, self.world_size):
                raise ValueError('sampler identity changed on resume')
            current = self.state_dict().get('sampling')
            if state.get('sampling_protocol') != self.state_dict().get('sampling_protocol'):
                raise ValueError('global sampling protocol changed on resume')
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
                        self.cursor['order'] = (list(range(len(self._cursor_shard))) if self._global_mode()
                                                else self.cursor_rng.permutation(len(self._cursor_shard)).tolist())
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


def hardware_resume_options(plan, options):
    """Same scientific recipe and optimizer schedule; runtime controls only."""
    from .quantile_baseline import selected
    request = plan["request"]
    if (not selected(request) or plan.get("continuation") or not plan.get("formal_training")
            or len(request.get("gpus", [])) != 1):
        raise ValueError("hardware resume currently supports the single-card relative quantile baseline")
    if not isinstance(options, dict) or set(options) != {
            "microbatch", "gradient_accumulation_steps", "data_preparation_workers", "data_prefetch_shards"}:
        raise ValueError("explicit microbatch, accumulation, workers and prefetch depth required")
    micro, accum = options["microbatch"], options["gradient_accumulation_steps"]
    if type(micro) is not int or type(accum) is not int or micro not in (8, 16, 32) or accum < 1:
        raise ValueError("hardware resume supports microbatch 8, 16 or 32")
    ft = request["finetune"]
    effective = ft["global_batch_size"] * ft["gradient_accumulation_steps"]
    if micro * accum != effective or effective != 64:
        raise ValueError("hardware resume must preserve effective batch 64")
    preparation_options(options)
    return dict(options)


def apply_hardware_resume(plan, options):
    """Keep original request and recipe hash; record runtime controls separately."""
    options = hardware_resume_options(plan, options)
    result = copy.deepcopy(plan)
    result["hardware_resume"] = options
    result["batch"] = dict(world_size=1, microbatch=options["microbatch"],
                           accumulation=options["gradient_accumulation_steps"], effective=64)
    return result



def schedule_end_resume_available(plan, state, checkpoint_step, metric_step):
    """A deliberately capped formal run may finish before its scheduler horizon.

    Do not treat failed/partial saves, performance probes, or new LR phases as
    eligible. The backend still validates the full checkpoint on submission.
    """
    stop = plan.get("request", {}).get("stop_after_steps")
    horizon = plan.get("optimizer_steps")
    return bool(plan.get("formal_training") is True
        and not plan.get("request", {}).get("performance_only")
        and not plan.get("continuation") and not plan.get("schedule_resume")
        and state.get("state") == "complete" and state.get("worker_alive") is False
        and not (state.get("queue") or {}).get("supervisor_alive")
        and type(stop) is int and type(horizon) is int and 0 < stop < horizon
        and checkpoint_step == metric_step == state.get("step") == stop)


def schedule_resume_record(plan, step):
    """Runtime-only execution extension; never mutate the scientific recipe."""
    horizon = plan["optimizer_steps"]
    if type(step) is not int or step != plan["request"].get("stop_after_steps") or not 0 < step < horizon:
        raise ValueError("schedule continuation must start at the exact planned early stop")
    # Preserve the original phase cadence (e.g. 5k -> 10k,15k,20k).
    checkpoints = sorted(set(range(step * 2, horizon + 1, step)) | {horizon})
    return dict(parent_step=step, stop_after_step=horizon,
                checkpoint_steps=checkpoints, scheduler_policy="retain-original")


def runtime_stop_step(plan):
    """Execution cap is distinct from the original optimizer/scheduler horizon."""
    horizon = plan["optimizer_steps"]
    record = plan.get("schedule_resume")
    if record is not None:
        if record != schedule_resume_record(plan, record.get("parent_step")):
            raise ValueError("invalid original-schedule continuation record")
        return horizon
    return min(horizon, plan["request"].get("stop_after_steps") or horizon)
