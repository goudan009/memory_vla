"""CPU-only acceptance of native data prefetch against a published run cursor.

No model is loaded, no optimizer is run and no experiment artifact is modified.
Invoke with the pinned training Python after normal Workbench source sync.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]


def sample_digest(value):
    import numpy as np
    import torch
    from PIL import Image
    h = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            h.update(str((item.dtype, tuple(item.shape))).encode())
            h.update(item.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        elif isinstance(item, Image.Image):
            h.update(str((item.mode, item.size)).encode()); h.update(item.tobytes())
        elif isinstance(item, np.ndarray):
            h.update(str((item.dtype, item.shape)).encode()); h.update(item.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                h.update(str(key).encode()); visit(item[key])
        elif isinstance(item, (list, tuple)):
            h.update(str(len(item)).encode())
            for child in item: visit(child)
        else:
            h.update(repr(item).encode())
    visit(value)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--overlap-seconds', type=float, default=0,
                        help='Simulate current-shard compute while CPU prefetch runs (no GPU use).')
    args = parser.parse_args()
    plan = json.loads((args.job / 'job.json').read_text())
    sys.path.insert(0, plan['upstream'])
    import numpy as np
    import torch
    from benchmarks.b1k2026.training.worker import native_config
    from benchmarks.b1k2026.training.resume import resumable_type
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    from gr00t.data.dataset.factory import DatasetFactory
    from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
    config, _ = native_config(args.job, plan, json.loads((args.job / 'data_manifest.json').read_text()), args.checkpoint)
    processor = Gr00tN1d7Processor.from_pretrained(args.checkpoint,
        transformers_loading_kwargs={'trust_remote_code': True, 'local_files_only': True})
    processor.train()
    native, _ = DatasetFactory(config).build(processor)
    state = json.loads((args.checkpoint / f'dataset_state_rank{args.rank}.json').read_text())
    count = len(state['cursor']['order']) - state['cursor']['offset'] + 2
    results = []
    expected = None
    for prefetch in (False, True):
        data = resumable_type(ShardedMixtureDataset, prefetch=prefetch)(native.datasets,
            native.weights, processor, seed=state['seed'], num_shards_per_epoch=config.data.num_shards_per_epoch)
        data.rank, data.world_size = state['rank'], state['world_size']
        data.load_state_dict(state)
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
        started = time.monotonic()
        hashes, waits = [], []
        try:
            stream = iter(data)
            for _ in range(count):
                tick = time.monotonic(); item = next(stream)
                waits.append(time.monotonic()-tick)
                hashes.append(sample_digest(item))
                if prefetch and len(hashes) == 1 and args.overlap_seconds:
                    time.sleep(args.overlap_seconds)
            assert random.getstate() == rng[0]
            assert np.array_equal(np.random.get_state()[1], rng[1][1])
            assert torch.equal(torch.get_rng_state(), rng[2])
            actual = (hashes, data.state_dict())
            if expected is None:
                expected = actual
            else:
                assert actual == expected, 'native prefetch changed sample tensors/order/cursor'
            results.append(dict(prefetch=prefetch, samples=count, seconds=time.monotonic()-started,
                first_wait_seconds=waits[0], boundary_wait_seconds=waits[-2],
                simulated_compute_seconds=args.overlap_seconds if prefetch else 0,
                sample_hash=hashlib.sha256(''.join(hashes).encode()).hexdigest()))
            print(json.dumps(results[-1]), flush=True)
        finally:
            data.close()
    print(json.dumps(dict(accepted=True, rank=args.rank, checkpoint=str(args.checkpoint),
        samples_and_cursor_exact=True, training_rng_unchanged=True, results=results)), flush=True)


if __name__ == '__main__':
    main()
