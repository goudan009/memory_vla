"""Behavior-only CPU-verified seed hook. Not connected to shared serving yet.

Owner integration point: install on each connection-local B1KPolicyWrapper,
after its construction and before upstream_server(wrapper,...). No model or
temporal ensemble replacement; privileged diagnostics stay outside observation.
"""
from contextlib import contextmanager
import hashlib
import random
import time

V02_TRAIN001_20K = '7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6'


@contextmanager
def request_rng(seed):
    import numpy as np
    import torch
    python_state=random.getstate();numpy_state=np.random.get_state()
    devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            if devices:torch.cuda.manual_seed_all(seed)
            yield
    finally:
        random.setstate(python_state);np.random.set_state(numpy_state)


def install(wrapper,checkpoint_sha,record,seed=42):
    from benchmarks.b1k2026.simulation.behavior_takeover import MODELS
    from benchmarks.b1k2026.diagnostics.target_shift_service import CHECKPOINT
    if (type(seed) is not int or seed!=42 or
            checkpoint_sha not in ({v[1] for v in MODELS.values()} | {CHECKPOINT, V02_TRAIN001_20K}) or
            wrapper.control_mode!='temporal_ensemble'):
        raise ValueError('only registered original Task40 seed42 TE scope')
    original_act,original_reset=wrapper.act,wrapper.reset
    tick=0
    def reset(*args,**kwargs):
        nonlocal tick
        result=original_reset(*args,**kwargs);tick=0;return result
    def act(obs):
        nonlocal tick
        import torch
        noise=[];randn=torch.randn
        def capture(*args,**kwargs):
            out=randn(*args,**kwargs)
            raw=out.detach().cpu().contiguous()
            noise.append(dict(shape=list(out.shape),dtype=str(out.dtype),
                sha256=hashlib.sha256(raw.view(torch.uint8).numpy().tobytes()).hexdigest()))
            return out
        # Native serving serializes synchronous act calls. Restore the global
        # RNG and observation-unrelated instrumentation even on an exception.
        started=time.time()
        try:
            with request_rng(seed+tick):
                torch.randn=capture
                action=original_act(obs)
        finally:
            torch.randn=randn
        if not noise:raise ValueError('actual flow-noise draw not observed; cannot claim pairing')
        record(dict(control_tick=tick,base_seed=seed,request_seed=seed+tick,
            checkpoint_sha256=checkpoint_sha,started_unix=started,noise=noise,
            action_semantics='original actual post-temporal-ensemble action'))
        tick+=1
        return action
    wrapper.act=act;wrapper.reset=reset
    return wrapper
