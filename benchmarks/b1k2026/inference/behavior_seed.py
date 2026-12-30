"""Connection-local policy RNG scope. Never seeds the simulator or replaces TE."""
from contextlib import contextmanager
import hashlib
import random
import time

AA_CHECKPOINT = '7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6'
AA_RUN = 'b1k2026__v0__v02__train001'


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


def validate_flow_noise(noise):
    import re
    if (not isinstance(noise, list) or len(noise) != 1 or not isinstance(noise[0], dict)
            or noise[0].get('shape') != [1, 40, 132]
            or noise[0].get('dtype') not in ('torch.float32', 'torch.bfloat16')
            or noise[0].get('device') not in ('cpu', 'cuda:0')
            or type(noise[0].get('initial_seed')) is not int
            or not re.fullmatch('[0-9a-f]{64}', noise[0].get('sha256', ''))):
        raise ValueError('invalid A/A flow noise')


def _te_state(wrapper, tick, action=None):
    """Read only the native five slots. Storage capacity may exceed valid H16."""
    import numpy as np
    buf, idx, lengths, count = (wrapper.action_buffer, wrapper.sequence_indices,
                                wrapper.sequence_lengths, wrapper.num_active_sequences)
    n = min(tick, 5)
    if wrapper.temporal_ensemble_max != 5:
        raise ValueError('A/A requires native five-slot TE')
    if not n and all(v is None for v in (buf, idx, lengths, count)):
        return dict(sha256=hashlib.sha256(b'uninitialized TE').hexdigest(), slots=[])
    if (not isinstance(buf, np.ndarray) or buf.shape != (1, 5, 50, 23) or buf.dtype != np.float32
            or not all(isinstance(v, np.ndarray) and v.dtype == np.int32 for v in (idx, lengths))
            or not np.isfinite(buf).all()
            or not all(isinstance(v, np.ndarray) and v.dtype.kind in 'iu' and v.shape == shape
                       for v, shape in ((idx, (1, 5)), (lengths, (1, 5)), (count, (1,))))
            or count[0] != n or not np.all(lengths[0, :n] == 16)
            or idx[0, :n].tolist() != list(range(n, 0, -1))):
        raise ValueError('invalid A/A TE slots, indices or H16 lengths')
    h = hashlib.sha256()
    for v in (buf, idx, lengths, count, wrapper.batch_size, wrapper.step_counter):
        array = np.asarray(v)
        if array.dtype.kind not in 'iuf' or not np.isfinite(array).all():
            raise ValueError('invalid A/A TE counter')
        h.update(str((array.dtype.str, array.shape)).encode())
        h.update(array.tobytes())
    if action is not None:
        # Same consumed indices and native latest-gripper rule as action_chunk.
        current = buf[0, np.arange(n), idx[0, :n] - 1]
        weights = np.exp(0.005 * np.arange(n))
        expected = (current * (weights / weights.sum())[:, None]).sum(axis=0)
        expected[[14, 22]] = current[-1, [14, 22]]
        if not np.allclose(action.detach().cpu().numpy().reshape(23), expected, rtol=1e-6, atol=1e-6):
            raise ValueError('A/A action inconsistent with native TE')
    return dict(sha256=h.hexdigest(), slots=[
        dict(index=int(idx[0, j]), length=int(lengths[0, j]),
             sha256=hashlib.sha256(buf[0, j, :16].tobytes()).hexdigest())
        for j in range(n)])


def install(wrapper,checkpoint_sha,record,seed=42, *, aa_prefix=False):
    from benchmarks.b1k2026.simulation.behavior_takeover import MODELS
    from benchmarks.b1k2026.diagnostics.target_shift_service import CHECKPOINT
    if (type(seed) is not int or seed!=42 or
            not (checkpoint_sha in ({v[1] for v in MODELS.values()} | {CHECKPOINT})
                 or (aa_prefix is True and checkpoint_sha == AA_CHECKPOINT)) or
            wrapper.control_mode!='temporal_ensemble'):
        raise ValueError('only registered original Task40 seed42 TE scope')
    original_act,original_reset=wrapper.act,wrapper.reset
    tick=0
    reset_index=0
    def reset(*args,**kwargs):
        nonlocal tick,reset_index
        result=original_reset(*args,**kwargs)
        tick=0
        reset_index+=1
        return result
    def act(obs):
        nonlocal tick
        import torch
        noise=[];randn=torch.randn
        def capture(*args,**kwargs):
            out=randn(*args,**kwargs)
            raw=out.detach().cpu().contiguous()
            noise.append(dict(shape=list(out.shape),dtype=str(out.dtype),
                sha256=hashlib.sha256(raw.view(torch.uint8).numpy().tobytes()).hexdigest()))
            if aa_prefix:
                if not torch.isfinite(raw).all():
                    raise ValueError('nonfinite A/A flow noise')
                if kwargs.get('generator') is not None:
                    raise ValueError('A/A noise uses a separate generator')
                observed = torch.cuda.initial_seed() if out.is_cuda else torch.initial_seed()
                if observed != seed + tick:
                    raise ValueError('unexpected A/A flow noise seed')
                noise[-1].update(device=str(out.device), initial_seed=observed)
            return out
        # Native serving serializes synchronous act calls. Restore the global
        # RNG and observation-unrelated instrumentation even on an exception.
        if aa_prefix:
            before = _te_state(wrapper, tick)
            raw_q = obs[wrapper.robot_obs['name']+'::proprio']
            raw_shape, raw_dtype = list(raw_q.shape), str(raw_q.dtype)
            if raw_shape != [1, 61] or raw_dtype not in ('float32', 'torch.float32'):
                raise ValueError('unexpected A/A raw proprioception layout')
        started=time.time()
        try:
            with request_rng(seed+tick):
                torch.randn=capture
                action=original_act(obs)
        finally:
            torch.randn=randn
        if not noise:raise ValueError('actual flow-noise draw not observed; cannot claim pairing')
        row = dict(control_tick=tick,base_seed=seed,request_seed=seed+tick,
            checkpoint_sha256=checkpoint_sha,started_unix=started,noise=noise,
            action_semantics='original actual post-temporal-ensemble action')
        if aa_prefix:
            if tuple(action.shape) != (1, 23) or action.dtype not in (torch.float32, torch.float64):
                raise ValueError('unexpected A/A native TE action layout')
            after = _te_state(wrapper, tick + 1, action)
            validate_flow_noise(noise)
            config = wrapper.policy.model.config
            if (config.action_horizon, config.max_action_dim) != (40, 132):
                raise ValueError('unexpected A/A raw action dimensions')
            row.update(reset_index=reset_index, control_mode=wrapper.control_mode,
                       te_before=before, te_after=after, action_dtype=str(action.dtype),
                       action_shape=list(action.shape), raw_shape=raw_shape, raw_dtype=raw_dtype,
                       prompt_sha256=hashlib.sha256(wrapper.text_prompt.encode()).hexdigest())
        record(row)
        tick+=1
        return action
    wrapper.act=act;wrapper.reset=reset
    return wrapper
