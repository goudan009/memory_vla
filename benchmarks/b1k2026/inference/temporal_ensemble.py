"""Opt-in diagnostics on the *already decoded* native five-slot TE cache."""
import math
from pathlib import Path

DEFAULT_DECAY = 0.005
SCHEMA = 'b1k-te-overlap-v1'


def settings(value):
    """Normalize the public Workbench/MCP contract; stdlib-only for preview."""
    if value is None:
        return None
    if not isinstance(value, dict) or not value or set(value) - {'decay', 'latest_only', 'diagnostics'}:
        raise ValueError('temporal_ensemble expects decay, latest_only and/or diagnostics')
    latest, diagnostics = value.get('latest_only', False), value.get('diagnostics', False)
    if type(latest) is not bool or type(diagnostics) is not bool:
        raise ValueError('latest_only and diagnostics must be booleans')
    k = value.get('decay', DEFAULT_DECAY)
    if latest:
        if 'decay' in value and value['decay'] is not None:
            raise ValueError('latest_only has no decay coefficient')
        k = None
    elif type(k) not in (int, float) or not 0 <= k <= 100 or not math.isfinite(k):
        raise ValueError('temporal_ensemble.decay must be a finite number in [0,100]')
    else:
        k = float(k)
    if not latest and not diagnostics and k == DEFAULT_DECAY:
        return None  # exactly the legacy launch spec and call path
    return dict(decay=k, latest_only=latest, diagnostics=diagnostics)


def bind_service(spec, value, root):
    import hashlib
    import json
    value = settings(value)
    if value is None:
        return spec
    if (spec.get('session_isolation') != 'connection-v1' or
            spec.get('control_mode') != 'temporal_ensemble' or spec.get('execution_steps') is not None):
        raise ValueError('TE options require native connection-local temporal_ensemble, without chunk replay')
    spec = dict(spec, temporal_ensemble=value)
    if value['diagnostics']:
        key = json.dumps([spec['checkpoint_sha256'], value], sort_keys=True).encode()
        spec['te_trace_dir'] = str(Path(root).resolve() / 'outputs/shared/web_launch/te_diagnostics' /
                                   f"policy-{spec['port']}-{hashlib.sha256(key).hexdigest()[:20]}")
    return spec


def check_dir(output):
    path = Path(output or '')
    if not path.is_absolute() or '..' in path.parts or path.parent.name != 'te_diagnostics':
        raise ValueError('expected an absolute registered TE diagnostics directory')
    return path


def aligned_output(wrapper, native, config, record=None):
    """Native advanced its cursors by one; read that same tick without modifying cache."""
    import numpy as np
    import torch
    buf = wrapper.action_buffer
    if (buf.ndim != 4 or buf.shape[1] != 5 or buf.shape[-1] != 23
            or tuple(wrapper.gripper_indices) != (14, 22)):
        raise ValueError('incompatible pinned five-slot/23-channel TE layout')
    output = native.detach().numpy().reshape(-1, 23)
    if output.shape[0] != buf.shape[0]:
        raise ValueError('native TE batch mismatch')
    override = config['latest_only'] or config['decay'] != DEFAULT_DECAY
    if override:
        output = output.copy()
    arms = [*range(7, 14), *range(15, 22)]
    for b, n in enumerate(wrapper.num_active_sequences):
        n = int(n)
        pos = wrapper.sequence_indices[b, :n] - 1
        lengths = wrapper.sequence_lengths[b, :n]
        if (not 1 <= n <= 5 or pos[-1] != 0 or (pos < 0).any()
                or (pos >= lengths).any() or (lengths > buf.shape[2]).any()):
            raise ValueError('incompatible or expired native TE cursors')
        slots = np.arange(n)
        current = buf[b, slots, pos]
        if config['latest_only']:
            weights = (slots == n - 1).astype(float)
        else:
            weights = np.exp(config['decay'] * slots)
            weights /= weights.sum()
        if override:
            # Grippers come from the native (pre-buffer) newest target. Do not
            # round them through the float32 cache, even for latest_only.
            grippers = output[b, [14, 22]].copy()
            output[b] = current[-1] if config['latest_only'] else (current * weights[:, None]).sum(axis=0)
            output[b, [14, 22]] = grippers
        if record is None:
            continue
        overlap = []
        for s in range(1, n):
            h = int(min(lengths[s-1] - pos[s-1], lengths[s] - pos[s]))
            a = buf[b, s-1, pos[s-1]:pos[s-1]+h]
            c = buf[b, s, pos[s]:pos[s]+h]
            delta = np.rad2deg(np.abs(a[:, arms] - c[:, arms]))
            overlap.append(dict(older_slot=s-1, newer_slot=s, ticks=h,
                                arm_max_deg=float(delta.max()), arm_mean_deg=float(delta.mean())))
        diff = np.abs(current[-1] - output[b])
        base = diff[:3]
        record(dict(batch_index=b, active_slots=n, slot_weights=weights.tolist(),
                    slot_offsets=pos.tolist(), adjacent_overlap=overlap,
                    latest_vs_te_arm_max_deg=float(np.rad2deg(diff[arms]).max()),
                    latest_vs_te_base_max_abs_command=float(base.max()),
                    latest_vs_te_base_abs_command=base.tolist(),
                    latest_vs_te_base_xy_max_m_s=float(.75 * base[:2].max()),
                    latest_vs_te_base_yaw_rad_s=float(base[2])))
    return torch.from_numpy(output.reshape(native.shape)) if override else native


def install(wrapper, config, record=None):
    if wrapper.control_mode != 'temporal_ensemble' or wrapper.temporal_ensemble_max != 5:
        raise ValueError('expected pinned native temporal_ensemble')
    if config['diagnostics'] != (record is not None):
        raise ValueError('TE trace sink must match diagnostics option')
    native = wrapper.act_temporal_ensemble
    original_reset = wrapper.reset
    episode, tick = 0, 0

    def act(*args, **kwargs):
        nonlocal tick
        result = native(*args, **kwargs)  # exactly one original policy forward
        def emit(row):
            record(dict(row, event='prediction', reset_sequence=episode, policy_tick=tick))
        result = aligned_output(wrapper, result, config, emit if record is not None else None)
        tick += 1
        return result

    def reset(*args, **kwargs):
        nonlocal episode, tick
        result = original_reset(*args, **kwargs)
        episode += 1
        tick = 0
        return result

    wrapper.act_temporal_ensemble = act
    wrapper.reset = reset
