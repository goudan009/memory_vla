"""Opt-in action chunk execution over the native decoded R1Pro policy.
No upstream source modification, no repeated relative-to-absolute conversion.
One cache per websocket wrapper; the historical TE path is untouched.
"""
def execution_identity(spec):
    return (spec.get('control_mode', 'temporal_ensemble'), spec.get('execution_steps'))


def validate_execution_steps(steps, valid_steps=16):
    if type(steps) is not int or not 1 <= steps <= valid_steps:
        raise ValueError("execution_steps must be an integer within the valid action horizon")
    return steps


class ChunkCursor:
    """Advance only after a successful action return; reset discards the plan."""
    def __init__(self, steps):
        self.steps = validate_execution_steps(steps)
        self.reset()

    def reset(self):
        self.index = self.steps

    @property
    def needs_plan(self):
        return self.index == self.steps

    def planned(self):
        if not self.needs_plan:
            raise RuntimeError("cannot replace a live action chunk")
        self.index = 0

    def advance(self):
        if self.needs_plan:
            raise RuntimeError("cannot advance without a valid action chunk")
        self.index += 1


def install_action_chunk(wrapper, execution_steps, acknowledgement=None):
    """Install on a fresh connection-local wrapper, not the shared model."""
    steps = validate_execution_steps(execution_steps)
    import numpy as np
    import torch
    native_reset = wrapper.reset
    cache = None
    cursor = ChunkCursor(steps)

    def reset():
        nonlocal cache
        cache = None
        cursor.reset()
        if acknowledgement is not None:
            acknowledgement.reset()
        return native_reset()

    def act(obs):
        nonlocal cache
        if acknowledgement is not None:
            acknowledgement.require_observation(obs)
        if cursor.needs_plan:
            inputs, batch = wrapper.process_input(obs)
            if batch != 1:
                raise ValueError("action chunk adapter requires one logical environment per connection")
            # Native get_action already returns physical absolute joint targets
            # anchored to the observation used to generate this whole chunk.
            actions, _ = wrapper.policy.get_action(inputs)
            keys = wrapper.robot["action"].modality_keys
            arrays = [np.asarray(actions[k]) for k in keys]
            if any(a.ndim != 3 or a.shape[:2] != (1, 16) for a in arrays):
                raise ValueError("unexpected native decoded action horizon")
            candidate = np.concatenate(arrays, axis=-1)
            if candidate.shape != (1, 16, 23) or not np.isfinite(candidate).all():
                raise ValueError("invalid native decoded physical action")
            cache = candidate[:, :steps].copy()
            cursor.planned()
        batched = obs[f"{wrapper.robot_obs['name']}::proprio"].ndim != 1
        value = cache[:, cursor.index] if batched else cache[0, cursor.index]
        from benchmarks.b1k2026.inference.action_safety import clamp_position_targets
        value, _ = clamp_position_targets(value)
        action = torch.from_numpy(value.copy())
        if acknowledgement is None:
            cursor.advance()
        else:
            acknowledgement.prepare(cursor.index, cursor.advance)
        return action

    wrapper.reset = reset
    wrapper.act = act
    return wrapper


# Explicit engineering-only timing comparison. Omitted mode preserves the
# upstream gripper override and incurs no per-step diagnostic cost.
GRIPPER_TE_MODES = ("latest-v1", "aligned-v1")


def gripper_te_identity(spec):
    mode = spec.get("gripper_te_mode")
    if mode is not None and mode not in GRIPPER_TE_MODES:
        raise ValueError("invalid gripper_te_mode")
    return mode


def install_gripper_te(wrapper, mode, record):
    """Use the existing native TE implementation, selecting only its gripper override.

    The five slots already contain predictions for the *same* target tick.
    Removing only the right-gripper overwrite is not averaging successive executed
    controls.  The upstream arm/base/torso arithmetic is identical in both
    modes. No access to simulator object state or shared policy mutation.
    """
    import numpy as np
    if (mode not in GRIPPER_TE_MODES or wrapper.control_mode != "temporal_ensemble"
            or wrapper.temporal_ensemble_max != 5
            or tuple(wrapper.gripper_indices) != (14, 22)):
        raise ValueError("gripper TE comparison requires the pinned R1Pro five-slot wrapper")
    native_act, native_reset = wrapper.act, wrapper.reset
    tick = 0
    epoch = 0
    grippers = (14, 22)
    summary = {}
    last = None

    def reset(*args, **kwargs):
        nonlocal tick, epoch, summary, last
        if tick:
            record(dict(event="summary", epoch=epoch, mode=mode, server_steps=tick,
                        status="server_pre_send_client_execution_unconfirmed", **summary))
        tick = 0
        epoch += 1
        summary = {}
        last = None
        return native_reset(*args, **kwargs)

    def act(obs):
        nonlocal tick, last
        # Input is a single logical environment, with raw61 proprio in the
        # established native convention. Require finite measured opening.
        q = np.asarray(obs[f"{wrapper.robot_obs['name']}::proprio"])
        if q.shape not in ((61,), (1, 61), (1, 1, 61)) or not np.isfinite(q).all():
            raise ValueError("gripper TE comparison requires one finite native observation")
        q = q.reshape(61)
        original = wrapper.gripper_indices
        if mode == "aligned-v1":
            wrapper.gripper_indices = [14]
        try:
            action = native_act(obs)
        finally:
            wrapper.gripper_indices = original
        # Native act incremented the slots' indices after producing the
        # result. Read the exact just-consumed positions, not h0 from older
        # chunks or the next unconsumed positions. TE has no compaction.
        buf = wrapper.action_buffer
        count = wrapper.num_active_sequences
        idx = wrapper.sequence_indices
        lengths = wrapper.sequence_lengths
        if (buf.ndim != 4 or buf.shape[0:2] != (1, 5) or buf.shape[-1] != 23
                or idx.shape != (1, 5) or lengths.shape != (1, 5)
                or count.shape != (1,) or not 1 <= int(count[0]) <= 5):
            raise ValueError("unexpected native TE cache")
        n = int(count[0])
        consumed = idx[0, :n] - 1
        if (int(consumed[-1]) != 0 or np.any(consumed < 0)
                or np.any(consumed >= lengths[0, :n])
                or np.any(lengths[0, :n] != 16)):
            raise ValueError("unexpected native TE horizon or consumed index")
        current = buf[0, np.arange(n), consumed]
        weights = np.exp(0.005 * np.arange(n))
        weights /= weights.sum()
        aligned = (current * weights[:, None]).sum(axis=0)[list(grippers)]
        returned = action.detach().cpu().numpy().reshape(23)[list(grippers)]
        latest = current[-1, list(grippers)]
        expected = np.array([latest[0], aligned[1]]) if mode == "aligned-v1" else latest
        if not np.isfinite(current).all() or not np.allclose(returned, expected, rtol=1e-6, atol=1e-6):
            raise ValueError("gripper TE return does not match the native selected slot/arithmetic")
        # Bounded summary goes to the existing service log at reset. Exact
        # per-tick candidates stay in the session JSONL. It is not an
        # execution receipt: final physical data come from native eval traces.
        signs = np.sign([latest[1], returned[1]])
        for prefix, value, sign_i in (("latest", latest[1], 0),
                                       ("returned", returned[1], 1)):
            full = int(np.float32(value) >= 1.0)
            summary[prefix+"_full_open_ticks"] = summary.get(prefix+"_full_open_ticks", 0)+full
            switches = int(last is not None and signs[sign_i]*last[sign_i] < 0)
            summary[prefix+"_polarity_switches"] = summary.get(prefix+"_polarity_switches", 0)+switches
        summary["changed_right_ticks"] = summary.get("changed_right_ticks",0)+int(
            not np.isclose(returned[1],latest[1],rtol=0,atol=1e-6))
        last = signs
        record(dict(epoch=epoch, tick=tick, mode=mode,
                    gripper_channels=list(grippers), consumed_indices=consumed.tolist(),
                    weights=weights.tolist(), same_target_candidates=current[:, list(grippers)].tolist(),
                    latest_buffer_h0=latest.tolist(), aligned=aligned.tolist(),
                    returned=returned.tolist(),
                    measured_finger_sum_mm=[float((q[24]+q[25])*1000),
                                            float((q[49]+q[50])*1000)],
                    status="server_pre_send_client_execution_unconfirmed"))
        tick += 1
        return action

    wrapper.act = act
    wrapper.reset = reset
    return wrapper
