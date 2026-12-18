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


def install_action_chunk(wrapper, execution_steps):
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
        return native_reset()

    def act(obs):
        nonlocal cache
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
        cursor.advance()
        return action

    wrapper.reset = reset
    wrapper.act = act
    return wrapper
