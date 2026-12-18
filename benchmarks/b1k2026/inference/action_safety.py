"""Mechanical position guard for decoded Task40 R1Pro actions.

The limits and 23-channel mapping are copied from the verified USD/URDF and
controller snapshot in train007/step006000/eval/task040/eval001. Base commands
and gripper commands have different normalized semantics and are untouched.
"""

ACTION_DIM = 23
POSITION_CHANNELS = (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
                     15, 16, 17, 18, 19, 20, 21)
POSITION_LIMITS = (
    (-1.1344999675789054, 1.8325999033842508),
    (-2.7924999251204463, 2.5306996646566713),
    (-1.8325999033842508, 1.570799922173156),
    (-3.054299836518372, 3.054299836518372),
    (-4.450600064561052, 1.308999993321938),
    (-0.17450000828974033, 3.141599809439726),
    (-2.3561958864557466, 2.3561958864557466),
    (-2.0943998147821756, 0.34909997158574235),
    (-2.3561958864557466, 2.3561958864557466),
    (-1.0471980224354958, 1.0471980224354958),
    (-1.570799922173156, 1.570799922173156),
    (-4.450600064561052, 1.308999993321938),
    (-3.141599809439726, 0.17450000828974033),
    (-2.3561958864557466, 2.3561958864557466),
    (-2.0943998147821756, 0.34909997158574235),
    (-2.3561958864557466, 2.3561958864557466),
    (-1.0471980224354958, 1.0471980224354958),
    (-1.570799922173156, 1.570799922173156),
)


def clamp_position_targets(action):
    """Return (safe_action, clipped_value_count); malformed actions fail closed."""
    if getattr(action, "shape", None) is None or action.shape[-1:] != (ACTION_DIM,):
        raise ValueError("expected R1Pro action with 23 channels")
    try:
        import torch
        if isinstance(action, torch.Tensor):
            if not torch.isfinite(action).all():
                raise ValueError("R1Pro action contains non-finite values")
            safe = action.clone()
            count = 0
            for channel, (lower, upper) in zip(POSITION_CHANNELS, POSITION_LIMITS):
                column = safe[..., channel]
                count += int(((column < lower) | (column > upper)).sum().item())
                safe[..., channel] = column.clamp(lower, upper)
            return safe, count
    except ImportError:
        pass
    import numpy as np
    values = np.asarray(action)
    if not np.isfinite(values).all():
        raise ValueError("R1Pro action contains non-finite values")
    safe = values.copy()
    count = 0
    for channel, (lower, upper) in zip(POSITION_CHANNELS, POSITION_LIMITS):
        column = safe[..., channel]
        count += int(np.count_nonzero((column < lower) | (column > upper)))
        safe[..., channel] = np.clip(column, lower, upper)
    return safe, count


def install_action_safety_gate(wrapper):
    """Guard the final wrapper action, after native temporal ensembling."""
    native_act = wrapper.act

    def act(observation):
        action = native_act(observation)
        safe, _ = clamp_position_targets(action)
        return safe

    wrapper.act = act
    return wrapper
