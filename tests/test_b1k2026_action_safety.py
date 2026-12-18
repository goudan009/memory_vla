import numpy as np
import pytest

from benchmarks.b1k2026.inference.action_safety import (
    ACTION_DIM,
    POSITION_CHANNELS,
    POSITION_LIMITS,
    clamp_position_targets,
    install_action_safety_gate,
)


def test_position_gate_clamps_only_the_18_absolute_joint_channels():
    action = np.zeros((2, ACTION_DIM), dtype=np.float32)
    action[:, :3] = [[-1.2, 0.4, 1.3], [0.1, -0.2, 0.3]]
    action[:, 14] = [-0.8, 0.7]
    action[:, 22] = [0.9, -0.6]
    for channel, (lower, upper) in zip(POSITION_CHANNELS, POSITION_LIMITS):
        action[0, channel] = lower - 1
        action[1, channel] = upper + 1

    safe, clipped = clamp_position_targets(action)

    assert clipped == 2 * len(POSITION_CHANNELS)
    assert safe.shape == action.shape
    for channel, (lower, upper) in zip(POSITION_CHANNELS, POSITION_LIMITS):
        np.testing.assert_allclose(safe[:, channel], [lower, upper])
    np.testing.assert_array_equal(safe[:, :3], action[:, :3])
    np.testing.assert_array_equal(safe[:, 14], action[:, 14])
    np.testing.assert_array_equal(safe[:, 22], action[:, 22])
    assert action[0, POSITION_CHANNELS[0]] == pytest.approx(POSITION_LIMITS[0][0] - 1)


def test_gate_accepts_single_actions_and_preserves_torch_type():
    torch = pytest.importorskip("torch")
    action = torch.zeros(ACTION_DIM, dtype=torch.float32)
    action[POSITION_CHANNELS[0]] = POSITION_LIMITS[0][1] + 1

    safe, clipped = clamp_position_targets(action)

    assert isinstance(safe, torch.Tensor)
    assert safe.shape == (ACTION_DIM,)
    assert clipped == 1
    assert safe[POSITION_CHANNELS[0]].item() == pytest.approx(POSITION_LIMITS[0][1])
    assert action[POSITION_CHANNELS[0]].item() > safe[POSITION_CHANNELS[0]].item()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_gate_rejects_non_finite_actions(bad):
    action = np.zeros(ACTION_DIM, dtype=np.float32)
    action[0] = bad
    with pytest.raises(ValueError, match="non-finite"):
        clamp_position_targets(action)


@pytest.mark.parametrize("shape", [(22,), (1, 24), ()])
def test_gate_rejects_malformed_shapes(shape):
    with pytest.raises(ValueError, match="23 channels"):
        clamp_position_targets(np.zeros(shape, dtype=np.float32))


def test_wrapper_gate_runs_after_native_action_and_returns_clamped_result():
    class Wrapper:
        def __init__(self):
            self.act = self.native_act

        @staticmethod
        def native_act(_observation):
            action = np.zeros(ACTION_DIM, dtype=np.float32)
            action[POSITION_CHANNELS[0]] = POSITION_LIMITS[0][0] - 0.5
            action[0] = 0.75
            return action

    wrapper = install_action_safety_gate(Wrapper())
    result = wrapper.act({})

    assert result[POSITION_CHANNELS[0]] == pytest.approx(POSITION_LIMITS[0][0])
    assert result[0] == pytest.approx(0.75)
