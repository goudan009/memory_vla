import numpy as np
import pytest
from types import SimpleNamespace

from benchmarks.b1k2026.inference.action_chunk import install_action_chunk, validate_execution_steps
from benchmarks.b1k2026.inference.action_safety import clamp_position_targets


class FakeWrapper:
    def __init__(self):
        self.robot = {"action": SimpleNamespace(modality_keys=["base","torso","left_arm","left_gripper","right_arm","right_gripper"])}
        self.robot_obs = {"name": "robot_r1"}
        self.policy = SimpleNamespace(get_action=self.get_action)
        self.calls = []
        self.inputs = 0
        self.resets = 0

    def process_input(self, obs):
        self.inputs += 1
        return obs, 1

    def reset(self):
        self.resets += 1

    def get_action(self, obs):
        q = float(obs["robot_r1::proprio"].flat[0])
        self.calls.append(q)
        actions = {}
        offset = 0
        for key, dim in zip(self.robot["action"].modality_keys, [3,4,7,1,7,1]):
            actions[key] = (q + np.arange(16)[:,None]*100 + np.arange(offset,offset+dim)[None,:])[None].astype(np.float32)
            offset += dim
        return actions, {}


def obs(q, batched=True):
    return {"robot_r1::proprio": np.full((1,61) if batched else (61,), q, dtype=np.float32)}


@pytest.mark.parametrize("steps",[1,4,8,16])
def test_chunk_uses_current_anchor_only_at_replan(steps):
    wrapper = install_action_chunk(FakeWrapper(), steps)
    for tick in range(2*steps+1):
        actual = wrapper.act(obs(tick)).numpy()
        expected = (tick//steps*steps + tick%steps*100 + np.arange(23)).astype(np.float32)
        expected, _ = clamp_position_targets(expected)
        np.testing.assert_array_equal(actual, expected[None])
    assert wrapper.calls == [0, steps, 2*steps]
    assert wrapper.inputs == 3


def test_isolated_cache_and_reset_and_shape():
    a = install_action_chunk(FakeWrapper(), 8)
    b = install_action_chunk(FakeWrapper(), 8)
    assert a.act(obs(11,False)).shape == (23,)
    assert b.act(obs(99)).numpy()[0,0] == 99
    assert a.act(obs(77)).numpy()[0,0] == 111
    a.reset()
    assert a.resets == 1
    assert a.act(obs(77)).numpy()[0,0] == 77
    assert b.act(obs(2)).numpy()[0,0] == 199


@pytest.mark.parametrize("steps",[0,17,True,8.0,"8"])
def test_invalid_execution_steps(steps):
    with pytest.raises(ValueError):
        validate_execution_steps(steps)


def test_bad_decoded_shape_and_nan_fail_closed():
    a = FakeWrapper()
    a.policy.get_action = lambda obs: ({"base": np.zeros((1,8,3)), **{k:np.zeros((1,16,1)) for k in a.robot["action"].modality_keys[1:]}}, {})
    install_action_chunk(a,8)
    with pytest.raises(ValueError, match="horizon"):
        a.act(obs(0))
    b = FakeWrapper()
    old = b.policy.get_action
    def bad(obs):
        actions, aux = old(obs)
        actions["base"][0,0,0] = np.nan
        return actions, aux
    b.policy.get_action = bad
    install_action_chunk(b,8)
    with pytest.raises(ValueError, match="physical"):
        b.act(obs(0))
