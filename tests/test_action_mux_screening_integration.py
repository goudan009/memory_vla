"""CPU-only tests through the native mux wrapper and wire boundary, no simulator."""
import asyncio
import json
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

from benchmarks.b1k2026.inference.action_mux import ActionMux
from benchmarks.b1k2026.inference.server import (
    _act_with_decoded_chunk, _ActionMuxDispatchTracker, _DispatchWebSocket,
    _install_action_mux,
)

KEYS = ("base", "torso", "left_arm", "left_gripper", "right_arm", "right_gripper")
WIDTHS = (3, 4, 7, 1, 7, 1)
FUTURE = "future_hand_kinematic_guide"
DRIFT = "drift_guard_equal_budget"


def test_prefix_counts_committed_episode_ticks_and_is_exact():
    mux = ActionMux(enabled=True, activate_at_tick=3)
    mux.submit("torso", [0.01] * 4)
    raw = np.zeros(23, dtype=np.float32)
    raw[0] = np.float32(-0.0)
    q = np.zeros(61, dtype=np.float32)
    for tick in (1, 2):
        first = mux.step(raw, q)
        assert first is raw
        assert mux.dispatch_receipt(first, q)["source"] == dict.fromkeys(KEYS, "MODEL")
        # A repeated proposal (failed/unsent) must not consume prefix ticks.
        assert mux.step(raw, q) is raw
        assert mux.dispatch_receipt(raw, q)["tick"] == tick
        mux.commit_final(raw, q)
    assert not mux.prefix_active()
    assert not np.array_equal(mux.step(raw, q), raw)
    mux.reset(preserve_sequence=True)
    assert mux.prefix_active()
    assert mux.step(raw, q) is raw
    assert mux.dispatch_receipt(raw, q)["tick"] == 3


class Guide:
    """Deterministic test double, real kinematics verified in the solver tests."""
    def __init__(self, mode, bad=None):
        self.mode = mode
        self.config = {"solver_time_budget_ms": 10000.0}
        self.bad = bad
        self.committed = 0
        self.observations = 0
        self.read = False

    def reset(self):
        self.committed = 0
        self.observations = 0

    def observe_committed_state(self, _raw61):
        self.observations += 1

    def propose(self, model_action, raw61, previous_final, **kwargs):
        if self.mode == DRIFT:
            assert "chunk" not in kwargs
        else:
            chunk = kwargs["chunk"]
            if chunk is None:
                return None, {"reason": "missing_chunk"}
            assert chunk.shape == (16, 23) and not chunk.flags.writeable
            self.read = True
        if self.bad == "raise":
            raise ValueError("failed solver")
        candidate = model_action.copy()
        candidate[0] += 0.01
        if self.bad == "slew":
            candidate[0] = 0.8
        if self.bad == "gripper":
            candidate[14] = 0.5
        if self.bad == "nan":
            candidate[0] = np.nan
        return candidate, {"reason": "solved", "future_chunk_read": self.read}

    def validate_candidate(self, *args):
        return True, {"first_pose_ok": True}

    def commit(self, model_action, actual):
        self.committed += 1


@pytest.mark.parametrize("bad", ["raise", "slew", "gripper", "nan"])
def test_guide_rejects_entire_invalid_solution_to_native_model(bad):
    mux = ActionMux(enabled=True, guide=Guide(DRIFT, bad))
    nominal = np.zeros(23, dtype=np.float32)
    observed = np.zeros(61, dtype=np.float32)
    result = mux.step(nominal, observed)
    assert result is nominal
    receipt = mux.dispatch_receipt(result, observed)
    assert receipt["source"] == dict.fromkeys(KEYS, "MODEL")
    assert receipt["rule_detail"]["applied"] is False
    assert mux.guide.observations == 0
    mux.commit_final(result, observed)
    assert mux.guide.committed == 0
    assert mux.guide.observations == 1


class Wrapper:
    def __init__(self):
        self.robot = {"action": SimpleNamespace(modality_keys=list(KEYS))}
        self.robot_obs = {"name": "robot"}
        self.policy = SimpleNamespace(get_action=self.get_action)
        self.actions = {key: np.full((1, 16, width), i / 100, dtype=np.float32)
                        for i, (key, width) in enumerate(zip(KEYS, WIDTHS))}
        self.calls = 0
        self.num_calls = 1
        self.raise_act = False

    def get_action(self, *_args, **_kwargs):
        self.calls += 1
        return self.actions, {}

    def act(self, observation):
        for _ in range(self.num_calls):
            self.policy.get_action(observation)
        if self.raise_act:
            raise RuntimeError("native failed")
        return torch.zeros(23, dtype=torch.float32)

    def reset(self):
        pass


def test_scoped_chunk_tap_single_policy_call_readonly_and_restores():
    w = Wrapper()
    original = w.policy.get_action
    action, chunk = _act_with_decoded_chunk(w, w.act, {})
    assert w.calls == 1
    assert w.policy.get_action is original
    assert torch.equal(action, torch.zeros(23))
    assert np.array_equal(chunk, np.concatenate(list(w.actions.values()), axis=-1)[0])
    assert not chunk.flags.writeable
    w.num_calls = 2
    _, absent = _act_with_decoded_chunk(w, w.act, {})
    assert absent is None and w.calls == 3
    w.num_calls = 1
    w.raise_act = True
    with pytest.raises(RuntimeError):
        _act_with_decoded_chunk(w, w.act, {})
    assert w.policy.get_action is original


@pytest.mark.parametrize("mode", [DRIFT, FUTURE])
def test_enabled_wrapper_gate_preserves_prefix_and_only_future_sees_chunk(mode):
    w = Wrapper()
    guide = Guide(mode)
    mux = ActionMux(enabled=True, activate_at_tick=2, guide=guide)
    tracker = _ActionMuxDispatchTracker(mux, "test")
    _install_action_mux(w, mux, tracker, mode)
    observation = {"action_mux_per_step": True, "robot::proprio": np.zeros(61)}
    first = w.act(observation)
    assert torch.equal(first, torch.zeros(23))
    assert mux.dispatch_receipt(first.numpy(), observation["robot::proprio"])["rule_detail"]["status"] == "prefix_model"
    mux.commit_final(first.numpy(), observation["robot::proprio"])
    second = w.act(observation)
    assert w.calls == 2
    assert second[0].item() == pytest.approx(.01)
    receipt = mux.dispatch_receipt(second.numpy(), observation["robot::proprio"])
    assert receipt["rule_detail"]["future_chunk_read"] is (mode == FUTURE)
    assert receipt["rule_detail"]["applied"]
    assert mux.guide.committed == 0
    mux.commit_final(second.numpy(), observation["robot::proprio"])
    assert mux.guide.committed == 1
    assert mux.guide.read is (mode == FUTURE)


def test_gated_wire_refuses_second_observation_without_client_ack(monkeypatch):
    import types
    codec = types.ModuleType("gr00t.policy.websocket_b1k_server")
    codec.unpackb = json.loads
    codec.Packer = lambda: types.SimpleNamespace(pack=json.dumps)
    monkeypatch.setitem(sys.modules, codec.__name__, codec)
    mux = ActionMux(enabled=True, activate_at_tick=2, guide=Guide(DRIFT))
    tracker = _ActionMuxDispatchTracker(mux, "test")

    class Socket:
        async def recv(self):
            return json.dumps({"robot::proprio": [0.] * 61})
        async def send(self, _message):
            pass

    socket = _DispatchWebSocket(Socket(), tracker)
    a = np.zeros(23, dtype=np.float32)
    q = np.zeros(61, dtype=np.float32)
    mux.step(a, q)
    tracker.set_pending(a, q)
    asyncio.run(socket.send(json.dumps({"action": a.tolist()})))
    with pytest.raises(ValueError, match="requires acknowledgement"):
        asyncio.run(socket.recv())
