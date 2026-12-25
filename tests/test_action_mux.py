"""CPU contract tests for the opt-in Action Mux.

These tests deliberately exercise the mux at the post-decoding boundary.  They
do not open a websocket, start a simulator, or claim that a client executed a
command.  A successful fake send calls commit_final; a failed send does not.
"""

import json
import math
import unittest

import numpy as np

from benchmarks.b1k2026.inference.action_mux import ActionMux, GROUPS


GROUP_SIZES = {
    "base": 3,
    "torso": 4,
    "left_arm": 7,
    "left_gripper": 1,
    "right_arm": 7,
    "right_gripper": 1,
}


def _mock_mux_codec(monkeypatch):
    import sys
    import types
    codec = types.ModuleType("gr00t.policy.websocket_b1k_server")
    codec.unpackb = json.loads
    codec.Packer = lambda: types.SimpleNamespace(pack=json.dumps)
    monkeypatch.setitem(sys.modules, codec.__name__, codec)


def test_dispatch_receipt_does_not_advance_on_failed_send(monkeypatch):
    import asyncio
    from benchmarks.b1k2026.inference.server import _ActionMuxDispatchTracker, _DispatchWebSocket

    # Exercise the real response envelope boundary without importing Isaac.
    _mock_mux_codec(monkeypatch)
    rows = []
    mux = ActionMux(enabled=True, record=rows.append)
    tracker = _ActionMuxDispatchTracker(mux, "connection-test")

    class Socket:
        fail = True
        sent = None

        async def send(self, value):
            if self.fail:
                raise OSError("test transport failure")
            self.sent = json.loads(value)

    socket = Socket()
    transport = _DispatchWebSocket(socket, tracker)
    a = _action()
    mux.step(a)
    tracker.set_pending(a, None)
    import pytest
    with pytest.raises(OSError):
        asyncio.run(transport.send(json.dumps({"action": a.tolist()})))
    assert mux.status()["tick"] == 0
    assert rows == []
    mux.step(a)
    tracker.set_pending(a, None)
    socket.fail = False
    asyncio.run(transport.send(json.dumps({"action": a.tolist()})))
    assert socket.sent["action_mux"]["tick"] == rows[0]["tick"] == 1
    assert socket.sent["action_mux"]["connection_id"] == "connection-test"
    assert socket.sent["action_mux"]["a_final"] == rows[0]["a_final"]
    assert socket.sent["action_mux"]["rule_reason"] == rows[0]["rule_reason"]
    assert rows[0]["dispatch_status"] == "server_sent_client_execution_unconfirmed"
    other = ActionMux(enabled=True)
    other.step(a)
    assert other.dispatch_receipt(a)["tick"] == 1


def test_formal_mode_limits_and_local_code_lease_preserve_human_timeout():
    import pytest
    from benchmarks.b1k2026.inference.server import validate_action_mux_settings
    config = validate_action_mux_settings("steady_waist", {"base_step_limit": 0.025})
    assert config["thresholds"]["base_step_limit"] == 0.025
    assert config["thresholds"]["joint_step_limit"] == math.radians(2)
    for mode, limits in (("unknown", {}), ("all_model", {"timeout_s": 0.6}),
                         ("all_model", {"joint_step_limit": 0.1}),
                         ("all_model", {"unknown": 1}), ("all_model", {"timeout_s": True})):
        with pytest.raises(ValueError):
            validate_action_mux_settings(mode, limits)
    mux = ActionMux(enabled=True, clock=lambda: 0)
    mux.set_source("torso", "CODE", now=0)
    mux.submit("left_arm", [0] * 7, now=0)
    mux.heartbeat_code(("torso",), now=0.6)
    mux.step(_action(), _q_actual(), now=0.6)
    assert mux.status()["sources"]["torso"] == "CODE"
    assert mux.status()["sources"]["left_arm"] == "MODEL"


def test_application_ack_exports_only_the_matching_committed_server_row(monkeypatch):
    import asyncio
    import pytest
    from benchmarks.b1k2026.inference.server import _ActionMuxDispatchTracker, _DispatchWebSocket
    _mock_mux_codec(monkeypatch)
    mux = ActionMux(enabled=True)
    tracker = _ActionMuxDispatchTracker(mux, "connection-test")
    action = _action()
    mux.step(action)
    tracker.set_pending(action, None)

    class Socket:
        messages = []
        responses = []

        async def send(self, message):
            self.responses.append(json.loads(message))

        async def recv(self):
            return json.dumps(self.messages.pop(0))

    sock = Socket()
    transport = _DispatchWebSocket(sock, tracker)
    asyncio.run(transport.send(json.dumps({"action": action.tolist()})))
    sock.messages = [{"action_mux_applied": {"connection_id": "other", "tick": 1}}]
    with pytest.raises(ValueError, match="acknowledgement"):
        asyncio.run(transport.recv())


    sock.messages = [{"action_mux_applied": {"connection_id": "connection-test", "tick": 1}},
                     {"next_observation": True}]
    assert json.loads(asyncio.run(transport.recv())) == {"next_observation": True}
    assert sock.responses[-1]["action_mux_committed"] == tracker.committed
    assert mux.status()["tick"] == 1
    sock.messages = [{"action_mux_applied": {"connection_id": "connection-test", "tick": 1}}]
    with pytest.raises(ValueError, match="acknowledgement"):
        asyncio.run(transport.recv())


def test_connection_sequence_survives_episode_reset_but_rule_state_does_not():
    mux = ActionMux(enabled=True)
    mux.step(_action())
    mux.commit_final(_action())
    mux.submit("base", [0., 0., 0.])
    mux.reset(preserve_sequence=True)
    mux.step(_action())
    assert mux.dispatch_receipt(_action())["tick"] == 2
    assert set(mux.status()["sources"].values()) == {"MODEL"}


def test_installed_formal_modes_apply_code_and_reset_without_direction_assumption():
    import torch
    from types import SimpleNamespace
    from benchmarks.b1k2026.inference.server import _ActionMuxDispatchTracker, _install_action_mux
    from benchmarks.b1k2026.inference.action_mux_rules import ActionMuxRules
    for mode, group in (("steady_waist", "torso"), ("rate_limited_unload", "base")):
        mux = ActionMux(enabled=True, rules=ActionMuxRules())
        wrapper = SimpleNamespace(robot_obs={"name": "robot_r1"},
                                  act=lambda obs: torch.zeros(23, dtype=torch.float64),
                                  reset=lambda: None)
        _install_action_mux(wrapper, mux, _ActionMuxDispatchTracker(mux), mode)
        wrapper.reset()
        result = wrapper.act(_observation())
        receipt = mux.dispatch_receipt(result.numpy(), _q_actual())
        assert receipt["source"][group] == "CODE"
        if group == "base":
            assert result[:3].tolist() == [0, 0, 0]
            assert "missing_holding_or_direction" in receipt["rule_reason"]["base"] or "history_not_ready" in receipt["rule_reason"]["base"]


def _action(dtype=np.float32, value=0.0):
    return np.full((23,), value, dtype=dtype)


def _q_actual():
    q = np.zeros((61,), dtype=np.float32)
    q[53:57] = [0.10, 0.20, 0.30, 0.40]
    q[3:10] = np.linspace(0.1, 0.7, 7)
    q[6] = 0.3
    q[28:35] = np.linspace(-0.1, -0.7, 7)
    q[0:3] = [0.01, -0.02, 0.03]
    q[24:26] = [0.4, 0.5]
    q[49:51] = [0.6, 0.7]
    return q


class TestActionMux(unittest.TestCase):
    def test_group_layout_is_six_groups_and_23_dimensions(self):
        self.assertEqual(set(GROUPS), set(GROUP_SIZES))
        self.assertEqual(sum(GROUP_SIZES.values()), 23)
        self.assertEqual([len(range(*GROUPS[name])) if not isinstance(GROUPS[name], slice)
                          else len(range(GROUPS[name].start, GROUPS[name].stop))
                          for name in GROUPS], list(GROUP_SIZES.values()))

    def test_disabled_float32_and_float64_are_byte_identical(self):
        for dtype in (np.float32, np.float64):
            values = np.arange(23, dtype=dtype) / 7
            mux = ActionMux(enabled=False)
            result = mux.step(values)
            self.assertIs(result, values)
            self.assertEqual(result.dtype, values.dtype)
            self.assertEqual(result.tobytes(), values.tobytes())

    def test_all_model_without_transition_preserves_shape_dtype_and_bits(self):
        for dtype in (np.float32, np.float64):
            values = np.arange(23, dtype=dtype) / 11
            mux = ActionMux(enabled=True)
            result = mux.step(values, q_actual=_q_actual(), now=0.0)
            self.assertEqual(result.shape, values.shape)
            self.assertEqual(result.dtype, values.dtype)
            self.assertEqual(result.tobytes(), values.tobytes())

    def test_partial_takeover_leaves_other_model_groups_unchanged(self):
        values = _action(np.float32)
        values[0:3] = [0.2, -0.3, 0.4]
        values[3:7] = [0.11, 0.21, 0.31, 0.41]
        mux = ActionMux(enabled=True, clock=lambda: 0.0)
        mux.set_source("left_arm", "HUMAN", now=0.0)
        mux.submit("left_arm", np.ones(7, dtype=np.float32), now=0.0)
        result = mux.step(values, q_actual=_q_actual(), now=0.0)
        self.assertEqual(result[0:7].tobytes(), values[0:7].tobytes())
        self.assertNotEqual(result[7:14].tobytes(), values[7:14].tobytes())
        self.assertEqual(result[14:].tobytes(), values[14:].tobytes())

    def test_takeover_and_release_are_limited_from_last_committed_final(self):
        mux = ActionMux(enabled=True, joint_step_limit=math.radians(2), clock=lambda: 0.0)
        model = _action(np.float64)
        q = _q_actual()
        mux.commit_final(model, q_actual=q, now=0.0)
        mux.set_source("left_arm", "HUMAN", now=0.1)
        mux.submit("left_arm", np.full(7, 3.0), now=0.1)
        takeover = mux.step(model, q_actual=q, now=0.1)
        self.assertLessEqual(np.max(np.abs(takeover[7:14] - model[7:14])), math.radians(2) + 1e-9)
        mux.commit_final(takeover, q_actual=q, now=0.1)
        mux.return_all()
        release = mux.step(model, q_actual=q, now=0.2)
        self.assertLessEqual(np.max(np.abs(release[7:14] - takeover[7:14])), math.radians(2) + 1e-9)

    def test_timeout_nonfinite_and_dead_source_fall_back_bounded(self):
        mux = ActionMux(enabled=True, timeout_s=0.5, joint_step_limit=math.radians(2), clock=lambda: 0.0)
        model = _action(np.float32)
        q = _q_actual()
        mux.commit_final(model, q_actual=q, now=0.0)
        mux.set_source("torso", "HUMAN", now=0.0)
        mux.submit("torso", np.full(4, 3.0, dtype=np.float32), now=0.0)
        active = mux.step(model, q_actual=q, now=0.0)
        mux.commit_final(active, q_actual=q, now=0.0)
        fallback = mux.step(np.full(23, np.nan, dtype=np.float32), q_actual=q, now=0.6)
        self.assertTrue(np.isfinite(fallback).all())
        self.assertLessEqual(np.max(np.abs(fallback[3:7] - active[3:7])), math.radians(2) + 1e-6)

    def test_pause_hold_and_single_step_are_explicit(self):
        mux = ActionMux(enabled=True, clock=lambda: 0.0)
        model = _action(np.float32)
        model[:3] = 0.3
        q = _q_actual()
        mux.commit_final(model, q_actual=q, now=0.0)
        mux.set_paused(True)
        held = mux.step(model, q_actual=q, now=0.1)
        np.testing.assert_allclose(held[0:3], 0.25)
        self.assertEqual(held[3:].tobytes(), model[3:].tobytes())
        mux.single_step()
        stepped = mux.step(model, q_actual=q, now=0.2)
        self.assertEqual(stepped.shape, model.shape)

    def test_reset_clears_stale_source_pause_and_pending_output(self):
        mux = ActionMux(enabled=True)
        mux.set_source("base", "HUMAN", now=0.0)
        mux.set_paused(True)
        mux.reset()
        status = mux.status()
        self.assertFalse(status["paused"])
        self.assertEqual(status["sources"]["base"], "MODEL")

    def test_jsonl_record_contains_actual_observation_and_dispatch_status(self):
        rows = []
        mux = ActionMux(enabled=True, record=rows.append)
        model = _action(np.float32, 0.1)
        q = _q_actual()
        mux.commit_final(model, q_actual=q, now=0.0)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        for key in ("source", "a_vla", "a_final", "q_actual", "dispatch_status"):
            self.assertIn(key, row)
        json.dumps(row)
        self.assertEqual(len(row["q_actual"]), 61)

    def test_failed_send_does_not_advance_previous_final_but_success_does(self):
        rows = []
        mux = ActionMux(enabled=True, record=rows.append)
        q = _q_actual()
        first = _action(np.float32, 0.2)
        candidate = mux.step(first, q_actual=q, now=0.0)

        def fake_send(action, ok):
            if ok:
                mux.commit_final(action, q_actual=q, dispatch_status="server_sent_client_execution_unconfirmed")

        fake_send(candidate, False)
        status_after_failure = mux.status()
        self.assertIsNone(status_after_failure.get("last_final"))
        fake_send(candidate, True)
        self.assertIsNotNone(mux.status().get("last_final"))

    def test_control_validation_is_atomic_and_hold_is_not_clock_pause(self):
        from benchmarks.b1k2026.inference.action_mux_control import ActionMuxControl

        mux = ActionMux(enabled=True)
        control = ActionMuxControl(mux)
        before = control.snapshot()
        with self.assertRaises((TypeError, ValueError)):
            control.apply({"op": "source", "group": "not-a-group", "source": "HUMAN"})
        self.assertEqual(control.snapshot(), before)
        control.apply({"op": "pause", "value": True})
        self.assertTrue(control.snapshot()["paused"])
        self.assertEqual(control.apply({"op": "step"}).get("op"), "step")


if __name__ == "__main__":
    unittest.main()


def _stack(mux, action=None):
    import torch
    from benchmarks.b1k2026.inference.server import (
        _ActionMuxDispatchTracker, _install_action_mux, _track_final_dispatch,
    )
    from benchmarks.b1k2026.inference.action_safety import install_action_safety_gate

    class Wrapper:
        robot_obs = {"name": "robot_r1"}

        def __init__(self):
            self.action = torch.zeros(23, dtype=torch.float64) if action is None else action
            self.calls = 0

        def act(self, observation):
            self.calls += 1
            return self.action.clone()

        def reset(self):
            pass

    wrapper = Wrapper()
    tracker = _ActionMuxDispatchTracker(mux)
    _install_action_mux(wrapper, mux, tracker)
    install_action_safety_gate(wrapper)
    _track_final_dispatch(wrapper, tracker)
    return wrapper, tracker


def _observation():
    return {"robot_r1::proprio": _q_actual(), "action_mux_per_step": True}


def test_transport_a_success_b_failure_c_uses_a_and_keeps_session_isolated():
    import asyncio
    import pytest
    from benchmarks.b1k2026.inference.server import _DispatchWebSocket

    rows = []
    mux = ActionMux(enabled=True, record=rows.append)
    wrapper, tracker = _stack(mux)
    wrapper.action[7] = 9.0
    other = ActionMux(enabled=True)

    class Socket:
        fail = False

        async def send(self, message):
            if self.fail:
                raise OSError("test send failed")

    sock = Socket()
    transport = _DispatchWebSocket(sock, tracker)
    wrapper.act(_observation())
    asyncio.run(transport.send(b"action A"))
    assert rows[0]["a_vla"][7] == 9.0
    assert rows[0]["a_final"][7] < 2.0
    sent_a = np.asarray(rows[0]["a_final"])
    mux.submit("left_arm", -np.ones(7))
    b = wrapper.act(_observation()).numpy()
    sock.fail = True
    with pytest.raises(OSError):
        asyncio.run(transport.send(b"action B"))
    c = wrapper.act(_observation()).numpy()
    np.testing.assert_array_equal(c, b)
    assert np.max(np.abs(c[7:14] - sent_a[7:14])) <= math.radians(2) + 1e-12
    sock.fail = False
    asyncio.run(transport.send(b"action C"))
    assert len(rows) == 2
    assert other.status()["last_final"] is None
    assert rows[-1]["observation_received_monotonic"] is not None
    assert rows[-1]["observation_source_time"] is None
    assert rows[-1]["dispatch_status"] == "server_sent_client_execution_unconfirmed"
    np.testing.assert_array_equal(rows[-1]["q_actual"], _q_actual())
    wrapper.reset()
    assert mux.status()["last_final"] is None
    assert tracker.pop_pending() is None


def test_single_step_credit_survives_failed_dispatch():
    mux = ActionMux(enabled=True, clock=lambda: 0)
    a = _action(np.float64)
    mux.commit_final(a)
    mux.set_paused(True)
    mux.single_step()
    mux.step(a, now=0)
    assert mux.status()["pending_step"]
    c = mux.step(a, now=0)
    assert mux.status()["pending_step"]
    mux.commit_final(c)
    assert not mux.status()["pending_step"]


def test_client_cadence_and_chunk_gate_before_inference():
    import pytest
    import torch
    from benchmarks.b1k2026.inference.server import session_server_class
    wrapper, _ = _stack(ActionMux(enabled=True))
    for value in (None, False, 1, "true"):
        with pytest.raises(ValueError, match="action_mux_per_step"):
            wrapper.act({"robot_r1::proprio": _q_actual(), "action_mux_per_step": value})
    assert wrapper.calls == 0
    wrapper.action = torch.zeros((2, 23), dtype=torch.float64)
    with pytest.raises(ValueError, match="one robot"):
        wrapper.act(_observation())
    with pytest.raises(ValueError, match="cached"):
        session_server_class(object, object, execution_steps=2, action_mux={})


def test_torso_jitter_slow_motion_envelope_and_reanchor():
    from benchmarks.b1k2026.inference.action_mux_rules import ActionMuxRules
    rules = ActionMuxRules()
    q = np.zeros(61)
    a = _action(np.float64)
    rules.target("torso", a, q, a)
    for i in range(100):
        a[3:7] = 0.002 if i % 2 else -0.002
        np.testing.assert_array_equal(rules.target("torso", a, q, a), np.zeros(4))
    for value in np.linspace(0, 0.02, 20):
        a[3:7] = value
        out = rules.target("torso", a, q, a)
    np.testing.assert_array_equal(out, a[3:7])
    a[3:7] = 0.2
    np.testing.assert_array_equal(rules.target("torso", a, q, a), a[3:7])
    rules.reanchor()
    q[53:57] = 0.2
    np.testing.assert_array_equal(rules.target("torso", a, q, a), q[53:57])


def test_code_control_unload_from_nonzero_velocity_slews_to_stop():
    from benchmarks.b1k2026.inference.action_mux_rules import ActionMuxRules
    from benchmarks.b1k2026.inference.action_mux_control import ActionMuxControl
    mux = ActionMux(enabled=True, rules=ActionMuxRules())
    ctl = ActionMuxControl(mux, session_id="one")
    a = _action(np.float64)
    a[:3] = [0.4, -0.2, 0.1]
    mux.commit_final(a)
    ctl.apply({"op": "unloading", "enabled": True, "holding": True, "target": [-1, 0, 0]})
    out = mux.step(a)
    np.testing.assert_allclose(out[:3], [0.35, -0.15, 0.05])
    mux.commit_final(out)
    ctl.apply({"op": "nudge", "group": "torso", "delta": [0.01] * 4})
    assert mux.status()["sources"]["torso"] == "HUMAN"


def test_rules_failed_candidate_does_not_advance_anchor_or_tracking_history():
    from benchmarks.b1k2026.inference.action_mux_rules import ActionMuxRules
    rules = ActionMuxRules()
    mux = ActionMux(enabled=True, rules=rules, clock=lambda: 0)
    a = _action(np.float64)
    mux.commit_final(a)
    mux.set_source("torso", "CODE")
    mux.step(a, q_actual=_q_actual())
    assert mux.rules._torso_anchor is None
    c = mux.step(a, q_actual=_q_actual())
    mux.commit_final(c, q_actual=_q_actual())
    assert mux.rules._torso_anchor is not None
    assert rules is mux.rules
    np.testing.assert_array_equal(rules._torso_anchor, _q_actual()[53:57])


def test_all_six_takeover_and_release_are_bounded_and_model_groups_exact():
    for dtype in (np.float32, np.float64):
        for group, slc in GROUPS.items():
            mux = ActionMux(enabled=True, clock=lambda: 0)
            a = _action(dtype)
            mux.commit_final(a)
            mux.submit(group, np.ones(slc.stop - slc.start))
            b = mux.step(a, _q_actual())
            limit = 0.05 if group == "base" else 0.1 if "gripper" in group else math.radians(2)
            assert np.max(np.abs(b[slc])) <= limit + 1e-7
            for other, other_slc in GROUPS.items():
                if other != group:
                    assert b[other_slc].tobytes() == a[other_slc].tobytes()
            mux.commit_final(b)
            mux.return_all()
            c = mux.step(a, _q_actual())
            assert np.max(np.abs(c[slc] - b[slc])) <= limit + 1e-7


def test_control_http_handler_and_cli_through_public_entrypoint(monkeypatch):
    import io
    import urllib.request
    from benchmarks.b1k2026.inference import action_mux_control as control_module
    mux = ActionMux(enabled=True)
    control = control_module.ActionMuxControl(mux, session_id="cpu-session", require_session=True)
    handlers = []

    class FakeServer:
        def __init__(self, address, handler):
            self.server_address = address
            handlers.append(handler)

        def serve_forever(self):
            pass

        def shutdown(self):
            pass

        def server_close(self):
            pass

    monkeypatch.setattr(control_module, "ThreadingHTTPServer", FakeServer)
    control.start(port=9876)

    requests = []

    def urlopen(request, timeout):
        requests.append(request)
        body = request.data or b""
        handler = object.__new__(handlers[0])
        handler.path = request.full_url.rsplit("/", 1)[-1]
        handler.path = "/" + handler.path
        handler.headers = {"Content-Length": str(len(body))}
        handler.rfile = io.BytesIO(body)
        handler.wfile = io.BytesIO()
        statuses = []
        handler.send_response = statuses.append
        handler.send_header = lambda *args: None
        handler.end_headers = lambda: None
        if request.data is None:
            handler.do_GET()
        else:
            handler.do_POST()
        assert statuses == [200]
        if request.data is not None:
            assert json.loads(body)["session"] == "cpu-session"
        handler.wfile.seek(0)
        return handler.wfile

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    try:
        assert control_module.main(["http://127.0.0.1:9876", "--session", "cpu-session",
                                    "source", "left_arm", "HUMAN"]) == 0
        assert mux.status()["sources"]["left_arm"] == "HUMAN"
        assert control_module.main(["http://127.0.0.1:9876", "source", "left_arm", "MODEL"]) == 0
        assert mux.status()["sources"]["left_arm"] == "MODEL"
        assert requests[-2].full_url.endswith("/state")
        assert requests[-1].full_url.endswith("/command")
    finally:
        control.close()


def test_first_takeover_rejects_incompatible_measured_joint_bounds():
    import pytest
    mux = ActionMux(enabled=True, clock=lambda: 0)
    mux.submit("torso", [0, 0, 0, 0])
    q = _q_actual()
    q[53:57] = 99
    with pytest.raises(ValueError, match="safety bounds"):
        mux.step(_action(np.float64), q)


def test_session_entrypoint_jsonl_replay_and_disabled_resource_absence(tmp_path, monkeypatch):
    import asyncio
    import builtins
    from types import SimpleNamespace
    import torch
    from benchmarks.b1k2026.inference.server import session_server_class
    _mock_mux_codec(monkeypatch)

    class Wrapper:
        robot_obs = {"name": "robot_r1"}

        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

        def act(self, observation):
            return torch.zeros(23, dtype=torch.float64)

        def reset(self):
            pass

    class Upstream:
        def __init__(self, policy, host, port, metadata):
            self._policy, self._host, self._port, self._metadata = policy, host, port, metadata

        async def _handler(self, websocket):
            await websocket.send(b"metadata")
            await asyncio.sleep(0)
            action = self._policy.act(_observation())
            await websocket.send(json.dumps({"action": action.tolist()}))

    class Socket:
        async def send(self, message):
            pass

    template = SimpleNamespace(policy=SimpleNamespace(embodiment_tag="mock"),
                               modality_config={}, text_prompt="test", control_mode="temporal_ensemble",
                               obs_size=1, action_horizon=16)
    cls = session_server_class(Upstream, Wrapper, action_mux={"output": str(tmp_path), "control_port": None})
    server = cls(template)

    async def run():
        await asyncio.gather(server._handler(Socket()), server._handler(Socket()))

    asyncio.run(run())
    paths = list(tmp_path.glob("*.jsonl"))
    assert len(paths) == 2
    rows = [json.loads(path.read_text()) for path in paths]
    assert len({row["connection_id"] for row in rows}) == 2
    assert all(row["tick"] == 1 for row in rows)
    assert all(row["a_final"] == [0] * 23 for row in rows)
    assert all(len(row["q_actual"]) == 61 for row in rows)
    assert server._connections == 0

    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.startswith("benchmarks.b1k2026.inference.action_mux"):
            raise AssertionError("default-off path imported mux")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    off = session_server_class(Upstream, Wrapper)(template)
    asyncio.run(off._handler(Socket()))
    assert len(list(tmp_path.iterdir())) == 2


def _te_wrapper():
    from types import SimpleNamespace
    return SimpleNamespace(
        control_mode="temporal_ensemble", temporal_ensemble_max=5,
        action_buffer=np.ones((1, 5, 16, 23), dtype=np.float32),
        sequence_indices=np.ones((1, 5), dtype=np.int32),
        sequence_lengths=np.full((1, 5), 16, dtype=np.int32),
        num_active_sequences=np.full(1, 5, dtype=np.int32),
        batch_size=1, step_counter=np.array([123]), policy=object(),
        persistent_context=object())


def test_te_clear_only_five_slot_arrays_preserves_policy_context_and_clock():
    import pytest
    from benchmarks.b1k2026.inference.server import _clear_session_te
    wrapper = _te_wrapper()
    other_session = _te_wrapper()
    before = dict(wrapper.__dict__)
    rows = []
    _clear_session_te(wrapper, rows.append)
    for name in ("action_buffer", "sequence_indices", "sequence_lengths", "num_active_sequences"):
        assert getattr(wrapper, name) is before[name]
        assert not getattr(wrapper, name).any()
    for name in ("policy", "persistent_context", "step_counter", "batch_size"):
        assert getattr(wrapper, name) is before[name]
    assert wrapper.step_counter.tolist() == [123]
    assert rows == [dict(event="clear_te", scope="connection_temporal_ensemble",
                         slots=5, initialized=True,
                         dispatch_status="server_sent_client_execution_unconfirmed")]
    wrapper.temporal_ensemble_max = 6
    with pytest.raises(ValueError, match="five-slot"):
        _clear_session_te(wrapper, rows.append)
    assert len(rows) == 1
    assert other_session.action_buffer.all()
    assert other_session.sequence_indices.all()
    assert other_session.num_active_sequences.all()
    wrapper.control_mode = "receeding_horizon"
    _clear_session_te(wrapper, rows.append)
    assert len(rows) == 1


def test_te_return_clear_is_transactional_through_actual_dispatch():
    import asyncio
    import pytest
    from benchmarks.b1k2026.inference.server import _DispatchWebSocket, _clear_session_te
    te = _te_wrapper()
    rows = []
    mux = ActionMux(enabled=True, clear_te=lambda: _clear_session_te(te, rows.append))
    wrapper, tracker = _stack(mux)

    class Socket:
        fail = False

        async def send(self, message):
            if self.fail:
                raise OSError("failed send")

    socket = Socket()
    transport = _DispatchWebSocket(socket, tracker)
    mux.submit("left_gripper", [0.5])
    assert rows == []
    wrapper.act(_observation())
    asyncio.run(transport.send(b"takeover"))
    assert rows == []
    mux.set_source("left_gripper", "MODEL")
    assert rows == []
    wrapper.act(_observation())
    socket.fail = True
    with pytest.raises(OSError):
        asyncio.run(transport.send(b"failed return"))
    assert rows == []
    assert te.action_buffer.all()
    wrapper.act(_observation())
    socket.fail = False
    asyncio.run(transport.send(b"successful return"))
    assert len(rows) == 1
    assert not te.action_buffer.any()
    wrapper.act(_observation())
    asyncio.run(transport.send(b"next model"))
    assert len(rows) == 1


def test_session_constructor_wires_te_callback_and_jsonl(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import torch
    from benchmarks.b1k2026.inference import action_mux as core
    from benchmarks.b1k2026.inference.action_mux_control import ActionMuxControl
    from benchmarks.b1k2026.inference.server import session_server_class
    _mock_mux_codec(monkeypatch)
    muxes = []
    contexts = []
    controls = []
    original = core.ActionMux

    def capture(**kwargs):
        mux = original(**kwargs)
        muxes.append(mux)
        return mux

    monkeypatch.setattr(core, "ActionMux", capture)
    monkeypatch.setattr(ActionMuxControl, "start", lambda self, **kwargs: controls.append(self))

    class Wrapper:
        robot_obs = {"name": "robot_r1"}

        def __init__(self, **kwargs):
            self.__dict__.update(_te_wrapper().__dict__)
            self.__dict__.update(kwargs)
            self.resets = 0
            contexts.append(self)

        def act(self, observation):
            return torch.zeros(23, dtype=torch.float64)

        def reset(self):
            self.resets += 1

    class Upstream:
        def __init__(self, policy, host, port, metadata):
            self._policy, self._host, self._port, self._metadata = policy, host, port, metadata

        async def _handler(self, websocket):
            import pytest
            current = self._policy
            mux = muxes[-1]
            control = controls[-1]
            assert control.require_session is True
            with pytest.raises(ValueError, match="session"):
                control.apply({"op": "heartbeat"})
            control.apply({"op": "heartbeat", "session": control.session_id})
            policy = current.policy
            context = current.persistent_context
            mux.submit("left_gripper", [0.5])
            action = current.act(_observation())
            await websocket.send(json.dumps({"action": action.tolist()}))
            assert current.action_buffer.all()
            mux.set_source("left_gripper", "MODEL")
            assert current.action_buffer.all()
            action = current.act(_observation())
            await websocket.send(json.dumps({"action": action.tolist()}))
            assert not current.action_buffer.any()
            assert current.policy is policy
            assert current.persistent_context is context
            assert current.step_counter.tolist() == [123]
            assert current.resets == 0

    class Socket:
        async def send(self, message):
            pass

    template = SimpleNamespace(policy=SimpleNamespace(embodiment_tag="mock"),
                               modality_config={}, text_prompt="test", control_mode="temporal_ensemble",
                               obs_size=1, action_horizon=16)
    server = session_server_class(Upstream, Wrapper, action_mux={"output": str(tmp_path),
                                  "control_port": 5876, "require_session": True})(template)
    assert server._metadata["action_mux_per_step_required"] is True
    baseline_server = session_server_class(Upstream, Wrapper)(template)
    assert "action_mux_per_step_required" not in baseline_server._metadata
    asyncio.run(server._handler(Socket()))
    rows = [json.loads(line) for path in tmp_path.glob("*.jsonl") for line in path.read_text().splitlines()]
    events = [row for row in rows if row.get("event") == "clear_te"]
    assert len(events) == 1
    assert events[0]["scope"] == "connection_temporal_ensemble"
    assert len({row["connection_id"] for row in rows}) == 1
    assert contexts[0].resets == 1


def test_torso_first_offset_holds_jitter_and_releases_slow_signed_motion():
    from benchmarks.b1k2026.inference.action_mux_rules import ActionMuxRules
    q = np.zeros(61)
    for direction in (-1, 1):
        rules = ActionMuxRules()
        a = _action(np.float64)
        a[3:7] = direction * 0.02
        np.testing.assert_array_equal(rules.target("torso", a, q, a), np.zeros(4))
        for index in range(100):
            a[3:7] = direction * 0.02 + (0.001 if index % 2 else -0.001)
            np.testing.assert_array_equal(rules.target("torso", a, q, a), np.zeros(4))
        for value in np.linspace(0.02, 0.03, 30):
            a[3:7] = direction * value
            out = rules.target("torso", a, q, a)
        np.testing.assert_array_equal(out, a[3:7])
        a[3:7] = direction * 0.2
        np.testing.assert_array_equal(rules.target("torso", a, q, a), a[3:7])
        rules.reanchor()
        q[53:57] = direction * 0.2
        np.testing.assert_array_equal(rules.target("torso", a, q, a), q[53:57])
        q[53:57] = 0


def test_te_code_return_all_timeout_and_revision_changes_are_deferred():
    for route in ("source", "all", "timeout"):
        clears = []
        mux = ActionMux(enabled=True, clear_te=lambda: clears.append("clear"), clock=lambda: 0)
        a = _action(np.float64)
        mux.set_source("base", "CODE", now=0)
        mux.commit_final(mux.step(a, now=0))
        assert clears == []
        if route == "source":
            mux.set_source("base", "MODEL", now=0)
        elif route == "all":
            mux.return_all()
        mux.step(a, now=0.6 if route == "timeout" else 0)
        assert clears == []
        result = mux.step(a, now=0.6 if route == "timeout" else 0)
        mux.commit_final(result)
        assert clears == ["clear"]
        mux.commit_final(mux.step(a, now=0.6))
        assert clears == ["clear"]

    clears = []
    mux = ActionMux(enabled=True, clear_te=lambda: clears.append("clear"), clock=lambda: 0)
    mux.submit("base", [0, 0, 0], now=0)
    sent = mux.step(_action(np.float64), now=0)
    mux.set_source("base", "MODEL", now=0)
    mux.commit_final(sent)
    assert clears == []
    mux.commit_final(mux.step(_action(np.float64), now=0))
    assert clears == ["clear"]


def test_server_cli_strict_session_option_reaches_constructor_config(monkeypatch, tmp_path):
    import sys
    from contextlib import contextmanager
    from types import SimpleNamespace
    import pytest
    from benchmarks.b1k2026.inference import server
    calls = []

    @contextmanager
    def isolate(*args):
        calls.append(args[-1])
        yield

    monkeypatch.setitem(sys.modules, "gr00t.eval", SimpleNamespace(eval_b1k_wrapper=object()))
    monkeypatch.setitem(sys.modules, "gr00t.policy", SimpleNamespace(websocket_b1k_server=object()))
    monkeypatch.setattr(server, "isolated_sessions", isolate)
    monkeypatch.setattr(server.runpy, "run_path", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["server", "--official-script", "mock.py"])
    server.main()
    assert calls == [None]
    monkeypatch.setattr(sys, "argv", ["server", "--official-script", "mock.py", "--action-mux",
                                     "--action-mux-output", str(tmp_path),
                                     "--action-mux-control-port", "5876", "--action-mux-require-session"])
    server.main()
    assert calls[-1] == dict(output=str(tmp_path), control_port=5876, require_session=True,
                            **server.validate_action_mux_settings())
    monkeypatch.setattr(sys, "argv", ["server", "--official-script", "mock.py", "--action-mux-require-session"])
    with pytest.raises(ValueError, match="require --action-mux"):
        server.main()


def test_strict_control_session_rejects_missing_wrong_and_nonstring_atomically():
    import pytest
    from benchmarks.b1k2026.inference.action_mux_control import ActionMuxControl, PANEL_HTML
    mux = ActionMux(enabled=True)
    control = ActionMuxControl(mux, session_id="connection-one", require_session=True)
    for value in (None, "", "connection-two", 1, True, [], {}):
        before = mux.status()
        with pytest.raises(ValueError, match="session"):
            control.apply({"op": "source", "group": "base", "source": "HUMAN", "session": value})
        assert mux.status() == before
    control.apply({"op": "source", "group": "base", "source": "HUMAN", "session": "connection-one"})
    assert mux.status()["sources"]["base"] == "HUMAN"
    assert "session" in PANEL_HTML
    assert "heartbeat" in PANEL_HTML
    legacy = ActionMuxControl(ActionMux(enabled=True))
    legacy.apply({"op": "heartbeat"})
    with pytest.raises(ValueError, match="session"):
        legacy.apply({"op": "heartbeat", "session": "other"})


def test_te_code_exception_return_clears_after_success_and_keeps_anchor_transactional():
    class FailingRules:
        def __init__(self):
            self.anchor = None

        def target(self, *args, **kwargs):
            self.anchor = "failed candidate"
            raise ValueError("unavailable CODE input")

    clears = []
    rules = FailingRules()
    mux = ActionMux(enabled=True, clear_te=lambda: clears.append("clear"), rules=rules,
                    clock=lambda: 0)
    a = _action(np.float64)
    mux.commit_final(a)
    mux.set_source("base", "CODE")
    candidate = mux.step(a)
    assert clears == []
    assert rules.anchor is None
    mux.commit_final(candidate)
    assert clears == ["clear"]


def _client_policy(metadata):
    """Mirror the pinned client's two cache boundaries without opening sockets."""
    import torch
    from benchmarks.b1k2026.evaluation.evaluator import install_action_mux_client_contract

    class Client:
        def __init__(self):
            import msgpack
            self._action_mux_unpackb = lambda data: msgpack.unpackb(data, raw=False)
            self._server_metadata = metadata
            self._ws = FakeConnection(self) if metadata is not None else None
            self._action_chunk_size = 4
            self._chunk_requests_supported = True
            self._action_chunk = None
            self._action_chunk_index = 0
            self.requests = []
            self.handshakes = 0
            self.handshake_metadata = {}

        def _wait_for_server(self):
            self.handshakes += 1
            return FakeConnection(self), self.handshake_metadata

        def act(self, obs):
            if self._action_chunk is not None and self._action_chunk_index < self._action_chunk.shape[-2]:
                action = self._action_chunk[self._action_chunk_index].clone()
                self._action_chunk_index += 1
                return action
            if self._ws is None:
                self._ws, self._server_metadata = self._wait_for_server()
            request = obs
            if self._chunk_requests_supported:
                request = dict(obs, __action_chunk_size__=self._action_chunk_size)
            self.requests.append(request)
            action = torch.full((23,), float(len(self.requests)))
            self._ws.recv()
            return action

    class FakeConnection:
        def __init__(self, client):
            self.client = client
        def recv(self):
            import msgpack
            action = [float(len(self.client.requests))] * 23
            return msgpack.packb({"action_mux": {
                "connection_id": "mock-connection", "tick": len(self.client.requests),
                "a_final": action, "a_vla": action, "q_actual": [0.0] * 61,
                "source": {"base": "MODEL"}, "rule_reason": None, "clear_te": False,
            }}, use_bin_type=True)

    class Policy:
        def __init__(self):
            self.policy = Client()
            self.last_action = None
            self.original_calls = []

        def forward(self, obs, *args, **kwargs):
            self.original_calls.append((obs, args, kwargs))
            if "need_new_action" in obs and not obs["need_new_action"] and self.last_action is not None:
                return self.last_action
            self.last_action = self.policy.act(obs).detach().cpu()
            return self.last_action

    assert install_action_mux_client_contract(Policy) is True
    assert install_action_mux_client_contract(Policy) is False
    return Policy()


def test_client_enabled_every_tick_tags_request_and_disables_both_caches():
    import torch
    policy = _client_policy({"action_mux_per_step_required": True})
    client = policy.policy
    policy.last_action = torch.full((23,), -1.)
    observation = {"need_new_action": False, "image": np.zeros((2, 2, 3), dtype=np.uint8)}
    before = observation["image"].tobytes()
    for index in range(3):
        client._action_chunk = torch.full((4, 23), -100.)
        client._action_chunk_index = 0
        output = policy.forward(observation)
        assert output.tolist() == [float(index + 1)] * 23
        assert len(client.requests) == index + 1
        assert client.requests[-1]["action_mux_per_step"] is True
        assert "__action_chunk_size__" not in client.requests[-1]
        assert client._action_chunk is None
        assert client._action_chunk_size == 0
        assert client._chunk_requests_supported is False
        pending = client._action_mux_apply_journal.pending
        client._action_mux_apply_journal.commit_applied(pending["connection_id"], pending["tick"])
    assert policy.original_calls == []
    assert "action_mux_per_step" not in observation
    assert client.requests[-1]["image"] is observation["image"]
    assert observation["image"].tobytes() == before


def test_real_client_response_proxy_confirms_exact_applied_sequence():
    import msgpack
    from types import SimpleNamespace
    import pytest
    policy = _client_policy({"action_mux_per_step_required": True,
                             "action_mux_application_ack_required": True})
    policy.forward({"need_new_action": True})
    client = policy.policy
    wire = client._action_mux_apply_journal.pending
    committed = dict(wire, clear_te_status="not_cleared")
    sent = []
    client._packer = SimpleNamespace(pack=lambda obj: msgpack.packb(obj, use_bin_type=True))
    proxy = client._ws
    proxy._connection.send = lambda payload: sent.append(msgpack.unpackb(payload, raw=False))
    proxy._connection.recv = lambda: msgpack.packb({"action_mux_committed": committed}, use_bin_type=True)
    assert proxy.confirm_applied(wire) == committed
    assert sent == [{"action_mux_applied": {"connection_id": wire["connection_id"], "tick": wire["tick"]}}]
    committed["tick"] = 99
    with pytest.raises(RuntimeError, match="differs"):
        proxy.confirm_applied(wire)


def test_client_rejects_second_inference_before_application_without_sending():
    import pytest
    policy = _client_policy({'action_mux_per_step_required': True})
    policy.forward({'need_new_action': True})
    with pytest.raises(RuntimeError, match='no successful application receipt'):
        policy.forward({'need_new_action': True})
    assert len(policy.policy.requests) == 1


def test_client_default_preserves_original_forward_identity_kwargs_and_caches():
    import torch
    for metadata in ({}, {"action_mux_per_step_required": False}, {"action_mux_per_step_required": 1}, None):
        policy = _client_policy(metadata)
        client = policy.policy
        obs = {"need_new_action": False}
        policy.last_action = torch.full((23,), -2., dtype=torch.float64)
        cached = policy.last_action
        assert policy.forward(obs, "extra", mode="old") is cached
        assert policy.original_calls[-1] == (obs, ("extra",), {"mode": "old"})
        assert policy.original_calls[-1][0] is obs
        assert client.handshakes == 0
        assert client.requests == []
        policy.last_action = None
        client._action_chunk = torch.full((4, 23), -3.)
        result = policy.forward(obs)
        assert result.tolist() == [-3.] * 23
        assert client._action_chunk_index == 1
        assert client._action_chunk_size == 4
        assert client._chunk_requests_supported is True
        assert client.handshakes == 0


def test_client_direct_first_forward_handshakes_before_tagging_enabled_request():
    for enabled in (False, True):
        policy = _client_policy(None)
        policy.policy.handshake_metadata = {"action_mux_per_step_required": enabled}
        obs = {"need_new_action": True}
        policy.forward(obs)
        client = policy.policy
        assert client.handshakes == 1
        assert client.requests[0].get("action_mux_per_step", False) is enabled
        assert ("__action_chunk_size__" in client.requests[0]) is not enabled
        assert "action_mux_per_step" not in obs
        assert len(policy.original_calls) == (0 if enabled else 1)


def test_control_http_strict_session_rejects_before_mutating(monkeypatch):
    import io
    from benchmarks.b1k2026.inference import action_mux_control as control_module
    handlers = []

    class Server:
        def __init__(self, address, handler):
            self.server_address = address
            handlers.append(handler)

        def serve_forever(self):
            pass

        def shutdown(self):
            pass

        def server_close(self):
            pass

    monkeypatch.setattr(control_module, "ThreadingHTTPServer", Server)
    mux = ActionMux(enabled=True)
    control = control_module.ActionMuxControl(mux, session_id="exact", require_session=True)
    control.start()
    try:
        for supplied in (None, "wrong", 42, "exact"):
            command = dict(op="source", group="base", source="HUMAN", session=supplied)
            body = json.dumps(command).encode()
            handler = object.__new__(handlers[0])
            handler.path = "/command"
            handler.headers = {"Content-Length": str(len(body))}
            handler.rfile = io.BytesIO(body)
            handler.wfile = io.BytesIO()
            statuses = []
            handler.send_response = statuses.append
            handler.send_header = lambda *args: None
            handler.end_headers = lambda: None
            before = mux.status()
            handler.do_POST()
            assert statuses == [200 if supplied == "exact" else 400]
            if supplied != "exact":
                assert mux.status() == before
        assert mux.status()["sources"]["base"] == "HUMAN"
    finally:
        control.close()
