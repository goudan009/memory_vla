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
    control = control_module.ActionMuxControl(mux, session_id="cpu-session")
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

    def urlopen(request, timeout):
        command = json.loads(request.data)
        body = request.data
        handler = object.__new__(handlers[0])
        handler.path = "/command"
        handler.headers = {"Content-Length": str(len(body))}
        handler.rfile = io.BytesIO(body)
        handler.wfile = io.BytesIO()
        statuses = []
        handler.send_response = statuses.append
        handler.send_header = lambda *args: None
        handler.end_headers = lambda: None
        handler.do_POST()
        assert statuses == [200]
        assert command["session"] == "cpu-session"
        handler.wfile.seek(0)
        return handler.wfile

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    try:
        assert control_module.main(["http://127.0.0.1:9876", "--session", "cpu-session",
                                    "source", "left_arm", "HUMAN"]) == 0
        assert mux.status()["sources"]["left_arm"] == "HUMAN"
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
            await websocket.send(action.numpy().tobytes())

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
