"""Issue #114: no GPU/simulator; exercise the post-TE mux, safety and send boundary."""
import asyncio
import json
import sys
import types
import unittest

import numpy as np

from benchmarks.b1k2026.inference.action_mux import ActionMux
from benchmarks.b1k2026.inference.action_safety import clamp_position_targets
from benchmarks.b1k2026.inference.server import (
    _ActionMuxDispatchTracker, _DispatchWebSocket, validate_action_mux_settings,
)
from benchmarks.b1k2026.inference.workbench import normalize_action_mux_config


class _Transport:
    fail = False

    def __init__(self):
        self.messages = []
        self.sent = None

    async def send(self, message):
        if self.fail:
            raise OSError("not sent")
        self.sent = json.loads(message)
        receipt = self.sent.get("action_mux")
        if receipt is not None:
            self.messages.extend([
                json.dumps({"action_mux_applied": {
                    "connection_id": receipt["connection_id"], "tick": receipt["tick"]}}),
                json.dumps({"next_observation": True}),
            ])

    async def recv(self):
        return self.messages.pop(0)


class _Rig:
    def __init__(self, **kwargs):
        self.mux = ActionMux(enabled=True, **kwargs)
        self.tracker = _ActionMuxDispatchTracker(self.mux, "gripper-test")
        self.sock = _Transport()
        self.wire = _DispatchWebSocket(self.sock, self.tracker)

    def send(self, right, left=-1.0, fail=False, acknowledge=True):
        a = np.zeros((1, 23), dtype=np.float32)
        a[0, 3] = 9  # Force the real URDF gate to clip a separate channel.
        a[0, 14], a[0, 22] = left, right
        candidate = self.mux.step(a)
        final, _ = clamp_position_targets(candidate)
        assert final[0, 3] < 2
        self.tracker.set_pending(final, None)
        self.sock.fail = fail
        codec = types.ModuleType("gr00t.policy.websocket_b1k_server")
        codec.unpackb = json.loads
        codec.Packer = lambda: types.SimpleNamespace(pack=json.dumps)
        old_codec = sys.modules.get(codec.__name__)
        sys.modules[codec.__name__] = codec
        try:
            asyncio.run(self.wire.send(json.dumps({"action": final.tolist()})))
            if not fail and acknowledge:
                asyncio.run(self.wire.recv())
        finally:
            if old_codec is None:
                sys.modules.pop(codec.__name__, None)
            else:
                sys.modules[codec.__name__] = old_codec
        return self.tracker.committed

    def acknowledge_pending(self):
        codec = types.ModuleType("gr00t.policy.websocket_b1k_server")
        codec.unpackb = json.loads
        codec.Packer = lambda: types.SimpleNamespace(pack=json.dumps)
        old_codec = sys.modules.get(codec.__name__)
        sys.modules[codec.__name__] = codec
        try:
            return asyncio.run(self.wire.recv())
        finally:
            if old_codec is None:
                sys.modules.pop(codec.__name__, None)
            else:
                sys.modules[codec.__name__] = old_codec


class TestGripperOpenDebounce(unittest.TestCase):
    def test_legacy_identity_and_every_mode_accepts_explicit_opt_in(self):
        key = "gripper_open_confirm_ticks"
        for mode in ("all_model", "steady_waist", "rate_limited_unload"):
            base = dict(enabled=True, mode=mode)
            legacy = normalize_action_mux_config(base)
            self.assertEqual(normalize_action_mux_config(dict(base, thresholds={key: 0})), legacy)
            self.assertNotIn(key, legacy["thresholds"])
            self.assertEqual(normalize_action_mux_config(dict(base, thresholds={key: 3}))["thresholds"][key], 3)
        for bad in (True, False, 1, 4, -1, 2.0, "2", None):
            with self.assertRaises(ValueError):
                validate_action_mux_settings(thresholds={key: bad})
            with self.assertRaises(ValueError):
                ActionMux(enabled=True, **{key: bad})

    def test_zero_preserves_direct_native_shape_bits_and_metadata(self):
        for dtype in (np.float32, np.float64):
            for shape in ((23,), (1, 23)):
                mux = ActionMux(enabled=True, gripper_open_confirm_ticks=0)
                for g in (-1.0, 0.75, -0., -0.42, 1.0, -1.0):
                    a = np.linspace(-1, 1, 23, dtype=dtype).reshape(shape)
                    a.flat[22], a.flat[14] = g, -0.
                    raw = a.tobytes()
                    self.assertIs(mux.step(a), a)
                    self.assertEqual(a.tobytes(), raw)
                    self.assertNotIn("rule_detail", mux.commit_final(a))

    def test_n3_filters_one_two_and_releases_third_without_reversing_close(self):
        rig = _Rig(gripper_open_confirm_ticks=3)
        seq = [-0.625, .25, -.75, .25, .5, -.75, .125, .25, .75, .875, -1]
        expected = [-.625, -.625, -.75, -.75, -.75, -.75, -.75, -.75, .75, .875, -1]
        rows = [rig.send(v) for v in seq]
        self.assertEqual([r["a_final"][22] for r in rows], expected)
        self.assertEqual([r["a_vla"][22] for r in rows], seq)
        self.assertEqual(rows[7]["rule_detail"]["gripper_open_debounce"]["pending_open"], {"right_gripper": 2})
        self.assertEqual(rows[7]["source"]["right_gripper"], "CODE")
        self.assertEqual(rows[8]["source"]["right_gripper"], "MODEL")

    def test_hands_independent_n2_and_already_open_bootstrap(self):
        rig = _Rig(gripper_open_confirm_ticks=2)
        observed = [rig.send(r, l)["a_final"] for r,l in
                    [(1,-1), (-1,.5), (.5,.75), (-.25,.875), (.25,-.875), (.75,.75)]]
        self.assertEqual([(a[22], a[14]) for a in observed],
                         [(1,-1),(-1,-1),(-1,.75),(-.25,.875),(-.25,-.875),(.75,-.875)])

    def test_failed_candidate_and_failed_release_do_not_consume_dispatch_credit(self):
        rig = _Rig(gripper_open_confirm_ticks=3)
        rig.send(-1)
        with self.assertRaises(OSError):
            rig.send(1, fail=True)
        self.assertEqual(rig.mux.status()["tick"], 1)
        self.assertEqual(rig.send(1)["a_final"][22], -1)
        self.assertEqual(rig.send(1)["a_final"][22], -1)
        with self.assertRaises(OSError):
            rig.send(1, fail=True)
        self.assertEqual(rig.mux.status()["last_final"]["right_gripper"], [-1])
        self.assertEqual(rig.send(.5)["a_final"][22], .5)

    def test_open_streak_waits_for_application_ack_and_missing_ack_fails_closed(self):
        rig = _Rig(gripper_open_confirm_ticks=3)
        rig.send(-1)
        rig.send(1, acknowledge=False)
        self.assertEqual(rig.mux.status()["tick"], 1)
        self.assertEqual(rig.mux.status()["last_final"]["right_gripper"], [-1])
        with self.assertRaises(ValueError):
            asyncio.run(rig.wire.send(json.dumps({"action": []})))
        self.assertEqual(rig.mux.status()["tick"], 1)
        rig.acknowledge_pending()
        self.assertEqual(rig.mux.status()["tick"], 2)
        self.assertEqual(rig.mux.status()["last_final"]["right_gripper"], [-1])
        self.assertEqual(rig.send(1)["a_final"][22], -1)
        self.assertEqual(rig.send(1)["a_final"][22], 1)

    def test_handoff_reanchor_pause_and_episode_do_not_reuse_pending_confirmation(self):
        for interrupt in ("human", "code", "reanchor", "pause"):
            with self.subTest(interrupt=interrupt):
                rig = _Rig(gripper_open_confirm_ticks=3)
                rig.send(-1); rig.send(1); rig.send(1)
                m = rig.mux
                if interrupt in ("human", "code"):
                    m.set_source("right_gripper", interrupt.upper())
                    if interrupt == "human":
                        m.submit("right_gripper", [1])
                        row = rig.send(1)
                        self.assertEqual(row["source"]["right_gripper"], "HUMAN")
                        self.assertNotIn("rule_detail", row)
                        self.assertAlmostEqual(row["a_final"][22], -.9)
                    m.return_all()
                elif interrupt == "reanchor":
                    m.reanchor()
                else:
                    m.set_paused(True); m.set_paused(False)
                held = rig.send(1)
                self.assertLessEqual(held["a_final"][22], 0)
                self.assertEqual(held["rule_detail"]["gripper_open_debounce"]["pending_open"]["right_gripper"], 1)
                # Even after confirming, return-to-MODEL may not jump across its slew bound.
                second, third = rig.send(1), rig.send(1)
                if interrupt in ("human", "code", "pause"):
                    self.assertLessEqual(third["a_final"][22]-second["a_final"][22], .100001)
                m.reset(preserve_sequence=True)
                self.assertEqual(rig.send(1)["a_final"][22], 1)

    def test_real_eval040_scene301_observed_post_te_window(self):
        # Issue #105, scene301 tick663 +/- window. Commands are exact in 1/1024 units.
        raw = [-976,-988,-1004,-1004,-992,1024,-1024,-1020,-1024,-992,-1012,-968,-984,-996,-984,-988,-972,-1008,-1008,-1020,-976]
        rig = _Rig(gripper_open_confirm_ticks=2)
        out = [rig.send(i/1024)["a_final"][22] for i in raw]
        self.assertEqual(out, [i/1024 for i in raw[:5]+[raw[4]]+raw[6:]])


if __name__ == "__main__":
    unittest.main()
