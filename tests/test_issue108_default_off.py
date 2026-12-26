import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks.b1k2026.inference.action_mux import ActionMux
from benchmarks.b1k2026.inference.workbench import normalize_action_mux_config
from benchmarks.b1k2026.evaluation.runner import policy_command
from benchmarks.b1k2026.training.default_off_baselines import (
    SYMMETRIC_MODE,
    install_logit_normal,
    symmetric_statistics,
    validate_flow_time_schedule,
    validate_flow_time_version,
)
from benchmarks.b1k2026.training.v02_fk_submission import fk_runtime_spec


def _stats():
    return {"new_embodiment": {"relative_action": {
        name: {"q01": np.full((16, dim), -0.02).tolist(),
               "q99": np.full((16, dim), 0.04).tolist(),
               "min": np.full((16, dim), -0.02).tolist(),
               "max": np.full((16, dim), 0.04).tolist()}
        for name, dim in (("torso", 4), ("left_arm", 7), ("right_arm", 7))}}}


class TestIssue108DefaultOff(unittest.TestCase):
    def test_symmetric_bounds_zero_center_and_roundtrip_float32_float64(self):
        source = _stats()
        result = symmetric_statistics(source)
        self.assertEqual(result["new_embodiment"]["relative_action"]["torso"]["max"][0][0], 0.04)
        self.assertEqual(source["new_embodiment"]["relative_action"]["torso"]["min"][0][0], -0.02)
        for dtype in (np.float32, np.float64):
            magnitude = np.asarray(result["new_embodiment"]["relative_action"]["torso"]["max"], dtype=dtype)
            values = np.asarray([0.0, -0.01, 0.01], dtype=dtype)[:, None]
            encoded = values / magnitude[0, 0]
            decoded = encoded * magnitude[0, 0]
            self.assertEqual(float(encoded[0, 0]), 0.0)
            self.assertLessEqual(float(np.max(np.abs(decoded - values))), 1e-8 if dtype is np.float64 else 1e-7)
        self.assertEqual(SYMMETRIC_MODE, "symmetric_zero_quantile_v1")

    def test_logit_normal_is_explicit_and_default_is_unchanged(self):
        self.assertIsNone(validate_flow_time_schedule(None))
        schedule = validate_flow_time_schedule({"distribution": "logit_normal", "m": 1.5, "s": 1.0})

        class Head:
            def __init__(self):
                self.config = SimpleNamespace(noise_s=0.999)

            def sample_time(self, batch_size, device, dtype):
                return "native-beta"

        head = Head()
        self.assertEqual(head.sample_time(2, "cpu", None), "native-beta")
        install_logit_normal(Head, schedule)
        sample = head.sample_time(128, "cpu", __import__("torch").float32)
        self.assertEqual(tuple(sample.shape), (128,))
        self.assertTrue(bool(__import__("torch").isfinite(sample).all()))
        with self.assertRaises(ValueError):
            validate_flow_time_schedule({"distribution": "logit_normal", "m": 1.5, "s": 0})

    def test_logit_normal_can_pair_with_v02_fk_but_not_unrelated_versions(self):
        schedule = {"distribution": "logit_normal", "m": 1.5, "s": 1.0}
        self.assertEqual(validate_flow_time_version("V_0_2", schedule), schedule)
        self.assertEqual(validate_flow_time_version("V_0_0", schedule), schedule)
        with self.assertRaises(ValueError):
            validate_flow_time_version("V_0_3", schedule)

    def test_v02_fk_runtime_spec_freezes_the_requested_schedule(self):
        schedule = {"distribution": "logit_normal", "m": 1.5, "s": 1.0}
        plan = {"version": "V_0_2", "flow_time_schedule": schedule, "request": {
            "base_checkpoint": "/checkpoint", "whole_body_fk": {
                "geometry_reference": "/geometry.json", "target_ratio": 0.15},
            "flow_time_schedule": schedule}}
        with tempfile.TemporaryDirectory() as directory:
            spec = fk_runtime_spec(Path(directory) / "job", plan)
        self.assertEqual(spec["flow_time_schedule"], schedule)
        plan["flow_time_schedule"] = None
        with self.assertRaises(ValueError):
            fk_runtime_spec(Path("/tmp/job"), plan)

    def test_action_mux_guard_is_opt_in_bounded_and_transactional(self):
        action = np.zeros(23, dtype=np.float32)
        action[14] = -1.0
        mux = ActionMux(enabled=True)
        self.assertIs(mux.step(action), action)
        guard_cfg = normalize_action_mux_config({"enabled": True, "mode": "all_model",
            "gripper_release_guard": {"min_open_ticks": 2, "max_hold_ticks": 3}})
        mux = ActionMux(enabled=True, gripper_release_guard=guard_cfg["gripper_release_guard"])

        def sent(value):
            out = mux.step(value)
            mux.commit_final(out)
            return float(out[14])

        self.assertEqual(sent(action), -1.0)
        opened = action.copy(); opened[14] = 1.0
        self.assertEqual(sent(opened), 1.0)
        self.assertEqual(sent(action), 1.0)  # the next close is held for one successful tick
        self.assertEqual(sent(action), -1.0)  # and is released after the finite bound
        with self.assertRaises(ValueError):
            normalize_action_mux_config({"enabled": True, "mode": "all_model",
                "gripper_release_guard": {"min_open_ticks": 4, "max_hold_ticks": 2}})
        self.assertIsNone(normalize_action_mux_config(None))

    def test_action_mux_guard_is_frozen_into_the_policy_command(self):
        guard = {"min_open_ticks": 2, "max_hold_ticks": 3}
        settings = normalize_action_mux_config({"enabled": True, "mode": "all_model",
            "gripper_release_guard": guard})
        service = {"version": "V_0_0", "cwd": "/native", "argv": ["/python", "-u",
            "/native/scripts/b1k/serve_b1k.py", "--model-path", "/checkpoint"],
            "session_isolation": "connection-v1", "language": {
                "mode": "native_tasks", "text_prompt": "task prompt"},
            "checkpoint_sha256": "a" * 64,
            "action_mux": {"mode": settings["mode"], "thresholds": settings["thresholds"],
                "gripper_release_guard": guard, "output": "/tmp/action-mux"}}
        argv = policy_command(service)
        flag = "--action-mux-gripper-release-guard"
        self.assertEqual(json.loads(argv[argv.index(flag) + 1]), guard)


if __name__ == "__main__":
    unittest.main()
