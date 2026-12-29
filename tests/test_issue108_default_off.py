import unittest
import json
import tempfile
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks.b1k2026.inference.action_mux import ActionMux
from benchmarks.b1k2026.inference.workbench import normalize_action_mux_config
from benchmarks.b1k2026.evaluation.runner import policy_command
from benchmarks.b1k2026.training.default_off_baselines import (
    SYMMETRIC_MODE,
    install_logit_normal,
    install_symmetric_processor,
    flow_time_receipt,
    save_effective_config,
    symmetric_statistics,
    verify_symmetric_processor,
    symmetric_receipt,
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
        self.assertEqual(validate_flow_time_schedule({"distribution": "logit_normal"}),
                         {"distribution": "logit_normal", "m": 1.5, "s": 1.0})
        self.assertEqual(validate_flow_time_schedule({"distribution": "logit_normal", "s": 2}),
                         {"distribution": "logit_normal", "m": 1.5, "s": 2.0})
        self.assertEqual(validate_flow_time_schedule({"distribution": "logit_normal", "m": 0.5}),
                         {"distribution": "logit_normal", "m": 0.5, "s": 1.0})
        with self.assertRaises(ValueError):
            validate_flow_time_schedule({"distribution": "logit_normal", "noise_s": 1.0})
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
        with self.assertRaises(ValueError):
            validate_flow_time_schedule({"distribution": "logit_normal", "m": float("nan")})

    def test_real_n17_sampler_exact_seed_formula_and_saved_config(self):
        try:
            import torch
            from gr00t.configs.base_config import get_default_config
            from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
            from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
        except ImportError as exc:
            self.skipTest(f"fixed N1.7 runtime unavailable in this interpreter: {exc}")

        model_config = Gr00tN1d7Config()
        head = SimpleNamespace(
            config=model_config,
            beta_dist=torch.distributions.Beta(
                torch.tensor(model_config.noise_beta_alpha, dtype=torch.float32),
                torch.tensor(model_config.noise_beta_beta, dtype=torch.float32)))
        native = Gr00tN1d7ActionHead.sample_time
        torch.manual_seed(61208)
        native_beta = head.beta_dist.sample([9]).to("cpu", dtype=torch.float32)
        expected_native = (1 - native_beta) * model_config.noise_s
        torch.manual_seed(61208)
        actual_native = native(head, 9, "cpu", torch.float32)
        self.assertTrue(torch.equal(actual_native, expected_native))

        schedule = {"distribution": "logit_normal"}
        effective_schedule = validate_flow_time_schedule(schedule)
        try:
            install_logit_normal(Gr00tN1d7ActionHead, schedule)
            torch.manual_seed(61208)
            z = torch.randn((9,), device="cpu", dtype=torch.float32)
            expected = torch.sigmoid(effective_schedule["s"] * z - effective_schedule["m"])
            torch.manual_seed(61208)
            actual = Gr00tN1d7ActionHead.sample_time(head, 9, "cpu", torch.float32)
            self.assertTrue(torch.equal(actual, expected))
            self.assertFalse(torch.equal(actual, expected * model_config.noise_s))
            receipt = flow_time_receipt(schedule)
            self.assertEqual(receipt, {
                **effective_schedule, "formula": "sigmoid(s*z-m)", "noise_s_applied": False})

            config = get_default_config()
            config.training.flow_time_schedule = effective_schedule
            with tempfile.TemporaryDirectory() as directory:
                snapshot = Path(directory) / "effective_config.yaml"
                self.assertEqual(save_effective_config(config, snapshot, schedule), receipt)
                text = snapshot.read_text()
                self.assertIn("flow_time_schedule", text)
                self.assertIn("distribution: logit_normal", text)
                self.assertIn("m: 1.5", text)
                self.assertIn("s: 1.0", text)
                self.assertIn("noise_s_applied: false", text)
        finally:
            Gr00tN1d7ActionHead.sample_time = native

    def test_real_qnext_statistics_train_processor_and_checkpoint_reload(self):
        try:
            from gr00t.data.state_action.state_action_processor import StateActionProcessor
            from gr00t.data.utils import to_json_serializable
            from gr00t.eval.eval_b1k_wrapper import load_modality_config
            from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
        except ImportError as exc:
            self.skipTest(f"fixed N1.7 processor unavailable in this interpreter: {exc}")

        from benchmarks.b1k2026.data.realized_a100 import DESTINATION, reference_statistics
        from benchmarks.b1k2026.relative_quantile import TAG
        from benchmarks.b1k2026.training.quantile_baseline import QNEXT_RECIPE
        from benchmarks.b1k2026.training.worker import symmetric_publication_receipt, publish_checkpoint_files

        reference_path = DESTINATION / "train/meta/relative_stats.json"
        self.assertEqual(hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                         "703be74a580554e91b90148475d7679e4b0977954805c420da7684e29e519fb6")
        upstream = Path("/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9")
        if not upstream.is_dir():
            self.skipTest("fixed N1.7 source checkout unavailable")
        load_modality_config(str(upstream / "examples/b1k/r1pro.py"))
        reference = reference_statistics()

        original_set_statistics = StateActionProcessor.set_statistics
        try:
            install_symmetric_processor()
            actual = StateActionProcessor(
                {TAG: MODALITY_CONFIGS[TAG]}, reference,
                use_percentiles=True, clip_outliers=True, use_relative_action=True)
            training_receipt = verify_symmetric_processor(
                SimpleNamespace(state_action_processor=actual), reference)
            self.assertTrue(training_receipt["processor_verified"])
            self.assertEqual(training_receipt["action_dimensions"], {
                "base": 3, "torso": 4, "left_arm": 7,
                "left_gripper": 1, "right_arm": 7, "right_gripper": 1})
            self.assertEqual(training_receipt["action_representation"]["left_arm"], "relative")
            self.assertEqual(training_receipt["action_representation"]["left_gripper"], "absolute")
            for dtype, atol in ((np.float32, 1e-7), (np.float64, 1e-15)):
                shapes = training_receipt["action_dimensions"]
                state = {k: np.zeros((1, d), dtype=dtype) for k, d in shapes.items()}
                for fraction in (0.0, 0.37):
                    raw = {k: np.broadcast_to(np.asarray((v["min"] + v["max"]) * 0.5,
                                                         dtype=dtype), (16, shapes[k])).copy()
                           for k, v in actual.norm_params[TAG]["action"].items()}
                    for group in ("torso", "left_arm", "right_arm"):
                        raw[group] = np.asarray(actual.norm_params[TAG]["action"][group]["max"]
                                                * fraction, dtype=dtype)
                    encoded = actual.apply_action(raw, TAG, state)
                    decoded = actual.unapply_action(encoded, TAG, state)
                    for group in ("torso", "left_arm", "right_arm"):
                        if fraction == 0:
                            np.testing.assert_array_equal(encoded[group], 0)
                        np.testing.assert_allclose(decoded[group], raw[group], atol=atol, rtol=0)

            with tempfile.TemporaryDirectory() as directory:
                job = Path(directory)
                checkpoint = job / 'native' / 'checkpoint-1'
                checkpoint.mkdir(parents=True)
                (job / 'symmetric_zero_quantile_processor.json').write_text(json.dumps(training_receipt))
                (checkpoint / "statistics.json").write_text(json.dumps(actual.statistics))
                processor_kwargs = {
                    "modality_configs": to_json_serializable({TAG: MODALITY_CONFIGS[TAG]}),
                    "use_percentiles": True,
                    "clip_outliers": True,
                    "apply_sincos_state_encoding": False,
                    "use_relative_action": True,
                }
                (checkpoint / "processor_config.json").write_text(json.dumps({
                    "processor_class": "Gr00tN1d7Processor",
                    "processor_kwargs": processor_kwargs}))
                StateActionProcessor.set_statistics = original_set_statistics
                request = {"symmetric_zero_quantile": True, "paired_baseline": QNEXT_RECIPE}
                frozen = symmetric_receipt(reference_path, reference)
                # Only the A100-only acceptance availability is mocked. The
                # worker uses the real qnext loader, stats and native reload.
                with patch('benchmarks.b1k2026.data.realized_a100.accepted') as accept:
                    receipt = symmetric_publication_receipt(job, checkpoint, request, frozen)
                    accept.assert_called_once_with()
                    with self.assertRaisesRegex(ValueError, 'changed between train and publication'):
                        symmetric_publication_receipt(job, checkpoint, request,
                                                      dict(frozen, effective_bounds_sha256='wrong'))
                identity = dict(optimizer_step=1, checkpoint_sha256='fixture',
                                symmetric_zero_quantile=receipt)
                canonical = publish_checkpoint_files(job, checkpoint, identity, dict(identity))
                published = json.loads((canonical / 'b1k2026_training.json').read_text())
                self.assertEqual(published['symmetric_zero_quantile']['processor'], training_receipt)
        finally:
            StateActionProcessor.set_statistics = original_set_statistics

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

    def test_gripper_guard_uses_model_intent_and_cancels_on_takeover_or_pause(self):
        guard = {"min_open_ticks": 2, "max_hold_ticks": 3}
        mux = ActionMux(enabled=True, gripper_release_guard=guard)

        def send(action):
            output = mux.step(action)
            receipt = mux.dispatch_receipt(output)
            mux.commit_final(output)
            return output, receipt

        action = np.zeros(23, dtype=np.float32)
        action[14] = -1.0
        send(action)
        opened = action.copy()
        opened[14] = 1.0
        output, receipt = send(opened)
        self.assertLessEqual(float(output[14]), 1.0)
        self.assertEqual(receipt["gripper_release_guard"]["left_gripper"]["event"],
                         "model_closed_to_open")

        output, receipt = send(action)
        self.assertGreater(float(output[14]), 0.0)
        self.assertEqual(receipt["gripper_release_guard"]["left_gripper"]["event"],
                         "hold_model_close_after_open")

        # Human closure owns the target immediately; the previous MODEL hold
        # must not override the transition command.
        mux.submit("left_gripper", [-1.0])
        output = mux.step(action)
        receipt = mux.dispatch_receipt(output)
        self.assertNotIn("gripper_release_guard", receipt)
        self.assertLess(float(output[14]), 1.0)
        mux.commit_final(output)
        self.assertEqual(mux._release_hold["left_gripper"], (0, 0.0))

        mux.reset()
        send(action)
        send(opened)
        send(action)
        mux.set_paused(True)
        output = mux.step(action)
        receipt = mux.dispatch_receipt(output)
        self.assertNotIn("gripper_release_guard", receipt)
        mux.commit_final(output)
        self.assertEqual(mux._release_hold["left_gripper"], (0, 0.0))

    def test_guard_output_passes_authoritative_serving_safety_gate(self):
        import torch
        from benchmarks.b1k2026.inference.action_safety import POSITION_LIMITS, install_action_safety_gate
        from benchmarks.b1k2026.inference.server import (
            _ActionMuxDispatchTracker, _install_action_mux, _track_final_dispatch)

        mux = ActionMux(enabled=True, gripper_release_guard={"min_open_ticks": 2, "max_hold_ticks": 3})
        tracker = _ActionMuxDispatchTracker(mux)
        action = torch.zeros(23, dtype=torch.float64)
        wrapper = SimpleNamespace(act=lambda _: action.clone(), reset=lambda: None,
                                  robot_obs={"name": "r1"})
        _install_action_mux(wrapper, mux, tracker)
        install_action_safety_gate(wrapper)
        _track_final_dispatch(wrapper, tracker)
        for value in (-1.0, 1.0, -1.0):
            action[14] = value
            action[3] = 100.0
            output = wrapper.act({"action_mux_per_step": True})
            self.assertEqual(float(output[3]), POSITION_LIMITS[0][1])
            tracked, state, _ = tracker.pop_pending()
            self.assertEqual(tracked[3], POSITION_LIMITS[0][1])
            row = mux.commit_final(tracked, state)
        self.assertEqual(row['a_vla'][14], -1.0)
        self.assertEqual(row['a_final'][14], 1.0)
        self.assertEqual(row['gripper_release_guard']['left_gripper']['event'], 'hold_model_close_after_open')

    def test_formal_eval_rejects_guard_without_explicit_engineering_identity(self):
        from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin

        with self.assertRaisesRegex(ValueError, 'requires engineering_only=true'):
            B1K2026EvaluationMixin()._v12_prepare({"action_mux": {
                "enabled": True, "mode": "all_model",
                "gripper_release_guard": {"min_open_ticks": 2, "max_hold_ticks": 3}}})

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
