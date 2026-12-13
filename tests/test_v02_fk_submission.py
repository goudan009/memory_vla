import unittest
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from benchmarks.b1k2026.training.v02_fk_submission import (
    certify_qnext_statistics,
    verify_saved_qnext_processor,
)


class QNextCertificationTests(unittest.TestCase):
    def test_certified_reference_is_used_and_recorded(self):
        saved = {"new_embodiment": {"relative_action": {}}}
        reference = {"new_embodiment": {"relative_action": {"train": True}}}
        receipt = {
            "manifest_sha256": "manifest-sha",
            "effective_bounds_sha256": "bounds-sha",
        }
        with (
            patch(
                "benchmarks.b1k2026.data.realized_a100.accepted",
                return_value=receipt,
            ),
            patch(
                "benchmarks.b1k2026.data.realized_a100.reference_statistics",
                return_value=reference,
            ),
            patch(
                "benchmarks.b1k2026.relative_quantile.verify_effective",
                return_value="bounds-sha",
            ) as verify,
        ):
            result = certify_qnext_statistics("manifest-sha", saved)

        verify.assert_called_once_with(saved, reference)
        self.assertEqual(
            result,
            {
                "mode": "relative_quantile_v1",
                "effective_bounds_sha256": "bounds-sha",
                "dataset_version": "task40-realized-qnext-v001",
            },
        )

    def test_manifest_mismatch_fails_before_statistics_are_accepted(self):
        receipt = {
            "manifest_sha256": "expected-manifest",
            "effective_bounds_sha256": "expected-bounds",
        }
        with (
            patch(
                "benchmarks.b1k2026.data.realized_a100.accepted",
                return_value=receipt,
            ),
            patch(
                "benchmarks.b1k2026.relative_quantile.verify_effective",
            ) as verify,
        ):
            with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                certify_qnext_statistics("different-manifest", {})
        verify.assert_not_called()

    def test_saved_bound_mismatch_is_never_silently_skipped(self):
        receipt = {
            "manifest_sha256": "manifest-sha",
            "effective_bounds_sha256": "expected-bounds",
        }
        with (
            patch(
                "benchmarks.b1k2026.data.realized_a100.accepted",
                return_value=receipt,
            ),
            patch(
                "benchmarks.b1k2026.data.realized_a100.reference_statistics",
                return_value={},
            ),
            patch(
                "benchmarks.b1k2026.relative_quantile.verify_effective",
                side_effect=ValueError(
                    "saved relative quantile bounds differ from train-only reference"
                ),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "saved relative quantile"):
                certify_qnext_statistics("manifest-sha", {})

    def test_saved_processor_flags_and_group_representations_are_verified(self):
        keys = ["base", "torso", "left_arm", "left_gripper",
                "right_arm", "right_gripper"]
        reps = ["ABSOLUTE", "RELATIVE", "RELATIVE", "ABSOLUTE",
                "RELATIVE", "ABSOLUTE"]
        config = {"processor_kwargs": {
            "use_relative_action": True,
            "use_percentiles": True,
            "clip_outliers": True,
            "modality_configs": {"new_embodiment": {"action": {
                "modality_keys": keys,
                "action_configs": [{"rep": rep} for rep in reps],
            }}},
        }}
        result = verify_saved_qnext_processor(config)
        self.assertEqual(result["representations"]["right_arm"], "RELATIVE")
        changed = {
            **config,
            "processor_kwargs": {
                **config["processor_kwargs"],
                "use_percentiles": False,
            },
        }
        with self.assertRaisesRegex(ValueError, "normalization flags"):
            verify_saved_qnext_processor(changed)

    def test_qnext_actual_processor_is_not_skipped_by_runtime_gate(self):
        from types import SimpleNamespace
        import torch
        from benchmarks.b1k2026 import v02_fk_runtime

        class Rep:
            def __init__(self, value):
                self.value = value

        action_configs = [
            SimpleNamespace(rep=Rep("absolute")),
            SimpleNamespace(rep=Rep("relative")),
            SimpleNamespace(rep=Rep("relative")),
            SimpleNamespace(rep=Rep("absolute")),
            SimpleNamespace(rep=Rep("relative")),
            SimpleNamespace(rep=Rep("absolute")),
        ]
        dimensions = {"base": 2, "torso": 4, "left_arm": 7, "right_arm": 7}
        decoder = SimpleNamespace(**{
            f"{key}_{bound}": torch.zeros(dim)
            for key, dim in dimensions.items()
            for bound in ("lo", "hi")
        })
        processor = SimpleNamespace(state_action_processor=SimpleNamespace(
            use_relative_action=True,
            use_percentiles=True,
            clip_outliers=True,
            modality_configs={"new_embodiment": {"action": SimpleNamespace(
                modality_keys=["base", "torso", "left_arm", "left_gripper",
                               "right_arm", "right_gripper"],
                action_configs=action_configs,
            )}},
            norm_params={"new_embodiment": {"action": {
                key: {"min": [0.0] * dim, "max": [0.0] * dim}
                for key, dim in dimensions.items()
            }}},
        ))
        with tempfile.TemporaryDirectory() as directory:
            spec = Path(directory) / "spec.json"
            spec.write_text('{"recipe":"generic_fk_realized_qnext_v1"}')
            with (
                patch.dict(os.environ, {v02_fk_runtime.ENV: str(spec)}),
                patch.object(v02_fk_runtime, "qnext_statistics", return_value={}),
                patch(
                    "benchmarks.b1k2026.r1pro_fk_action_decode.R1ProFKActionDecoder",
                    return_value=decoder,
                ),
            ):
                v02_fk_runtime.verify_actual_processor(processor)


if __name__ == "__main__":
    unittest.main()
