"""CPU contract regression; no GPUs, simulator, CloudCLI or actual data."""
import unittest
from unittest.mock import patch

from benchmarks.b1k2026.diagnostics.offline_workbench import KIND, validate_request


class OfflineDiagnosticContractTest(unittest.TestCase):
    def base(self):
        return dict(kind=KIND, mode="expert_labels", gpu=0, dataset_id="task40_native",
                    split="validation", episode=8180, start=1377, count=100)

    def model(self):
        return dict(self.base(), mode="offline_policy",
                    run_id="b1k2026__v0__v00__train009", step=20000,
                    checkpoint_sha256="a"*64)

    def test_label_audit_has_no_model_or_free_paths(self):
        self.assertEqual(validate_request(self.base())["joint"], 6)
        for bad in (dict(self.base(), path="/tmp/any"),
                    dict(self.base(), run_id="arbitrary"), dict(self.base(), count=201),
                    dict(self.base(), dataset_id="../etc"), dict(self.base(), gpu=True),
                    dict(self.base(), split="test")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_request(bad)

    def test_model_identity_and_budget(self):
        self.assertEqual(validate_request(self.model())["repeats"], 1)
        for bad in (dict(self.model(), run_id="../../x"),
                    dict(self.model(), checkpoint_sha256="bad"),
                    dict(self.model(), repeats=5),
                    dict(self.model(), perturb_deg=5)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_request(bad)

    def test_perturbation_limits(self):
        r = dict(self.model(), mode="state_perturbation", perturb_deg=-5)
        self.assertEqual(validate_request(r)["perturb_deg"], -5)
        for bad in (dict(r, perturb_deg=0), dict(r, perturb_deg=float("nan")),
                    dict(r, perturb_deg=11), dict(r, repeats=3)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_request(bad)

    def test_mcp_routes_use_same_validator(self):
        from workbench.mcp.job_control import _benchmark_config, BENCHMARK_KINDS, _preview_digest
        self.assertIn(KIND, BENCHMARK_KINDS)
        request = dict(self.base(), benchmark="b1k2026", device="local")
        self.assertEqual(_benchmark_config(request), validate_request(self.base()))
        receipt = {"stages": [{"name": "audit", "spec": {"source_sha256": "x",
                                    "dataset_manifest_sha256": "a"}}]}
        first = _preview_digest("benchmark", request, receipt)
        receipt["stages"][0]["spec"]["dataset_manifest_sha256"] = "b"
        self.assertNotEqual(first, _preview_digest("benchmark", request, receipt))

    def test_manager_dispatch(self):
        from workbench.jobs.benchmarks import BenchmarkManager
        manager = BenchmarkManager("/tmp")
        with patch("benchmarks.b1k2026.diagnostics.offline_workbench.prepare",
                   return_value={"ready": True}) as prepare:
            self.assertEqual(manager.prepare(self.base()), {"ready": True})
            prepare.assert_called_once_with(manager, self.base())

    def test_numeric_metrics_when_numpy_available(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("native numpy environment required")
        from benchmarks.b1k2026.offline_policy_diagnostic import self_test
        self_test()

    def test_grouped_failure_anchor_contract(self):
        request = dict(kind=KIND, mode="grouped_failure_anchor", gpu=0, notes="cpu contract",
                       run_id="b1k2026__v0__v02__train001", step=10000,
                       checkpoint_sha256="a" * 64, evaluation_job_id="eaf029ce67bd",
                       episode_key="native:env01-ep8180-f1377-f1840-r001-a01",
                       observation_tick=0, observation_request_sha256="b" * 64)
        self.assertEqual(validate_request(request)["mode"], "grouped_failure_anchor")
        for bad in (dict(request, gpu=2), dict(request, episode_key="/tmp/x"),
                    dict(request, observation_tick=-1), dict(request, observation_request_sha256="bad"),
                    dict(request, run_id="../../checkpoint")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_request(bad)


if __name__ == "__main__":
    unittest.main()
