"""Read-only guide to existing execution families; never constructs a job."""
from __future__ import annotations

_CATALOG_QUERY = {
    "tool": "get_experiments",
    "arguments": {"view": "options", "kind": "benchmark", "field": "execution_catalog"},
}


def _control(family: str, **parameters: str) -> dict:
    return {"tool": "control_job",
            "arguments": {"kind": family, "operation": "start", "preview": True,
                          "parameters": parameters}}


def _families() -> dict:
    return {
        "evaluation": {
            "purpose": "Evaluate an existing policy: official full task, or registered stage selection.",
            "route": _control("evaluation"),
            "runtime": "Existing registered evaluation manager and native worker",
            "sources": ["workbench/jobs/evaluation_registration.py",
                        "workbench/jobs/evaluation_pipeline.py",
                        "benchmarks/b1k2026/evaluation/workbench.py",
                        "benchmarks/b1k2026/evaluation/stage_runner.py"],
            "formal_denominator": "validated_evaluation_only",
            "profiles": {
                "full": "Use the exact official task protocol without stage_selection.",
                "stage": "Set registered stage_selection; keep stage results separate from full task.",
            },
        },
        "native_benchmark": {
            "purpose": "Restore/certify a native scene or run a registered native diagnostic.",
            "route": _control("benchmark", kind="b1k2026_stage_restore"),
            "runtime": "Registered BenchmarkManager / native benchmark worker",
            "sources": ["workbench/jobs/registered_benchmarks.py",
                        "workbench/jobs/benchmarks.py",
                        "workbench/jobs/benchmark_worker.py",
                        "benchmarks/b1k2026/simulation/restore_workbench.py",
                        "benchmarks/b1k2026/simulation/native_runner.py",
                        "workbench/mcp/job_control.py"],
            "formal_denominator": "never",
            "mode_source": "workbench.mcp.job_control.RESTORE_MODES",
            "when_busy": {
                "route": _control("benchmark", operation="queue_when_available"),
                "request_field": "request",
                "supported": ["task40_load_readback_v1 / mass_only / allow_a3_concurrency"],
                "status": {"tool": "get_experiments",
                           "arguments": {"kind": "benchmark", "view": "options",
                                         "field": "native_resource_queue"}},
                "semantics": "Queue only the exact verified request; no inference about an unknown launch.",
            },
        },
        "offline_benchmark": {
            "purpose": "Reuse registered data/label and frozen-observation policy diagnostics without a simulator.",
            "route": _control("benchmark", kind="b1k2026_offline_diagnostic"),
            "runtime": "Registered BenchmarkManager / mode-specific offline worker",
            "sources": ["workbench/jobs/registered_benchmarks.py",
                        "workbench/jobs/benchmark_worker.py",
                        "benchmarks/b1k2026/diagnostics/offline_workbench.py"],
            "formal_denominator": "never",
            "mode_source": "benchmarks.b1k2026.diagnostics.offline_workbench.MODES",
        },
        "isolated_test": {
            "purpose": "Run an isolated test pinned to exact source: test files, committed script or registered recipe.",
            "route": _control("benchmark", operation="isolated_test"),
            "compatibility_route": {
                "tool": "engineering_action",
                "arguments": {"action": "test", "suite": "isolated", "preview": True},
            },
            "recipes_route": {
                "tool": "engineering_action",
                "arguments": {"action": "receipt", "diagnostic_id": "list"},
            },
            "runtime": "Existing engineering test runner; select a registered runtime profile",
            "sources": ["workbench/mcp/server.py", "workbench/mcp/engineering_worker.py"],
            "formal_denominator": "never",
            "profiles": {
                "test_files": "Use the accepted test file list.",
                "script": "Use a committed tests/engineering script with bounded arguments.",
                "diagnostic_id": "Use an existing registered recipe ID.",
            },
        },
        "historical": {
            "purpose": "Read original evidence by exact job ID, never start or relabel an old job.",
            "route": {"tool": "get_results", "arguments": {"view": "artifact"}},
            "runtime": "Read-only result/artifact lookup",
            "sources": ["workbench/mcp/operations.py", "workbench/mcp/job_control.py"],
            "formal_denominator": "original_record_only",
            "profiles": {
                "evaluation": "Native evaluation artifacts and episode diagnostics.",
                "benchmark": "Archived benchmark receipt; legacy action diagnostic is not MCP-startable.",
                "training": "Original registered training artifacts, not a new training run.",
            },
        },
    }


def reuse_route(kind: str, mode: str | None = None) -> dict:
    """Find the existing route; its input validation and admission remain authoritative."""
    families = _families()
    if not isinstance(kind, str) or kind not in families:
        raise ValueError("unknown execution family")
    row = families[kind]
    arguments = row["route"]["arguments"]
    if kind in {"native_benchmark", "offline_benchmark"}:
        parameters = arguments["parameters"]
        if kind == "native_benchmark":
            from workbench.mcp.job_control import RESTORE_MODES as modes
        else:
            from benchmarks.b1k2026.diagnostics.offline_workbench import MODES as modes
        row["modes"] = sorted(modes)
        if mode is not None:
            if not isinstance(mode, str) or mode not in modes:
                raise ValueError("unknown registered diagnostic mode")
            parameters["mode"] = mode
    elif mode is not None:
        if not isinstance(mode, str) or mode not in row["profiles"]:
            raise ValueError("unknown execution profile")
        if kind == "historical":
            arguments["kind"] = mode
    if mode is not None:
        row["profile"] = mode
    return {"id": kind, **row}


def execution_catalog() -> dict:
    """Return JSON data, not a readiness, success or dispatch receipt."""
    return {
        "schema": "execution-catalog-v1",
        "query": {"tool": _CATALOG_QUERY["tool"], "arguments": dict(_CATALOG_QUERY["arguments"])},
        "families": [reuse_route(kind) for kind in _families()],
        "reuse_policy": {
            "order": ["reuse_exact", "extend_existing_adapter", "propose_new_adapter_if_no_fit"],
            "compare": ["intent", "protocol", "input_identity", "runtime", "output_contract"],
            "automatic_deletion": False,
        },
    }
