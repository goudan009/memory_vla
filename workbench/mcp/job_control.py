"""Bounded native B1K-2026 job control; no CloudCLI or shell execution."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import PurePosixPath
from typing import Any

import httpx

try:
    from .workbench_client import (
        WorkbenchClient, WorkbenchError, _job_id, _jobs_from_payload,
        _normalise_training_job, _normalise_inference_job,
        _normalise_evaluation_job, _normalise_result,
    )
except ImportError:
    from workbench_client import (
        WorkbenchClient, WorkbenchError, _job_id, _jobs_from_payload,
        _normalise_training_job, _normalise_inference_job,
        _normalise_evaluation_job, _normalise_result,
    )

ROUTES = {"training": "/api/training", "inference": "/api/inference",
          "evaluation": "/api/launch"}
DEVICES = {"training": "a100", "inference": "a100", "evaluation": "local"}
ALLOWED = {
    "training": set("""version run_id initiator notes engineering_only
        base_checkpoint base_sha256 data_manifest finetune gpu_index seed
        gradient_checkpointing minimum_free_mib pause_after_steps benchmark
        gpus microbatch effective_batch video_backend decode_only_used_frames
        training preflight_only accept_preflight formal_training_number
        stop_after_steps supersedes_run enqueue depends_on observation_stride
        sampling_phase data_preparation_workers data_prefetch_shards
        video_decode_threads stage_selection gpu_sharing_group performance_only
        sampling_mode kinematic_geometry geometry_acceptance checkpoint_steps
        calibration_decision paired_baseline whole_body_fk agent_plan device
        action_representation auto_resume_preflight""".split()),
    "inference": set("""checkpoint gpu_index port source_dir python_path task
        language_mode spatial_diagnostics residual_diagnostic behavior_seed
        visual_grounding benchmark device""".split()),
    "evaluation": set("""version protocol task instance rollouts seed gpu_index
        policy_host policy_port run_tag notes record_video wait_for_gpu attempt
        language_mode model_role checkpoint checkpoint_sha256 engineering_only
        benchmark use_existing_policy policy_endpoints instances environment_gpus
        video_steps_per_render engineering_smoke engineering_id
        diagnostic_capture stage_selection device""".split()),
}
BENCHMARK = "b1k2026"
PROJECT = PurePosixPath("/nvme3/projects/memory_vla")
MAX_BODY = 8192


def _fail(message: str, code: str = "invalid_job_request") -> WorkbenchError:
    return WorkbenchError(code, message)


def _kind(kind: str) -> str:
    if kind not in ROUTES:
        raise _fail("kind must be training, inference or evaluation")
    return kind


def _json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _request_config(kind: str, request: dict[str, Any]) -> dict[str, Any]:
    kind = _kind(kind)
    if not isinstance(request, dict) or set(request) - ALLOWED[kind]:
        raise _fail("unsupported native job fields")
    config = dict(request)
    if config.get("benchmark", BENCHMARK) != BENCHMARK:
        raise _fail("only native b1k2026 is supported")
    if config.get("device", DEVICES[kind]) != DEVICES[kind]:
        raise _fail("training/inference use a100; evaluation uses local")
    config.update(benchmark=BENCHMARK, device=DEVICES[kind])
    if kind == "training":
        if config.get("initiator", "agent") != "agent":
            raise _fail("MCP training must use the native agent plan binding")
        config["initiator"] = "agent"
        if (not isinstance(config.get("agent_plan"), dict)
                or set(config["agent_plan"]) != {"version", "node"}):
            raise _fail("training requires agent_plan {version,node}")
        if not re.fullmatch(r"b1k2026__v0__v(?:00|01|02)__train\d{3,}(?:__preflight\d{3,})?",
                            str(config.get("run_id", ""))):
            raise _fail("explicit canonical training run_id required")
        if not config.get("gpus") and type(config.get("gpu_index")) is not int:
            raise _fail("explicit training GPU selection required")
    if kind == "inference":
        if type(config.get("gpu_index")) is not int or type(config.get("port")) is not int:
            raise _fail("explicit inference GPU and port required")
    if kind == "evaluation":
        if config.get("protocol") != "b1k2026_websocket":
            raise _fail("native b1k2026_websocket protocol required")
        if config.get("use_existing_policy") is not True:
            raise _fail("start inference first; evaluate only an existing ready policy")
        if type(config.get("gpu_index")) is not int:
            raise _fail("explicit evaluation GPU required")
        if type(config.get("rollouts")) is not int or not 1 <= config["rollouts"] <= 100:
            raise _fail("explicit rollout budget between 1 and 100 required")
        if type(config.get("seed")) is not int:
            raise _fail("explicit evaluation seed required")
        if not isinstance(config.get("policy_host"), str) or type(config.get("policy_port")) is not int:
            raise _fail("explicit policy host and port required")
    if len(_json(config)) > MAX_BODY:
        raise _fail("native request exceeds 8192 bytes")
    return config


def _identity(kind: str, row: dict[str, Any]) -> str:
    if kind == "inference":
        pid, ticks = row.get("pid"), row.get("start_ticks")
        if type(pid) is int and pid > 0 and str(ticks).isdigit() and int(ticks) > 0:
            return f"{pid}:{ticks}"
        return "unknown"
    return _job_id(row)


def _evaluation_reference(row: dict[str, Any]) -> str:
    raw = row.get("output") or row.get("folder")
    if not isinstance(raw, str):
        raise _fail("evaluation has no recorded output")
    path = PurePosixPath(raw)
    if path.is_absolute():
        try:
            path = path.relative_to(PROJECT)
        except ValueError:
            raise _fail("evaluation output is outside the project") from None
    if ".." in path.parts or not re.fullmatch(
        r"Output/B1k2026/v0/v(?:00|01|02)/.+/eval/task\d{3}/eval\d+", str(path)
    ):
        raise _fail("evaluation is not a canonical native task output")
    return str(path)


def _checkpoint_hash(kind: str, value: dict[str, Any]) -> Any:
    if kind == "inference":
        spec = value.get("serve_spec") or {}
        return value.get("checkpoint_sha256") or spec.get("checkpoint_sha256")
    if kind == "evaluation":
        plan = value.get("plan") or {}
        return value.get("checkpoint_sha256") or plan.get("checkpoint_sha256")
    return None


def _preview_digest(kind: str, config: dict[str, Any], receipt: dict[str, Any]) -> str:
    native = receipt.get("plan") if isinstance(receipt.get("plan"), dict) else receipt
    identity = {"checkpoint_sha256": _checkpoint_hash(kind, receipt)}
    if kind == "training":
        for key in ("recipe_sha256", "data_manifest_sha256", "source_revision"):
            if native.get(key) is not None:
                identity[key] = native[key]
    return hashlib.sha256(_json({"kind": kind, "request": config,
                                "identity": identity})).hexdigest()


def _summary(kind: str, row: dict[str, Any]) -> dict[str, Any]:
    if kind == "training":
        result = _normalise_training_job(row, device=DEVICES[kind])
    elif kind == "inference":
        result = _normalise_inference_job(row, device=DEVICES[kind])
        result.update(pid=row.get("pid"), start_ticks=row.get("start_ticks"))
    else:
        result = _normalise_evaluation_job(row)
        result["metrics"] = _normalise_result(row)["metrics"]
    result["id"] = _identity(kind, row)
    if isinstance(row.get("log_tail"), str):
        result["log_tail"] = row["log_tail"][-12000:]
    for key in ("worker_alive", "error", "stop_after_step", "log"):
        if key in row:
            result[key] = row[key]
    return result


class JobControl:
    def __init__(self, workbench: WorkbenchClient) -> None:
        self.workbench = workbench

    async def _post(self, kind: str, action: str, config: dict[str, Any]) -> dict[str, Any]:
        # No caller-provided URL, route, shell command, or deletion operation.
        _kind(kind)
        valid = {"preview", "start", "pause" if kind == "evaluation" else "stop"}
        if action not in valid:
            raise _fail("unsupported job operation")
        body = _json(config)
        if len(body) > MAX_BODY:
            raise _fail("native request exceeds 8192 bytes")
        try:
            async with httpx.AsyncClient(base_url=self.workbench.base_url,
                    timeout=120.0, trust_env=False, follow_redirects=False) as client:
                response = await client.post(ROUTES[kind] + "/" + action,
                    content=body, headers={"Content-Type": "application/json"})
        except httpx.HTTPError as exc:
            raise _fail("Native response unavailable; inspect job inventory before retrying.",
                        "submission_unknown" if action != "preview" else "workbench_unreachable") from exc
        try:
            value = response.json()
        except ValueError as exc:
            raise _fail("Invalid native JSON; inspect job inventory before retrying.",
                        "submission_unknown" if action != "preview" else "invalid_response") from exc
        # Native Workbench mutations return 202 Accepted as well as 200 OK.
        # An accepted request is not proof that the worker is ready or stopped.
        accepted = (200,) if action == "preview" else (200, 202)
        if response.status_code in accepted:
            if not isinstance(value, dict) or not value or value.get("error") or value.get("ok") is False:
                message = value.get("error") if isinstance(value, dict) else None
                raise WorkbenchError(
                    "invalid_response" if action == "preview" else "submission_unknown",
                    str(message or "Invalid native acceptance receipt; inspect inventory before retrying.")[:2000],
                    status=response.status_code)
            return value
        message = value.get("error") if isinstance(value, dict) else None
        # Unexpected 2xx and 5xx may still follow a real mutation. Never auto-retry.
        uncertain = response.is_success or response.status_code >= 500
        code = "submission_unknown" if action != "preview" and uncertain else "native_rejected"
        raise WorkbenchError(code, str(message or f"Native HTTP {response.status_code}")[:2000],
                             status=response.status_code)

    async def _rows(self, kind: str) -> list[dict[str, Any]]:
        kind = _kind(kind)
        params = {"benchmark": BENCHMARK}
        if kind != "evaluation":
            params["device"] = DEVICES[kind]
        value = await self.workbench._request(ROUTES[kind] + "/jobs", params=params)
        if isinstance(value, dict) and (value.get("device_errors") or value.get("error")):
            raise _fail("Native inventory incomplete; no action taken", "inventory_unavailable")
        return _jobs_from_payload(value, kind)

    async def _find(self, kind: str, job_id: str) -> dict[str, Any]:
        if not job_id or job_id == "unknown":
            raise _fail("exact native job identity required")
        matches = [r for r in await self._rows(kind) if _identity(kind, r) == job_id]
        if len(matches) != 1:
            raise _fail("Job identity absent or ambiguous; refresh inventory", "job_not_unique")
        return matches[0]

    async def _check_policy(self, config: dict[str, Any]) -> None:
        endpoints = config.get("policy_endpoints") or [
            {"host": config["policy_host"], "port": config["policy_port"]}]
        if not isinstance(endpoints, list) or not endpoints or len(endpoints) > 4:
            raise _fail("one to four explicit existing policy endpoints required")
        rows = await self._rows("inference")
        for endpoint in endpoints:
            if not isinstance(endpoint, dict) or set(endpoint) != {"host", "port"}:
                raise _fail("each policy endpoint must contain host and port")
            matches = [r for r in rows if r.get("state") == "ready"
                       and r.get("host") == endpoint["host"] and r.get("port") == endpoint["port"]
                       and _identity("inference", r) != "unknown"]
            if len(matches) != 1:
                raise _fail("policy endpoint must match one ready native A100 service")
            expected = config.get("checkpoint_sha256")
            actual = _checkpoint_hash("inference", matches[0])
            if expected and actual != expected:
                raise _fail("ready policy checkpoint hash mismatch")

    async def preview(self, kind: str, request: dict[str, Any]) -> dict[str, Any]:
        config = _request_config(kind, request)
        if kind == "evaluation":
            await self._check_policy(config)
        receipt = await self._post(kind, "preview", config)
        return {"ok": True, "status": "preview", "kind": kind,
                "preview_sha256": _preview_digest(kind, config, receipt),
                "request": config, "native_preview": receipt}

    async def start(self, kind: str, request: dict[str, Any], preview_sha256: str) -> dict[str, Any]:
        config = _request_config(kind, request)
        # Re-run the authoritative native validator. No cached preview bypasses it.
        preview = await self.preview(kind, config)
        if preview["preview_sha256"] != preview_sha256:
            raise _fail("request or checkpoint changed; obtain a fresh preview", "preview_mismatch")
        receipt = await self._post(kind, "start", config)
        expected = _checkpoint_hash(kind, preview["native_preview"])
        actual = _checkpoint_hash(kind, receipt)
        if expected and actual and actual != expected:
            raise _fail("Native receipt identity changed; inspect inventory; do not retry",
                        "submission_unknown")
        return {"ok": True, "status": "submitted", "kind": kind,
                "job_id": _identity(kind, receipt), "native_receipt": receipt,
                "note": "Submission is not proof of running, first step or completion."}

    async def detail(self, kind: str, job_id: str) -> dict[str, Any]:
        row = await self._find(kind, job_id)
        result = _summary(kind, row)
        if kind == "training":
            run = row.get("run") or row.get("training_run_id") or job_id
            detail = await self.workbench._request("/api/training/detail",
                params={"benchmark": BENCHMARK, "device": DEVICES[kind], "run": run})
            if not isinstance(detail, dict):
                raise _fail("training detail is not an object", "invalid_response")
            for key in ("metrics", "losses", "checkpoints", "validation", "validations"):
                if isinstance(detail.get(key), list):
                    result[key] = detail[key][-100:]
            detail_job = detail.get("job") or {}
            if isinstance(detail_job, dict):
                for key in ("resume", "additional_training"):
                    if key in detail_job:
                        result[key] = detail_job[key]
            for key in ("epoch_progress", "checkpoint_index", "log_tail"):
                if key in detail:
                    result[key] = detail[key][-12000:] if isinstance(detail[key], str) else detail[key]
        elif kind == "evaluation":
            records = row.get("stage_records")
            if not isinstance(records, list):
                records = row.get("native_metrics")
            if isinstance(records, list):
                allowed = ("episode", "episode_id", "instance", "seed", "valid",
                           "success", "sequence_success", "termination_reason",
                           "physical_steps", "steps", "task_progress")
                result["episodes"] = [{k: r[k] for k in allowed if k in r}
                    for r in records[-100:] if isinstance(r, dict)]
        return {"ok": True, "status": "ok", "job": result}

    async def stop(self, kind: str, job_id: str) -> dict[str, Any]:
        row = await self._find(kind, job_id)
        config = {"benchmark": BENCHMARK, "device": DEVICES[kind]}
        state = str(row.get("state") or row.get("status"))
        if kind == "training":
            if state not in ("running", "starting") or row.get("worker_alive") is not True:
                raise _fail("only a live training job may be paused at the next checkpoint")
            config.update(run=row.get("run") or row.get("training_run_id") or job_id,
                          next_checkpoint=True)
        elif kind == "inference":
            if state not in ("ready", "loading"):
                raise _fail("only a live inference service may be stopped")
            for key in ("pid", "start_ticks", "port", "checkpoint"):
                if row.get(key) is None:
                    raise _fail("native process identity incomplete")
                config[key] = row[key]
        else:
            if state not in ("running", "starting"):
                raise _fail("only an active evaluation may be paused")
            config["run"] = _evaluation_reference(row)
        receipt = await self._post(kind, "pause" if kind == "evaluation" else "stop", config)
        return {"ok": True, "status": "stop_requested", "kind": kind,
                "job_id": job_id, "native_receipt": receipt,
                "note": "Verify terminal state before releasing resources."}
