from __future__ import annotations

import asyncio
import re
from collections import Counter
from datetime import datetime
from typing import Any, Iterable

import httpx
from workbench.episode_validity import (
    deduplicate_native_rows,
    episode_validity_summary,
)


ACTIVE_STATES = {
    "creating",
    "loading",
    "pending",
    "preparing",
    "queued",
    "ready",
    "running",
    "starting",
    "initializing",
    "launching",
    "submitted",
    "waiting",
    "waiting_for_gpus",
    "resuming",
    "pausing",
    "stopping",
}


class WorkbenchError(RuntimeError):
    def __init__(self, code: str, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status = status

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "source": "workbench",
            "code": self.code,
            "message": str(self),
        }
        if self.status is not None:
            payload["http_status"] = self.status
        return payload


def _text(value: Any, limit: int = 500) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if len(text) <= limit else f"{text[: limit - 3]}..."


def _timestamp(job: dict[str, Any]) -> str:
    for key in ("updated_at", "finished_at", "started_at", "created_at"):
        value = job.get(key)
        if value:
            return str(value)
    return ""


def _planned_episode_count(job: dict[str, Any], stage: dict[str, Any] | None = None) -> int | None:
    """Return only an explicit frozen/requested plan count, never observed progress."""
    stage = stage if isinstance(stage, dict) else {}
    for value in (
        stage.get("planned_units"),
        job.get("requested_episodes"),
        job.get("rollouts"),
        job.get("planned_episodes"),
    ):
        if type(value) is int and value >= 0:
            return value
    return None


def _evaluation_display_fields(
    job: dict[str, Any], metrics: dict[str, Any] | None,
) -> tuple[dict[str, Any], bool]:
    """Keep display metadata, but use the same statistical evidence in both views."""
    native = metrics is not None and not metrics.get("protocol")
    counts = {
        "valid_episodes": "episodes_valid",
        "invalid_episodes": "episodes_invalid",
        "validity_unknown_episodes": "episodes_validity_unknown",
    }
    try:
        from workbench.experiments.evaluation_ledger import describe
        if native:
            evidence = {k: v for k, v in job.items() if k != "native_metrics"}
            evidence["episode_validity"] = {
                key: metrics[key] for key in (*counts.values(), "episodes_total")
            }
            if evidence.get("rollouts") is None:
                evidence["rollouts"] = _planned_episode_count(job)
        else:
            evidence = job
        described = describe(evidence)
    except (AttributeError, KeyError, TypeError, ValueError):
        described = {}
    display = {
        key: job.get(key) if job.get(key) is not None else described.get(key)
        for key in (
            "evaluation_family", "evaluation_category", "evaluation_archive_reason",
            "valid_episodes", "invalid_episodes", "validity_unknown_episodes",
            "planned_episodes", "evaluation_purpose", "evaluation_budget_steps",
            "evaluation_capture", "evaluation_condition", "evaluation_stage_ids",
        )
    }
    if metrics is not None:
        for field, key in counts.items():
            if native or type(metrics.get(key)) is int:
                display[field] = metrics.get(key)
    if native and job.get("evaluation_category") not in ("archived", "engineering"):
        display["evaluation_category"] = described.get("evaluation_category")
    engineering = (job.get("evaluation_category") == "engineering"
                   or described.get("evaluation_category") == "engineering"
                   or job.get("engineering_smoke") is True
                   or job.get("engineering_only") is True
                   or job.get("research_denominator_eligible") is False
                   or (metrics or {}).get("research_denominator_eligible") is False)
    if engineering and display["evaluation_category"] != "archived":
        display["evaluation_category"] = "engineering"
    display["research_denominator_eligible"] = not engineering and display["evaluation_category"] not in (
        "archived", "no_valid_result", "unverified"
    )
    return display, engineering


def _state(job: dict[str, Any]) -> str:
    return str(job.get("state") or job.get("status") or "unknown").lower()


def _is_active(job: dict[str, Any]) -> bool:
    queue = job.get("queue")
    return (_state(job) in ACTIVE_STATES or job.get("worker_alive") is True
            or (isinstance(queue, dict) and queue.get("supervisor_alive") is True))


def _job_id(job: dict[str, Any]) -> str:
    # ACT native records carry both an engineering display number and a
    # canonical run identity. Never use the short number for control/lookup.
    if job.get("method_family")=="ACT" or job.get("version")=="ACT":
        values={str(job[k]) for k in ("run","run_id","training_run_id","id")
                if re.fullmatch(r"b1k2026__act__task40__engineering\d{3,}",str(job.get(k,"")))}
        if len(values)==1:
            return values.pop()
        if len(values)>1 or re.fullmatch(r"engineering\d{3,}",str(job.get("id",""))):
            return "unknown"
    for key in ("id", "job_id", "run", "training_run_id", "folder"):
        value = job.get(key)
        if value:
            return str(value)
    return "unknown"


def _jobs_from_payload(payload: Any, source: str) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        raise WorkbenchError(
            "invalid_response",
            f"{source} returned a non-object response.",
        )
    jobs = payload.get("jobs")
    if not isinstance(jobs, list):
        raise WorkbenchError(
            "invalid_response",
            f"{source} did not return a jobs list.",
        )
    return [job for job in jobs if isinstance(job, dict)]


def _normalise_gpu(gpu: dict[str, Any]) -> dict[str, Any]:
    return {
        "index": gpu.get("index"),
        "name": gpu.get("name"),
        "memory_used_mb": gpu.get("used_mb"),
        "memory_total_mb": gpu.get("total_mb"),
        "utilization_percent": gpu.get("utilization"),
    }


def _normalise_training_job(
    job: dict[str, Any],
    *,
    device: str,
) -> dict[str, Any]:
    step = job.get("step")
    max_steps = job.get("max_steps")
    return {
        "id": _job_id(job),
        "kind": "training",
        "name": job.get("run") or job.get("training_run_id") or _job_id(job),
        "state": _state(job),
        "active": _is_active(job),
        "device": device,
        "gpus": job.get("gpus") or [],
        "queue": ({"supervisor_alive":job["queue"].get("supervisor_alive")}
                  if isinstance(job.get("queue"),dict) else None),
        "progress": {
            "step": step,
            "max_steps": max_steps,
            "worker_alive": job.get("worker_alive"),
        },
        "started_at": job.get("started_at"),
        "updated_at": job.get("updated_at") or job.get("finished_at"),
        "checkpoint": job.get("checkpoint"),
        "output": job.get("output"),
        "notes": _text(job.get("notes"), 300),
    }


def _normalise_inference_job(
    job: dict[str, Any],
    *,
    device: str,
) -> dict[str, Any]:
    serve_spec = job.get("serve_spec") if isinstance(job.get("serve_spec"), dict) else {}
    checkpoint = serve_spec.get("checkpoint") if isinstance(serve_spec.get("checkpoint"), dict) else {}
    pid, ticks = job.get("pid"), job.get("start_ticks")
    identity = (f"{pid}:{ticks}" if type(pid) is int and pid > 0
                and str(ticks).isdigit() and int(ticks) > 0 else _job_id(job))
    return {
        "id": identity,
        "pid": pid,
        "start_ticks": ticks,
        "kind": "inference",
        "name": job.get("task_name") or job.get("method") or _job_id(job),
        "state": _state(job),
        "active": _is_active(job),
        "device": device,
        "gpu_index": job.get("gpu_index"),
        "host": job.get("host"),
        "port": job.get("port"),
        "started_at": job.get("started_at"),
        "updated_at": job.get("updated_at") or job.get("finished_at"),
        "checkpoint": checkpoint.get("path") or job.get("checkpoint"),
        "checkpoint_sha256": job.get("checkpoint_sha256") or serve_spec.get("checkpoint_sha256"),
        "label": job.get("label"),
        "lifecycle": job.get("lifecycle") or ("temporary" if job.get("evaluation_owned") else "legacy"),
    }


def _normalise_evaluation_job(job: dict[str, Any]) -> dict[str, Any]:
    policy = job.get("policy_identity") if isinstance(job.get("policy_identity"), dict) else {}
    checkpoint = policy.get("checkpoint") if isinstance(policy.get("checkpoint"), dict) else {}
    stage = job.get("stage_summary") or {}
    metrics = _evaluation_metrics(job)
    display, _ = _evaluation_display_fields(job, metrics)
    return {
        "id": _job_id(job),
        "kind": "evaluation",
        "pid": job.get("pid"),
        "process_start": job.get("process_start"),
        "runner_command": job.get("command") if _is_active(job) else None,
        "name": job.get("display_version") or job.get("task_id") or _job_id(job),
        "state": _state(job),
        "active": _is_active(job),
        "device": job.get("device"),
        "gpus": job.get("gpus") or [],
        "started_at": job.get("started_at"),
        "updated_at": job.get("updated_at") or job.get("finished_at"),
        "progress": {
            "recorded_episodes": (metrics["episodes_total"]
                if metrics is not None and not metrics.get("protocol")
                else stage.get("recorded_units", job.get("recorded_episodes"))),
            "completed_episodes": (
                min(job["completed_episodes"], metrics["episodes_total"])
                if metrics is not None and metrics.get("episodes_identity_duplicates_suppressed")
                and type(job.get("completed_episodes")) is int
                else stage["planned_units"] - stage["remaining_units"]
                if all(type(stage.get(k)) is int for k in ("planned_units", "remaining_units"))
                else job.get("completed_episodes")),
            "requested_episodes": _planned_episode_count(job, stage),
        },
        "task_id": job.get("task_id"),
        "version": job.get("version"),
        "registry_source": job.get("registry_source"),
        "output": job.get("output"),
        "checkpoint": checkpoint.get("path") or job.get("checkpoint")
            or (policy.get("checkpoint") if isinstance(policy.get("checkpoint"), str) else None),
        "checkpoint_sha256": job.get("checkpoint_sha256") or policy.get("checkpoint_sha256"),
        "notes": _text(job.get("notes"), 300),
        **{k:job.get(k) for k in ("evaluation_number","display_evaluation_name","physical_evaluation_name","evaluation_category","valid_episodes","invalid_episodes","validity_unknown_episodes","planned_episodes","evaluation_purpose","evaluation_budget_steps","evaluation_capture","evaluation_condition","evaluation_stage_ids","episode_validity","stage_protocol","continuous_boundary_protocol","stage_summary","continuous_boundary","legacy_shadow","continuous_boundary_observation","execution_summary","sources","identity_ambiguous")},
        **display,
    }


def _native_episode_summary(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    raw_rows = list(rows)
    episodes, identity_conflicts = deduplicate_native_rows(raw_rows)
    validity = episode_validity_summary(episodes)
    valid = [row for row in episodes if isinstance(row, dict) and row.get("valid") is True]
    successful = [row for row in valid if row.get("success") is True]
    outcomes_known = [row for row in valid if isinstance(row.get("success"), bool)]
    q_values = [
        float(row["q_score"])
        for row in valid
        if isinstance(row.get("q_score"), (int, float))
    ]
    progress_values = [
        float(row["task_progress"])
        for row in valid
        if isinstance(row.get("task_progress"), (int, float))
    ]
    terminations = Counter(
        str(row.get("termination_reason") or "unknown") for row in valid
    )
    valid_count = validity["episodes_valid"]
    summary = {
        "episodes_total": validity["episodes_total"],
        "episodes_valid": valid_count,
        "episodes_successful": len(successful),
        "episodes_invalid": validity["episodes_invalid"],
        "episodes_validity_unknown": validity["episodes_validity_unknown"],
        "episodes_outcome_unknown": valid_count - len(outcomes_known),
        "success_rate": (round(len(successful) / valid_count, 6)
                         if valid_count and len(outcomes_known) == valid_count
                         and validity["episodes_validity_unknown"] == 0 else None),
        "mean_q_score": (
            round(sum(q_values) / len(q_values), 6) if q_values else None
        ),
        "mean_task_progress": (
            round(sum(progress_values) / len(progress_values), 6)
            if progress_values
            else None
        ),
        "termination_reasons": dict(sorted(terminations.items())),
    }
    if validity["episodes_validity_unknown"] and valid_count and len(outcomes_known) == valid_count:
        summary["verified_subset_success_rate"] = round(len(successful) / valid_count, 6)
    if len(episodes) < len(raw_rows):
        summary["episodes_identity_duplicates_suppressed"] = len(raw_rows) - len(episodes)
    if identity_conflicts:
        summary["episodes_identity_conflicts"] = identity_conflicts
    return summary


def _stage_episode_summary(job: dict[str, Any]) -> dict[str, Any] | None:
    """Use native stage units, never the deliberately empty full-task metrics."""
    summary = job.get("stage_summary")
    records = job.get("stage_records", job.get("stage_metric_records"))
    if not (job.get("stage_protocol") == "diagnostic-stage-v1"
            or isinstance(summary, dict) or isinstance(records, list)):
        return None
    from workbench.artifacts.episodes import (
        CONTINUOUS_BOUNDARY_PROTOCOL, navigation_observation_job,
        NAVIGATION_OBSERVATION_MODE, NAVIGATION_OBSERVATION_MODES,
    )
    from workbench.experiments.evaluation_ledger import is_base_pose_diagnostic
    if is_base_pose_diagnostic(job):
        measured=summary.get('stage_base_pose') if isinstance(summary,dict) else None
        valid=measured.get('valid') if isinstance(measured,dict) else None
        invalid=measured.get('invalid') if isinstance(measured,dict) else None
        known=type(valid) is int and type(invalid) is int and min(valid,invalid)>=0
        return dict(episodes_total=valid+invalid if known else None, episodes_valid=valid if known else None,
            episodes_invalid=invalid if known else None, episodes_successful=None,
            success_rate=None,mean_q_score=None,mean_task_progress=None,termination_reasons=None,
            protocol='stage-base-pose-engineering-v1',research_denominator_eligible=False,
            stage_base_pose=measured)
    if navigation_observation_job(job):
        if job.get("continuous_boundary_protocol") == CONTINUOUS_BOUNDARY_PROTOCOL:
            boundary=summary.get("continuous_boundary") if isinstance(summary,dict) else job.get("continuous_boundary")
            boundary=boundary if isinstance(boundary,dict) else {}
            valid=boundary.get("valid")
            invalid=boundary.get("invalid")
            recorded=summary.get("recorded_units") if isinstance(summary,dict) else None
            known=(type(recorded) is int and recorded == 0 and valid is None and invalid is None)
            if known:
                valid=invalid=0
            else:
                known=(type(valid) is int and valid>=0 and type(invalid) is int and invalid>=0
                       and type(recorded) is int and recorded>=valid+invalid)
            return dict(episodes_total=recorded if type(recorded) is int else None,
                episodes_valid=valid if known else None,episodes_successful=None,
                episodes_invalid=invalid if known else None,
                episodes_validity_unknown=recorded-valid-invalid if known else None,
                episodes_outcome_unknown=valid if known else None,success_rate=None,
                mean_q_score=None,mean_task_progress=None,termination_reasons=None,
                protocol=CONTINUOUS_BOUNDARY_PROTOCOL,research_denominator_eligible=False,
                continuous_boundary=boundary,legacy_shadow=summary.get("legacy_shadow") if isinstance(summary,dict) else job.get("legacy_shadow"))
        raw=summary.get("navigation_observation") if isinstance(summary,dict) and summary.get("navigation_observation_mode") in NAVIGATION_OBSERVATION_MODES else None
        valid=raw.get("eligible_valid") if isinstance(raw,dict) and raw.get("research_denominator_eligible") is False else None
        recorded=summary.get("recorded_units") if isinstance(summary,dict) else None
        known=type(valid) is int and type(recorded) is int and 0<=valid<=recorded
        return dict(episodes_total=recorded if known else None,episodes_valid=valid if known else None,
                    episodes_successful=None,episodes_invalid=recorded-valid if known else None,
                    episodes_validity_unknown=0 if known else None,episodes_outcome_unknown=valid if known else None,
                    success_rate=None,mean_q_score=None,mean_task_progress=None,termination_reasons=None,
                    protocol=(summary or {}).get("navigation_observation_mode",NAVIGATION_OBSERVATION_MODE),research_denominator_eligible=False,
                    invalid_attempts=summary.get("invalid_attempts") if known else None,
                    navigation_observation=raw if known else None)
    if isinstance(records, list):
        metrics = _native_episode_summary([
            dict(valid=row.get("valid"), success=row.get("sequence_success"),
                 termination_reason=next((s.get("reason") or s.get("status")
                    for s in row.get("stages", []) if s.get("status") == "failed"),
                    "stage_success" if row.get("sequence_success") else "unknown"))
            for row in records if isinstance(row, dict)
        ])
    else:
        units = summary.get("units") if isinstance(summary, dict) else None
        known = isinstance(units, list) and (bool(units) or summary.get("recorded_units") == 0)
        valid = sum(u["valid"] for u in units) if known else None
        success = sum(u["success"] for u in units) if known else None
        metrics = dict(episodes_total=summary.get("recorded_units") if isinstance(summary, dict) else None,
            episodes_valid=valid, episodes_successful=success,
            episodes_invalid=sum(u["invalid"] for u in units) if known else None,
            episodes_validity_unknown=0 if known else None,
            episodes_outcome_unknown=0 if known else None,
            success_rate=success / valid if valid else None,
            mean_q_score=None, mean_task_progress=None, termination_reasons=None)
    metrics["protocol"] = "diagnostic-stage-v1"
    metrics["invalid_attempts"] = summary.get("invalid_attempts") if isinstance(summary, dict) else None
    return metrics


def _evaluation_metrics(job: dict[str, Any]) -> dict[str, Any] | None:
    metrics = _stage_episode_summary(job)
    if metrics is not None:
        return metrics
    rows = job.get("native_metrics")
    detailed = (_native_episode_summary(rows)
                if isinstance(rows, list) and (rows or not job.get("catalog_only"))
                else None)
    validity = job.get("episode_validity")
    if isinstance(validity, dict):
        keys = ("episodes_total", "episodes_valid", "episodes_invalid", "episodes_validity_unknown")
        values = [validity.get(key) for key in keys]
        if (all(type(value) is int and value >= 0 for value in values)
                and sum(values[1:]) == values[0]):
            # Catalog details can omit unreadable records or contain only a page.
            if (detailed is not None and len(rows) >= validity["episodes_total"]
                    and (all(detailed[key] == validity[key] for key in keys)
                         or detailed["episodes_total"] < len(rows))):
                return detailed
            metrics = dict(zip(keys, values))
            metrics.update(episodes_successful=None, episodes_outcome_unknown=None,
                           success_rate=None, mean_q_score=None,
                           mean_task_progress=None, termination_reasons=None)
            return metrics
    return detailed


def _normalise_result(job: dict[str, Any]) -> dict[str, Any]:
    policy = job.get("policy_identity") if isinstance(job.get("policy_identity"), dict) else {}
    checkpoint = policy.get("checkpoint") if isinstance(policy.get("checkpoint"), dict) else {}
    metrics = _evaluation_metrics(job)
    display, engineering = _evaluation_display_fields(job, metrics)
    if metrics is None:
        metrics = {
            "episodes_total": job.get("recorded_episodes"),
            "episodes_valid": job.get("valid_episodes"),
            "episodes_successful": job.get("successful_episodes"),
            "episodes_invalid": job.get("invalid_episodes"),
            "success_rate": job.get("success_rate"),
            "mean_q_score": job.get("mean_q_score"),
            "mean_task_progress": job.get("mean_task_progress"),
            "termination_reasons": None,
        }
    valid = metrics.get("episodes_valid")
    if engineering or type(valid) is not int or valid <= 0:
        metrics = {**metrics, "success_rate": None}
    return {
        "id": _job_id(job),
        "state": _state(job),
        "active": _is_active(job),
        "task_id": job.get("task_id"),
        "task_name": job.get("task_name"),
        "started_at": job.get("started_at"),
        "updated_at": job.get("updated_at") or job.get("finished_at"),
        "output": job.get("output") or job.get("folder"),
        "checkpoint": (
            checkpoint.get("path")
            or job.get("checkpoint")
            or (job.get("policy_identity") or {}).get("checkpoint")
        ),
        "checkpoint_sha256": (
            job.get("checkpoint_sha256")
            or policy.get("checkpoint_sha256")
            or (job.get("policy_identity") or {}).get("checkpoint_sha256")
        ),
        "metrics": metrics,
        "stage_protocol": job.get("stage_protocol"),
        "continuous_boundary_protocol": job.get("continuous_boundary_protocol"),
        "stage_summary": job.get("stage_summary"),
        "continuous_boundary": job.get("continuous_boundary"),
        "legacy_shadow": job.get("legacy_shadow"),
        "continuous_boundary_observation": job.get("continuous_boundary_observation"),
        "continuous_boundary_observation_records": job.get("continuous_boundary_observation_records"),
        "execution_summary": job.get("execution_summary"),
        **display,
        "sources": job.get("sources"),
        "identity_ambiguous": job.get("identity_ambiguous"),
        "version": job.get("version"),
        "registry_source": job.get("registry_source"),
        "notes": _text(job.get("notes"), 300),
    }


def _normalise_legacy_result(run: dict[str, Any]) -> dict[str, Any]:
    policy = run.get("policy_identity") if isinstance(run.get("policy_identity"), dict) else {}
    return {
        "id": run.get("evaluation_id") or run.get("folder") or run.get("_folder") or "unknown",
        "state": str(run.get("status") or "unknown").lower(),
        "active": _is_active(run),
        "task_id": run.get("task_id"),
        "task_name": run.get("task_name"),
        "started_at": run.get("started_at"),
        "updated_at": run.get("ended_at"),
        "output": run.get("output") or run.get("folder") or run.get("_folder"),
        "checkpoint": policy.get("checkpoint"),
        "checkpoint_sha256": policy.get("checkpoint_sha256"),
        "metrics": {
            "episodes_total": run.get("recorded_episodes"),
            "episodes_valid": run.get("official_episodes"),
            "episodes_successful": run.get("successful_episodes"),
            "episodes_invalid": run.get("invalid_episodes"),
            "success_rate": run.get("success_rate"),
            "mean_q_score": run.get("mean_q_score"),
            "mean_task_progress": run.get("mean_task_progress"),
            "termination_reasons": None,
        },
        "notes": _text(run.get("run_tag"), 300),
    }


class WorkbenchClient:
    def __init__(
        self,
        base_url: str,
        *,
        benchmark: str = "b1k2026",
        timeout: float = 20.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.benchmark = benchmark
        self.timeout = timeout

    async def _request(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout if timeout is None else timeout,
                trust_env=False,
            ) as client:
                response = await client.get(path, params=params)
        except httpx.HTTPError as exc:
            raise WorkbenchError(
                "workbench_unreachable",
                f"Workbench request failed: {type(exc).__name__}",
            ) from exc

        if response.status_code >= 400:
            message = f"Workbench returned HTTP {response.status_code}."
            try:
                payload = response.json()
            except ValueError:
                payload = None
            if isinstance(payload, dict):
                message = str(payload.get("error") or payload.get("message") or message)
            raise WorkbenchError(
                "workbench_http_error",
                message,
                status=response.status_code,
            )

        try:
            return response.json()
        except ValueError as exc:
            raise WorkbenchError(
                "workbench_invalid_json",
                "Workbench returned invalid JSON.",
                status=response.status_code,
            ) from exc

    async def get_resources(self) -> dict[str, Any]:
        payload = await self._request("/api/services")
        if not isinstance(payload, dict):
            raise WorkbenchError(
                "invalid_response",
                "Workbench services response was not an object.",
            )

        devices: list[dict[str, Any]] = []
        read_errors: list[dict[str, Any]] = []
        for device_name in ("local", "remote", "a6000"):
            raw = payload.get(device_name)
            if not isinstance(raw, dict):
                error = {
                    "source": "workbench",
                    "device": device_name,
                    "code": "device_unknown",
                    "message": "Workbench did not return a device health record.",
                }
                read_errors.append(error)
                devices.append(
                    {
                        "device": device_name,
                        "status": "unknown",
                        "ok": False,
                        "sampled_at": None,
                        "error": error["message"],
                        "gpus": [],
                        "processes": [],
                    }
                )
                continue

            reachable = raw.get("ok") is True
            gpus = raw.get("gpus")
            processes = raw.get("processes")
            telemetry_known = isinstance(gpus, list) and bool(gpus) and isinstance(processes, list)
            gpu_processes_known = raw.get("gpu_processes_known") is True and isinstance(raw.get("gpu_processes"), list)
            ok = reachable and telemetry_known
            if not ok:
                read_errors.append(
                    {
                        "source": "workbench",
                        "device": device_name,
                        "code": "device_telemetry_unknown" if reachable else "device_health_failed",
                        "message": ("GPU/process inventory unavailable; do not interpret as idle."
                                    if reachable else str(raw.get("error") or "Device health check failed.")),
                    }
                )
            devices.append(
                {
                    "device": device_name,
                    "hostname": raw.get("hostname"),
                    "status": "ok" if ok else "unknown",
                    "ok": ok,
                    "reachable": reachable,
                    "telemetry_known": telemetry_known,
                    "sampled_at": raw.get("checked_at") or raw.get("last_seen"),
                    "error": (None if ok else "GPU/process inventory unavailable" if reachable
                              else str(raw.get("error") or "unknown")),
                    "gpus": [
                        _normalise_gpu(gpu)
                        for gpu in (gpus if isinstance(gpus, list) else [])
                        if isinstance(gpu, dict)
                    ],
                    "processes": processes if isinstance(processes, list) else [],
                    "gpu_processes_known": gpu_processes_known,
                    "gpu_processes": raw.get("gpu_processes") if gpu_processes_known else None,
                    "gpu_processes_error": raw.get("gpu_processes_error") if not gpu_processes_known else None,
                }
            )

        # A6000 is explicitly optional for the current project. Keep unknown
        # telemetry visible, but never degrade required-host status for it.
        warnings = [e for e in read_errors if e.get("device") == "a6000"]
        read_errors = [e for e in read_errors if e.get("device") != "a6000"]
        for device in devices:
            device["optional"] = device["device"] == "a6000"
            if device["optional"] and not device["ok"]:
                device["status"] = "optional_unavailable"
        return {
            "ok": not read_errors,
            "status": "ok" if not read_errors else "partial",
            "devices": devices,
            "warnings": warnings,
            "read_errors": read_errors,
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }

    async def get_experiments(
        self,
        *,
        benchmark: str | None = None,
        limit: int = 30,
        sources: dict[str, list[str]] | None = None,
        kind_filter: str | None = None,
        offset: int = 0,
    ) -> dict[str, Any]:
        benchmark = benchmark or self.benchmark
        limit = max(1, min(int(limit), 100))
        if kind_filter not in (None,"training","inference","evaluation"):
            raise WorkbenchError("invalid_job_request","Invalid job kind filter.")
        if type(offset) is not int or offset < 0:
            raise WorkbenchError("invalid_job_request","offset must be a nonnegative integer.")

        if sources is None:
            sources = {"training":["a100"],"inference":["local","a100"]}
        if (set(sources) != {"training","inference"} or any(
                not isinstance(devices,list) or not devices or
                any(not isinstance(device,str) or not device or "/" in device for device in devices)
                or len(set(devices))!=len(devices) for devices in sources.values())):
            raise WorkbenchError("invalid_response","Invalid registered job sources.")
        requests = [(kind,device,"/api/"+kind+"/jobs",{"benchmark":benchmark,"device":device})
                    for kind in ("training","inference") for device in sources[kind]]
        evaluation_params = {"benchmark": benchmark}
        if benchmark == "b1k2026":
            evaluation_params.update(view="catalog", coverage="0")
        requests.append(("evaluation",None,"/api/launch/jobs",evaluation_params))
        if kind_filter is not None:
            requests=[request for request in requests if request[0]==kind_filter]

        async def read(
            kind: str,
            device: str | None,
            path: str,
            params: dict[str, Any],
        ) -> tuple[str, str | None, list[dict[str, Any]], dict[str, Any] | None]:
            try:
                payload = await self._request(path, params=params)
                rows = _jobs_from_payload(payload, f"{kind} jobs")
                if payload.get("device_errors") or any(not isinstance(row, dict) or row.get("detail_error") for row in payload["jobs"]):
                    return kind, device, rows, WorkbenchError(
                        "partial_job_inventory", f"{kind} jobs inventory incomplete; do not interpret absence as idle."
                    ).as_dict()
                return kind, device, rows, None
            except WorkbenchError as exc:
                return kind, device, [], exc.as_dict()

        source_results = await asyncio.gather(*(read(*request) for request in requests))
        jobs: list[dict[str, Any]] = []
        source_status: list[dict[str, Any]] = []
        read_errors: list[dict[str, Any]] = []

        for kind, device, raw_jobs, error in source_results:
            source_status.append(
                {
                    "kind": kind,
                    "device": device,
                    "ok": error is None,
                    "count": len(raw_jobs),
                    "error": error,
                }
            )
            if error:
                read_errors.append(error)
            if kind == "training":
                jobs.extend(
                    _normalise_training_job(job, device=device or "unknown")
                    for job in raw_jobs
                )
            elif kind == "inference":
                jobs.extend(
                    _normalise_inference_job(job, device=device or "unknown")
                    for job in raw_jobs
                )
            else:
                jobs.extend(_normalise_evaluation_job(job) for job in raw_jobs)

        jobs.sort(
            key=lambda job: str(job.get("started_at") or ""),
            reverse=True,
        )
        jobs.sort(key=lambda job: 0 if job.get("active") else 1)
        successful_sources = sum(1 for source in source_status if source["ok"])
        return {
            "ok": successful_sources > 0,
            "status": (
                "ok"
                if successful_sources == len(source_status)
                else "partial"
                if successful_sources
                else "error"
            ),
            "benchmark": benchmark,
            "active_jobs": [job for job in jobs if job.get("active")],
            "recent_jobs": [job for job in jobs if not job.get("active")][:limit],
            "jobs": jobs[offset:offset+limit],
            "kind_filter":kind_filter,
            "total":len(jobs),
            "offset":offset,
            "next_offset":offset+limit if offset+limit<len(jobs) else None,
            "source_status": source_status,
            "read_errors": read_errors,
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
    async def get_results(
        self,
        *,
        benchmark: str | None = None,
        limit: int = 30,
        offset: int = 0,
    ) -> dict[str, Any]:
        benchmark = benchmark or self.benchmark
        limit = max(1, min(int(limit), 100))
        if type(offset) is not int or offset < 0:
            raise WorkbenchError("invalid_job_request", "offset must be a nonnegative integer.")

        async def read(
            source: str,
            path: str,
            params: dict[str, Any] | None,
        ) -> tuple[str, Any, dict[str, Any] | None]:
            try:
                return source, await self._request(path, params=params), None
            except WorkbenchError as exc:
                return source, None, exc.as_dict()

        evaluation_params = {"benchmark": benchmark}
        if benchmark == "b1k2026":
            evaluation_params.update(view="catalog", coverage="0")
        launch_result, legacy_result = await asyncio.gather(
            read("launch_jobs", "/api/launch/jobs", evaluation_params),
            read("results", "/api/results", {"view": "summary"}),
        )

        results: list[dict[str, Any]] = []
        read_errors: list[dict[str, Any]] = []
        source_status: list[dict[str, Any]] = []

        source, payload, error = launch_result
        if error:
            read_errors.append(error)
            source_status.append(
                {"source": source, "ok": False, "count": 0, "error": error}
            )
        else:
            try:
                jobs = _jobs_from_payload(payload, "evaluation jobs")
            except WorkbenchError as exc:
                error = exc.as_dict()
                read_errors.append(error)
                source_status.append(
                    {"source": source, "ok": False, "count": 0, "error": error}
                )
            else:
                results.extend(_normalise_result(job) for job in jobs)
                incomplete = (payload.get("device_errors") or any(not isinstance(row, dict)
                    or row.get("detail_error") for row in payload["jobs"]))
                error = (WorkbenchError("partial_job_inventory",
                    "Evaluation inventory incomplete; missing rows or metrics are not zero results.").as_dict()
                    if incomplete else None)
                if error:
                    read_errors.append(error)
                source_status.append(
                    {"source": source, "ok": error is None, "count": len(jobs), "error": error}
                )

        source, payload, error = legacy_result
        if error:
            read_errors.append(error)
            source_status.append(
                {"source": source, "ok": False, "count": 0, "error": error}
            )
        else:
            runs = payload.get("runs") if isinstance(payload, dict) else None
            if not isinstance(runs, list):
                error = WorkbenchError(
                    "invalid_response",
                    "Workbench results response did not return a runs list.",
                ).as_dict()
                read_errors.append(error)
                source_status.append(
                    {"source": source, "ok": False, "count": 0, "error": error}
                )
            else:
                matching = [
                    run
                    for run in runs
                    if isinstance(run, dict)
                    and (
                        str(run.get("benchmark") or "") == benchmark
                        or (benchmark == "b1k2026" and (
                            "/B1k2026/" in str(run.get("folder") or run.get("_folder") or "")
                            or "Output/B1k2026/" in str(run.get("output") or "")
                        ))
                    )
                ]
                # The jobs endpoint is the live lifecycle owner. A historical
                # results snapshot of that same output must not resurrect its
                # old running state or add a second, empty-metric evaluation.
                def output_key(value: Any) -> str | None:
                    value = str(value or "")
                    marker = "Output/B1k2026/"
                    return marker + value.split(marker, 1)[1] if marker in value else value or None

                live_outputs = {output_key(r.get("output")) for r in results} - {None}
                live_ids = {r["id"] for r in results} - {"unknown"}
                for run in matching:
                    legacy = _normalise_legacy_result(run)
                    if legacy["id"] in live_ids or output_key(legacy.get("output")) in live_outputs:
                        continue
                    results.append(legacy)
                source_status.append(
                    {
                        "source": source,
                        "ok": True,
                        "count": len(matching),
                        "error": None,
                    }
                )

        results.sort(
            key=lambda result: str(result.get("started_at") or ""),
            reverse=True,
        )
        results.sort(key=lambda result: 0 if result.get("active") else 1)
        successful_sources = sum(1 for source in source_status if source["ok"])
        return {
            "ok": successful_sources > 0,
            "status": (
                "ok"
                if successful_sources == len(source_status)
                else "partial"
                if successful_sources
                else "error"
            ),
            "benchmark": benchmark,
            "active_evaluations": [
                result for result in results if result.get("active")
            ],
            "recent_evaluations": [
                result for result in results if not result.get("active")
            ][:limit],
            "evaluations": results[offset:offset+limit],
            "total": len(results),
            "offset": offset,
            "next_offset": offset+limit if offset+limit<len(results) else None,
            "source_status": source_status,
            "read_errors": read_errors,
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
