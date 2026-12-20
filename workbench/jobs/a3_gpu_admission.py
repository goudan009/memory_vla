"""Resource forecast for registered local Task40 A3 workers, under manager lock."""

import json
import os
from pathlib import Path
import re
import subprocess

from workbench.experiments.submissions import PreDispatchResourceWait

A3_KIND = "b1k2026_stage_restore"
A3_MODE = "task40_load_readback_v1"
DEFAULT_PEAK_MIB = 16000
TARGET_CEILING_MIB = 42000
SAFETY_MARGIN_MIB = 4 * 1024
WARMUP_STEP = 60
WARM_TAIL_MIB = 4 * 1024
RUN_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{8}\Z")
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]+(?:-[0-9a-fA-F]+)*\Z")


def _smi(query):
    try:
        return subprocess.check_output(
            ["nvidia-smi", query, "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("A3 GPU telemetry unavailable") from exc


def _telemetry(index):
    rows = [row.split(",") for row in _smi(
        "--query-gpu=index,uuid,memory.used,memory.total"
    ).splitlines()]
    selected = [[f.strip() for f in row] for row in rows if row[0].strip() == str(index)]
    if len(selected) != 1 or len(selected[0]) != 4:
        raise ValueError("A3 GPU identity unavailable")
    _, uuid, used, total = selected[0]
    if not GPU_UUID.fullmatch(uuid) or not used.isdecimal() or not total.isdecimal():
        raise ValueError("A3 GPU telemetry incomplete")
    processes = {}
    duplicates = set()
    for row in _smi("--query-compute-apps=gpu_uuid,pid,used_gpu_memory").splitlines():
        values = [f.strip() for f in row.split(",")]
        if values[0] != uuid:
            continue
        if len(values) != 3 or not values[1].isdecimal():
            raise ValueError("A3 GPU process telemetry incomplete")
        pid, rss = int(values[1]), values[2]
        if pid <= 0:
            raise ValueError("A3 GPU process identity invalid")
        if pid in processes:
            duplicates.add(pid)
        processes[pid] = int(rss) if rss.isdecimal() else None
    for pid in duplicates:
        # The GPU total still includes this PID; unknown ownership credit is zero.
        processes[pid] = None
    return uuid, int(used), int(total), processes


def _record(path):
    try:
        if path.is_symlink() or not path.is_file():
            return {}
        with path.open(encoding="utf-8") as handle:
            result = json.load(handle)
        return result if isinstance(result, dict) else {}
    except (OSError, ValueError):
        return {}


def _process_start(pid):
    # Import lazily because BenchmarkManager imports the admission helper.
    from workbench.jobs.benchmarks import process_start
    return process_start(pid)


def _job_session(record):
    pid, start = record.get("pid"), record.get("start")
    if type(pid) is not int or pid <= 0 or not isinstance(start, str) or not start.isdecimal():
        return None
    try:
        if _process_start(pid) != start or os.getsid(pid) != pid or _process_start(pid) != start:
            return None
    except (OSError, ValueError, IndexError):
        return None
    return pid


def _in_session(pid):
    try:
        return os.getsid(pid)
    except OSError:
        return None


def check_a3_admission(runs, device, active_jobs, required_free_mb):
    """Reserve only unallocated A3 memory; GPU's measured total already counts all residents.

    Call while the manager's submit lock is held, with same-card active rows. Non-A3
    consumers are accounted by observed GPU memory but receive no resident credit.
    This is an admission forecast, not a physical peak measured for the new run.
    """
    index = device.get("index")
    if type(index) is not int or index < 0 or type(required_free_mb) is not int or required_free_mb <= 0:
        raise ValueError("A3 GPU admission requires an explicit positive budget")
    uuid, observed, total, processes = _telemetry(index)
    if (device.get("uuid", uuid) != uuid or device.get("total_mb", total) != total
            or not 0 <= observed <= total):
        raise ValueError("A3 GPU identity or total memory changed")
    ceiling = min(TARGET_CEILING_MIB, total - SAFETY_MARGIN_MIB)

    active = []
    seen = set()
    process_sids = {pid:_in_session(pid) for pid, mb in processes.items() if mb is not None}
    for job in active_jobs:
        config = job.get("config", {})
        if job.get("kind") != A3_KIND or config.get("mode") != A3_MODE or config.get("gpu") != index:
            continue
        job_id = job.get("id")
        if not isinstance(job_id, str) or not RUN_ID.fullmatch(job_id) or job_id in seen:
            raise ValueError("A3 reservation has no unique registered run identity")
        seen.add(job_id)
        directory = Path(runs) / job_id
        if directory.is_symlink():
            raise ValueError("A3 reservation run identity redirected")
        plan = _record(directory / "plan.json")
        verified_plan = (plan.get("id") == job_id and plan.get("config") == config)
        declared = plan.get("required_free_mb") if verified_plan else None
        peak = declared if type(declared) is int and DEFAULT_PEAK_MIB <= declared <= total else DEFAULT_PEAK_MIB
        sid = _job_session(_record(directory / "process.json")) if verified_plan else None
        step, steps = job.get("step"), job.get("steps")
        committed_progress = (
            job.get("status") == "running"
            and type(step) is int and step >= WARMUP_STEP
            and (steps is None or (type(steps) is int and step <= steps))
        )
        active.append((job_id, peak, sid, committed_progress))

    seen_sid = set()
    reserved = 0
    credited = 0
    rows = []
    for job_id, peak, sid, committed_progress in active:
        resident = 0
        if sid is not None:
            if sid in seen_sid:
                raise ValueError("A3 sessions are not uniquely attributable")
            seen_sid.add(sid)
            resident = sum(mb for pid, mb in processes.items() if mb is not None and process_sids.get(pid) == sid)
        # benchmark_worker publishes this captured control step only after
        # the actual Isaac scene and CUDA allocations have initialized.
        # A positive attributed GPU allocation is required independently.
        initialized = committed_progress and resident > 0
        remaining = WARM_TAIL_MIB if initialized else max(peak - resident, 0)
        reserved += remaining
        credited += resident
        rows.append(dict(run_id=job_id, registered_peak_mib=peak, resident_mib=resident,
                         pending_mib=remaining, session_verified=sid is not None,
                         initialization_observed=initialized))

    if credited > observed:
        raise ValueError("A3 GPU samples changed during admission; refresh")
    forecast = observed + reserved + required_free_mb
    if required_free_mb >= ceiling:
        raise ValueError("requested A3 reservation cannot fit this physical GPU")
    if forecast >= ceiling:
        raise PreDispatchResourceWait(
            f"A3 GPU headroom insufficient: observed {observed} MiB + pending {reserved} MiB + "
            f"new {required_free_mb} MiB = {forecast} MiB >= {ceiling} MiB ceiling"
        )
    return dict(gpu_uuid=uuid, physical_total_mib=total, observed_mib=observed,
                attributed_resident_mib=credited, unattributed_observed_mib=observed-credited,
                held_out_reserved_mib=reserved, requested_peak_mib=required_free_mb,
                forecast_mib=forecast, ceiling_mib=ceiling, active_a3=rows)
