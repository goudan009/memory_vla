#!/usr/bin/env python3
"""Run one frozen B1K-2026 evaluation on the optional A6000 worker."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def refresh_query_index(output):
    """Request optional cache publication without delaying worker finalization."""
    try:
        from workbench.artifacts.episode_query_index import request_finalize_build
        request_finalize_build(output)
    except Exception:
        pass


def process_ticks(pid):
    fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    return None if fields[0] == "Z" else fields[19]


def native_artifacts(output):
    paths = sorted(output.glob("json/*.json"))
    paths.extend(sorted(output.glob("env*/json/*.json")))
    return [path for path in paths if path.is_file() and not path.is_symlink()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, type=Path)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    output = Path(spec["output"])
    if not output.is_absolute() or output.resolve() != output:
        raise ValueError("A6000 evaluation output must be an absolute real path")
    output.mkdir(parents=True, exist_ok=False)
    job = dict(spec["job"])
    job["remote_staging_output"] = str(output)
    atomic_json(output / "job.json", job)
    evaluation = dict(spec["evaluation_record"])
    evaluation["state"] = "running"
    atomic_json(output / "evaluation.json", evaluation)

    worker = {
        "schema": "b1k2026-a6000-worker-v1",
        "state": "running",
        "pid": os.getpid(),
        "start_ticks": process_ticks(os.getpid()),
        "job_id": job["job_id"],
        "output": str(output),
        "started_epoch": time.time(),
        "source_snapshot": spec["source_snapshot"],
        "source_digest": spec["source_digest"],
    }
    atomic_json(output / "a6000_worker.json", worker)

    env = os.environ.copy()
    env.update(spec.get("environment") or {})
    log = (output / "a6000-worker.log").open("ab")
    process = None
    interrupted = False

    def pause(signum, frame):
        nonlocal interrupted
        interrupted = True
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGINT)

    signal.signal(signal.SIGINT, pause)
    signal.signal(signal.SIGTERM, pause)
    try:
        process = subprocess.Popen(
            spec["argv"],
            cwd=spec["cwd"],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        worker["evaluator_pid"] = process.pid
        worker["evaluator_start_ticks"] = process_ticks(process.pid)
        atomic_json(output / "a6000_worker.json", worker)
        returncode = process.wait()
        runner_state = None
        try:
            runner_state = json.loads((output / "runner.json").read_text()).get("state")
        except (OSError, ValueError, TypeError):
            pass
        artifacts = native_artifacts(output)
        metrics = []
        for path in artifacts:
            try:
                from benchmarks.b1k2026.evaluation.progress import native_episode_metrics
                metrics.append(native_episode_metrics(json.loads(path.read_text())))
            except Exception as error:
                metrics.append({"artifact": path.relative_to(output).as_posix(),
                                "parse_error": type(error).__name__})
        parallel = job.get("parallel_environments") or []
        if parallel:
            expected = sum(
                int((child.get("eval_spec") or {}).get("num_rollouts") or 0)
                for child in parallel
            )
        else:
            expected = int(job.get("rollouts") or 0)
        artifact_complete = expected > 0 and len(artifacts) >= expected
        if interrupted or runner_state == "paused":
            state = "paused"
        elif returncode == 0 and artifact_complete:
            state = "complete"
        else:
            state = "failed"
        evaluation.update(
            state=state,
            metrics=metrics,
            native_episode_keys=[path.relative_to(output).as_posix() for path in artifacts],
            artifacts=[path.relative_to(output).as_posix() for path in artifacts],
            returncode=returncode,
            artifact_complete=artifact_complete,
            expected_episodes=expected,
            completed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        if state == "failed":
            evaluation.update(
                research_outcome="invalid",
                failure_scope="infrastructure_or_protocol_unknown",
                research_denominator_eligible=False,
            )
        atomic_json(output / "evaluation.json", evaluation)
        refresh_query_index(output)
        worker.update(
            state=state,
            returncode=returncode,
            runner_state=runner_state,
            artifact_count=len(artifacts),
            artifact_complete=artifact_complete,
            completed_epoch=time.time(),
        )
        atomic_json(output / "a6000_worker.json", worker)
        return 130 if state == "paused" else 0 if state == "complete" else 1
    except Exception as error:
        evaluation.update(
            state="failed",
            error_type=type(error).__name__,
            error=str(error)[:2000],
            research_outcome="invalid",
            failure_scope="infrastructure_or_protocol_unknown",
            research_denominator_eligible=False,
            completed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        atomic_json(output / "evaluation.json", evaluation)
        refresh_query_index(output)
        worker.update(state="failed", error_type=type(error).__name__, error=str(error)[:2000],
                      completed_epoch=time.time())
        atomic_json(output / "a6000_worker.json", worker)
        raise
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
