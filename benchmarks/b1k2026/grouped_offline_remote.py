"""Bounded A100 transport and Workbench plan for grouped failure anchors."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile


def paired_execution_seed(job_id, episode_key, anchor_tick, repeat=0):
    """Freeze a deterministic execution seed for one paired anchor decode."""
    if (not isinstance(job_id, str) or not job_id
            or not isinstance(episode_key, str) or not episode_key
            or type(anchor_tick) is not int or anchor_tick < 0
            or type(repeat) is not int or repeat < 0):
        raise ValueError("invalid paired execution seed identity")
    payload = f"grouped-anchor-v1\0{job_id}\0{episode_key}\0{anchor_tick}\0{repeat}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7fffffff


def iter_anchor_repeats(manifest):
    """Yield each exact anchor/repeat pair with its frozen paired seed."""
    repeats = manifest.get("repeats", 1)
    if type(repeats) is not int or not 1 <= repeats <= 2:
        raise ValueError("grouped repeats must be an integer in 1..2")
    for item in manifest.get("anchors", []):
        for repeat in range(repeats):
            yield item, repeat, paired_execution_seed(
                manifest["source_job_id"], manifest["episode_key"], item["control_tick"], repeat)

MAX_ANCHORS = 32
MAX_NPZ_BYTES = 8 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_TIMELINE_BYTES = 1024 * 1024
REMOTE_KIND = "b1k2026_grouped_remote"
REMOTE_INPUT_ROOT = "b1k2026_grouped_inputs"


def validate_native_request(request):
    required = {"kind", "mode", "benchmark", "device", "run", "run_id", "step", "checkpoint_sha256", "gpu", "notes",
                "evaluation_job_id", "episode_key", "observation_tick", "observation_request_sha256"}
    allowed = required | {"grouped_input_snapshot", "grouped_input_manifest_sha256", "repeats",
                          "expected_grouped_input_manifest_sha256"}
    if not isinstance(request, dict) or not required <= set(request) or set(request) - allowed:
        raise ValueError("grouped native request fields are incomplete or unsupported")
    if bool("grouped_input_snapshot" in request) != bool("grouped_input_manifest_sha256" in request):
        raise ValueError("grouped input snapshot and manifest identity must be paired")
    import re
    if "expected_grouped_input_manifest_sha256" in request:
        expected = request["expected_grouped_input_manifest_sha256"]
        if (not isinstance(expected,str) or not re.fullmatch(r"[0-9a-f]{64}",expected)
                or ("grouped_input_manifest_sha256" in request and request["grouped_input_manifest_sha256"] != expected)):
            raise ValueError("grouped input differs from exact preview manifest")
    if (request["kind"] != "n17_validation" or request["mode"] != "grouped_failure_anchor"
            or request["benchmark"] != "b1k2026" or request["device"] != "a100"):
        raise ValueError("registered grouped N1.7 validation request required")
    if request["run"] != request["run_id"] or not re.fullmatch(
            r"b1k2026__v0__v(?:00|01|02|03|04)__train[0-9]{3,}(?:__preflight[0-9]{3,})?",
            str(request["run_id"])):
        raise ValueError("exact registered A100 training run required")
    if type(request["step"]) is not int or not 1 <= request["step"] <= 99_999_999:
        raise ValueError("exact registered checkpoint step required")
    if not re.fullmatch(r"[0-9a-f]{64}", str(request["checkpoint_sha256"])):
        raise ValueError("exact registered checkpoint digest required")
    if type(request["gpu"]) is not int or request["gpu"] not in range(4):
        raise ValueError("explicit A100 GPU index required")
    if not isinstance(request["notes"], str) or not 1 <= len(request["notes"].strip()) <= 500:
        raise ValueError("short grouped validation note required")
    if not re.fullmatch(r"[0-9a-f]{12}", str(request["evaluation_job_id"])):
        raise ValueError("exact registered source evaluation job required")
    if not isinstance(request["episode_key"], str) or not request["episode_key"].startswith("native:"):
        raise ValueError("exact native source episode key required")
    if type(request["observation_tick"]) is not int or request["observation_tick"] < 0:
        raise ValueError("exact source observation tick required")
    if not re.fullmatch(r"[0-9a-f]{64}", str(request["observation_request_sha256"])):
        raise ValueError("exact source observation request SHA required")
    repeats = request.get("repeats", 1)
    if type(repeats) is not int or not 1 <= repeats <= 2:
        raise ValueError("grouped repeats must be an integer in 1..2")
    result = dict(request)
    result["repeats"] = repeats
    return result


def freeze_inputs(root, request, destination):
    """Freeze exact source NPZ bytes and source identities for transport."""
    from workbench.artifacts.grouped_offline_screen import (
        exact_replay_receipts, group_timeline, load_verified_replay, registered_anchor,
    )
    from workbench.artifacts.episode_diagnostics import read_failure

    root = Path(root).resolve(strict=True)
    anchor = registered_anchor(root, request["evaluation_job_id"], request["episode_key"],
                               request["observation_tick"], request["observation_request_sha256"])
    if not anchor["source_language"].get("text_prompt") or not anchor["source_processor"]:
        raise ValueError("source prompt or pinned processor identity unavailable")
    policy = anchor["job"].get("policy_identity") or {}
    source = policy.get("source") or {}
    checkpoint_contract = policy.get("checkpoint") or {}
    if (policy.get("protocol") != "b1k2026_websocket"
            or policy.get("checkpoint_sha256") != anchor["source_checkpoint_sha256"]
            or policy.get("language") != anchor["source_language"]
            or source.get("verified_files") != anchor["source_processor"]
            or checkpoint_contract.get("physical_action_dim") != 23
            or checkpoint_contract.get("valid_action_steps") != 16
            or policy.get("control_mode") not in ("temporal_ensemble", "receeding_horizon")
            or type(policy.get("rtc")) is not bool):
        raise ValueError("source model, processor, language or control identity is incomplete")
    receipts = exact_replay_receipts(anchor["output"],
        {**anchor["job"], "job_id": request["evaluation_job_id"]}, anchor["row"])
    receipts = [item for item in receipts if item.get("status") == "observed"]
    if not receipts or len(receipts) > MAX_ANCHORS:
        raise ValueError("exact NPZ anchor count is outside the 1..32 transfer bound")
    failure = read_failure(anchor["output"], anchor["row"])
    if not failure.get("available") or not failure.get("timeline"):
        raise ValueError("source failure timeline unavailable")
    timeline_bytes = json.dumps(failure["timeline"], ensure_ascii=False,
                                allow_nan=False, separators=(",", ":")).encode()
    if len(timeline_bytes) > MAX_TIMELINE_BYTES:
        raise ValueError("failure timeline exceeds the frozen input bound")

    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    rows, total = [], 0
    for index, item in enumerate(receipts):
        _, verified = load_verified_replay(Path(item["replay_root"]), item["request"],
                                           item["exact_observation"])
        source_npz = Path(item["replay_root"]) / verified["relative"]
        if source_npz.is_symlink() or not source_npz.is_file():
            raise ValueError("exact NPZ is not a regular registered file")
        raw = source_npz.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != verified.get("sha256") or len(raw) > MAX_NPZ_BYTES:
            raise ValueError("NPZ bytes changed or exceed the per-anchor bound")
        total += len(raw)
        if total > MAX_TOTAL_BYTES:
            raise ValueError("grouped NPZ payload exceeds the 64 MiB bound")
        name = f"anchor-{index:02d}.npz"
        (destination / name).write_bytes(raw)
        rows.append(dict(control_tick=item["control_tick"], request_id=item["request_id"],
            observation_sha256=item["observation_sha256"], npz=name, npz_sha256=sha,
            npz_bytes=len(raw), request=item["request"], replay_receipt=verified))
    manifest = dict(schema="b1k2026-grouped-anchor-input-v1",
        source_job_id=request["evaluation_job_id"], episode_key=request["episode_key"],
        source_checkpoint_sha256=anchor["source_checkpoint_sha256"],
        source_language=anchor["source_language"], source_processor=anchor["source_processor"],
        source_model_identity={key: policy.get(key) for key in
            ("version", "method_family", "method", "protocol", "checkpoint_sha256", "control_mode", "rtc")},
        source_training_identity={key: (policy.get("training_identity") or {}).get(key)
                                  for key in ("run_id", "optimizer_step")},
        source_checkpoint_contract={key: checkpoint_contract.get(key) for key in
            ("model_horizon", "valid_action_steps", "physical_action_dim", "raw_state_dim",
             "selected_state_dim", "protocol")},
        control_contract=anchor["job"].get("native_diagnostics") or {},
        paired_instance_id=anchor["row"].get("instance_id") or anchor["row"].get("source_episode_id"),
        paired_source_seed=anchor["row"].get("seed"),
        historical_observation=dict(control_tick=request["observation_tick"],
            request_id=request["observation_request_sha256"]),
        failure_categories=group_timeline(failure["timeline"],
                                           [item["control_tick"] for item in receipts]),
        anchors=rows, total_npz_bytes=total, repeats=request.get("repeats", 1))
    payload = json.dumps(manifest, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()
    (destination / "manifest.json").write_bytes(payload)
    manifest["manifest_sha256"] = hashlib.sha256(payload).hexdigest()
    return manifest


def publish_inputs(training, request):
    """Use existing immutable source_sync transport for a small NPZ bundle."""
    from .training.source_sync import file_manifest, publish

    request = validate_native_request(request)
    with tempfile.TemporaryDirectory(prefix="grouped-anchor-") as temp:
        stage = Path(temp) / "inputs"
        manifest = freeze_inputs(training.root, request, stage)
        if ("expected_grouped_input_manifest_sha256" in request
                and manifest["manifest_sha256"] != request["expected_grouped_input_manifest_sha256"]):
            raise ValueError("grouped input differs from exact preview manifest")
        files = [path for path in stage.iterdir() if path.is_file()]
        transfer = file_manifest(stage, files)
        target = Path(training.live).parent / REMOTE_INPUT_ROOT
        remote = publish(training, transfer, target)
        return {**request, "grouped_input_snapshot": remote,
                "grouped_input_manifest_sha256": manifest["manifest_sha256"]}


def verify_remote_inputs(training, request):
    if ("expected_grouped_input_manifest_sha256" in request
            and request.get("grouped_input_manifest_sha256") != request["expected_grouped_input_manifest_sha256"]):
        raise ValueError("grouped input differs from exact preview manifest")
    root = (Path(training.experiment_root) / "deployments" / REMOTE_INPUT_ROOT).resolve()
    snapshot = Path(request.get("grouped_input_snapshot", "")).resolve(strict=True)
    if snapshot.parent != root or snapshot.is_symlink():
        raise ValueError("grouped input snapshot is outside the fixed A100 input root")
    marker = snapshot / "web_source_manifest.json"
    manifest_path = snapshot / "manifest.json"
    if (marker.is_symlink() or manifest_path.is_symlink()
            or not marker.is_file() or not manifest_path.is_file()):
        raise ValueError("grouped input manifest is missing")
    marker_data = json.loads(marker.read_text())
    raw_manifest = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(raw_manifest).hexdigest()
    if manifest_sha != request.get("grouped_input_manifest_sha256"):
        raise ValueError("grouped input manifest identity mismatch")
    if marker_data.get("files", {}).get("manifest.json") != hashlib.sha256(raw_manifest).hexdigest():
        raise ValueError("published grouped manifest file hash mismatch")
    data = json.loads(raw_manifest)
    if data.get("schema") != "b1k2026-grouped-anchor-input-v1" or not 1 <= len(data.get("anchors", [])) <= MAX_ANCHORS:
        raise ValueError("invalid bounded grouped anchor manifest")
    repeats = request.get("repeats", 1)
    if type(repeats) is not int or not 1 <= repeats <= 2 or data.get("repeats", 1) != repeats:
        raise ValueError("grouped repeats missing or inconsistent")
    for key in ("source_job_id", "episode_key"):
        if request.get(key) is not None and data.get(key) != request[key]:
            raise ValueError("grouped source evaluation identity mismatch")
    historical = data.get("historical_observation") or {}
    if (request.get("observation_tick") is not None
            and (historical.get("control_tick") != request["observation_tick"]
                 or historical.get("request_id") != request.get("observation_request_sha256"))):
        raise ValueError("grouped exact observation request identity mismatch")
    total = 0
    for item in data["anchors"]:
        name = item.get("npz")
        if not isinstance(name, str) or Path(name).name != name or not name.startswith("anchor-"):
            raise ValueError("invalid grouped NPZ name")
        path = snapshot / name
        if path.is_symlink() or path.resolve() != path or not path.is_file():
            raise ValueError("remote grouped NPZ path is not a regular in-snapshot file")
        raw = path.read_bytes()
        total += len(raw)
        if (len(raw) != item.get("npz_bytes") or len(raw) > MAX_NPZ_BYTES
                or hashlib.sha256(raw).hexdigest() != item.get("npz_sha256")
                or marker_data.get("files", {}).get(name) != item.get("npz_sha256")):
            raise ValueError("remote grouped NPZ hash/size mismatch")
    if total > MAX_TOTAL_BYTES or total != data.get("total_npz_bytes"):
        raise ValueError("remote grouped NPZ total size mismatch")
    return snapshot, data


def prepare_a100(training, request):
    """Bind the transferred anchors to a real registered A100 checkpoint."""
    from workbench.jobs.benchmarks import BenchmarkManager

    request = validate_native_request(request)
    snapshot, manifest = verify_remote_inputs(training, request)
    job, plan = training._job({"run": request["run_id"]})
    checkpoint = next((row for row in training._checkpoints(job, plan)
                       if row.get("step") == request.get("step")
                       and row.get("sha") == request.get("checkpoint_sha256")), None)
    if checkpoint is None:
        raise ValueError("target checkpoint is not in the registered A100 training checkpoint index")
    manager = BenchmarkManager(training.root)
    manager.training_adapter = training
    manager.runs = Path(training.experiment_root) / "outputs/benchmarks/web"
    native = dict(kind=REMOTE_KIND, mode="grouped_failure_anchor", gpu=request["gpu"],
        notes=request["notes"], run_id=request["run_id"], step=request["step"],
        checkpoint_sha256=request["checkpoint_sha256"], checkpoint=checkpoint["path"],
        source_job_id=request["evaluation_job_id"], episode_key=request["episode_key"],
        observation_tick=request["observation_tick"],
        observation_request_sha256=request["observation_request_sha256"],
        repeats=request["repeats"],
        grouped_input_snapshot=str(snapshot), grouped_input_manifest_sha256=request["grouped_input_manifest_sha256"])
    return manager.prepare(native)


def start_a100(training, request):
    from workbench.jobs.benchmarks import BenchmarkManager
    manager = BenchmarkManager(training.root)
    manager.training_adapter = training
    manager.runs = Path(training.experiment_root) / "outputs/benchmarks/web"
    plan = prepare_a100(training, request)
    checkpoint = plan["stages"][0]["spec"]["target_checkpoint"]
    return manager.start(dict(kind=REMOTE_KIND, mode="grouped_failure_anchor", gpu=request["gpu"],
        notes=request["notes"], run_id=request["run_id"], step=request["step"],
        checkpoint_sha256=request["checkpoint_sha256"], checkpoint=checkpoint,
        source_job_id=request["evaluation_job_id"], episode_key=request["episode_key"],
        observation_tick=request["observation_tick"],
        observation_request_sha256=request["observation_request_sha256"],
        repeats=request["repeats"],
        grouped_input_snapshot=request["grouped_input_snapshot"],
        grouped_input_manifest_sha256=request["grouped_input_manifest_sha256"]))


def stop_a100(training, request):
    from workbench.jobs.benchmarks import BenchmarkManager
    manager = BenchmarkManager(training.root)
    manager.runs = Path(training.experiment_root) / "outputs/benchmarks/web"
    if request.get("mode") != "grouped_failure_anchor" or not isinstance(request.get("job_id"), str):
        raise ValueError("exact grouped native job identity required")
    row = manager.detail({"run": request["job_id"]}).get("job") or {}
    if row.get("id") != request["job_id"] or row.get("kind") != REMOTE_KIND:
        raise ValueError("job is not a registered grouped A100 diagnostic")
    return manager.stop({"run": request["job_id"]})


def prepare(manager, request):
    """Build the normal detached-worker plan on the A100 host."""
    from benchmarks.b1k2026.diagnostics.offline_workbench import UPSTREAM, REPORT
    from workbench.jobs.benchmarks import local_gpus

    snapshot, _ = verify_remote_inputs(manager.training_adapter, request)
    checkpoint = Path(request["checkpoint"]).resolve(strict=True)
    gpus = local_gpus()
    gpu = next((item for item in gpus if item["index"] == request["gpu"]), None)
    if gpu is None:
        raise ValueError("registered A100 GPU is unavailable")
    spec = dict(kind="b1k2026_offline_diagnostic", mode="grouped_failure_anchor",
        run_id=request["run_id"], step=request["step"], checkpoint_sha256=request["checkpoint_sha256"],
        evaluation_job_id=request["source_job_id"], episode_key=request["episode_key"],
        observation_tick=request["observation_tick"],
        observation_request_sha256=request["observation_request_sha256"],
        repeats=request["repeats"],
        target_checkpoint=str(checkpoint), grouped_input_snapshot=str(snapshot),
        repository_root=str(Path(manager.training_adapter.experiment_root).resolve(strict=True)),
        grouped_input_manifest_sha256=request["grouped_input_manifest_sha256"])
    argv = [str(UPSTREAM / ".venv/bin/python"), "-m", "benchmarks.b1k2026.diagnostics.offline_workbench",
            "--spec", "{run}/offline-spec.json", "--output", "{run}/" + REPORT]
    return dict(config=dict(kind=REMOTE_KIND, mode="grouped_failure_anchor", gpu=request["gpu"],
            run_id=request["run_id"], step=request["step"], checkpoint_sha256=request["checkpoint_sha256"],
            input_manifest_sha256=request["grouped_input_manifest_sha256"], benchmark="b1k2026"),
        title="B1K2026 · A100 离线失败锚点解码", gpu=gpu, required_free_mb=22000,
        ready=gpu["free_mb"] >= 22000, source_files=[
            "benchmarks/b1k2026/diagnostics/offline_workbench.py",
            "benchmarks/b1k2026/offline_policy_diagnostic.py",
            "benchmarks/b1k2026/grouped_offline_remote.py",
            "benchmarks/b1k2026/evaluation/decision_binding.py",
            "workbench/jobs/benchmark_worker.py", "workbench/jobs/benchmarks.py"],
        commands=[argv], stages=[dict(name="独立观测锚点 GR00T N1.7 解码", argv=argv,
            report=REPORT, steps=1, spec_file="offline-spec.json", spec=spec)],
        environment=dict(PYTHONPATH=os.pathsep.join((str(manager.root), str(UPSTREAM))),
            HF_HUB_CACHE="/nvme3/models/.hf-cache/hub", GROOT_HF_LOCAL_FIRST="1",
            GROOT_PATCH_MISTRAL="1"))


def main():
    raise SystemExit("grouped remote module is a Workbench adapter, not a direct CLI")
