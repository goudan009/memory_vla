"""Registered Workbench diagnostic jobs: expert labels or local native policy.

No CloudCLI, free-form commands, arbitrary paths, or simulator. Only the
registered Task40 LeRobot v3 split is accepted. Policy weights must already be
published locally; A100-only checkpoints are deliberately rejected here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

KIND = "b1k2026_offline_diagnostic"
MODES = ("expert_labels", "offline_policy", "state_perturbation", "relabel_dataset", "relabel_audit", "relabel_chunk_audit", "relabel_a100", "grouped_failure_anchor")
DATASETS = {
    "task40_native": Path("/nvme3/datasets/b1k2026-v0_0-task40-test04-exp01-run001"),
}
UPSTREAM = Path("/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9")
PYTHON = UPSTREAM / ".venv/bin/python"
SOURCE = "benchmarks/b1k2026/diagnostics/offline_workbench.py"
WORKER = "benchmarks/b1k2026/offline_policy_diagnostic.py"
SOURCES = [SOURCE, WORKER, "benchmarks/b1k2026/data/audit.py",
           "benchmarks/b1k2026/contracts.py", "benchmarks/b1k2026/data/manifest.py",
           "workbench/jobs/benchmark_worker.py", "workbench/jobs/benchmarks.py"]
FIELDS = {"kind", "mode", "gpu", "dataset_id", "split", "episode", "start",
          "count", "stride", "notes", "run_id", "step", "checkpoint_sha256",
          "repeats", "seed", "group", "joint", "perturb_deg", "evaluation_job_id",
          "episode_key", "observation_tick", "observation_request_sha256"}
GROUPS = {"left_arm": (3, 7, 7), "right_arm": (28, 15, 7),
          "torso": (53, 3, 4)}
REPORT = "offline-diagnostic.json"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_request(request):
    if not isinstance(request, dict) or set(request) - FIELDS or request.get("kind") != KIND:
        raise ValueError("unsupported offline diagnostic fields")
    r = dict(request)
    if r.get("mode") == "grouped_failure_anchor":
        required = {"kind", "mode", "gpu", "notes", "run_id", "step", "checkpoint_sha256",
                    "evaluation_job_id", "episode_key", "observation_tick", "observation_request_sha256"}
        if set(r) not in (required, required | {"repeats"}):
            raise ValueError("grouped failure anchor requires exact registered source and checkpoint")
        r.setdefault("repeats", 1)
        if type(r["repeats"]) is not int or not 1 <= r["repeats"] <= 2:
            raise ValueError("grouped repeats must be an integer in 1..2")
        if type(r["gpu"]) is not int or r["gpu"] not in (0, 1):
            raise ValueError("grouped failure anchor supports local 4090/Ada only")
        if not re.fullmatch(r"[0-9a-f]{12}", str(r["evaluation_job_id"])):
            raise ValueError("invalid registered evaluation job id")
        if not isinstance(r["episode_key"], str) or not r["episode_key"].startswith("native:"):
            raise ValueError("exact native episode key required")
        if type(r["observation_tick"]) is not int or r["observation_tick"] < 0:
            raise ValueError("invalid exact observation tick")
        if not re.fullmatch(r"[0-9a-f]{64}", str(r["observation_request_sha256"])):
            raise ValueError("exact observation request SHA required")
        if not isinstance(r["notes"], str) or not 1 <= len(r["notes"]) <= 500:
            raise ValueError("invalid notes")
        if not re.fullmatch(r"b1k2026__v0__v(?:00|01|02|03|04)__train[0-9]{3,5}", str(r["run_id"])):
            raise ValueError("canonical registered training run required")
        if type(r["step"]) is not int or not 1 <= r["step"] <= 99999999:
            raise ValueError("explicit checkpoint step required")
        if not re.fullmatch(r"[0-9a-f]{64}", str(r["checkpoint_sha256"])):
            raise ValueError("exact checkpoint digest required")
        return r
    if r.get("mode") in ("relabel_dataset", "relabel_audit", "relabel_chunk_audit", "relabel_a100"):
        if (set(r) != {"kind", "mode", "gpu", "dataset_id", "notes"} or
                r["dataset_id"] != "task40_native" or type(r["gpu"]) is not int or
                r["gpu"] not in (0, 1) or not isinstance(r["notes"], str) or
                not 1 <= len(r["notes"]) <= 500):
            raise ValueError("registered Task40 full next-state view only")
        return r
    if r.get("mode") not in MODES or r.get("dataset_id") not in DATASETS or r.get("split") not in ("train", "validation"):
        raise ValueError("registered mode, dataset and split required")
    r.setdefault("count", 100)
    r.setdefault("stride", 1)
    r.setdefault("notes", "")
    r.setdefault("group", "left_arm")
    r.setdefault("joint", 6)
    for k, low, high in (("gpu", 0, 15), ("episode", 0, 10**7),
                         ("start", 0, 10**6), ("count", 1, 200),
                         ("stride", 1, 100)):
        if type(r.get(k)) is not int or not low <= r[k] <= high:
            raise ValueError("invalid diagnostic " + k)
    if r["group"] not in GROUPS or type(r["joint"]) is not int or not 1 <= r["joint"] <= GROUPS[r["group"]][2]:
        raise ValueError("invalid joint")
    if not isinstance(r["notes"], str) or len(r["notes"]) > 500:
        raise ValueError("invalid notes")
    model_fields = {"run_id", "step", "checkpoint_sha256", "repeats", "seed", "perturb_deg"}
    if r["mode"] == "expert_labels":
        if set(r) & model_fields:
            raise ValueError("label audit cannot accept model parameters")
    else:
        if not re.fullmatch(r"b1k2026__v0__v(?:00|01|02)__train[0-9]{3,5}", str(r.get("run_id", ""))):
            raise ValueError("canonical registered training run required")
        if type(r.get("step")) is not int or not 1 <= r["step"] <= 99999999:
            raise ValueError("explicit checkpoint step required")
        if not re.fullmatch(r"[0-9a-f]{64}", str(r.get("checkpoint_sha256", ""))):
            raise ValueError("exact checkpoint digest required")
        r.setdefault("repeats", 1)
        r.setdefault("seed", 42)
        if type(r["repeats"]) is not int or not 1 <= r["repeats"] <= 16 or r["repeats"] * r["count"] > 400:
            raise ValueError("inference budget exceeded")
        if type(r["seed"]) is not int or not 0 <= r["seed"] < 2**31 - 1000:
            raise ValueError("invalid seed")
        if r["mode"] == "state_perturbation":
            delta = r.get("perturb_deg")
            if type(delta) not in (int, float) or not 0 < abs(delta) <= 10 or r["repeats"] * r["count"] > 200:
                raise ValueError("bounded nonzero perturbation required")
        elif "perturb_deg" in r:
            raise ValueError("perturbation requires its own mode")
    return r


def dataset_view(r):
    root = DATASETS[r["dataset_id"]].resolve(strict=True)
    manifest_path = root / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("benchmark") != "b1k2026" or manifest.get("schema") != "native-v3-split-v1":
        raise ValueError("invalid registered split manifest")
    info = manifest["views"][r["split"]]
    view = (root / r["split"]).resolve(strict=True)
    if Path(info["path"]).resolve(strict=True) != view or r["episode"] not in info["episodes"]:
        raise ValueError("episode absent from registered split")
    return view, manifest_path, info


def checkpoint_path(root, r):
    # Resolve only canonical registered artifact paths, never a caller path.
    _, _, version, train = r["run_id"].split("__")
    base = (root / "Output/B1k2026/v0").resolve(strict=True)
    target = base / version / train / ("step%06d" % r["step"]) / "checkpoint"
    if not target.is_dir():
        raise ValueError("checkpoint not present on this host; A100-only model requires remote diagnostic support")
    checkpoint = target.resolve(strict=True)
    if not checkpoint.is_relative_to(base):
        raise ValueError("checkpoint escapes registered output root")
    meta = json.loads((checkpoint / "checkpoint_manifest.json").read_text())
    if meta.get("run_id") != r["run_id"] or meta.get("optimizer_step") != r["step"] or meta.get("checkpoint_sha256") != r["checkpoint_sha256"]:
        raise ValueError("checkpoint identity mismatch")
    return checkpoint


def prepare(manager, request):
    from workbench.jobs.benchmarks import local_gpus
    r = validate_request(request)
    if r["mode"] == "grouped_failure_anchor":
        from workbench.artifacts.grouped_offline_screen import registered_anchor
        anchor = registered_anchor(manager.root, r["evaluation_job_id"], r["episode_key"],
                                  r["observation_tick"], r["observation_request_sha256"])
        target = checkpoint_path(manager.root, r)
        if r["gpu"] not in (0, 1):
            raise ValueError("A100/native remote grouped screen is unsupported")
        if anchor["request"].get("observation_sha256") != r["observation_request_sha256"]:
            raise ValueError("observation request fingerprint changed")
        source_hash = anchor["source_checkpoint_sha256"]
        if not isinstance(source_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", source_hash):
            raise ValueError("source evaluation checkpoint identity unavailable")
        language = anchor["source_language"]
        if not isinstance(language, dict) or not isinstance(language.get("text_prompt"), str) or not language["text_prompt"]:
            raise ValueError("source language.text_prompt unavailable")
        processor = anchor["source_processor"]
        if not isinstance(processor, dict) or not processor:
            raise ValueError("source native processor identity unavailable")
        manifest = {
            "schema": "b1k2026-grouped-failure-anchor-v1",
            "evaluation_job_id": r["evaluation_job_id"], "episode_key": r["episode_key"],
            "observation_tick": r["observation_tick"],
            "observation_request_sha256": r["observation_request_sha256"],
            "source_checkpoint_sha256": source_hash,
            "target_checkpoint_sha256": r["checkpoint_sha256"],
            "language": language, "processor_files": processor,
            "target_checkpoint": str(target),
            "source_output": str(anchor["output"]),
            "source_row": anchor["row"],
        }
        manifest_path = manager.root / "outputs" / "benchmarks" / "offline-anchor-source.json"
        # This path is only a preview-local source descriptor; the worker copies
        # the frozen bytes into its run directory before execution.
        spec = {**r, "anchor_manifest": manifest}
        gpu = next((g for g in local_gpus() if g["index"] == r["gpu"]), None)
        if gpu is None:
            raise ValueError("explicit registered local device required")
        argv = [str(PYTHON), "-m", "benchmarks.b1k2026.diagnostics.offline_workbench",
                "--spec", "{run}/offline-spec.json", "--output", "{run}/" + REPORT]
        return dict(config={**r, "benchmark": "b1k2026", "category": "grouped_failure_anchor"},
            title="B1K2026 · 离线失败类别锚点原生推理", gpu=gpu,
            required_free_mb=22000, ready=gpu["free_mb"] >= 22000,
            source_files=SOURCES + ["workbench/artifacts/grouped_offline_screen.py"],
            commands=[argv], stages=[dict(name="失败类别单锚点原生推理", argv=argv,
                report=REPORT, steps=1, spec_file="offline-spec.json", spec=spec)],
            environment=dict(PYTHONPATH=os.pathsep.join((str(manager.root), str(UPSTREAM))),
                             HF_HUB_CACHE="/nvme3/models/.hf-cache/hub",
                             GROOT_HF_LOCAL_FIRST="1", GROOT_PATCH_MISTRAL="1"))
    if r["mode"] == "relabel_dataset":
        from benchmarks.b1k2026.data.realized_actions import DESTINATION
        if DESTINATION.exists():
            raise ValueError("corrected dataset already published")
        manifest_path = DATASETS[r["dataset_id"]] / "data_manifest.json"
        sources = SOURCES + ["benchmarks/b1k2026/data/realized_actions.py"]
    elif r["mode"] in ("relabel_audit", "relabel_chunk_audit", "relabel_a100"):
        from benchmarks.b1k2026.data.realized_actions import DESTINATION
        manifest_path = DATASETS[r["dataset_id"]] / "data_manifest.json"
        if not (DESTINATION / "data_manifest.json").is_file():
            raise ValueError("published corrected view required")
        sources = SOURCES + ["benchmarks/b1k2026/data/realized_actions.py", "benchmarks/b1k2026/data/realized_audit.py"]
        if r["mode"] == "relabel_chunk_audit":
            sources += ["benchmarks/b1k2026/data/realized_chunk_audit.py", "benchmarks/b1k2026/relative_quantile.py"]
        if r["mode"] == "relabel_a100":
            sources += ["benchmarks/b1k2026/data/realized_a100.py", "benchmarks/b1k2026/data/remote_qnext.py", "benchmarks/b1k2026/relative_quantile.py"]
    else:
        view, manifest_path, _ = dataset_view(r)
        sources = SOURCES
    if not PYTHON.is_file():
        raise ValueError("pinned local native Python environment unavailable")
    gpu = next((g for g in local_gpus() if g["index"] == r["gpu"]), None)
    if gpu is None:
        raise ValueError("explicit registered local device required")
    spec = {**r, "dataset_manifest_sha256": digest(manifest_path),
            "source_sha256": hashlib.sha256("".join(digest(manager.root / p) for p in sources).encode()).hexdigest()}
    if r["mode"] == "relabel_a100":
        from benchmarks.b1k2026.data.remote_qnext import deployment
        spec["a100_source"] = deployment(manager.root)
    # The CPU audit uses the standard benchmark lifecycle, but no CUDA work.
    if r["mode"] not in ("expert_labels", "relabel_dataset", "relabel_audit", "relabel_chunk_audit", "relabel_a100"):
        checkpoint_path(manager.root, r)
    budget = 0 if r["mode"] in ("expert_labels", "relabel_dataset", "relabel_audit", "relabel_chunk_audit", "relabel_a100") else 22000
    argv = [str(PYTHON), "-m", "benchmarks.b1k2026.diagnostics.offline_workbench",
            "--spec", "{run}/offline-spec.json", "--output", "{run}/" + REPORT]
    return dict(config={**r, "benchmark": "b1k2026", "category": "research_diagnostic"},
        title=("B1K2026 · 数据修正 · task40-realized-qnext-v001" if r["mode"] == "relabel_dataset" else "B1K2026 · qnext-v001 异常值与逐帧验收" if r["mode"] == "relabel_audit" else "B1K2026 · qnext-v001 16步动作与归一化闭环验收" if r["mode"] == "relabel_chunk_audit" else "B1K2026 · A100 qnext数据接入与验收" if r["mode"] == "relabel_a100" else "B1K2026 · 离线诊断 · " + r["mode"]), gpu=gpu,
        required_free_mb=budget, ready=gpu["free_mb"] >= budget,
        source_files=sources, commands=[argv],
        stages=[dict(name="全量动作标签修正与统计重算" if r["mode"] == "relabel_dataset" else "离线诊断", argv=argv, report=REPORT, steps=r.get("count", 200),
                     spec_file="offline-spec.json", spec=spec)],
        environment=dict(PYTHONPATH=os.pathsep.join((str(manager.root), str(UPSTREAM))),
                         HF_HUB_CACHE="/nvme3/models/.hf-cache/hub",
                         GROOT_HF_LOCAL_FIRST="1", GROOT_PATCH_MISTRAL="1"))


def label_audit(r, view, info):
    import numpy as np
    import pyarrow.parquet as pq
    from benchmarks.b1k2026.data.audit import episode_rows
    from benchmarks.b1k2026.offline_policy_diagnostic import summarize

    episode = next((e for e in episode_rows(view) if e["episode_index"] == r["episode"]), None)
    if episode is None:
        raise ValueError("physical episode absent")
    length = int(episode["length"])
    frames = np.arange(r["start"], r["start"] + r["count"] * r["stride"], r["stride"])
    if frames[-1] + 15 >= length:
        raise ValueError("full label horizon unavailable")
    meta = json.loads((view / "meta/info.json").read_text())
    rel = meta["data_path"].format(chunk_index=episode["data/chunk_index"],
                                    file_index=episode["data/file_index"])
    path = (view / rel).resolve(strict=True)
    if not path.is_relative_to(view) or digest(path) != info["files"].get(rel):
        raise ValueError("registered physical parquet digest mismatch")
    table = pq.read_table(path, columns=["frame_index", "episode_index", "task_index",
                                         "observation.state", "action"],
                          filters=[("episode_index", "=", r["episode"])])
    if len(table) != length or table["frame_index"].to_pylist() != list(range(length)) or set(table["task_index"].to_pylist()) != {40}:
        raise ValueError("unexpected physical episode ordering/task")
    q = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    a = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    if q.shape != (length, 61) or a.shape != (length, 23) or not np.isfinite(q).all() or not np.isfinite(a).all():
        raise ValueError("invalid physical state/action layout")
    result = {}
    for g, (s, p, d) in GROUPS.items():
        target = a[frames[:, None] + np.arange(16), p:p+d]
        anchor = q[frames, s:s+d]
        residual = target[:, None] - anchor[:, None, None]
        stat = summarize(residual)
        result[g] = {
            "mean_deg": stat["mean_deg"][0],
            "std_deg": stat["std_deg"][0],
            "positive_fraction": stat["positive_fraction"][0],
            "negative_fraction": stat["negative_fraction"][0],
            "static_target_anchor_count_per_joint": (np.ptp(np.rad2deg(target), axis=1) <= .1).sum(axis=0).tolist(),
        }
    g = r["group"]
    s, p, d = GROUPS[g]
    j = r["joint"] - 1
    target = a[frames[:, None] + np.arange(16), p+j:p+j+1]
    anchor = q[frames, s+j:s+j+1]
    mask = np.ptp(np.rad2deg(target), axis=1)[:, 0] <= .1
    static = summarize((target[:, None] - anchor[:, None, None])[mask]) if mask.any() else None
    return {
        "passed": True, "mode": "expert_labels", "episode": r["episode"],
        "split": r["split"], "frame_start": int(frames[0]), "frame_end": int(frames[-1]),
        "anchor_count": len(frames), "group": g, "joint": r["joint"],
        "groups_first_step": result,
        "static_anchor_count": int(mask.sum()),
        "static_selected_joint_first_step": None if static is None else
          {k: static[k][0][0] for k in ("mean_deg", "std_deg", "positive_fraction", "negative_fraction")},
        "physical_parquet_sha256": info["files"][rel],
        "semantics": "expert absolute command minus observed joint position; static means command range <= 0.1 degree across 16 frames",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    if (spec.get("mode") == "grouped_failure_anchor"
            and spec.get("grouped_input_snapshot") is not None):
        from benchmarks.b1k2026.offline_policy_diagnostic import run_grouped_remote_payload
        run_grouped_remote_payload(spec, args.output)
        return
    r = validate_request({k: v for k, v in spec.items() if k in FIELDS})
    if r["mode"] == "grouped_failure_anchor":
        from benchmarks.b1k2026.offline_policy_diagnostic import run_grouped_failure_anchor
        run_grouped_failure_anchor(spec, args.output)
        return
    if r["mode"] == "relabel_a100":
        from benchmarks.b1k2026.data.remote_qnext import run
        run(spec["a100_source"], args.output)
        return
    if r["mode"] == "relabel_chunk_audit":
        from benchmarks.b1k2026.data.realized_chunk_audit import audit
        manifest_path = DATASETS[r["dataset_id"]] / "data_manifest.json"
        if digest(manifest_path) != spec["dataset_manifest_sha256"]:
            raise ValueError("source dataset manifest changed after preview")
        audit(manifest_path, UPSTREAM, args.output)
        return
    if r["mode"] == "relabel_audit":
        from benchmarks.b1k2026.data.realized_audit import audit
        manifest_path = DATASETS[r["dataset_id"]] / "data_manifest.json"
        if digest(manifest_path) != spec["dataset_manifest_sha256"]:
            raise ValueError("source dataset manifest changed after preview")
        audit(manifest_path, args.output)
        return
    if r["mode"] == "relabel_dataset":
        from benchmarks.b1k2026.data.realized_actions import build
        manifest_path = DATASETS[r["dataset_id"]] / "data_manifest.json"
        if digest(manifest_path) != spec["dataset_manifest_sha256"]:
            raise ValueError("source dataset manifest changed after preview")
        build(manifest_path, UPSTREAM, args.output)
        return
    view, manifest_path, info = dataset_view(r)
    if digest(manifest_path) != spec["dataset_manifest_sha256"]:
        raise ValueError("dataset manifest changed after preview")
    if r["mode"] == "expert_labels":
        result = label_audit(r, view, info)
        result["dataset_manifest_sha256"] = spec["dataset_manifest_sha256"]
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(temporary, args.output)
    else:
        from benchmarks.b1k2026.offline_policy_diagnostic import run
        root = Path(__file__).resolve().parents[3]
        cp = checkpoint_path(root, r)
        run(argparse.Namespace(checkpoint=str(cp), checkpoint_sha=r["checkpoint_sha256"],
            dataset=str(view), episode=r["episode"], start=r["start"], count=r["count"],
            stride=r["stride"], repeats=r["repeats"], seed=r["seed"], device="cuda:0",
            deadband_deg=.01, static_deg=.1, perturb_deg=r.get("perturb_deg", 0),
            group=r["group"], joint=r["joint"], output=str(args.output.with_name("offline-evidence.json")),
            summary=str(args.output)))


if __name__ == "__main__":
    main()
