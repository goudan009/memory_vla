"""Audit real L2 native captures without executing policies or simulators.

Only terminal evaluation artifacts are read. Missing VLM attention, missing
masks, and unaligned raw masks remain explicit missing values; they are never
converted into zero attention or fabricated heatmaps.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics

import numpy as np


SCHEMA = "b1k2026-l2-paired-native-audit-v1"


def _read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _mean(values):
    values = [float(v) for v in values if _finite(v)]
    return sum(values) / len(values) if values else None


def _median(values):
    values = [float(v) for v in values if _finite(v)]
    return statistics.median(values) if values else None


def _camera_short(name):
    if "zed_link" in name:
        return "头部相机"
    if "left_realsense" in name:
        return "左腕相机"
    if "right_realsense" in name:
        return "右腕相机"
    return name


def _map_stats(weights, rows, cols):
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or len(values) != rows * cols or not np.isfinite(values).all():
        return None
    if np.any(values < 0):
        return None
    mass = float(values.sum())
    sumsq = float(np.square(values).sum())
    edge = np.r_[
        values[:cols],
        values[-cols:],
        values[::cols],
        values[cols - 1::cols],
    ]
    return dict(
        mass=mass,
        baseline=mass / len(values) if mass > 0 else None,
        diffusion=mass * mass / (len(values) * sumsq) if mass > 0 and sumsq > 0 else None,
        edge_enrichment=(
            float(edge.sum()) / mass / (len(edge) / len(values))
            if mass > 0 else None
        ),
    )


def _find_journal(evaluation_root, unit_id):
    name = unit_id + ".json"
    candidates = [
        evaluation_root / "diagnostics" / "native" / name,
        evaluation_root / "env01" / "diagnostics" / "native" / name,
    ]
    candidates.extend(evaluation_root.glob("**/diagnostics/native/" + name))
    unique = []
    for path in candidates:
        if path.is_file() and path not in unique:
            unique.append(path)
    return unique


def _sample_layers(sample):
    capture = sample.get("capture") or {}
    cameras = {
        cam.get("name"): cam
        for cam in capture.get("cameras", [])
        if isinstance(cam, dict) and isinstance(cam.get("name"), str)
    }
    masks = (sample.get("target_masks") or {}).get("cameras") or {}
    metrics = (sample.get("target_masks") or {}).get("metrics") or []
    rows = []
    for layer in capture.get("attention", []):
        layer_name = layer.get("layer")
        if not isinstance(layer_name, str):
            continue
        for weight_map in layer.get("maps", []):
            camera = cameras.get(weight_map.get("name"))
            if camera is None:
                continue
            stats = _map_stats(
                weight_map.get("weights", []),
                int(camera.get("rows", 0)),
                int(camera.get("cols", 0)),
            )
            if stats is None:
                continue
            mask = masks.get(camera.get("name")) or {}
            metric = next(
                (
                    row for row in metrics
                    if row.get("camera") == camera.get("name")
                    and row.get("layer") == layer_name
                ),
                None,
            )
            coverage = mask.get("token_target_coverage")
            aligned = (
                bool(mask.get("alignment"))
                and isinstance(coverage, list)
                and len(coverage) == camera.get("rows", 0) * camera.get("cols", 0)
                and metric is not None
            )
            rows.append(dict(
                layer=layer_name,
                camera=camera.get("name"),
                camera_label=_camera_short(camera.get("name")),
                query_count=layer.get("query_count"),
                context_max_error=layer.get("context_max_error"),
                **stats,
                target_alignment=(
                    "aligned" if aligned
                    else "raw_only_unverified" if mask.get("pixels", 0) > 0
                    else "no_raw_mask" if not mask
                    else "aligned_target_not_visible" if mask.get("alignment")
                    else "unaligned_or_missing_metric"
                ),
                target_visible=metric.get("target_visible") if metric else None,
                target_area=metric.get("target_area") if metric else None,
                target_mass=metric.get("target_mass") if metric else None,
                camera_conditioned_mass=(
                    metric.get("camera_conditioned_mass") if metric else None
                ),
                enrichment=metric.get("enrichment") if metric else None,
                peak_hit=metric.get("peak_hit") if metric else None,
                peak_target_fraction=(
                    metric.get("peak_target_fraction") if metric else None
                ),
            ))
    return rows


def _first_decision(sample):
    layers = _sample_layers(sample)
    masks = (sample.get("target_masks") or {}).get("cameras") or {}
    return dict(
        control_tick=sample.get("control_tick"),
        request_id=sample.get("request_id"),
        observation_sha256=sample.get("observation_sha256"),
        target=(sample.get("target_masks") or {}).get("target"),
        target_stage_id=(sample.get("target_masks") or {}).get("stage_id"),
        cameras=[
            dict(
                name=name,
                label=_camera_short(name),
                raw_pixels=mask.get("pixels"),
                aligned_pixels=mask.get("aligned_pixels"),
                alignment=mask.get("alignment"),
                token_grid_shape=mask.get("token_grid_shape"),
            )
            for name, mask in masks.items()
        ],
        layers=layers,
        vlm_attention_status="not_recorded",
    )


def _aggregate(samples):
    grouped = {}
    for sample in samples:
        for row in _sample_layers(sample):
            grouped.setdefault((row["layer"], row["camera"]), []).append(row)
    output = []
    for (layer, camera), rows in sorted(grouped.items()):
        target_visible = [row for row in rows if row["target_visible"] is True]
        unaligned = [
            row for row in rows
            if row["target_alignment"] != "aligned"
        ]
        output.append(dict(
            layer=layer,
            camera=camera,
            camera_label=_camera_short(camera),
            effective_samples=len(rows),
            target_visible_samples=len(target_visible),
            unavailable_target_samples=len(rows) - len(target_visible),
            unaligned_samples=len(unaligned),
            camera_mass_mean=_mean(row["mass"] for row in rows),
            diffusion_mean=_mean(row["diffusion"] for row in rows),
            edge_enrichment_mean=_mean(row["edge_enrichment"] for row in rows),
            target_area_median=_median(row["target_area"] for row in target_visible),
            camera_conditioned_mass_mean=_mean(
                row["camera_conditioned_mass"] for row in target_visible
            ),
            enrichment_median=_median(row["enrichment"] for row in target_visible),
            enrichment_mean=_mean(row["enrichment"] for row in target_visible),
            peak_hit_mean=_mean(row["peak_hit"] for row in target_visible),
        ))
    return output


def audit_evaluation(path, *, anchor="ep8180-f1377-f1840"):
    evaluation_path = Path(path)
    evaluation = _read_json(evaluation_path)
    records = evaluation.get("stage_records") or []
    matching = [row for row in records if anchor in str(row.get("unit_id", ""))]
    if not matching:
        raise ValueError(f"anchor round {anchor!r} not found")
    # Full-task evaluations use env01/env02 names. The first decision is read
    # from env01 round 1; all ten/eight rounds remain in ``result.rounds``.
    env01 = [row for row in matching if str(row.get("unit_id", "")).startswith("env01-")]
    round_row = (env01 or matching)[0]
    evaluation_root = evaluation_path.parent
    job_path = evaluation_root / "job.json"
    job = _read_json(job_path) if job_path.is_file() else {}
    unit_id = round_row["unit_id"]
    journals = _find_journal(evaluation_root, unit_id)
    result = dict(
        evaluation_path=str(evaluation_path),
        job_path=str(job_path) if job_path.is_file() else None,
        run_id=evaluation.get("run_id"),
        checkpoint_id=evaluation.get("checkpoint_id"),
        checkpoint_sha256=evaluation.get("checkpoint_sha256"),
        workbench_job_id=evaluation.get("workbench_job_id"),
        task_id=evaluation.get("task_id"),
        task=evaluation.get("task"),
        engineering_only=bool(job.get("request", {}).get("engineering_only")),
        engineering_id=job.get("request", {}).get("engineering_id"),
        evaluation_data=evaluation.get("evaluation_data") or {},
        anchor_round=dict(
            unit_id=unit_id,
            seed=round_row.get("seed"),
            attempt=round_row.get("attempt"),
            state_ref=round_row.get("state_ref"),
            steps=round_row.get("steps"),
            sequence_success=round_row.get("sequence_success"),
            stages=round_row.get("stages"),
        ),
        rounds=[
            dict(
                unit_id=row.get("unit_id"),
                seed=row.get("seed"),
                attempt=row.get("attempt"),
                state_ref=row.get("state_ref"),
                steps=row.get("steps"),
                sequence_success=row.get("sequence_success"),
                stages=row.get("stages"),
            )
            for row in records
        ],
        native=dict(
            status="missing",
            journal_paths=[str(item) for item in journals],
            reason="no native journal for anchor round" if not journals else None,
        ),
    )
    if len(journals) == 1:
        journal = _read_json(journals[0])
        identity = journal.get("identity") or {}
        samples = journal.get("samples") or []
        checkpoint_match = (
            identity.get("checkpoint_sha256") == evaluation.get("checkpoint_sha256")
            and job.get("checkpoint_sha256") == evaluation.get("checkpoint_sha256")
        )
        first = _first_decision(samples[0]) if samples else None
        capture_errors = sorted({
            error
            for sample in samples
            for error in (sample.get("capture") or {}).get("errors", [])
        })
        result["native"] = dict(
            status="present" if samples else "empty",
            journal_paths=[str(journals[0])],
            schema=journal.get("schema"),
            identity=identity,
            configuration=journal.get("configuration"),
            requested=journal.get("requested"),
            received=len(samples),
            checkpoint_match=checkpoint_match,
            first_decision=first,
            aggregate_layers=_aggregate(samples),
            capture_errors=capture_errors,
            vlm_attention_status=(
                "recorded"
                if any(row["layer"].startswith("language.") for row in _sample_layers(samples[0]) if samples)
                else "unavailable_not_recorded"
            ),
            geometry_status=dict(
                computed=False,
                reason="缺少已认证相机内参、世界外参及单一物理目标点；不以热图代替几何",
            ),
        )
    return result


def audit_many(paths, *, anchor="ep8180-f1377-f1840"):
    checkpoints = [audit_evaluation(path, anchor=anchor) for path in paths]
    groups = {}
    for row in checkpoints:
        anchor_round = row["anchor_round"]
        key = (
            row["evaluation_data"].get("bundle_sha256"),
            anchor_round.get("state_ref"),
            anchor_round.get("seed"),
        )
        groups.setdefault(key, []).append(row)
    pairings = []
    for (bundle, state_ref, seed), rows in groups.items():
        observations = [
            ((row.get("native") or {}).get("first_decision") or {}).get("observation_sha256")
            for row in rows
        ]
        observations = [value for value in observations if isinstance(value, str)]
        pairings.append(dict(
            bundle_sha256=bundle,
            state_ref=state_ref,
            seed=seed,
            checkpoints=[row["checkpoint_id"] for row in rows],
            same_start_and_seed=len(rows) > 1,
            first_observation_hashes=observations,
            first_observations_identical=(
                len(observations) > 1 and len(set(observations)) == 1
            ),
        ))
    return dict(
        schema=SCHEMA,
        anchor=anchor,
        checkpoints=checkpoints,
        pairings=pairings,
        limitations=[
            "同 state_ref 与 seed 不等于逐像素同观测；首帧 observation_sha256 分别保留。",
            "当前 journal 仅记录 DiT 首个去噪调用的抽样 query，不代表全部 query 或因果贡献。",
            "VLM 末尾视觉 query attention 未记录时保持缺失，不用层激活代替。",
            "原始 mask 未具备 verified processed-image geometry 时不做 aligned enrichment。",
            "缺少相机内外参和单一物理目标点时，不计算米制射線距离。",
        ],
    )
