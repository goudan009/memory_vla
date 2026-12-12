"""Build a non-destructive ACT view of a split B1K-2026 LeRobot v3 dataset.

The upstream B1K dataset uses global episode identifiers (for example 8000)
and absolute frame indices.  LeRobot v0.5.2 indexes its episode metadata with
zero-based positions, so those identifiers cannot be passed through unchanged.
This module writes small ACT-specific tabular shards and metadata while linking
the original videos.  Source rows and source files are never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ACTION_SEMANTICS = "native_dataset_action_v1"
ACTION_SEMANTICS_EVIDENCE = "Output/B1k2026/v0/v00/workflow/cloud-handoff-v078.md"
IMAGE_STATS_SOURCE = "lerobot.utils.constants.IMAGENET_STATS"
IMAGENET_STATS = {
    "mean": [[[0.485]], [[0.456]], [[0.406]]],
    "std": [[[0.229]], [[0.224]], [[0.225]]],
}
CAMERA_MAP = {
    "observation.rgb.zed_link_camera_0": "observation.images.head",
    "observation.rgb.left_realsense_link_camera_0": "observation.images.left_wrist",
    "observation.rgb.right_realsense_link_camera_0": "observation.images.right_wrist",
}
CAMERA_SHAPES = {
    "observation.images.head": (720, 720),
    "observation.images.left_wrist": (480, 480),
    "observation.images.right_wrist": (480, 480),
}
STATE_COMPONENTS = (
    ("base_qvel", 0, 3),
    ("torso", 53, 57),
    ("left_arm", 3, 10),
    ("left_gripper", 24, 26),
    ("right_arm", 28, 35),
    ("right_gripper", 49, 51),
)
STATE_NAMES = tuple(
    f"{name}.{index - start}"
    for name, start, end in STATE_COMPONENTS
    for index in range(start, end)
)
STATE_VIEW_RANGES = {}
_state_offset = 0
for _state_name, _state_start, _state_end in STATE_COMPONENTS:
    STATE_VIEW_RANGES[_state_name] = (_state_offset, _state_offset + _state_end - _state_start)
    _state_offset += _state_end - _state_start
ACT_REQUIRED_DATA_COLUMNS = (
    "action",
    "observation.state",
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
)
ACT_DATA_COLUMNS = (
    "action",
    "observation.state",
    "timestamp",
    "frame_index",
    "episode_index",
    "source_episode_id",
    "index",
    "source_index",
    "task_index",
)
ACT_FEATURES = (
    "action",
    "observation.state",
    *CAMERA_MAP.values(),
    "timestamp",
    "frame_index",
    "episode_index",
    "source_episode_id",
    "index",
    "source_index",
    "task_index",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_symlink(target: Path, link: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        if link.is_symlink() and link.resolve() == target.resolve():
            return
        raise ValueError(f"ACT view video path already exists with another target: {link}")
    link.symlink_to(target.resolve())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_source(
    root: Path,
    *,
    act_view: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    info = _json(root / "meta/info.json")
    modality = _json(root / "meta/modality.json")
    _require(info.get("codebase_version") == "v3.0", "ACT view requires LeRobot v3.0 metadata")
    _require(info.get("fps") == 30, "ACT Task40 view requires the recorded 30 Hz contract")
    features = info.get("features", {})
    missing_data_features = [
        name for name in ACT_REQUIRED_DATA_COLUMNS if name not in features
    ]
    _require(
        not missing_data_features,
        "source metadata is missing required ACT data features: "
        + ", ".join(missing_data_features),
    )
    _require(features.get("action", {}).get("shape") == [23], "source action must be 23D")
    state_shape = 25 if act_view else 61
    _require(
        features.get("observation.state", {}).get("shape") == [state_shape],
        f"{'ACT view' if act_view else 'source'} observation.state must be {state_shape}D",
    )
    camera_keys = CAMERA_MAP.items() if not act_view else (
        (source_key, target_key) for source_key, target_key in CAMERA_MAP.items()
    )
    for source_key, target_key in camera_keys:
        feature = features.get(source_key if not act_view else target_key, {})
        _require(feature.get("dtype") == "video", f"missing video: {source_key if not act_view else target_key}")
        _require(
            tuple(feature.get("shape", ())) == (*CAMERA_SHAPES[target_key], 3),
            f"camera resolution changed: {source_key if not act_view else target_key}",
        )
    view_start = 0
    _require(
        list(modality.get("state", {}))
        == [component for component, _, _ in STATE_COMPONENTS],
        "state modality order differs from the verified N1.7 contract",
    )
    for component, start, end in STATE_COMPONENTS:
        expected = {"start": view_start, "end": view_start + end - start} if act_view else {
            "start": start,
            "end": end,
        }
        spec = modality.get("state", {}).get(component)
        _require(spec == expected, f"state mapping changed: {component}")
        view_start += end - start
    _require(sum(end - start for _, start, end in STATE_COMPONENTS) == 25, "ACT state must be 25D")
    return info, modality


def _select_state(values: list[float]) -> list[float]:
    _require(len(values) == 61, "source state row is not 61D")
    return [values[index] for _, start, end in STATE_COMPONENTS for index in range(start, end)]


def _selected_stats(stats: dict[str, Any]) -> dict[str, Any]:
    state = stats.get("observation.state")
    _require(isinstance(state, dict), "train metadata is missing observation.state statistics")
    selected_state: dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(value, list) and len(value) == 61:
            selected_state[key] = [
                value[index]
                for _, start, end in STATE_COMPONENTS
                for index in range(start, end)
            ]
        else:
            selected_state[key] = value
    action = stats.get("action")
    _require(
        isinstance(action, dict)
        and isinstance(action.get("mean"), list)
        and len(action["mean"]) == 23,
        "train metadata is missing the native 23D action statistics",
    )
    selected: dict[str, Any] = {
        "observation.state": selected_state,
        "action": action,
    }
    for camera in CAMERA_MAP.values():
        # LeRobotDataset expects official ImageNet channel statistics for
        # visual features. They are fixed constants, not dataset-derived
        # validation statistics and not zero-filled placeholders.
        selected[camera] = {
            "mean": [list(channel) for channel in IMAGENET_STATS["mean"]],
            "std": [list(channel) for channel in IMAGENET_STATS["std"]],
        }
    return selected


def _episode_tables(root: Path) -> list[Any]:
    import pyarrow.parquet as pq

    paths = sorted((root / "meta/episodes").glob("*/*.parquet"))
    _require(bool(paths), f"episode metadata is missing: {root}")
    return [pq.read_table(path) for path in paths]


def _build_split(
    source: Path,
    output: Path,
    *,
    train_stats: dict[str, Any] | None,
    train_stats_path: Path,
) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    info, modality = _validate_source(source)
    episodes = pa.concat_tables(_episode_tables(source)).to_pylist()
    _require(episodes, f"no episode metadata in {source}")
    source_ids = [int(row["episode_index"]) for row in episodes]
    base_id = source_ids[0]
    expected_ids = list(range(base_id, base_id + len(source_ids)))
    _require(source_ids == expected_ids, f"source episode ids are not contiguous: {source}")
    _require(
        int(info["total_episodes"]) == len(episodes),
        f"episode count mismatch in {source}",
    )

    source_index_base = min(int(row["dataset_from_index"]) for row in episodes)
    source_files = sorted((source / "data").glob("*/*.parquet"))
    _require(bool(source_files), f"no parquet data files in {source}")
    for source_file in source_files:
        names = set(pq.ParquetFile(source_file).schema_arrow.names)
        missing = [name for name in ACT_REQUIRED_DATA_COLUMNS if name not in names]
        _require(
            not missing,
            f"missing required ACT data columns in {source_file}: " + ", ".join(missing),
        )

    output.mkdir(parents=True, exist_ok=False)
    for source_file in source_files:
        relative = source_file.relative_to(source)
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        parquet = pq.ParquetFile(source_file)
        writer = None
        rows = 0
        try:
            for batch in parquet.iter_batches(
                batch_size=32768,
                columns=list(ACT_REQUIRED_DATA_COLUMNS),
            ):
                table = pa.Table.from_batches([batch])
                source_values = pc.cast(table["episode_index"], pa.int64()).to_pylist()
                episode_values = [value - base_id for value in source_values]
                source_index_values = pc.cast(table["index"], pa.int64()).to_pylist()
                index_values = [value - source_index_base for value in source_index_values]
                state_values = [_select_state(value) for value in table["observation.state"].to_pylist()]
                table = table.set_column(
                    table.schema.get_field_index("episode_index"),
                    pa.field("episode_index", pa.int64()),
                    pa.array(episode_values, type=pa.int64()),
                )
                table = table.set_column(
                    table.schema.get_field_index("observation.state"),
                    pa.field("observation.state", table.schema.field("observation.state").type),
                    pa.array(state_values, type=table.schema.field("observation.state").type),
                )
                table = table.set_column(
                    table.schema.get_field_index("task_index"),
                    pa.field("task_index", pa.int64()),
                    pa.array([0] * table.num_rows, type=pa.int64()),
                )
                table = table.set_column(
                    table.schema.get_field_index("index"),
                    pa.field("index", pa.int64()),
                    pa.array(index_values, type=pa.int64()),
                )
                table = table.append_column(
                    pa.field("source_episode_id", pa.int64()),
                    pa.array(source_values, type=pa.int64()),
                )
                table = table.append_column(
                    pa.field("source_index", pa.int64()),
                    pa.array(source_index_values, type=pa.int64()),
                )
                table = table.select(list(ACT_DATA_COLUMNS))
                if writer is None:
                    writer = pq.ParquetWriter(target, table.schema, compression="snappy")
                writer.write_table(table)
                rows += table.num_rows
        finally:
            if writer is not None:
                writer.close()
        _require(rows > 0, f"empty source data file: {source_file}")

    episode_rows = []
    linked_videos: dict[str, str] = {}
    for episode in episodes:
        row = dict(episode)
        source_episode_id = int(row["episode_index"])
        row["source_episode_id"] = source_episode_id
        row["episode_index"] = source_episode_id - base_id
        row["source_dataset_from_index"] = int(row["dataset_from_index"])
        row["source_dataset_to_index"] = int(row["dataset_to_index"])
        row["dataset_from_index"] = int(row["dataset_from_index"]) - source_index_base
        row["dataset_to_index"] = int(row["dataset_to_index"]) - source_index_base
        row["task_index"] = 0
        for source_key, target_key in CAMERA_MAP.items():
            for suffix in ("chunk_index", "file_index", "from_timestamp", "to_timestamp"):
                source_column = f"videos/{source_key}/{suffix}"
                target_column = f"videos/{target_key}/{suffix}"
                _require(source_column in row, f"episode metadata missing {source_column}")
                row[target_column] = row.pop(source_column)
            chunk = int(row[f"videos/{target_key}/chunk_index"])
            file_index = int(row[f"videos/{target_key}/file_index"])
            source_video = source / "videos" / source_key / f"chunk-{chunk:03d}" / f"file-{file_index:03d}.mp4"
            _require(source_video.exists(), f"source video is missing: {source_video}")
            target_video = output / "videos" / target_key / f"chunk-{chunk:03d}" / f"file-{file_index:03d}.mp4"
            _atomic_symlink(source_video, target_video)
            linked_videos[str(target_video.relative_to(output))] = str(source_video.resolve())
        episode_rows.append(row)

    episode_fields = []
    first = episode_rows[0]
    for name in first:
        values = [row[name] for row in episode_rows]
        if name == "tasks":
            field_type = pa.list_(pa.string())
        elif name.endswith("timestamp") or name.endswith("to_timestamp"):
            field_type = pa.float64()
        elif name.endswith("annotation_path") or name == "annotation_path":
            field_type = pa.string()
        elif isinstance(values[0], str):
            field_type = pa.string()
        else:
            field_type = pa.int64()
        episode_fields.append(pa.field(name, field_type))
    episode_table = pa.Table.from_pylist(episode_rows, schema=pa.schema(episode_fields))
    episode_target = output / "meta/episodes/chunk-000/file-000.parquet"
    episode_target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(episode_table, episode_target, compression="snappy")

    tasks = pq.read_table(source / "meta/tasks.parquet").to_pylist()
    _require(len(tasks) == 1, "ACT single-task view requires exactly one task")
    task_table = pa.Table.from_pylist(
        [{"task_index": 0, "task": tasks[0]["task"]}],
        schema=pa.schema([pa.field("task_index", pa.int64()), pa.field("task", pa.string())]),
    )
    pq.write_table(task_table, output / "meta/tasks.parquet", compression="snappy")

    features = {}
    for name in ACT_FEATURES:
        if name in CAMERA_MAP.values():
            source_key = next(key for key, value in CAMERA_MAP.items() if value == name)
            features[name] = dict(info["features"][source_key])
        elif name == "observation.state":
            features[name] = dict(
                dtype="float32",
                shape=[25],
                names=[None],
            )
        elif name == "source_episode_id":
            features[name] = dict(dtype="int64", shape=[1], names=[None])
        elif name == "source_index":
            features[name] = dict(dtype="int64", shape=[1], names=[None])
        elif name in info["features"]:
            features[name] = dict(info["features"][name])
    total_frames = sum(int(episode["length"]) for episode in episodes)
    view_info = dict(info)
    view_info.update(
        features=features,
        total_episodes=len(episodes),
        total_frames=total_frames,
        total_tasks=1,
        splits={output.name: f"0:{len(episodes)}"},
        total_videos=len(linked_videos),
    )
    _write_json(output / "meta/info.json", view_info)

    source_stats = train_stats if train_stats is not None else _json(source / "meta/stats.json")
    _write_json(output / "meta/stats.json", _selected_stats(source_stats))

    modality_view = dict(modality)
    modality_view["state"] = {
        name: {"start": start, "end": end}
        for name, (start, end) in STATE_VIEW_RANGES.items()
    }
    modality_view["action"] = dict(modality["action"])
    modality_view["video"] = {
        camera_name: {"original_key": source_key}
        for camera_name, source_key in zip(
            ("head", "left_wrist", "right_wrist"),
            CAMERA_MAP,
        )
    }
    _write_json(output / "meta/modality.json", modality_view)
    return dict(
        path=str(output),
        split=output.name,
        source=str(source),
        source_episode_ids=source_ids,
        view_episode_ids=list(range(len(episodes))),
        episode_count=len(episodes),
        frames=total_frames,
        source_index_base=source_index_base,
        fps=30,
        action_shape=[23],
        state_shape=[25],
        state_components=[
            dict(name=name, source_start=start, source_end=end, view_start=view_start)
            for name, start, end in STATE_COMPONENTS
            for view_start in (STATE_VIEW_RANGES[name][0],)
        ],
        state_names=list(STATE_NAMES),
        cameras={source_key: target_key for source_key, target_key in CAMERA_MAP.items()},
        action_semantics=ACTION_SEMANTICS,
        image_statistics_source=IMAGE_STATS_SOURCE,
        statistics_source=str(train_stats_path),
        linked_videos=dict(sorted(linked_videos.items())),
    )


def build_act_view(
    source_root: str | Path,
    output_root: str | Path,
    *,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build ``train`` and ``validation`` ACT roots from a split source."""

    source_root = Path(source_root).resolve(strict=True)
    output_root = Path(output_root).resolve()
    if output_root.exists():
        raise FileExistsError(f"ACT view output already exists: {output_root}")
    manifest_file = Path(manifest_path or source_root / "data_manifest.json").resolve(strict=True)
    manifest = _json(manifest_file)
    train = source_root / "train"
    validation = source_root / "validation"
    _require(train.is_dir() and validation.is_dir(), "source must contain train and validation roots")

    source_info, _ = _validate_source(train)
    validation_info, _ = _validate_source(validation)
    import pyarrow as pa

    train_episode_count = len(pa.concat_tables(_episode_tables(train)))
    validation_episode_count = len(pa.concat_tables(_episode_tables(validation)))
    _require(int(source_info["total_episodes"]) == train_episode_count, "train episode count mismatch")
    _require(
        int(validation_info["total_episodes"]) == validation_episode_count,
        "validation episode count mismatch",
    )
    _require((train_episode_count, validation_episode_count) == (180, 20), "Task40 split must be 180/20")

    source_files = {
        str(path.relative_to(source_root)): dict(size=path.stat().st_size, sha256=file_sha256(path))
        for root in (train, validation)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix in (".json", ".parquet") and not path.is_symlink()
    }
    output_root.mkdir(parents=True)
    train_stats_path = train / "meta/stats.json"
    train_receipt = _build_split(
        train,
        output_root / "train",
        train_stats=None,
        train_stats_path=train_stats_path,
    )
    validation_receipt = _build_split(
        validation,
        output_root / "validation",
        train_stats=_json(train_stats_path),
        train_stats_path=train_stats_path,
    )
    receipt = dict(
        schema="b1k2026-act-view-v2",
        method_family="ACT",
        benchmark="b1k2026",
        task=40,
        source_manifest=str(manifest_file),
        source_manifest_sha256=file_sha256(manifest_file),
        source_manifest_schema=manifest.get("schema"),
        source_files=source_files,
        views=dict(train=train_receipt, validation=validation_receipt),
        action_semantics=ACTION_SEMANTICS,
        action_semantics_verified=True,
        action_semantics_evidence=ACTION_SEMANTICS_EVIDENCE,
        image_statistics_source=IMAGE_STATS_SOURCE,
        relative_absolute_actions_available=False,
        language_input=False,
        train_statistics_only=True,
    )
    _write_json(output_root / "act_view_manifest.json", receipt)
    return receipt


def inspect_view(output_root: str | Path) -> dict[str, Any]:
    """Read and cross-check a generated ACT view without importing LeRobot."""

    import pyarrow.parquet as pq

    root = Path(output_root).resolve(strict=True)
    receipt = _json(root / "act_view_manifest.json")
    _require(
        receipt.get("action_semantics") == ACTION_SEMANTICS
        and receipt.get("action_semantics_verified") is True
        and receipt.get("action_semantics_evidence") == ACTION_SEMANTICS_EVIDENCE,
        "ACT action semantics receipt is missing or unverified",
    )
    summary = {}
    for split in ("train", "validation"):
        split_root = root / split
        info, _ = _validate_source(split_root, act_view=True)
        stats = _json(split_root / "meta/stats.json")
        _require(
            isinstance(stats.get("observation.state"), dict)
            and len(stats["observation.state"].get("mean", [])) == 25,
            f"{split} statistics are missing the 25D observation.state mean",
        )
        _require(
            isinstance(stats.get("action"), dict)
            and len(stats["action"].get("mean", [])) == 23,
            f"{split} statistics are missing the 23D action mean",
        )
        for camera in CAMERA_MAP.values():
            camera_stats = stats.get(camera)
            _require(
                isinstance(camera_stats, dict)
                and camera_stats.get("mean") == IMAGENET_STATS["mean"]
                and camera_stats.get("std") == IMAGENET_STATS["std"],
                f"{split} {camera} statistics do not match {IMAGE_STATS_SOURCE}",
            )
        episodes = pq.read_table(split_root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
        rows = 0
        data_files = sorted((split_root / "data").glob("*/*.parquet"))
        expected_boundary = 0
        for episode in sorted(episodes, key=lambda row: int(row["episode_index"])):
            _require(
                int(episode["dataset_from_index"]) == expected_boundary,
                f"{split} episode boundaries are not zero based",
            )
            expected_boundary += int(episode["length"])
            _require(
                int(episode["dataset_to_index"]) == expected_boundary,
                f"{split} episode end boundary mismatch",
            )
        view_indices = []
        source_indices = []
        for path in data_files:
            _require(
                pq.read_schema(path).names == list(ACT_DATA_COLUMNS),
                f"{split} physical parquet columns do not match the ACT feature contract: {path}",
            )
            table = pq.read_table(
                path,
                columns=[
                    "action",
                    "observation.state",
                    "episode_index",
                    "source_episode_id",
                    "index",
                    "source_index",
                ],
            )
            rows += table.num_rows
            view_indices.extend(table["index"].to_pylist())
            source_indices.extend(table["source_index"].to_pylist())
            for row in table.slice(0, min(table.num_rows, 4)).to_pylist():
                _require(len(row["action"]) == 23, "ACT action shape mismatch")
                _require(len(row["observation.state"]) == 25, "ACT state shape mismatch")
                _require(int(row["episode_index"]) < len(episodes), "episode index is not zero based")
        _require(
            sorted(row["episode_index"] for row in episodes) == list(range(len(episodes))),
            f"{split} episode ids are not zero based",
        )
        _require(rows == info["total_frames"], f"{split} frame count mismatch")
        _require(sorted(view_indices) == list(range(rows)), f"{split} frame indices are not zero based")
        source_index_base = int(receipt["views"][split]["source_index_base"])
        _require(
            all(source - index == source_index_base for index, source in zip(view_indices, source_indices)),
            f"{split} source_index provenance mismatch",
        )
        _require(expected_boundary == rows, f"{split} episode boundary total mismatch")
        summary[split] = dict(
            path=str(split_root),
            episodes=len(episodes),
            frames=rows,
            fps=info["fps"],
            action_shape=[23],
            state_shape=[25],
            cameras=sorted(CAMERA_MAP.values()),
            image_statistics_source=IMAGE_STATS_SOURCE,
        )
    return dict(receipt=receipt, summary=summary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    if args.inspect_only:
        value = inspect_view(args.output_root)
    else:
        if args.source_root is None:
            parser.error("--source-root is required unless --inspect-only is used")
        value = build_act_view(args.source_root, args.output_root, manifest_path=args.manifest)
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
