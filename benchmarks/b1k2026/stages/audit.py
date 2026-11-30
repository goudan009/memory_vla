"""CPU Task40 audit. Output must be an existing Workbench-allocated directory.

Run in an existing environment with numpy, pyarrow, av. Raw HDF5 can be
inspected in a second existing Python environment with h5py, without installing
or importing the simulator. No worker, dataset or official source is modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from benchmarks.b1k2026.data.audit import CAMERAS, episode_rows
from benchmarks.b1k2026.data.manifest import digest, validate_split
from .annotations import align_skills, learn_template, parse_annotation
from .registry import StageRegistry
from .planning import training_anchors


def verify_pinned_file(path, entry):
    """HF LFS files use SHA256; small Git files use the Git blob SHA1."""
    path = Path(path)
    if path.stat().st_size != entry["bytes"]:
        raise ValueError("pinned file size differs: " + str(path))
    sha256 = digest(path)
    if entry.get("sha256"):
        valid = sha256 == entry["sha256"]
    else:
        data = path.read_bytes()
        blob = hashlib.sha1((f"blob {len(data)}\0").encode() + data).hexdigest()
        valid = bool(entry.get("git_blob_sha1")) and blob == entry["git_blob_sha1"]
    if not valid:
        raise ValueError("file differs from pinned inventory: " + str(path))
    return sha256


def verify_indices(row, table, fps):
    import numpy as np

    n = row["length"]
    eid = row["episode_index"]
    if len(table) != n or row["dataset_to_index"] - row["dataset_from_index"] != n:
        raise ValueError(f"episode length mismatch: {eid}")
    expected = dict(episode_index=np.full(n, eid), task_index=np.full(n, 40),
                    frame_index=np.arange(n),
                    index=np.arange(row["dataset_from_index"], row["dataset_to_index"]))
    for name, values in expected.items():
        if not np.array_equal(table[name].to_numpy(), values):
            raise ValueError(f"{eid}: invalid {name}")
    errors = np.abs(table["timestamp"].to_numpy() - np.arange(n) / fps)
    if not np.isfinite(errors).all() or errors.max() > 2e-5:
        raise ValueError(f"{eid}: invalid timestamp")
    return float(errors.max())


def audit(source, split_manifest, pinned_manifest, raw_root, hdf5_python):
    import av
    import numpy as np
    import pyarrow.parquet as pq

    source, split_manifest, pinned_manifest = map(Path, (source, split_manifest, pinned_manifest))
    manifest = json.loads(split_manifest.read_text())
    split = {name: v["episodes"] for name, v in manifest["views"].items()}
    groups = validate_split(source, split)
    if {k: len(v) for k, v in groups.items()} != {"train": 180, "validation": 20}:
        raise ValueError("expected existing Task40 180/20 split")
    rows = sorted([r for records in groups.values() for r in records], key=lambda r: r["episode_index"])
    if any(r["task_index"] != 40 for r in rows):
        raise ValueError("expected Task40 only")
    # Check actual split-view metadata, not just the episode lists in its manifest.
    for name, records in groups.items():
        view_rows = episode_rows(manifest["views"][name]["path"])
        if view_rows != records:
            raise ValueError(f"split-view metadata differs from source: {name}")
    info = json.loads((source / "meta/info.json").read_text())
    if (info["codebase_version"], info["fps"], info["robot_type"]) != ("v3.0", 30, "R1Pro"):
        raise ValueError("expected released LeRobot v3 / 30Hz / R1Pro")
    pinned = json.loads(pinned_manifest.read_text())
    resource, = [r for r in pinned["resources"] if r.get("repo") == "behavior-1k/2026-challenge-demos"]
    inventory = {f["path"]: f for f in resource["files"]}
    files = {"meta/info.json", "meta/tasks.jsonl", "meta/tasks.parquet"}
    files.update(p.relative_to(source).as_posix() for p in (source / "meta/episodes").glob("*/*.parquet"))
    files.update(r["annotation_path"] for r in rows)
    files.update(info["data_path"].format(chunk_index=r["data/chunk_index"], file_index=r["data/file_index"])
                 for r in rows)
    hashes = {}
    for rel in sorted(files):
        hashes[rel] = verify_pinned_file(source / rel, inventory[rel])
    annotations = {r["episode_index"]: parse_annotation(json.loads((source / r["annotation_path"]).read_text()))
                   for r in rows}
    stages = learn_template([annotations[eid] for eid in split["train"]])
    hdf5 = json.loads(subprocess.check_output(
        [str(hdf5_python), "-m", "benchmarks.b1k2026.stages.hdf5_audit", str(raw_root)], text=True))
    raw_by_id = {r["raw_episode_id"]: r for r in hdf5}
    if len(raw_by_id) != len(hdf5):
        raise ValueError("duplicate raw episode IDs")
    tables, videos, episodes, checks, unmatched = {}, {}, [], [], []
    split_by_id = {eid: name for name, ids in split.items() for eid in ids}
    for row in rows:
        eid, n = row["episode_index"], row["length"]
        rel = info["data_path"].format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"])
        if rel not in tables:
            tables[rel] = pq.read_table(source / rel, columns=["episode_index", "task_index", "index",
                                                             "frame_index", "timestamp", "action"])
        import pyarrow.compute as pc
        table = tables[rel].filter(pc.equal(tables[rel]["episode_index"], eid))
        max_error = verify_indices(row, table, info["fps"])
        actions = np.asarray(table["action"].to_pylist(), dtype="<f4")
        action_sha = hashlib.sha256(actions.tobytes()).hexdigest()
        raw = raw_by_id.get(row["raw_episode_id"])
        matches = [] if raw is None else [d for d in raw["demos"] if d.get("action_sha256") == action_sha
                                          and d["length"] == n and d["state_shape"][0] >= n]
        if len(matches) != 1:
            raise ValueError(f"{eid}: no unique exact HDF5 action correspondence")
        raw_config = raw["env"]
        if (raw["robots"] != ["R1Pro"] or raw["task"]["activity_name"] != "make_microwave_popcorn"
                or raw_config["action_frequency"] != 30 or raw_config["rendering_frequency"] != 30):
            raise ValueError(f"{eid}: incompatible raw task/robot/clock")
        expected_annotation = f"annotations/task-0040/episode_{row['raw_episode_id']:08d}.json"
        if row["annotation_path"] != expected_annotation:
            raise ValueError(f"{eid}: annotation/raw identity differs")
        annotation = annotations[eid]
        if annotation["valid_duration"][1] > n:
            raise ValueError(f"{eid}: raw annotation exceeds released frames")
        spans = {}
        for key in CAMERAS.values():
            prefix = "videos/" + key + "/"
            video_rel = info["video_path"].format(video_key=key, chunk_index=row[prefix + "chunk_index"],
                                                  file_index=row[prefix + "file_index"])
            if video_rel not in videos:
                with av.open(str(source / video_rel)) as container:
                    stream = container.streams.video[0]
                    height, width = info["features"][key]["shape"][:2]
                    if (float(stream.average_rate) != 30 or stream.width != width or stream.height != height):
                        raise ValueError("video clock/shape mismatch: " + video_rel)
                    videos[video_rel] = dict(frames=stream.frames,
                                            sha256=verify_pinned_file(source / video_rel, inventory[video_rel]))
            start, end = row[prefix + "from_timestamp"], row[prefix + "to_timestamp"]
            if start < 0 or abs((end-start)*30-n) > .01 or round(end*30) > videos[video_rel]["frames"]:
                raise ValueError(f"{eid}: invalid video episode span")
            spans[key] = dict(path=video_rel, start_seconds=start, end_seconds=end,
                              source_frame_to_video_frame_offset=round(start*30))
        occurrences, missing = align_skills(annotation, stages)
        for item in occurrences:
            item["annotation_ref"] = dict(path=row["annotation_path"], sha256=hashes[row["annotation_path"]],
                                           skill_idx=item["raw_annotation"]["skill_idx"])
        unmatched.extend(dict(source_episode_id=eid, split=split_by_id[eid], **m) for m in missing)
        episodes.append(dict(source_episode_id=eid, raw_episode_id=row["raw_episode_id"], length=n,
                             split=split_by_id[eid], task_instance_id=row["task_instance_id"],
                             occurrences=occurrences, annotation_gaps=annotation["gaps"],
                             raw_valid_duration=annotation["valid_duration"],
                             raw_annotation=json.loads((source/row["annotation_path"]).read_text()),
                             video_spans=spans, raw_hdf5=dict(path=raw["path"], sha256=raw["file_sha256"],
                                                            group=matches[0]["group"])))
        checks.append(dict(source_episode_id=eid, timestamp_max_abs_error=max_error,
                           raw_episode_id=row["raw_episode_id"], action_sha256=action_sha,
                           hdf5_group=matches[0]["group"], frames=n,
                           annotation_duration=annotation["valid_duration"][1]-annotation["valid_duration"][0]))
    descriptions = [json.loads(line) for line in (source/"meta/tasks.jsonl").read_text().splitlines()]
    description, = [r["task"] for r in descriptions if r["task_index"] == 40]
    payload = dict(schema_version=1, task_id=40, task_prompt=description,
                   dataset_revision=resource["revision"], annotation_revision=resource["revision"],
                   stages=stages, episodes=episodes,
                   provenance=dict(source=str(source), split_manifest=str(split_manifest),
                                   split_manifest_sha256=digest(split_manifest), source_files=hashes,
                                   template_split="train", mapping="raw_frame_identity_no_crop_no_rescale",
                                   interval="half_open", execution_verified=False,
                                   skill_language_verified=False, partial_training_verified=False))
    registry = StageRegistry(payload)
    summary = dict(registry_sha256=registry.sha256, task_id=40, episodes=len(episodes),
                   raw_skills=sum(len(a["skills"]) for a in annotations.values()),
                   mapped_occurrences=sum(len(e["occurrences"]) for e in episodes), unmatched=unmatched,
                   missing_stages=[dict(source_episode_id=eid, missing=[s for s in registry.ids
                                           if s not in {o.stage_id for o in occ}])
                                   for eid, occ in registry.episodes.items() if {o.stage_id for o in occ} != set(registry.ids)],
                   gaps=sum(len(a["gaps"]) for a in annotations.values()),
                   gap_frames=sum(hi-lo for a in annotations.values() for lo,hi in a["gaps"]),
                   length_mismatch_count=sum(c["frames"] != c["annotation_duration"] for c in checks),
                   checked_frames=sum(c["frames"] for c in checks), video_files=len(videos),
                   hdf5_action_matches=len(checks),
                   window_policy=dict(action_offsets=list(range(16)), stride=1,
                                      valid_length="max(0,length-16+1), pinned native horizon 16"), stages=[])
    for stage in stages:
        counts = {}
        for name, ids in split.items():
            occs = [o for eid in ids for o in registry.episodes[eid] if o.stage_id == stage["stage_id"]]
            counts[name] = dict(episodes=sum(any(o.stage_id == stage["stage_id"] for o in registry.episodes[eid])
                                               for eid in ids), occurrences=len(occs),
                                frames=sum(o.end-o.start for o in occs),
                                windows=sum(len(training_anchors(registry, registry.select([stage["stage_id"]]), eid,
                                                    valid_length=max(0, registry.lengths[eid]-15),
                                                    action_offsets=tuple(range(16)))) for eid in ids))
        summary["stages"].append(dict(stage_id=stage["stage_id"], label=stage["label"], **counts))
    summary["order_differences"] = [eid for eid, occ in registry.episodes.items()
                                   if [registry.ids.index(o.stage_id) for o in occ] !=
                                   sorted(registry.ids.index(o.stage_id) for o in occ)]
    summary["repeated_stage_episodes"] = [eid for eid, occ in registry.episodes.items()
                                           if len({o.stage_id for o in occ}) != len(occ)]
    summary["raw_inventory_unreferenced"] = sorted(set(raw_by_id)-{r["raw_episode_id"] for r in rows})
    return payload, dict(summary=summary, episode_checks=checks, video_files=videos, raw_hdf5=hdf5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "split-manifest", "pinned-manifest", "raw-root", "hdf5-python", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    if not args.output.is_dir() or any(args.output.iterdir()):
        parser.error("output must be an existing empty Workbench resource directory")
    payload, evidence = audit(args.source, args.split_manifest, args.pinned_manifest,
                              args.raw_root, args.hdf5_python)
    for name, value in (("task040.registry.json", payload), ("audit.json", evidence)):
        with (args.output/name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
    # Separate files enforce split isolation for downstream consumers.
    for split in ("train", "validation"):
        subset = dict(payload, episodes=[e for e in payload["episodes"] if e["split"] == split])
        with (args.output/f"task040.{split}.registry.json").open("x", encoding="utf-8") as stream:
            json.dump(subset, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(evidence["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
