import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.b1k2026.data.act_view import (
    ACT_DATA_COLUMNS,
    ACTION_SEMANTICS_EVIDENCE,
    CAMERA_MAP,
    IMAGE_STATS_SOURCE,
    STATE_COMPONENTS,
    _build_split,
    _select_state,
    _selected_stats,
    inspect_view,
)

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ModuleNotFoundError:
    pa = None
    pq = None


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipUnless(pa is not None, "pyarrow is required for the ACT data adapter")
class ActViewTest(unittest.TestCase):
    def test_inspection_rejects_an_unverified_action_semantics_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "act_view_manifest.json").write_text(
                json.dumps(
                    {
                        "action_semantics": "native_dataset_action_v1",
                        "action_semantics_verified": False,
                        "action_semantics_evidence": ACTION_SEMANTICS_EVIDENCE,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "action semantics"):
                inspect_view(root)

    def test_state_selection_follows_modality_contract(self):
        source = [float(index) for index in range(61)]
        selected = _select_state(source)
        expected = (
            source[0:3]
            + source[53:57]
            + source[3:10]
            + source[24:26]
            + source[28:35]
            + source[49:51]
        )
        self.assertEqual(selected, expected)
        self.assertEqual(len(selected), 25)
        self.assertEqual(
            [name for name, _, _ in STATE_COMPONENTS],
            ["base_qvel", "torso", "left_arm", "left_gripper", "right_arm", "right_gripper"],
        )

    def test_train_statistics_are_subset_not_recomputed_from_validation(self):
        source = {"observation.state": {}, "action": {}}
        for key in ("mean", "std", "min", "max", "q01", "q99"):
            source["observation.state"][key] = [float(index) for index in range(61)]
            source["action"][key] = [float(index) for index in range(23)]
        source["observation.state"]["count"] = 583195
        source["action"]["count"] = 583195
        selected = _selected_stats(source)
        self.assertEqual(selected["action"], source["action"])
        self.assertEqual(len(selected["observation.state"]["mean"]), 25)
        self.assertEqual(selected["observation.state"]["mean"], _select_state(source["observation.state"]["mean"]))
        self.assertEqual(selected["observation.state"]["count"], 583195)
        self.assertEqual(IMAGE_STATS_SOURCE, "lerobot.utils.constants.IMAGENET_STATS")
        for camera in CAMERA_MAP.values():
            self.assertEqual(
                selected[camera],
                {
                    "mean": [[[0.485]], [[0.456]], [[0.406]]],
                    "std": [[[0.229]], [[0.224]], [[0.225]]],
                },
            )

    def test_missing_required_source_column_fails_before_writing_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            output = root / "view" / "train"
            (source / "meta/episodes/chunk-000").mkdir(parents=True)
            (source / "data/chunk-040").mkdir(parents=True)
            for key in CAMERA_MAP:
                (source / "videos" / key / "chunk-040").mkdir(parents=True)
                (source / "videos" / key / "chunk-040/file-000.mp4").write_bytes(b"video")

            features = {
                "action": {"dtype": "float32", "shape": [23], "names": ["action"]},
                "observation.state": {"dtype": "float32", "shape": [61], "names": [None]},
                "timestamp": {"dtype": "float32", "shape": [1], "names": [None]},
                "frame_index": {"dtype": "int64", "shape": [1], "names": [None]},
                "episode_index": {"dtype": "int64", "shape": [1], "names": [None]},
                "index": {"dtype": "int64", "shape": [1], "names": [None]},
                "task_index": {"dtype": "int64", "shape": [1], "names": [None]},
            }
            for key in CAMERA_MAP:
                features[key] = {
                    "dtype": "video",
                    "shape": [720, 720, 3] if key.endswith("zed_link_camera_0") else [480, 480, 3],
                    "names": ["height", "width", "channel"],
                }
            (source / "meta/info.json").write_text(
                json.dumps(
                    {
                        "codebase_version": "v3.0",
                        "fps": 30,
                        "features": features,
                        "total_episodes": 1,
                        "total_frames": 1,
                    }
                )
            )
            (source / "meta/modality.json").write_text(
                json.dumps(
                    {
                        "state": {
                            name: {"start": start, "end": end}
                            for name, start, end in STATE_COMPONENTS
                        },
                        "action": {},
                    }
                )
            )
            episode = {
                "episode_index": 8000,
                "tasks": ["task"],
                "length": 1,
                "dataset_from_index": 900,
                "dataset_to_index": 901,
                "task_index": 40,
            }
            for key in CAMERA_MAP:
                episode.update(
                    {
                        f"videos/{key}/chunk_index": 40,
                        f"videos/{key}/file_index": 0,
                        f"videos/{key}/from_timestamp": 0.0,
                        f"videos/{key}/to_timestamp": 1.0,
                    }
                )
            pq.write_table(
                pa.Table.from_pylist([episode]),
                source / "meta/episodes/chunk-000/file-000.parquet",
            )
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "observation.state": [0.0] * 61,
                            "timestamp": 0.0,
                            "frame_index": 0,
                            "episode_index": 8000,
                            "index": 900,
                            "task_index": 40,
                        }
                    ]
                ),
                source / "data/chunk-040/file-000.parquet",
            )

            with self.assertRaisesRegex(ValueError, "missing required ACT data columns.*action"):
                _build_split(
                    source,
                    output,
                    train_stats=None,
                    train_stats_path=source / "meta/stats.json",
                )
            self.assertFalse(output.exists())

    def test_split_rewrites_episode_ids_and_links_videos_without_changing_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            output = root / "view" / "train"
            (source / "meta/episodes/chunk-000").mkdir(parents=True)
            (source / "data/chunk-040").mkdir(parents=True)
            (source / "videos").mkdir()
            for key in CAMERA_MAP:
                (source / "videos" / key / "chunk-040").mkdir(parents=True)

            features = {
                "action": {"dtype": "float32", "shape": [23], "names": ["action"]},
                "observation.state": {"dtype": "float32", "shape": [61], "names": [None]},
                "timestamp": {"dtype": "float32", "shape": [1], "names": [None]},
                "frame_index": {"dtype": "int64", "shape": [1], "names": [None]},
                "episode_index": {"dtype": "int64", "shape": [1], "names": [None]},
                "index": {"dtype": "int64", "shape": [1], "names": [None]},
                "task_index": {"dtype": "int64", "shape": [1], "names": [None]},
            }
            for key in CAMERA_MAP:
                features[key] = {
                    "dtype": "video",
                    "shape": [720, 720, 3] if key.endswith("zed_link_camera_0") else [480, 480, 3],
                    "names": ["height", "width", "channel"],
                    "info": {"is_depth_map": False},
                }
            info = {
                "codebase_version": "v3.0",
                "fps": 30,
                "features": features,
                "total_episodes": 2,
                "total_frames": 2,
                "total_tasks": 1,
                "robot_type": "R1Pro",
                "splits": {"train": "0:2"},
            }
            (source / "meta/info.json").write_text(json.dumps(info))
            modality = {
                "state": {
                    name: {"start": start, "end": end}
                    for name, start, end in STATE_COMPONENTS
                },
                "action": {
                    "base": {"start": 0, "end": 3},
                    "torso": {"start": 3, "end": 7},
                    "left_arm": {"start": 7, "end": 14},
                    "left_gripper": {"start": 14, "end": 15},
                    "right_arm": {"start": 15, "end": 22},
                    "right_gripper": {"start": 22, "end": 23},
                },
            }
            (source / "meta/modality.json").write_text(json.dumps(modality))
            stats = {"action": {}, "observation.state": {}}
            for key in ("mean", "std", "min", "max", "q01", "q99"):
                stats["action"][key] = [float(index) for index in range(23)]
                stats["observation.state"][key] = [float(index) for index in range(61)]
            stats["action"]["count"] = 2
            stats["observation.state"]["count"] = 2
            (source / "meta/stats.json").write_text(json.dumps(stats))
            pq.write_table(
                pa.Table.from_pylist(
                    [{"task_index": 40, "task": "task"}],
                    schema=pa.schema([("task_index", pa.int64()), ("task", pa.string())]),
                ),
                source / "meta/tasks.parquet",
            )
            episode_fields = [
                pa.field("episode_index", pa.int64()),
                pa.field("tasks", pa.list_(pa.string())),
                pa.field("length", pa.int64()),
                pa.field("data/chunk_index", pa.int64()),
                pa.field("data/file_index", pa.int64()),
                pa.field("dataset_from_index", pa.int64()),
                pa.field("dataset_to_index", pa.int64()),
                pa.field("task_index", pa.int64()),
                pa.field("annotation_path", pa.string()),
            ]
            for key in CAMERA_MAP:
                episode_fields.extend(
                    pa.field(f"videos/{key}/{suffix}", field_type)
                    for suffix, field_type in (
                        ("chunk_index", pa.int64()),
                        ("file_index", pa.int64()),
                        ("from_timestamp", pa.float64()),
                        ("to_timestamp", pa.float64()),
                    )
                )
            episodes = []
            for offset, episode_id in enumerate((8000, 8001)):
                row = {
                    "episode_index": episode_id,
                    "tasks": ["task"],
                    "length": 1,
                    "data/chunk_index": 40,
                    "data/file_index": 0,
                    "dataset_from_index": 900 + offset,
                    "dataset_to_index": 901 + offset,
                    "task_index": 40,
                    "annotation_path": f"episode-{episode_id}.json",
                }
                for key in CAMERA_MAP:
                    row.update(
                        {
                            f"videos/{key}/chunk_index": 40,
                            f"videos/{key}/file_index": 0,
                            f"videos/{key}/from_timestamp": float(offset * 2),
                            f"videos/{key}/to_timestamp": float(offset * 2 + 2),
                        }
                    )
                    (source / "videos" / key / "chunk-040/file-000.mp4").write_bytes(key.encode())
                episodes.append(row)
            pq.write_table(
                pa.Table.from_pylist(episodes, schema=pa.schema(episode_fields)),
                source / "meta/episodes/chunk-000/file-000.parquet",
            )
            rows = []
            for offset, episode_id in enumerate((8000, 8001)):
                rows.append(
                    {
                        "action": [float(index) for index in range(23)],
                        "observation.state": [float(index) for index in range(61)],
                        "timestamp": float(offset) / 30,
                        "frame_index": 0,
                        "episode_index": episode_id,
                        "index": 900 + offset,
                        "task_index": 40,
                        "next.reward": 1.0,
                        "next.terminated": False,
                        "next.truncated": False,
                        "observation.robot2cam_pose.robot_r1": [0.0] * 7,
                    }
                )
            source_data = source / "data/chunk-040/file-000.parquet"
            pq.write_table(pa.Table.from_pylist(rows), source_data)
            before = sha256(source_data)

            receipt = _build_split(
                source,
                output,
                train_stats=None,
                train_stats_path=source / "meta/stats.json",
            )

            self.assertEqual(sha256(source_data), before)
            self.assertEqual(receipt["source_episode_ids"], [8000, 8001])
            episodes = pq.read_table(output / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
            self.assertEqual([row["episode_index"] for row in episodes], [0, 1])
            self.assertEqual([row["source_episode_id"] for row in episodes], [8000, 8001])
            data = pq.read_table(output / "data/chunk-040/file-000.parquet").to_pylist()
            self.assertEqual(pq.read_schema(output / "data/chunk-040/file-000.parquet").names, list(ACT_DATA_COLUMNS))
            self.assertEqual([row["episode_index"] for row in data], [0, 1])
            self.assertEqual([row["source_episode_id"] for row in data], [8000, 8001])
            self.assertEqual([row["index"] for row in data], [0, 1])
            self.assertEqual([row["source_index"] for row in data], [900, 901])
            self.assertEqual([row["dataset_from_index"] for row in episodes], [0, 1])
            self.assertEqual([row["dataset_to_index"] for row in episodes], [1, 2])
            self.assertEqual([row["source_dataset_from_index"] for row in episodes], [900, 901])
            self.assertEqual([row["source_dataset_to_index"] for row in episodes], [901, 902])
            self.assertEqual([len(row["action"]) for row in data], [23, 23])
            self.assertEqual([len(row["observation.state"]) for row in data], [25, 25])
            for row in data:
                self.assertEqual(row["observation.state"], _select_state([float(i) for i in range(61)]))
            for target in CAMERA_MAP.values():
                link = output / "videos" / target / "chunk-040/file-000.mp4"
                self.assertTrue(link.is_symlink())
                self.assertTrue(link.resolve().is_file())


if __name__ == "__main__":
    unittest.main()
