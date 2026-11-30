"""Small native-format fixtures for hash and HDF5 inspection contracts."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.b1k2026.stages.audit import verify_pinned_file, verify_indices


class PinnedFileTests(unittest.TestCase):
    def test_git_blob_and_lfs_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"annotation.json"
            data = b'{"annotation":1}\n'
            path.write_bytes(data)
            sha = hashlib.sha256(data).hexdigest()
            blob = hashlib.sha1((f"blob {len(data)}\0").encode()+data).hexdigest()
            for entry in (dict(bytes=len(data), sha256=sha),
                          dict(bytes=len(data), sha256=None, git_blob_sha1=blob)):
                self.assertEqual(verify_pinned_file(path, entry), sha)
                with self.assertRaises(ValueError):
                    verify_pinned_file(path, dict(entry, bytes=len(data)+1))
            with self.assertRaises(ValueError):
                verify_pinned_file(path, dict(bytes=len(data), sha256=None))
            with self.assertRaises(ValueError):
                verify_pinned_file(path, dict(bytes=len(data), sha256="0"*64))

    @unittest.skipUnless(importlib.util.find_spec("h5py"), "h5py in separate audit environment")
    def test_hdf5_empty_groups_do_not_hide_valid_demo(self):
        import h5py
        import numpy as np
        from benchmarks.b1k2026.stages.hdf5_audit import inspect

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"episode_00400010.hdf5"
            actions = np.arange(46, dtype=np.float32).reshape(2, 23)
            with h5py.File(path, "w") as handle:
                group = handle.create_group("data")
                group.attrs["config"] = json.dumps(dict(env={}, task={}, robots=[dict(type="R1Pro")]))
                group.attrs["scene_file"] = json.dumps(dict(versions={}))
                demo = group.create_group("demo_0")
                demo["action"] = actions
                demo["state"] = np.zeros((3, 10))
                demo["state_size"] = np.full(3, 10)
                group.create_group("demo_1")
            result = inspect(path)
            self.assertEqual(result["raw_episode_id"], 400010)
            self.assertEqual(result["demos"][1], dict(group="demo_1", empty=True))
            self.assertEqual(result["demos"][0]["action_sha256"],
                             hashlib.sha256(actions.astype("<f4").tobytes()).hexdigest())


@unittest.skipUnless(importlib.util.find_spec("pyarrow"), "pyarrow in existing native data environment")
class IndexTests(unittest.TestCase):
    def test_local_and_global_coordinates(self):
        import pyarrow as pa
        row = dict(episode_index=8000, length=3, dataset_from_index=99, dataset_to_index=102)
        cols = dict(episode_index=[8000]*3, task_index=[40]*3, frame_index=[0, 1, 2],
                    index=[99, 100, 101], timestamp=[0., 1/30, 2/30])
        self.assertEqual(verify_indices(row, pa.table(cols), 30), 0.)
        for name, wrong in (("frame_index", [1, 2, 3]), ("index", [0, 1, 2]),
                            ("timestamp", [0., 1/15, 2/15]), ("task_index", [0]*3)):
            with self.assertRaises(ValueError):
                verify_indices(row, pa.table(dict(cols, **{name: wrong})), 30)


if __name__ == "__main__":
    unittest.main()
