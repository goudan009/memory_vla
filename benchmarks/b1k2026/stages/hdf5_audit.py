"""Read existing raw HDF5 on CPU; no simulator imports or data mutation."""
import argparse
import hashlib
import json
from pathlib import Path


def inspect(path):
    import h5py
    import numpy as np

    path = Path(path)
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    with h5py.File(path, "r") as f:
        data = f["data"]
        config = json.loads(data.attrs["config"])
        scene = json.loads(data.attrs["scene_file"])
        demos = []
        for name, group in data.items():
            if not name.startswith("demo_"):
                continue
            if "action" not in group:
                demos.append(dict(group=name, empty=True))
                continue
            actions = np.asarray(group["action"], dtype="<f4")
            demos.append(dict(group=name, length=len(actions), action_shape=list(actions.shape),
                              action_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),
                              state_shape=list(group["state"].shape),
                              state_size_shape=list(group["state_size"].shape),
                              transitions=json.loads(group.attrs.get("transitions", "{}"))))
        return dict(path=str(path), file_sha256=sha.hexdigest(),
                    raw_episode_id=int(path.stem.split("_")[1]), demos=demos,
                    versions=scene.get("versions"), env=config["env"],
                    task=config.get("task"),
                    robots=[r.get("type") for r in config.get("robots", [])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    files = sorted(args.root.glob("episode_*.hdf5"))
    if not files:
        parser.error("no existing episode HDF5 files")
    print(json.dumps([inspect(p) for p in files], ensure_ascii=False))


if __name__ == "__main__":
    main()
