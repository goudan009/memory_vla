"""Read-only, content-addressed access to migrated historical training source."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

REPORT = Path("reports/training")
INDEX = REPORT / "source_archive.json"
CACHE = Path("outputs/shared/training_archive/source-cache/sha256")
SOURCE_METADATA = "source/web_source_manifest.json"
COMPONENT = r"[A-Za-z0-9_.-]+"
EVENT = rf"runs/{COMPONENT}/{COMPONENT}/{COMPONENT}/events/[a-f0-9]+-[a-f0-9]+"
SHA256 = r"[a-f0-9]{64}"
MAX_BYTES = 128 * 1024 * 1024


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _source(name):
    return (name.startswith("source/") and name != SOURCE_METADATA
            and all(re.fullmatch(COMPONENT, p) and p not in (".", "..") for p in name.split("/")))


def _size(meta):
    size = meta.get("bytes")
    if type(size) is not int or not 0 <= size <= MAX_BYTES:
        raise ValueError("training archive source size invalid")
    return size


def _verified(data, meta):
    if len(data) != _size(meta) or _sha(data) != meta.get("sha256"):
        raise ValueError("training archive source checksum mismatch")
    return data


def _cached(file, meta):
    with file.open("rb") as stream:
        return _verified(stream.read(_size(meta) + 1), meta)


class TrainingSourceArchive:
    """Reads only a receipt-listed source from a preheated cache, never the network."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.index_path = self.root / INDEX
        if self.index_path.resolve() != self.index_path:
            raise ValueError("training source archive index contains a symlink")
        self.index = json.loads(self.index_path.read_bytes()) if self.index_path.is_file() else {}
        if not isinstance(self.index, dict) or self.index and (
            self.index.get("schema") != 1
            or not re.fullmatch(r"[a-f0-9]{40}", str(self.index.get("commit", "")))
            or not isinstance(self.index.get("events"), dict)
            or not all(re.fullmatch(EVENT, k) and not {".", ".."}.intersection(k.split("/"))
                       and isinstance(sha, str) and re.fullmatch(SHA256, sha)
                       for k, sha in self.index["events"].items())
        ):
            raise ValueError("invalid training source archive index")
        self._manifests = {}

    def _manifest(self, key, data=None):
        expected = self.index.get("events", {}).get(key)
        if not expected:
            raise FileNotFoundError("training event not registered for source archive")
        if key not in self._manifests:
            manifest = self.root / REPORT / key / "MANIFEST.json"
            if manifest.resolve() != manifest:
                raise ValueError("training archive manifest contains a symlink")
            if data is None:
                data = manifest.read_bytes()
            if _sha(data) != expected:
                raise ValueError("training archive manifest identity changed")
            value = json.loads(data)
            _, device, run, arm, _, event = key.split("/")
            if (value.get("device"), value.get("run"), value.get("arm"), value.get("event")) != (
                    device, run, arm, event):
                raise ValueError("training archive manifest identity mismatch")
            self._manifests[key] = value["files"]
        return self._manifests[key]

    def _cache_path(self, digest):
        if not isinstance(digest, str) or not re.fullmatch(SHA256, digest):
            raise ValueError("training archive source SHA-256 required")
        p = self.root / CACHE / digest[:2] / digest
        if p.resolve() != p:
            raise ValueError("training archive cache contains a symlink")
        return p

    def read_missing(self, file, expected):
        """Only the exact fallback for an absent, manifest-declared source file."""
        try:
            rel = Path(file).relative_to(self.root / REPORT)
        except ValueError as exc:
            raise FileNotFoundError("not a historical training source path") from exc
        key, name = "/".join(rel.parts[:6]), "/".join(rel.parts[6:])
        if not _source(name) or Path(file).resolve() != Path(file):
            raise FileNotFoundError("not a historical training source path")
        meta = self._manifest(key).get(name)
        if not isinstance(meta, dict) or not expected or meta.get("sha256") != expected:
            raise FileNotFoundError("training archive source not in the event receipt")
        return _cached(self._cache_path(expected), meta)

    def prepare_cache(self):
        """Maintenance only: seed local cache from the pinned original Git tree."""
        if not self.index:
            raise ValueError("no training source archive index")
        env = {**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"}

        def original(path):
            return subprocess.check_output(
                ["git", "--no-replace-objects", "-C", str(self.root), "cat-file", "blob",
                 self.index["commit"] + ":" + (REPORT / path).as_posix()], env=env)

        verified = created = 0
        for key in sorted(self.index["events"]):
            files = self._manifest(key, original(key + "/MANIFEST.json"))
            for name, meta in sorted(files.items()):
                if not _source(name):
                    continue
                destination = self._cache_path(meta.get("sha256"))
                if destination.is_file():
                    _cached(destination, meta)
                else:
                    data = _verified(original(key + "/" + name), meta)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as cache:
                        tmp = Path(cache.name)
                        try:
                            cache.write(data)
                            cache.close()
                            tmp.replace(destination)
                        finally:
                            tmp.unlink(missing_ok=True)
                    created += 1
                verified += 1
        return {"verified_source_paths": verified, "cached_unique_objects_added": created}
