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
        raw = self.index_path.read_bytes() if self.index_path.is_file() else b""
        self.index_sha256 = _sha(raw) if raw else None
        self.index = json.loads(raw) if raw else {}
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
                try:
                    data = manifest.read_bytes()
                except FileNotFoundError:
                    if not (self.root / REPORT / "structured_evidence.json").is_file():
                        raise
                    from workbench.artifacts.historical_evidence_index import read_missing
                    data = read_missing(self.root, manifest, expected)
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

    def verify_release_cache(self, previous=None):
        """One-time deployment check invoked only by the existing locked archive timer."""
        import io
        import zipfile

        examples = self.index.get("verification_examples")
        if examples is None:
            return None  # Phase A before the explicit production preheat rollout.
        receipt = dict(index_sha256=self.index_sha256, archive_commit=self.index["commit"])
        if (isinstance(previous, dict) and previous.get("status") == "verified"
                and all(previous.get(k) == v for k, v in receipt.items())):
            return previous
        if (not isinstance(examples, list) or len(examples) != 2
                or not all(isinstance(e, dict) and set(e) == {"key", "zip_members", "evaluations"}
                           and isinstance(e["key"], str) and e["key"] in self.index["events"]
                           and type(e["zip_members"]) is int and e["zip_members"] > 3
                           and type(e["evaluations"]) is int and e["evaluations"] >= 0 for e in examples)
                or len({item["key"].rsplit("/events/", 1)[0] for item in examples}) != 2
                or not any(item["evaluations"] for item in examples)):
            raise ValueError("invalid exact witnesses for training archive release")

        from workbench.jobs.training import TrainingManager

        def inspect(pack):
            with zipfile.ZipFile(io.BytesIO(pack)) as z:
                names = z.namelist()
                if len(names) != len(set(names)):
                    raise ValueError("duplicate names in training evidence")
                rows = []
                for name in names:
                    data = z.read(name)
                    rows.append((name, len(data), _sha(data)))
            return rows

        counts = self.prepare_cache()
        checks = []
        for sample in examples:
            key = sample["key"]
            _, device, run, arm, _, event = key.split("/")
            loc = self._manifest(key)
            originals = [self.root / REPORT / key / name for name in loc if _source(name)]
            if not originals or not all(path.is_file() and path.resolve() == path for path in originals):
                raise ValueError("training archive witness requires original sources before removal")
            # Both calls use the exact published Workbench ZIP reader. The second forces
            # registered source bytes from the real local cache without unlinking original files.
            first_name, original = TrainingManager.archive_evidence(self.root, device, run, arm, expected_event=event)
            second_name, recovered = TrainingManager.archive_evidence(
                self.root, device, run, arm, expected_event=event, prefer_source_cache=self)
            first, second = inspect(original), inspect(recovered)
            evaluations = sum(n.startswith("evaluations/") and n.endswith("/origin.json") for n, _, _ in first)
            if (first_name != second_name or first != second or len(first) != sample["zip_members"]
                    or evaluations != sample["evaluations"]):
                raise ValueError("training archive proof did not reproduce the witnessed ZIP")
            checks.append(dict(key=key, zip_members=len(first), evaluations=evaluations,
                               members_sha256=_sha(json.dumps(first, separators=(",", ":")).encode())))
        return dict(receipt, status="verified", **counts, bundles=checks)


def release_cache_status(root):
    """Read only the fixed timer receipt; never expose the raw archive state."""
    root = Path(root).resolve()
    receipt_path = root / CACHE.parents[1] / "state.json"
    try:
        if receipt_path.resolve() != receipt_path or not receipt_path.is_file():
            return {"status": "pending"}
        with receipt_path.open("rb") as f:
            raw = f.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            return {"status": "unavailable"}
        receipt = json.loads(raw).get("historical_source_cache")
        if receipt is None:
            return {"status": "pending"}
        if receipt.get("status") == "blocked":
            return {"status": "blocked"}
        archive = TrainingSourceArchive(root)
        examples = archive.index.get("verification_examples")
        bundles = receipt.get("bundles")
        if (receipt.get("status") != "verified" or not isinstance(examples, list) or len(examples) != 2
                or receipt.get("index_sha256") != archive.index_sha256
                or receipt.get("archive_commit") != archive.index.get("commit")
                or type(receipt.get("verified_source_paths")) is not int
                or receipt["verified_source_paths"] <= 0
                or not isinstance(bundles, list) or len(bundles) != 2
                or not isinstance(receipt.get("verified_at"), str)
                or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T[0-9:.]+\+00:00", receipt["verified_at"])):
            return {"status": "unavailable"}
        public = []
        for example, bundle in zip(examples, bundles, strict=True):
            if (any(bundle.get(k) != example.get(k) for k in ("key", "zip_members", "evaluations"))
                    or not re.fullmatch(SHA256, str(bundle.get("members_sha256", "")))):
                return {"status": "unavailable"}
            public.append({key: bundle[key] for key in ("zip_members", "evaluations", "members_sha256")})
        fields = ("status", "index_sha256", "archive_commit", "verified_source_paths", "verified_at")
        return {**{key: receipt[key] for key in fields}, "bundles": public}
    except (AttributeError, OSError, TypeError, KeyError, ValueError):
        return {"status": "unavailable"}
