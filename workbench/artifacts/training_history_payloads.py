"""Read migrated historical evidence from a pinned, local Git tree only."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess

from workbench.artifacts.training_source_archive import CACHE

_STATE = CACHE.parents[1] / "state.json"
_RECEIPT = "historical_payload_readiness"

REPORT = Path("reports/training")
INDEX = REPORT / "historical_payloads.json"
MAX_BYTES = 128 * 1024 * 1024
_SAFE = re.compile(r"[A-Za-z0-9_.-]+")
_SHA256 = re.compile(r"[a-f0-9]{64}")
_COMMIT = re.compile(r"[a-f0-9]{40}")


def _relative(value: str) -> bool:
    parts = value.split("/")
    if (
        len(parts) < 6 or parts[0] != "runs"
        or not all(part not in {".", ".."} and _SAFE.fullmatch(part) for part in parts)
    ):
        return False
    family = parts[4]
    if family == "events":
        return (
            len(parts) >= 8 and parts[6] in {"source", "recorded"}
            and parts[-1] != "web_source_manifest.json"
        )
    if family == "native_evaluations":
        return len(parts) >= 7 and parts[-1] not in {"MANIFEST.json", "evaluation.json"}
    return family in {"raw_metrics", "report_revisions"} and len(parts) == 6


def _local_git_env():
    return dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0")


class HistoricalTrainingPayloads:
    """Only exact receipt paths; never downloads, writes or scans project data."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.index_sha256 = None
        path = self.root / INDEX
        if path.resolve() != path:
            raise ValueError("historical training payload index contains a symlink")
        if not path.is_file():
            self.commit, self.paths = None, {}
            return
        with path.open("rb") as stream:
            data = stream.read(4 * 1024 * 1024 + 1)
        if len(data) > 4 * 1024 * 1024:
            raise ValueError("historical training payload index exceeds its size limit")
        self.index_sha256 = hashlib.sha256(data).hexdigest()
        spec = json.loads(data)
        if (
            not isinstance(spec, dict) or set(spec) != {"schema", "commit", "paths"}
            or spec["schema"] != 1 or type(spec["schema"]) is not int
            or not isinstance(spec["commit"], str) or not _COMMIT.fullmatch(spec["commit"])
            or not isinstance(spec["paths"], dict)
        ):
            raise ValueError("invalid historical training payload index")
        for name, meta in spec["paths"].items():
            if (
                not _relative(name) or not isinstance(meta, list) or len(meta) != 2
                or not isinstance(meta[0], str) or not _SHA256.fullmatch(meta[0])
                or type(meta[1]) is not int or not 0 <= meta[1] <= MAX_BYTES
            ):
                raise ValueError("invalid historical training payload receipt")
        self.commit, self.paths = spec["commit"], spec["paths"]

    def read_missing(self, file: Path, expected: str | None = None) -> bytes:
        file = Path(file)
        try:
            name = file.relative_to(self.root / REPORT).as_posix()
        except ValueError as exc:
            raise FileNotFoundError("not a registered historical training payload") from exc
        if file.resolve() != file or not _relative(name) or name not in self.paths:
            raise FileNotFoundError("not a registered historical training payload")
        digest, size = self.paths[name]
        if expected is not None and digest != expected:
            raise ValueError("historical training payload receipt checksum mismatch")
        cached = self.root / CACHE / digest[:2] / digest
        if cached.resolve() != cached:
            raise ValueError("historical training payload cache contains a symlink")
        if cached.is_file():
            with cached.open("rb") as stream:
                return self._verify(stream.read(size + 1), digest, size)
        try:
            data = subprocess.check_output(
                ["git", "--no-replace-objects", "-C", str(self.root), "cat-file", "blob",
                 f"{self.commit}:{(REPORT/PurePosixPath(name)).as_posix()}"],
                env=_local_git_env(), stderr=subprocess.DEVNULL, timeout=15,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            raise FileNotFoundError("pinned historical training payload is unavailable locally") from exc
        return self._verify(data, digest, size)

    def verify_pin(self) -> int:
        """Fast deployment gate: every exact original blob is already local."""
        if not self.paths:
            return 0
        names = [f"{self.commit}:{(REPORT/PurePosixPath(n)).as_posix()}" for n in self.paths]
        try:
            out = subprocess.check_output(
                ["git", "--no-replace-objects", "-C", str(self.root), "cat-file",
                 "--batch-check=%(objecttype) %(objectsize)"],
                input=("\n".join(names) + "\n").encode(), env=_local_git_env(),
                stderr=subprocess.DEVNULL, timeout=30,
            ).decode().splitlines()
        except (subprocess.SubprocessError, OSError) as exc:
            raise FileNotFoundError("historical training payload Git preflight unavailable") from exc
        if out != [f"blob {size}" for _, size in self.paths.values()]:
            raise ValueError("historical training payload pin lacks original local blobs")
        return len(out)

    def receipt_identity(self) -> dict:
        identity = {
            "archive_commit": self.commit, "index_sha256": self.index_sha256,
            "expected_paths": len(self.paths),
        }
        from workbench.mcp import locked_vendor_source as vendor
        if (self.root / vendor.LOCK).is_file():
            identity.update(vendor_tree=vendor.HISTORICAL_TREE,
                            vendor_lock_sha256=vendor.LOCK_SHA256, expected_vendor_paths=206)
        from workbench.artifacts.historical_evidence_index import catalog
        _,paths,aliases,structured_digest=catalog(self.root)
        if structured_digest is not None:
            identity.update(structured_index_sha256=structured_digest,
                            expected_structured_paths=len(paths),expected_legacy_aliases=len(aliases))
        return identity

    def deployment_receipt(self, previous=None) -> dict | None:
        """Reuse the existing archive timer; run once per exact catalog."""
        identity = self.receipt_identity()
        if not self.paths and "structured_index_sha256" not in identity:
            return None
        if _verified_receipt(previous, identity):
            return previous
        try:
            count = self.verify_pin()
            vendor_proof = {}
            if identity.get("expected_vendor_paths"):
                from workbench.mcp import locked_vendor_source as vendor
                lock = vendor.read_lock(self.root)
                # Exercise the missing-cache route even while the old path is still tracked.
                vendor.historical_python_payloads(self.root, lock)
                vendor_proof["verified_vendor_paths"] = len(lock["files"])
            if "structured_index_sha256" in identity:
                from workbench.artifacts.historical_evidence_index import hydrate
                vendor_proof.update(hydrate(self.root))
        except (OSError, ValueError):
            return {**identity, "status": "blocked"}
        return {
            **identity, **vendor_proof, "status": "verified", "verified_paths": count,
            "verified_at": datetime.now(timezone.utc).isoformat(),
        }

    @staticmethod
    def _verify(data: bytes, digest: str, size: int) -> bytes:
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("historical training payload failed its byte checksum")
        return data


def read_historical_file(root: Path, path: Path, expected: str | None = None) -> bytes:
    """Keep current/local evidence first; only missing, indexed history falls back."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return HistoricalTrainingPayloads(root).read_missing(path, expected)


def _verified_receipt(receipt, identity) -> bool:
    return (
        isinstance(receipt, dict) and receipt.get("status") == "verified"
        and all(receipt.get(k) == v for k, v in identity.items())
        and type(receipt.get("verified_paths")) is int
        and receipt["verified_paths"] == identity["expected_paths"]
        and (not identity.get("expected_vendor_paths")
             or receipt.get("verified_vendor_paths") == identity["expected_vendor_paths"])
        and ("structured_index_sha256" not in identity
             or (receipt.get("verified_structured_paths")==identity["expected_structured_paths"]
                 and receipt.get("verified_legacy_aliases")==identity["expected_legacy_aliases"]))
        and isinstance(receipt.get("verified_at"), str)
        and re.fullmatch(r"\d{4}-\d{2}-\d{2}T[0-9:.]+\+00:00", receipt["verified_at"]) is not None
    )


def release_payload_status(root: Path) -> dict:
    """Health exposes only the bound receipt, never archive paths or contents."""
    try:
        archive = HistoricalTrainingPayloads(root)
    except (OSError, ValueError, TypeError):
        return {"status": "unavailable"}
    try:
        identity = archive.receipt_identity()
    except (OSError,ValueError,TypeError):
        return {"status": "unavailable"}
    if not archive.paths and "structured_index_sha256" not in identity:
        return {"status": "not_configured"}
    try:
        location = archive.root / _STATE
        if location.resolve() != location or not location.is_file():
            return {"status": "pending", **identity}
        with location.open("rb") as stream:
            raw = stream.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            return {"status": "unavailable", **identity}
        receipt = json.loads(raw).get(_RECEIPT)
        if _verified_receipt(receipt, identity):
            return {"status": "verified", **identity,
                    **{k: receipt[k] for k in ("verified_paths","verified_vendor_paths","verified_at",
                                               "verified_structured_paths","verified_legacy_aliases",
                                               "inline_structured_paths","git_structured_paths")
                       if k in receipt}}
        if isinstance(receipt, dict) and receipt.get("status") == "blocked" and all(
            receipt.get(k) == v for k, v in identity.items()
        ):
            return {"status": "blocked", **identity}
        return {"status": "pending", **identity}
    except (AttributeError, OSError, TypeError, ValueError):
        return {"status": "unavailable", **identity}
