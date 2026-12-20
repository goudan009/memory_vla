"""Exact evidence bytes keyed by the native run and path, not a job manager.

Callers must keep their native run/per-artifact authorization. A seal does not
move, overwrite, or remove the original. No watcher, job or route lives here.
"""
from __future__ import annotations

from contextlib import closing, nullcontext
import gzip
import hashlib
from io import BytesIO
import os
from pathlib import Path
import re
import stat
import tempfile

from workbench.experiments.submissions import SubmissionRegister, submission_path


INLINE = 64 * 1024
CHUNK = 1024 * 1024
MAX_READ = 8 * CHUNK
MAX_OBJECT = 16 * 1024 * CHUNK
INDEX_TIMEOUT = 0.5
_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+\-]{0,199}\Z")
_HASH = re.compile(r"[a-f0-9]{64}\Z")
_TABLE = "workbench_evidence_refs_v1"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS workbench_evidence_objects_v1 (
    sha256 TEXT PRIMARY KEY, size INTEGER NOT NULL, codec TEXT NOT NULL,
    inline_blob BLOB
);
CREATE TABLE IF NOT EXISTS workbench_evidence_refs_v1 (
    kind TEXT NOT NULL, native_id TEXT NOT NULL, logical_path TEXT NOT NULL,
    sha256 TEXT NOT NULL REFERENCES workbench_evidence_objects_v1(sha256),
    PRIMARY KEY (kind, native_id, logical_path)
);
"""


def _key(kind, native_id, logical_path):
    if (kind not in ("benchmark", "evaluation", "training")
            or not isinstance(native_id, str) or not _PART.fullmatch(native_id)
            or not isinstance(logical_path, str) or len(logical_path) > 600
            or not all(_PART.fullmatch(part) for part in logical_path.split("/"))):
        raise ValueError("invalid registered evidence key")
    return kind, native_id, logical_path


def _open_file(path):
    if path.resolve() != path:
        raise ValueError("redirected evidence path")
    desc = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    stream = os.fdopen(desc, "rb")
    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
        stream.close()
        raise ValueError("evidence must be a regular file")
    return stream


def _signature(stream):
    f = os.fstat(stream.fileno())
    return f.st_dev, f.st_ino, f.st_size, f.st_mtime_ns, f.st_ctime_ns


def _verify_stream(stream, destination, digest, size):
    h = hashlib.sha256()
    consumed = 0
    for chunk in iter(lambda: stream.read(CHUNK), b""):
        consumed += len(chunk)
        if consumed > size:
            raise ValueError("evidence grew beyond its receipt")
        h.update(chunk)
        if destination is not None:
            destination.write(chunk)
    if consumed != size or h.hexdigest() != digest:
        raise ValueError("evidence bytes do not match the receipt")


def _readable(source, codec):
    return gzip.GzipFile(fileobj=source, mode="rb") if codec == "gzip" else nullcontext(source)


def _codec(prefix):
    # Leave existing HDF5/MP4/NPZ and other binary files in their original
    # encoding; JSON/JSONL/text/logs share one lossless compressed format.
    try:
        prefix.decode("utf-8")
    except UnicodeDecodeError:
        return "raw"
    return "raw" if b"\0" in prefix else "gzip"


class EvidenceStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.register = SubmissionRegister(submission_path(self.root))
        self.objects = self.register.path.parent / "evidence-objects-v1"

    def seal_file(self, kind, native_id, logical_path, source):
        """Copy one closed native file and commit its immutable evidence ref."""
        key = _key(kind, native_id, logical_path)
        source = Path(source)
        if not source.is_absolute() or not source.is_relative_to(self.root):
            raise ValueError("source must be an in-project native artifact")
        with _open_file(source) as stream:
            before = _signature(stream)
            def seal_is_stable():
                current = source.stat(follow_symlinks=False)
                if (_signature(stream) != before or source.resolve() != source
                        or (current.st_dev,current.st_ino) != before[:2]):
                    raise ValueError("native artifact changed while being sealed")
            return self._seal(key, stream, before[2], seal_is_stable)

    def seal_bytes(self, kind, native_id, logical_path, data):
        """For finalized tiny summaries; callers need not create loose files."""
        if type(data) is not bytes or len(data) > INLINE:
            raise ValueError("inline evidence exceeds the small-summary limit")
        return self._seal(_key(kind,native_id,logical_path), BytesIO(data), len(data), lambda: None)

    def seal_pinned_git_ref(self, kind, native_id, logical_path, *, digest, size):
        """Record verified Git-only history without copying its large bytes."""
        if (not isinstance(digest,str) or not _HASH.fullmatch(digest)
                or type(size) is not int or not INLINE < size <= MAX_READ):
            raise ValueError("invalid pinned historical object receipt")
        return self._commit(_key(kind,native_id,logical_path),digest,size,"pinned_git",None)

    def _seal(self, key, stream, size, stable):
        if not 0 <= size <= MAX_OBJECT:
            raise ValueError("evidence size exceeds the host archival limit")
        if size <= INLINE:
            raw = stream.read(size + 1)
            if len(raw) != size:
                raise ValueError("native artifact size changed")
            stable()
            digest = hashlib.sha256(raw).hexdigest()
            return self._commit(key, digest, size, "gzip", gzip.compress(raw, mtime=0))

        self.objects.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.objects.resolve() != self.objects:
            raise ValueError("redirected evidence object directory")
        prefix = stream.read(4096)
        codec = _codec(prefix)
        h, copied = hashlib.sha256(), 0
        with tempfile.NamedTemporaryFile(dir=self.objects, prefix=".receiving-") as tmp:
            writer = (gzip.GzipFile(fileobj=tmp, mode="wb", mtime=0, filename="")
                      if codec == "gzip" else nullcontext(tmp))
            with writer as sink:
                chunk = prefix
                while chunk:
                    copied += len(chunk)
                    if copied > size:
                        raise ValueError("native artifact grew while being sealed")
                    h.update(chunk)
                    sink.write(chunk)
                    chunk = stream.read(CHUNK)
            stable()
            if copied != size:
                raise ValueError("native artifact was truncated while being sealed")
            tmp.flush()
            os.fsync(tmp.fileno())
            digest = h.hexdigest()
            path = self.objects / f"{digest}.{codec}"
            try:
                os.link(tmp.name, path)
            except FileExistsError:
                with _open_file(path) as existing, _readable(existing, codec) as raw:
                    _verify_stream(raw, None, digest, size)
            fd = os.open(self.objects, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        return self._commit(key, digest, size, codec, None)

    def _commit(self, key, digest, size, codec, inline):
        # Original bytes or the durable, immutable object exist before the
        # reference is published. No large-file I/O inside the SQLite lock.
        with self.register._database(write=True, timeout=INDEX_TIMEOUT) as db:
            db.executescript(_SCHEMA)
            with db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT sha256 FROM workbench_evidence_refs_v1 "
                                 "WHERE kind=? AND native_id=? AND logical_path=?", key).fetchone()
                if row is not None and row["sha256"] != digest:
                    raise ValueError("sealed evidence cannot be overwritten; keep a new revision")
                db.execute("INSERT INTO workbench_evidence_objects_v1 VALUES (?,?,?,?) "
                           "ON CONFLICT(sha256) DO UPDATE SET codec=excluded.codec,inline_blob=excluded.inline_blob "
                           "WHERE workbench_evidence_objects_v1.codec='pinned_git' AND excluded.codec!='pinned_git'",
                           (digest,size,codec,inline))
                db.execute("INSERT OR IGNORE INTO workbench_evidence_refs_v1 VALUES (?,?,?,?)", (*key,digest))
        return dict(sha256=digest, size=size, codec=codec, inline=inline is not None)

    def _row(self, kind, native_id, logical_path):
        key = _key(kind,native_id,logical_path)
        with self.register._database(write=False, timeout=INDEX_TIMEOUT) as db:
            if db is None or not db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (_TABLE,)).fetchone():
                row = None
            else:
                row = db.execute(
                    "SELECT o.* FROM workbench_evidence_refs_v1 r "
                    "LEFT JOIN workbench_evidence_objects_v1 o ON o.sha256=r.sha256 "
                    "WHERE r.kind=? AND r.native_id=? AND r.logical_path=?", key).fetchone()
        if row is None:
            raise FileNotFoundError("no sealed artifact for this native run")
        if (not isinstance(row["sha256"], str) or not _HASH.fullmatch(row["sha256"])
                or type(row["size"]) is not int or not 0 <= row["size"] <= MAX_OBJECT
                or row["codec"] not in ("gzip","raw","pinned_git")):
            raise ValueError("invalid or missing sealed evidence object")
        return row

    def _copy(self, row, dest):
        digest,size,codec = (row[x] for x in ("sha256","size","codec"))
        if codec == "pinned_git":
            raise FileNotFoundError("exact pinned Git content must be opened through the historical index")
        inline = row["inline_blob"]
        if inline is None:
            try:
                source = _open_file(self.objects / f"{digest}.{codec}")
            except FileNotFoundError as exc:
                raise OSError("sealed evidence reference exists but its object is missing") from exc
        else:
            if size > INLINE or len(inline) > INLINE + 1024:
                raise ValueError("invalid inline evidence receipt")
            source = BytesIO(inline)
        with closing(source), _readable(source,codec) as raw:
            _verify_stream(raw,dest,digest,size)

    def read_bytes(self, kind, native_id, logical_path, *, limit=MAX_READ):
        row = self._row(kind,native_id,logical_path)
        if type(limit) is not int or not 0 <= limit <= MAX_READ or row["size"] > limit:
            raise ValueError("sealed evidence exceeds small-read limit; use the native stream or restore")
        dest = BytesIO()
        self._copy(row,dest)
        return dest.getvalue()

    def restore_file(self, kind, native_id, logical_path, target):
        """Verify while copying, then atomically publish a new regular file."""
        row = self._row(kind,native_id,logical_path)
        target = Path(target)
        if not target.is_absolute() or target.parent.resolve(strict=True) != target.parent:
            raise ValueError("restore destination must be a known, unredirected directory")
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".restoring-") as tmp:
            self._copy(row,tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(tmp.name,target)  # never overwrite
        return row["sha256"]
