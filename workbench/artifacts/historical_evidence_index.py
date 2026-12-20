"""Exact historical small receipts in the existing Workbench evidence index."""
from __future__ import annotations

from fnmatch import fnmatchcase
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import subprocess
from urllib.parse import quote

from workbench.artifacts.evidence_store import EvidenceStore, INLINE, MAX_READ


REPORT = Path("reports/training")
INDEX = REPORT/"structured_evidence.json"
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+\-]{0,199}\Z")
_RUN = r"reports/training/runs/[A-Za-z0-9][A-Za-z0-9_.+\-]*/[A-Za-z0-9][A-Za-z0-9_.+\-]*/[A-Za-z0-9][A-Za-z0-9_.+\-]*"
_STRUCT = re.compile(_RUN+r"/(?:latest\.json|events/[a-f0-9]+-[a-f0-9]+/(?:workbench\.json|MANIFEST\.json|source/web_source_manifest\.json)|native_evaluations/[a-f0-9]{16}/(?:evaluation|MANIFEST)\.json)\Z")
_CANONICAL = re.compile(r"reports/training/evaluations/([a-f0-9]{16})/(origin|results)\.json\Z")
_LEGACY = re.compile(_RUN+r"/evaluations/([a-f0-9]{16})/(origin\.json|results\.json|episodes\.jsonl)\Z")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _size_digest(digest,size,limit):
    return (isinstance(digest,str) and _SHA.fullmatch(digest) is not None
            and type(size) is int and 0 <= size <= limit)


@lru_cache(maxsize=12)
def _catalog(path, identity):
    # Cache parsing only while the tracked index inode, size and mtime agree.
    with path.open("rb") as stream:
        raw=stream.read(1024*1024+1)
    if len(raw)>1024*1024:
        raise ValueError("historical evidence index exceeds its bound")
    spec=json.loads(raw)
    if (not isinstance(spec,dict) or set(spec)-{"schema","commit","paths","aliases"}
            or type(spec.get("schema")) is not int or spec["schema"]!=1
            or re.fullmatch(r"[a-f0-9]{40}",str(spec.get("commit",""))) is None
            or not isinstance(spec.get("paths"),dict) or not isinstance(spec.get("aliases",{}),dict)):
        raise ValueError("invalid historical evidence index")
    paths,aliases=spec["paths"],spec.get("aliases",{})
    for name,row in paths.items():
        if (not (_STRUCT.fullmatch(name) or _CANONICAL.fullmatch(name)) or not isinstance(row,list) or len(row)!=4
                or row[0] not in ("training","evaluation") or not isinstance(row[1],str)
                or not _ID.fullmatch(row[1]) or not _size_digest(row[2],row[3],MAX_READ)):
            raise ValueError("invalid indexed historical structured receipt")
    for name,row in aliases.items():
        m=_LEGACY.fullmatch(name)
        if (m is None or not isinstance(row,list) or len(row)!=3
                or row[0]!=f"reports/training/evaluations/{m[1]}/{m[2]}"
                or not _size_digest(row[1],row[2],MAX_READ)):
            raise ValueError("invalid exact historical evaluation alias")
    return spec["commit"], paths, aliases, _sha(raw)


def catalog(root):
    index=Path(root).resolve()/INDEX
    if index.resolve()!=index:
        raise ValueError("redirected historical evidence index")
    if not index.is_file():
        return None,{},{},None
    s=index.stat()
    return _catalog(index,(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns))


def _relative(root,path):
    path=Path(path)
    if path.resolve()!=path or not path.is_relative_to(root/REPORT):
        raise FileNotFoundError("not a registered historical evidence path")
    return path.relative_to(root).as_posix()


def _same(data,digest,size):
    if len(data)!=size or _sha(data)!=digest:
        raise ValueError("historical archived bytes do not match their pinned receipt")
    return data


def _git(root,commit,names):
    """Exact object transport only; never allow a lazy network fetch."""
    if not names:
        return
    command=["git","--no-replace-objects","-c","protocol.allow=never",
             "-c","protocol.file.allow=never","-c","protocol.https.allow=never",
             "-c","protocol.http.allow=never","-c","protocol.ssh.allow=never",
             "-C",str(root),"cat-file","--batch"]
    raw_input="".join(f"{commit}:{name}\n" for name in names).encode("ascii")
    env={k:v for k,v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_NO_LAZY_FETCH="1",GIT_TERMINAL_PROMPT="0")
    try:
        raw=subprocess.check_output(command,input=raw_input,env=env,stderr=subprocess.DEVNULL,timeout=30)
    except (OSError,subprocess.SubprocessError) as exc:
        raise FileNotFoundError("fixed historical evidence is unavailable from local Git") from exc
    offset=0
    for name,(digest,expected_size) in names.items():
        end=raw.find(b"\n",offset)
        header=raw[offset:end].split()
        if (end<offset or len(header)!=3 or header[1]!=b"blob"
                or header[2] != str(expected_size).encode()):
            raise FileNotFoundError("exact historical evidence object missing or has unexpected size")
        offset=end+1+expected_size
        if raw[offset:offset+1]!=b"\n":
            raise ValueError("truncated historical Git object")
        yield name,_same(raw[end+1:offset],digest,expected_size)
        offset+=1
    if offset!=len(raw):
        raise ValueError("unexpected historical Git response")


def _physical(root,name):
    p=root/name
    if p.resolve()!=p:
        raise ValueError("redirected historical evidence file")
    _relative(root,p)
    if not p.is_file():
        raise FileNotFoundError("historical evidence is not materialized")
    return p


def read_missing(root,absolute_path,expected_sha=None):
    root=Path(root).resolve()
    name=_relative(root,absolute_path)
    commit,paths,aliases,_=catalog(root)
    if name in paths:
        kind,native_id,digest,size=paths[name]
        if expected_sha is not None and expected_sha!=digest:
            raise ValueError("historical evidence expected digest changed")
        try:
            raw=EvidenceStore(root).read_bytes(kind,native_id,name,limit=MAX_READ)
        except FileNotFoundError:
            raw=dict(_git(root,commit,{name:(digest,size)}))[name]
        except OSError as exc:
            # A transient competing SQLite writer is not corruption. Never
            # hide invalid gzip, a lost object, or a corrupt database.
            error=exc.__cause__
            if not isinstance(error,sqlite3.OperationalError) or "locked" not in str(error).lower():
                raise
            raw=dict(_git(root,commit,{name:(digest,size)}))[name]
        return _same(raw,digest,size)
    if name in aliases:
        target,digest,size=aliases[name]
        if expected_sha is not None and expected_sha!=digest:
            raise ValueError("historical evaluation expected digest changed")
        try:
            with _physical(root,target).open("rb") as stream:
                return _same(stream.read(size+1),digest,size)
        except FileNotFoundError:
            if target in paths:
                return _same(read_missing(root,root/target,digest),digest,size)
            return dict(_git(root,commit,{target:(digest,size)}))[target]
    raise FileNotFoundError("not an indexed historical structured artifact")


def read_registered_history(root,absolute_path,expected_sha=None):
    root=Path(root).resolve()
    name=_relative(root,absolute_path)
    try:
        raw=_physical(root,name).read_bytes()
    except FileNotFoundError:
        return read_missing(root,absolute_path,expected_sha)
    if expected_sha is not None and _sha(raw)!=expected_sha:
        raise ValueError("existing historical evidence digest changed")
    return raw


def _matches(pattern,parts):
    if not pattern:
        return not parts
    if pattern[0]=="**":
        return _matches(pattern[1:],parts) or bool(parts) and _matches(pattern,parts[1:])
    return bool(parts) and fnmatchcase(parts[0],pattern[0]) and _matches(pattern[1:],parts[1:])


def list_entries(root,absolute_directory,pattern):
    """Like Path.glob for files, including exact archive records no longer loose."""
    root=Path(root).resolve()
    directory=Path(absolute_directory)
    base=_relative(root,directory)
    bits=PurePosixPath(pattern).parts
    if not bits or PurePosixPath(pattern).is_absolute() or any(p in (".","..") for p in bits):
        raise ValueError("historical evidence listing requires a relative glob")
    _,paths,aliases,_=catalog(root)
    existing={p for p in directory.glob(pattern) if p.is_file() and p.resolve()==p}
    virtual={root/k for k in (*paths,*aliases) if k.startswith(base+"/")
             and _matches(bits,tuple(k[len(base)+1:].split("/")))}
    return sorted(existing|virtual)


def pinned_reference(root,absolute_path):
    """Exact repository target of a migrated file or alias, if registered."""
    root=Path(root).resolve()
    name=_relative(root,absolute_path)
    commit,paths,aliases,_=catalog(root)
    if name not in paths and name not in aliases:
        return None
    return commit,aliases.get(name,[name])[0]


def archived_link(root,absolute_path):
    reference=pinned_reference(root,absolute_path)
    if reference is None:
        return None
    commit,target=reference
    return f"https://github.com/goudan009/memory_vla/blob/{commit}/{quote(target)}"


def hydrate(root):
    """Existing archive timer only; verify originals before indexing."""
    root=Path(root).resolve()
    commit,paths,aliases,digest=catalog(root)
    originals={name:(row[2],row[3]) for name,row in paths.items()}
    for target,sha,size in aliases.values():
        if originals.get(target,(sha,size))!=(sha,size):
            raise ValueError("conflicting canonical historical evaluation receipt")
        originals[target]=(sha,size)
    if sum(row[3] for row in paths.values() if row[3]<=INLINE)>MAX_READ:
        raise ValueError("small structured evidence exceeds hydration memory bound")

    data={}
    batch,cumulative={},0
    def check(items):
        for name,body in _git(root,commit,items):
            if name in paths and len(body)<=INLINE:
                data[name]=body
    for name,meta in originals.items():
        if cumulative+meta[1]>MAX_READ:
            check(batch)
            batch,cumulative={},0
        batch[name]=meta
        cumulative+=meta[1]
    check(batch)

    store=EvidenceStore(root)
    for name,(kind,native_id,expected,size) in paths.items():
        if size<=INLINE:
            proof=store.seal_bytes(kind,native_id,name,data[name])
            _same(store.read_bytes(kind,native_id,name,limit=INLINE),expected,size)
        else:
            proof=store.seal_pinned_git_ref(kind,native_id,name,digest=expected,size=size)
        if proof["sha256"]!=expected or proof["size"]!=size:
            raise ValueError("structured archive receipt mismatch")
    return dict(structured_index_sha256=digest,verified_structured_paths=len(paths),
                verified_legacy_aliases=len(aliases),inline_structured_paths=len(data),
                git_structured_paths=len(paths)-len(data),unique_structured_objects=len({
                    path[2] for path in paths.values()}))
