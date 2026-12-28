"""Registered local LeRobot views, bounded CPU scanner, atomic cache and HTTP adapter."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import parse_qs, urlparse

from benchmarks.b1k2026.data.realized_actions import DESTINATION
from workbench.resources.storage import StorageService, clean_path

# Change when input interpretation, calculation or cache wire format changes.
ENGINE = "joint-distribution-1"
MAX_JSON = 16 * 1024 * 1024
MAX_CACHE = 48 * 1024 * 1024
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,79})?")


class Busy(ValueError):
    pass


def _regular(path, root):
    if not path.is_relative_to(root) or path.resolve() != path or not path.is_file():
        raise ValueError("Expected regular, non-redirected file in registered dataset")
    return path


def _json(path, root, limit=MAX_JSON):
    path = _regular(path,root)
    if path.stat().st_size > limit:
        raise ValueError("JSON exceeds diagnostics size limit")
    with path.open("rb") as f:
        return json.load(f)


def _id(value):
    if not isinstance(value,str) or not ID.fullmatch(value):
        raise ValueError("Exact registered dataset ID required")
    return value


def catalog(project, rows):
    """Explicit storage registrations plus shipped pinned download/label references.

    Do not evaluate training options (queries GPUs), glob drives, follow links,
    or let request fields supply a file/manifest path. Only canonical immediate
    child views declared in a registered dataset's own manifest are trusted.
    """
    project = Path(project).resolve()
    result, seen = {}, set()

    def add(key, name, path, raw=False):
        key = _id(key)
        if not path.is_absolute() or path != path.resolve() or path in seen:
            return
        if key in result:
            raise ValueError("Ambiguous registered dataset ID")
        if not path.is_dir() or not (path/"meta/info.json").is_file():
            return
        result[key] = dict(id=key,label=name,path=path,native_source=raw)
        seen.add(path)

    def views(key, label, directory):
        if not directory.is_absolute() or directory != directory.resolve() or not directory.is_dir():
            return
        add(key,label,directory)
        manifest = directory/"data_manifest.json"
        if not manifest.is_file():
            return
        try:
            records = _json(manifest,directory).get("views",{})
        except (ValueError, OSError, AttributeError):
            return
        if not isinstance(records,dict):
            return
        for split, value in records.items():
            if not isinstance(split,str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}",split):
                continue
            if not isinstance(value,dict) or value.get("path") != str(directory/split):
                continue
            add(f"{key}/{split}", f"{label}/{split}", directory/split)

    download = project/"docs/v1_2/downloads/manifest.json"
    if download.is_file():
        for row in _json(download,project).get("resources",[]):
            if row.get("repo_type") == "dataset":
                p = Path(row["target"])
                if ID.fullmatch(p.name):
                    add(p.name,p.name,p,raw=row.get("repo")=="behavior-1k/2026-challenge-demos")
    views(DESTINATION.name,DESTINATION.name,DESTINATION)
    for row in rows:
        if (not isinstance(row,dict) or row.get("registered") is not True or row.get("host")!="4090"
                or row.get("kind")!="dataset" or not re.fullmatch(r"resource:[a-f0-9]{20}",str(row.get("id")))):
            continue
        key = row["id"].replace(":","-")
        path = Path(clean_path(row.get("path")))
        views(key, str(row.get("name") or path.name), path)
    return result


def _input(view):
    root = view["path"]
    if not root.is_dir() or root.resolve() != root:
        raise ValueError("Registered dataset missing or redirected")
    h = hashlib.sha256()
    for part in (ENGINE,str(root),str(view["native_source"])):
        h.update(part.encode()+b"\0")
    meta = {}
    for name in ("info","modality","stats","relative_stats"):
        path = root/"meta"/(name+".json")
        if path.exists() or path.is_symlink():
            _regular(path,root)
            if path.stat().st_size > MAX_JSON:
                raise ValueError("Statistics file exceeds size limit")
            data = path.read_bytes()
            meta[name] = json.loads(data)
            if not isinstance(meta[name],dict):
                raise ValueError("Expected JSON object for "+name)
            h.update(name.encode()+b":"+hashlib.sha256(data).digest())
        elif name == "info":
            raise ValueError("Missing dataset metadata")
        else:
            meta[name] = {}
    data_dir = root/"data"
    if not data_dir.is_dir() or data_dir.resolve()!=data_dir:
        raise ValueError("Missing or redirected registered data directory")
    def fail_walk(exc):
        raise exc

    def parquet_files(parent):
        found = []
        for directory,dirs,names in os.walk(parent,followlinks=False,onerror=fail_walk):
            directory = Path(directory)
            if any((directory/d).is_symlink() for d in dirs):
                raise ValueError("Redirected data subtree")
            for name in names:
                if name.endswith(".parquet"):
                    found.append(_regular(directory/name,root))
        return sorted(found)

    files = parquet_files(data_dir)
    if not files:
        raise ValueError("No parquet data in registered view")
    epdir = root/"meta/episodes"
    meta_files = []
    if epdir.exists() or epdir.is_symlink():
        if epdir.resolve()!=epdir or not epdir.is_dir():
            raise ValueError("Invalid episode metadata directory")
        meta_files = parquet_files(epdir)
        if not meta_files:
            raise ValueError("Episode metadata directory empty")
    meta["episode_files"] = meta_files
    for file in files+meta_files:
        st = file.stat()
        signature = (str(file.relative_to(root)),st.st_dev,st.st_ino,st.st_size,
                     st.st_mtime_ns,st.st_ctime_ns)
        h.update(json.dumps(signature,separators=(",",":")).encode()+b"\0")
    return h.hexdigest(),meta,files


class Audit:
    def __init__(self, project, rows, cache_dir=None):
        self.project = Path(project).resolve()
        self.datasets = catalog(self.project,rows)
        self.cache = Path(cache_dir) if cache_dir is not None else self.project/"outputs/distribution_audit"
        if not self.cache.is_absolute() or self.cache.resolve()!=self.cache:
            raise ValueError("Invalid cache directory")

    def options(self):
        return {"datasets":[dict(id=r["id"],label=r["label"]) for r in self.datasets.values()]}

    def _select(self,key):
        view = self.datasets.get(_id(key))
        if view is None:
            raise ValueError("Unknown or unavailable registered dataset")
        if self.cache.resolve()!=self.cache or self.cache.is_relative_to(view["path"]):
            raise ValueError("Invalid diagnostics cache location")
        file = self.cache/(hashlib.sha256(key.encode()).hexdigest()+".json")
        return view,file

    def get(self,key):
        view,file = self._select(key)
        base = dict(dataset_id=key)
        if not file.exists() and not file.is_symlink():
            return dict(base,status="missing")
        sig,_,_ = _input(view)  # hashes metadata and stats shard identities, never reads parquet rows
        cached = _json(file,self.cache,MAX_CACHE)
        if isinstance(cached,dict) and cached.get("fingerprint")==sig and cached.get("dataset_id")==key:
            report = cached.get("report")
            if isinstance(report,dict) and report.get("schema_version")==1:
                return dict(base,status="ready",fingerprint=sig,report=report)
        return dict(base,status="stale")

    def refresh(self,key):
        from workbench.resources.distribution_math import compute
        view,file = self._select(key)
        self.cache.mkdir(parents=True,exist_ok=True)
        # One CPU scan at a time (across processes/datasets). Never queue a
        # second expensive refresh behind an accidental double-click.
        fd = os.open(self.cache/".refresh.lock",os.O_CREAT|os.O_NOFOLLOW|os.O_RDWR,0o600)
        with os.fdopen(fd,"rb") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                raise Busy("Another distribution scan is running") from None
            sig,meta,files = _input(view)
            expected = None
            if meta["episode_files"]:
                import pyarrow.parquet as pq
                expected = {}
                for epfile in meta["episode_files"]:
                    for record in pq.ParquetFile(epfile).read(columns=["episode_index","length"]).to_pylist():
                        eid, length = record.get("episode_index"), record.get("length")
                        if type(eid)!=int or type(length)!=int or length<1 or eid in expected:
                            raise ValueError("Invalid episode metadata identity or length")
                        expected[eid] = length
            result = compute(files,meta["info"],meta["modality"],meta["stats"],
                             meta["relative_stats"],self.cache,native_source=view["native_source"],
                             expected=expected)
            if sig != _input(view)[0]:
                raise ValueError("Dataset changed during scan; previous cache was retained")
            reply = dict(dataset_id=key,fingerprint=sig,report=result,status="ready")
            with tempfile.NamedTemporaryFile(mode="w",prefix=".pending-",dir=self.cache,
                                             delete=False,encoding="utf-8") as out:
                tmp = Path(out.name)
                try:
                    json.dump(reply,out,allow_nan=False,ensure_ascii=False,separators=(",",":"))
                    out.flush()
                    if out.tell()>MAX_CACHE:
                        raise ValueError("Report exceeds cache size limit")
                    os.fsync(out.fileno())
                    os.replace(tmp,file)
                finally:
                    tmp.unlink(missing_ok=True)
            return reply


def handle(handler, project, write=False):
    """Bounded same-origin UI writes; cache reads never refresh even on a miss."""
    try:
        url = urlparse(handler.path)
        if write:
            if url.query or handler.headers.get("Transfer-Encoding") is not None:
                raise ValueError("Unexpected query or body encoding")
            origin = handler.headers.get("Origin")
            if origin and urlparse(origin).netloc != handler.headers.get("Host"):
                raise ValueError("Same-origin refresh required")
            if handler.headers.get("Content-Type","").split(";")[0].strip()!="application/json":
                raise ValueError("Expected application/json")
            size = int(handler.headers.get("Content-Length",0))
            if not 0 < size <= 1024:
                raise ValueError("Invalid request body size")
            payload = json.loads(handler.rfile.read(size))
            if not isinstance(payload,dict) or set(payload)!={"dataset_id"}:
                raise ValueError("Supply exactly dataset_id")
            key = _id(payload["dataset_id"])
        else:
            params = parse_qs(url.query, keep_blank_values=True, strict_parsing=True,max_num_fields=1)
            if url.path.endswith("/datasets"):
                if params:
                    raise ValueError("Dataset listing takes no parameters")
                key = None
            elif set(params)=={"dataset_id"} and len(params["dataset_id"])==1:
                key = _id(params["dataset_id"][0])
            else:
                raise ValueError("Supply exactly one dataset_id")
        svc = Audit(project,handler._storage().registered())
        result = svc.refresh(key) if write else svc.options() if key is None else svc.get(key)
        return handler._json(result)
    except Busy as err:
        return handler._json({"error":str(err)},409)
    except (ValueError, KeyError, TypeError, OverflowError, AttributeError) as err:
        # Some parser exceptions contain raw paths/data. Avoid exposing them.
        safe = str(err) if type(err) is ValueError and len(str(err))<180 and "/" not in str(err) else "Invalid dataset metadata or request"
        return handler._json({"error":safe},400)
    except ImportError:
        return handler._json({"error":"CPU diagnostics require numpy and pyarrow"},503)
    except OSError:
        return handler._json({"error":"Dataset or diagnostics cache unavailable"},503)


def compact(reply):
    if reply.get("status")!="ready":
        return reply
    report = reply["report"]
    flagged = []
    torso = []
    for c in report["channels"]:
        flagged_steps = [{"k":s["k"],"flags":s["flags"]} for s in c["steps"] if s["flags"]]
        if flagged_steps:
            flagged.append(dict(channel=c["id"],steps=flagged_steps))
        if c["group"]=="torso":
            for s in c["steps"]:
                if s["k"] in (0,3,7,15):
                    torso.append(dict(channel=c["id"],joint_number=c["group_index"]+1,action_index=c["action_index"],unit=c["unit"],source=c["bounds_source"],
                        **{f:s[f] for f in ("k","count","q01","q99","effective_min","effective_max",
                            "range_ratio","one_sided","zero_normalized","still_fraction","clip_fraction")}))
    return dict(dataset_id=reply["dataset_id"],fingerprint=reply["fingerprint"],
                frames=report["frame_count"],episodes=report["episode_count"],torso=torso,
                flagged=flagged,profile=report["profile"],warnings=report["warnings"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=["list","read","refresh"])
    parser.add_argument("--dataset-id")
    parser.add_argument("--cache-dir",type=Path,help="Standalone CPU acceptance only; must be outside source data")
    parser.add_argument("--compact",action="store_true",help="Issue acceptance table and all flagged channels")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    svc = Audit(project, StorageService(project,{},None).registered(),args.cache_dir)
    reply = (svc.options() if args.operation=="list" else svc.get(args.dataset_id)
             if args.operation=="read" else svc.refresh(args.dataset_id))
    print(json.dumps(compact(reply) if args.compact else reply,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
