"""Bounded read-only export of registered, finished evaluation recordings."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from workbench.artifacts.episodes import native_rows

MAX_EXPORT = 16 * 1024 * 1024
PAGE = 24 * 1024
MAX_CLIP_SECONDS = 30
CACHE_TTL = 3600
CACHE_MAX = 256 * 1024 * 1024


def _registered(root, row, key):
    root = Path(root).resolve(strict=True)
    directory = Path(row["output"]).resolve(strict=True)
    if not directory.is_relative_to(root):
        raise ValueError("evaluation outside registered project")
    rows = native_rows(row)
    matches = [r for r in rows if r["key"] == key]
    if len(matches) != 1:
        raise ValueError("select exact terminal episode_key")
    record = matches[0]
    ref = record.get("video_file") or record.get("video_ref")
    if ref is None and row.get("stage_protocol") != "diagnostic-stage-v1":
        # Official full-task recordings use sibling json/ and videos/
        # directories, with identical stems. Only a terminal registered
        # identity can select this exact counterpart; never search by index.
        match = re.fullmatch(r"native:((?:env[0-9]+/)?)(json)/([A-Za-z0-9_.-]+)\.json", key)
        if match:
            result_file = directory / key.removeprefix("native:")
            if (result_file.is_file() and not result_file.is_symlink()
                    and not any(p.is_symlink() for p in result_file.parents
                                if p != directory and p.is_relative_to(directory))
                    and result_file.resolve(strict=True).is_relative_to(directory)):
                ref = match.group(1) + "videos/" + match.group(3) + ".mp4"
    if not isinstance(ref, str):
        raise ValueError("no registered video for this episode")
    rel = Path(ref)
    if rel.is_absolute() or ".." in rel.parts or not re.fullmatch(
            r"(?:env[0-9]+/)?videos/(?:gpu[0-9]+(?:_resume[0-9]+)?/)?[A-Za-z0-9_.-]+\.mp4", ref):
        raise ValueError("invalid registered video reference")
    source = directory / rel
    if source.is_symlink() or any(p.is_symlink() for p in source.parents if p != directory and p.is_relative_to(directory)):
        raise ValueError("symlink video not supported")
    source = source.resolve(strict=True)
    if not source.is_relative_to(directory) or not source.is_file():
        raise ValueError("registered video unavailable")
    return source, record


def _probe(source):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height,avg_frame_rate,nb_frames,duration:format=duration",
                        "-of", "json", str(source)], capture_output=True, check=True, timeout=15)
    value = json.loads(p.stdout)
    s = value["streams"][0]
    duration = float(s.get("duration") or value["format"]["duration"])
    n, d = map(int, s["avg_frame_rate"].split("/"))
    fps = n/d
    if not math.isfinite(duration) or duration <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("recording timing metadata unavailable")
    return dict(duration_seconds=duration, fps=fps, width=int(s["width"]),
                height=int(s["height"]), frame_count=int(s["nb_frames"]) if str(s.get("nb_frames","")).isdigit() else None)


def _selector(field, metadata):
    if field in (None, "metadata"):
        return {"mode": "metadata"}
    try:
        if isinstance(field, str) and field.startswith("mode="):
            # Plain query syntax survives clients that auto-decode JSON strings.
            # No paths, URLs or arbitrary ffmpeg arguments are accepted.
            from urllib.parse import parse_qsl
            pairs = parse_qsl(field, strict_parsing=True, keep_blank_values=True,
                              max_num_fields=8)
            spec = {}
            for key, value in pairs:
                if key in spec:
                    raise ValueError("duplicate media selection field")
                if key in ("width", "fps", "frame_index"):
                    if not re.fullmatch(r"[0-9]+", value):
                        raise ValueError("integer required: " + key)
                    value = int(value)
                elif key in ("start_seconds", "end_seconds", "at_seconds"):
                    value = float(value)
                spec[key] = value
        else:
            spec = json.loads(field)
    except (TypeError, ValueError):
        raise ValueError("field must be metadata, mode=... query, or JSON media selection")
    if not isinstance(spec, dict) or spec.get("mode") not in ("clip", "frame", "original"):
        raise ValueError("mode must be clip, frame or original")
    mode = spec["mode"]
    allowed = {"mode", "width"} | ({"start_seconds", "end_seconds", "fps"} if mode == "clip" else
                                  {"at_seconds", "frame_index", "format"} if mode == "frame" else set())
    if set(spec)-allowed:
        raise ValueError("unknown media selection field")
    if mode == "original":
        if set(spec) != {"mode"}:
            raise ValueError("original mode accepts no other fields")
        return spec
    width = spec.get("width", 480)
    if type(width) is not int or not 160 <= width <= 1280 or width % 2:
        raise ValueError("width must be even, 160..1280")
    spec["width"] = width
    def number(key):
        v = spec.get(key)
        if type(v) not in (float, int) or not math.isfinite(v):
            raise ValueError("finite " + key + " required")
        return float(v)
    if mode == "clip":
        start, end = number("start_seconds"), number("end_seconds")
        if not 0 <= start < end <= metadata["duration_seconds"] + 1e-6 or end-start > MAX_CLIP_SECONDS:
            raise ValueError("clip outside recording or exceeds 30 seconds")
        fps = spec.get("fps", 12)
        if type(fps) is not int or not 1 <= fps <= 30:
            raise ValueError("fps must be 1..30")
        spec.update(start_seconds=start, end_seconds=end, fps=fps)
    else:
        if ("at_seconds" in spec) == ("frame_index" in spec):
            raise ValueError("specify exactly one of at_seconds or frame_index")
        if "frame_index" in spec:
            i = spec["frame_index"]
            count = metadata.get("frame_count")
            if type(i) is not int or i < 0 or count is None or i >= count:
                raise ValueError("frame index outside known recording")
        elif not 0 <= number("at_seconds") < metadata["duration_seconds"]:
            raise ValueError("frame time outside recording")
        fmt = spec.get("format","jpg")
        if fmt not in ("jpg","png"):
            raise ValueError("format must be jpg or png")
        spec["format"] = fmt
    return spec


def _stat(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


def _prune(cache):
    now = time.time()
    files = []
    for p in cache.iterdir():
        if not p.is_file() or p.is_symlink() or not re.fullmatch(r"[a-f0-9]{64}\.(mp4|jpg|png)", p.name):
            continue
        s = p.stat()
        if now-s.st_mtime > CACHE_TTL:
            p.unlink(missing_ok=True)
        else:
            files.append((s.st_mtime, s.st_size, p))
    total = sum(s for _, s, _ in files)
    for _, size, path in sorted(files):
        if total <= CACHE_MAX:
            break
        path.unlink(missing_ok=True)
        total -= size


def _render(source, spec, cache, identity):
    ext = "mp4" if spec["mode"] == "clip" else spec["format"]
    key = hashlib.sha256(json.dumps([identity, spec], sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    _prune(cache)
    output = cache / (key+"."+ext)
    if output.is_file() and not output.is_symlink():
        return output
    fd, name = tempfile.mkstemp(suffix="."+ext, dir=cache)
    os.close(fd)
    temp = Path(name)
    try:
        args = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "1"]
        if spec["mode"] == "clip":
            args += ["-ss", str(spec["start_seconds"]), "-i", str(source),
                     "-t", str(spec["end_seconds"]-spec["start_seconds"]),
                     "-map", "0:v:0", "-an",
                     "-vf", f'scale={spec["width"]}:-2,fps={spec["fps"]}',
                     "-c:v", "libx264", "-threads", "1", "-preset", "fast", "-crf", "27",
                     "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        else:
            if "at_seconds" in spec:
                args += ["-ss", str(spec["at_seconds"])]
            args += ["-i", str(source), "-map", "0:v:0", "-an"]
            filters = []
            if "frame_index" in spec:
                filters.append(f'select=eq(n\\,{spec["frame_index"]})')
            filters.append(f'scale={spec["width"]}:-2')
            args += ["-vf", ",".join(filters), "-frames:v", "1", "-threads", "1"]
            if ext == "jpg":
                args += ["-q:v", "3"]
        args += [str(temp)]
        subprocess.run(args, capture_output=True, check=True, timeout=45)
        if not 0 < temp.stat().st_size <= MAX_EXPORT:
            raise ValueError("export empty or too large; choose shorter clip or smaller width")
        if _stat(source) != identity:
            raise ValueError("source changed during export")
        os.replace(temp, output)
        return output
    finally:
        temp.unlink(missing_ok=True)


def export_media(root, row, episode_key, field=None, offset=0, limit=30):
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 200:
        raise ValueError("offset is bytes; limit must be 1..200 KiB")
    source, record = _registered(root, row, episode_key)
    identity = _stat(source)
    metadata = _probe(source)
    spec = _selector(field, metadata)
    result = dict(available=True, episode_key=episode_key, source_name=source.name,
                  source_bytes=identity[2], metadata=metadata, selection=spec,
                  time_basis="recording presentation time, not control tick")
    if spec["mode"] == "metadata":
        return result
    if spec["mode"] == "original":
        path = source
    else:
        path = _render(source, spec, Path(root)/"outputs"/"memory_vla_mcp"/"media_exports", identity)
    size = path.stat().st_size
    if not 0 < size <= MAX_EXPORT:
        raise ValueError("file exceeds export limit; select clip")
    if offset >= size:
        raise ValueError("byte offset outside export")
    # Hash before page return; client verifies concatenated bytes.
    with path.open("rb") as f:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
        digest = hasher.hexdigest()
        f.seek(offset)
        data = f.read(min(PAGE, limit*1024))
    if _stat(source) != identity:
        raise ValueError("source changed during export")
    end = offset+len(data)
    ext = path.suffix
    return dict(result, filename=source.stem+("-clip" if spec["mode"]=="clip" else "-frame" if spec["mode"]=="frame" else "")+ext,
                mime_type={".mp4":"video/mp4",".jpg":"image/jpeg",".png":"image/png"}[ext],
                total_bytes=size, sha256=digest, offset=offset, returned_bytes=len(data),
                next_offset=end if end<size else None, encoding="base64", content_base64=base64.b64encode(data).decode("ascii"))
