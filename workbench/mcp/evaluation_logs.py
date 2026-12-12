"""Bounded local native evaluation logs for exact registered job identities.

The launcher stdout can be empty because the evaluator writes into its own
artifact directory. No caller-controlled path or generic file read endpoint.
"""
import json
from pathlib import Path


def _inside(root, path):
    try:
        path = path.resolve(strict=True)
        return path if path.is_relative_to(root) else None
    except (OSError, ValueError):
        return None


def _json_file(root, path, limit=2 * 1024 * 1024):
    path = _inside(root, path)
    if path is None or not path.is_file() or path.stat().st_size > limit:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _tail(root, path, limit=2600):
    path = _inside(root, path)
    if path is None or not path.is_file():
        return ""
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - limit))
            return stream.read(limit).decode("utf-8", errors="replace")
    except OSError:
        return ""


def _registered_output(project, row, job_id):
    """Resolve only the output of the exact registered job."""
    if not isinstance(row.get("output"), str):
        return None
    try:
        root = (Path(project) / "Output" / "B1k2026").resolve(strict=True)
    except OSError:
        return None
    output = _inside(root, Path(row["output"]))
    if output is None or not output.is_dir():
        return None
    job = _json_file(output, output / "job.json")
    if job.get("job_id", job.get("id")) != job_id:
        return None
    return output


def read_evaluation_log_page(project, row, job_id, field=None, offset=0, limit=50):
    """Catalog and page fixed evaluator logs; offset is bytes, limit in 128-byte units."""
    import codecs
    import os
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 200:
        raise ValueError("offset >= 0 and limit 1..200 required")
    output = _registered_output(project, row, job_id)
    if output is None:
        return None
    allowed = {}
    for folder in ("", "env01/", "env02/", "env03/", "env04/"):
        for filename in ("evaluator.log", "evaluator-parent.log"):
            key = folder + filename
            # Reject symlinks that alias another file, even within this job.
            raw = output / key
            path = _inside(output, raw)
            if path == raw and path.is_file():
                allowed[key] = path
    if field is None:
        return {"logs": [{"field": key, "bytes": path.stat().st_size}
                         for key, path in allowed.items()],
                "offset_unit": "bytes", "limit_unit": "128 bytes"}
    if field not in allowed:
        raise ValueError("select an exact registered evaluator log from the catalog")
    with allowed[field].open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if offset > size:
            raise ValueError("offset exceeds current log size")
        stream.seek(offset)
        data = stream.read(min(limit * 128, size - offset))
    # Keep incomplete UTF-8 codepoints for the next page, not replacement characters.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    value = decoder.decode(data, final=offset + len(data) >= size)
    pending, _ = decoder.getstate()
    end = offset + len(data) - len(pending)
    return {"field": field, "value": value, "offset": offset,
            "next_offset": end if end < size else None,
            "bytes": size, "read_bytes": end - offset,
            "offset_unit": "bytes", "limit_unit": "128 bytes"}


def read_evaluation_logs(project, row, job_id):
    """Read only fixed filenames beneath the registered native job output."""
    output = _registered_output(project, row, job_id)
    if output is None:
        return None
    parent = _json_file(output, output / "runner.json")
    folders = [output]
    for name in ("env01", "env02", "env03", "env04"):
        folder = _inside(output, output / name)
        if folder is not None and folder.is_dir():
            folders.append(folder)
    logs, processes = [], []
    for folder in folders:
        runner = _json_file(output, folder / "runner.json")
        label = "." if folder == output else folder.name
        code = runner.get("evaluator_returncode")
        if runner:
            processes.append(dict(environment=label, state=runner.get("state"),
                                  evaluator_returncode=code,
                                  elapsed_wall_s=runner.get("elapsed_wall_s")))
        tail = _tail(output, folder / "evaluator.log")
        # The parent log contains Python-side prelaunch errors when no
        # evaluator was spawned. Keep it separate from the renderer output.
        prelaunch = _tail(output, folder / "evaluator-parent.log", limit=700)
        if tail or prelaunch:
            logs.append(f"[{label}/evaluator.log; exit={code}]\n{tail}\n{prelaunch}")
    return dict(log_tail="\n\n".join(logs)[-12000:],
                evaluation_runtime=processes,
                failure_reason=("native_evaluator_sigsegv"
                                if any(p["evaluator_returncode"] == -11 for p in processes)
                                else None),
                runner_state=parent.get("state"))
