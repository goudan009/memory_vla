import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

import pytest

from scripts import training_archive
from workbench.artifacts.training_history_payloads import (CACHE, INDEX, REPORT, HistoricalTrainingPayloads, release_payload_status)
from workbench.jobs.training import TrainingManager


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def test_pinned_history_keeps_exact_workbench_package_and_verify(tmp_path):
    root = tmp_path.resolve()
    lane = root / REPORT / "runs/a100/run-a/baseline"
    event = lane / "events/abc-def"
    native = lane / "native_evaluations/abcd"
    identity = {"run": "run-a", "device": "a100", "arm": "baseline", "event": "abc-def"}
    info = {}

    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())

    def data(path, raw):
        write(path, raw)
        info[path.relative_to(root/REPORT).as_posix()] = [_sha(raw), len(raw)]
        return {"sha256": _sha(raw), "bytes": len(raw)}

    recorded = event / "recorded/config.json"
    source = event / "source/worker.py"
    raw = lane/"raw_metrics/part.jsonl"
    sub = native/"env01/json/evidence.json"
    digest = data(recorded, b'{"weight":1}')
    src = data(source, b'# actual old source')
    metrics = data(raw, b'{"step":1}\n')
    attachment = data(sub, b'{"observed":true}')
    write(event/"MANIFEST.json", {**identity, "files": {"recorded/config.json": digest, "source/worker.py": src},
          "metrics": {**metrics, "parts": [{**metrics, "path":"raw_metrics/part.jsonl"}], "origin":metrics}})
    write(native/"MANIFEST.json", {"files":{"env01/json/evidence.json":attachment}})
    write(lane/"latest.json", identity)
    write(lane/"training_report.md", b'original report')

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args]).decode().strip()

    git("init", "-q")
    git("add", "-f", str(REPORT))
    git("-c", "user.name=Archive Test", "-c", "user.email=archive-test@example.com",
        "commit", "-qm", "pinned original")
    pin = git("rev-parse", "HEAD")

    def evidence():
        name, payload = TrainingManager.archive_evidence(root, "a100", "run-a", "baseline")
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            return name, {k:archive.read(k) for k in archive.namelist()}

    original = evidence()
    write(root/INDEX, {"schema":1, "commit":pin, "paths":info})
    for path in (recorded,source,raw,sub):
        path.unlink()
    assert evidence() == original
    training_archive.verify(root)

    resolver = HistoricalTrainingPayloads(root)
    assert resolver.verify_pin() == 4
    from types import SimpleNamespace
    args = SimpleNamespace(root=root, devices=[], publish=False, verify_only=False,
                           workbench="unused", backfill=[], refresh_run=[])
    assert release_payload_status(root)["status"] == "pending"
    training_archive.run_local_cli(args)
    receipt = release_payload_status(root)
    assert (receipt["status"], receipt["verified_paths"], receipt["archive_commit"]) == ("verified", 4, pin)
    assert "paths" not in receipt
    training_archive.run_local_cli(args)
    assert receipt == release_payload_status(root)
    with pytest.raises(ValueError, match="checksum"):
        resolver.read_missing(sub,"0"*64)
    with pytest.raises(FileNotFoundError, match="not a registered"):
        resolver.read_missing(lane/"latest.json")
    cache = root/CACHE/digest["sha256"][:2]/digest["sha256"]
    write(cache, b"corrupt cache")
    with pytest.raises(ValueError, match="checksum"):
        evidence()
    cache.unlink()
    assert evidence() == original


def test_archive_rejects_malformed_path_and_never_downloads(tmp_path):
    root = tmp_path.resolve()
    index = root/INDEX
    index.parent.mkdir(parents=True)
    value = {"schema":1,"commit":"1"*40,"paths":{"runs/a100/../run/a/b.json":["2"*64,2]}}
    index.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="receipt"):
        HistoricalTrainingPayloads(root)
    value["paths"] = {"runs/a100/z/run/raw_metrics/a.jsonl":["2"*64,2]}
    index.write_text(json.dumps(value))
    with pytest.raises(FileNotFoundError, match="unavailable locally"):
        HistoricalTrainingPayloads(root).read_missing(root/REPORT/"runs/a100/z/run/raw_metrics/a.jsonl")
    with pytest.raises(FileNotFoundError, match="preflight unavailable"):
        HistoricalTrainingPayloads(root).verify_pin()
    subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
    with pytest.raises(ValueError, match="lacks original"):
        HistoricalTrainingPayloads(root).verify_pin()
