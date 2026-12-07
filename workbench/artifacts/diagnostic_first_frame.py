"""Publish a new *restoration-bound first decision* without an older manifest.

The existing sparse observer does not emit independently bound later requests.
This narrow legacy bridge verifies actual RGB bytes and returned/executed action
at tick zero; it does NOT certify full wire identity or later sparse ticks.
Operator supplies the independently transferred, hash-verified archive paths.
No evaluation, inference, score change or image reconstruction from video.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .diagnostic_presentation import render_capture, file_sha
from .episode_diagnostics import (
    _terminal, _manifest, _presentation, _safe_name, SCHEMA, MAX_FRAMES,
    MAX_MANIFEST, MAX_PNG, SHA,
)
from benchmarks.b1k2026.evaluation.behavior_diagnostics import load_trace
from benchmarks.b1k2026.evaluation.decision_binding import action_signature
from benchmarks.b1k2026.evaluation.spatial_runtime import observation_sha


def _archive(path, expected, limit):
    p = Path(path)
    if (not isinstance(expected, str) or not SHA.fullmatch(expected)
            or p.is_symlink() or not p.is_file() or p.stat().st_size > limit
            or file_sha(p) != expected):
        raise ValueError("archive path, size or digest mismatch")
    return p


def certify_first_frame(directory, row, *, capture_path, raw_path, call_path,
                        capture_sha256, raw_sha256, call_sha256):
    binding = _terminal(directory, row)
    if binding is None:
        raise ValueError("registered valid terminal unit required")
    trace, stem, identity = binding
    start, states, actions, model_actions = load_trace(trace)
    if len(actions) != row.get("steps") or model_actions is None:
        raise ValueError("terminal step or native model action sequence mismatch")
    if file_sha(trace) != identity["trace_sha256"]:
        raise ValueError("trace changed during validation")
    capture = _archive(capture_path, capture_sha256, 128 * 1024 * 1024)
    raw = _archive(raw_path, raw_sha256, 128 * 1024 * 1024)
    call = _archive(call_path, call_sha256, MAX_MANIFEST)
    receipt = json.loads(call.read_text(encoding="utf-8"))
    cap_identity = receipt["identity"]
    if (cap_identity.get("checkpoint_sha256") != identity["checkpoint_sha256"]
            or type(cap_identity.get("control_tick")) is not int
            or cap_identity["control_tick"] != 0
            or cap_identity.get("decision_id") != "control-tick-0"
            or type(cap_identity.get("lambda_value")) is not int
            or cap_identity["lambda_value"] not in (0, 1)
            or receipt.get("capture_sha256") != capture_sha256
            or type(receipt.get("trace_action_error")) not in (int, float)
            or receipt["trace_action_error"] != 0):
        raise ValueError("not a verified sparse first-decision capture")
    connection = _safe_name(cap_identity["connection_id"])
    if not connection.startswith("connection-") or len({p.parent.resolve() for p in (capture, raw, call)}) != 1:
        raise ValueError("archive connection scope mismatch")
    # The verified resource transfer may rename the containing directory;
    # connection identity is retained in both receipt and capture metadata.
    if (raw.name != "tick0000-raw.npz" or capture.name != "tick0000-call0.npz"
            or call.name != "tick0000-call0.json"):
        raise ValueError("expected first capture and its actual call receipt")
    with np.load(capture, allow_pickle=False) as cap:
        meta = json.loads(str(cap["metadata_json"].item()))
        if (meta.get("schema") != "b1k2026-spatial-diagnostics-v1"
                or meta.get("identity") != cap_identity):
            raise ValueError("capture internal identity differs from call receipt")
    with np.load(raw, allow_pickle=False) as archive:
        obs = {k: archive[k] for k in archive.files}
        if observation_sha(obs) != cap_identity.get("observation_sha256"):
            raise ValueError("raw observation digest mismatch")
        rgb = {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
               for k, v in obs.items() if k.endswith("::rgb") and v.dtype == np.uint8}
    rows = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
    def one(event, tick):
        matches = [(i, r) for i, r in enumerate(rows)
                   if r.get("event") == event and r.get("control_tick") == tick]
        if len(matches) != 1:
            raise ValueError("missing or ambiguous independent " + event)
        return matches[0]
    oi, refresh = one("observation_refresh", 0)
    ai, action = one("model_action", 0)
    si, step = one("step", 1)
    if (not oi < ai < si or len(rgb) != 3
            or refresh.get("after_rgb_sha256") != rgb):
        raise ValueError("independent restoration RGB identity mismatch")
    expected = action_signature(np.asarray(receipt["physical_action"], dtype=np.float32))
    if any(action_signature(np.asarray(v, dtype=np.float32)) != expected
           for v in (action["action"], step["action"], model_actions[0], actions[0])):
        raise ValueError("returned and executed first action differ")
    if file_sha(trace) != identity["trace_sha256"]:
        raise ValueError("trace changed")
    return trace, stem, identity, dict(
        method="restoration_rgb_and_returned_executed_action_v1",
        control_tick=0, connection_id=connection,
        capture_sha256=capture_sha256, raw_sha256=raw_sha256,
        call_sha256=call_sha256, observation_sha256=cap_identity["observation_sha256"],
        independently_verified_rgb_sha256=rgb, returned_action=expected,
        lambda_value=cap_identity["lambda_value"],
        limitation="First restoration RGB and action only; no independent full-wire or later-tick binding."
    )


def publish_first_frame(directory, row, *, capture_path, raw_path, call_path,
                        capture_sha256, raw_sha256, call_sha256, camera_map, query_nodes):
    trace, stem, identity, evidence = certify_first_frame(
        directory, row, capture_path=capture_path, raw_path=raw_path,
        call_path=call_path, capture_sha256=capture_sha256,
        raw_sha256=raw_sha256, call_sha256=call_sha256)
    # Do not replace an existing certified manifest. The historical extension
    # path remains in diagnostic_presentation.publish_verified_capture.
    parent = trace.parent.parent / "diagnostics"
    parent.mkdir(exist_ok=True)
    if parent.is_symlink():
        raise ValueError("diagnostic directory symlink")
    target = parent / stem
    if target.exists() or target.is_symlink():
        raise ValueError("diagnostic directory exists; do not overwrite published evidence")
    with tempfile.TemporaryDirectory(dir=parent, prefix=".first-frame-") as td:
        pending = Path(td) / "bundle"
        frames, entry = render_capture(capture_path, raw_path, pending,
            control_tick=0, capture_sha256=capture_sha256, raw_sha256=raw_sha256,
            camera_map=camera_map, query_nodes=query_nodes)
        if not frames or len(frames) > MAX_FRAMES or len({f["id"] for f in frames}) != len(frames):
            raise ValueError("invalid new frame registry")
        for frame in frames:
            p = pending / _safe_name(frame["file"])
            if p.stat().st_size > MAX_PNG or file_sha(p) != frame["sha256"]:
                raise ValueError("rendered frame identity mismatch")
        manifest = dict(schema=SCHEMA, identity=identity, control_hz=None,
                        frames=frames, presentation=[entry],
                        presentation_sources=[dict(evidence, camera_map=camera_map,
                                                   query_nodes=query_nodes)])
        _presentation(manifest, frames, row["steps"])
        data = json.dumps(manifest, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode("utf-8")
        if len(data) > MAX_MANIFEST:
            raise ValueError("manifest oversized")
        (pending / "manifest.json").write_bytes(data)
        if target.exists() or target.is_symlink() or file_sha(trace) != identity["trace_sha256"]:
            raise ValueError("destination or trace changed before publication")
        # Single authorized publisher for this episode. Same-filesystem rename
        # publishes a complete image bundle, never a half-written manifest.
        os.rename(pending, target)
    _, checked = _manifest(trace, stem, identity)
    return dict(identity=identity, control_tick=0, images=len(checked["frames"]),
                evidence=evidence, manifest_sha256=file_sha(target / "manifest.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "row", "capture", "raw", "call", "binding"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    b = json.loads(a.binding.read_text())
    row = json.loads(a.row.read_text())
    args = dict(capture_path=a.capture, raw_path=a.raw, call_path=a.call,
                capture_sha256=b["capture_sha256"], raw_sha256=b["raw_sha256"],
                call_sha256=b["call_sha256"])
    if a.verify_only:
        _, _, ident, evidence = certify_first_frame(a.directory, row, **args)
        result = dict(identity=ident, evidence=evidence)
    else:
        result = publish_first_frame(a.directory, row, **args,
                    camera_map=b["camera_map"], query_nodes=b["query_nodes"])
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
