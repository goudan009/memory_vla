"""Read-only full-task taxel capture, written apart from scoring and motion."""
import hashlib
import json
from pathlib import Path
from uuid import uuid4

SCHEMA = "b1k_full_task_tactile_v1"
STRIDE = 6
MAX_BYTES = 16 * 1024 * 1024
PAD_KEYS = ("available", "geometry", "values", "active_taxels",
            "min_unsigned_distance_m", "min_signed_distance_m", "queried_taxels", "outline_values_hex")
FRAME_KEYS = ("schema", "available", "shape", "reason", "channel_order", "source",
              "positive_control", "target_mesh_count")


class FullTaskTactile:
    def __init__(self, root, instance, rollout):
        self.identity = dict(instance_id=int(instance), rollout_id=int(rollout))
        self.relative = "diagnostics/full-tactile/" + uuid4().hex + ".jsonl"
        self.path = Path(root) / self.relative
        self.tmp = self.path.with_suffix(".tmp")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.tmp.open("xb")
        self.digest = hashlib.sha256()
        self.frames = self.available = self.size = self.last = 0
        self.error = None
        try:
            self._write(dict(event="start", schema=SCHEMA, identity=self.identity, stride=STRIDE))
        except (OSError, ValueError):
            self.abort("cannot initialize tactile capture")
            raise

    def _write(self, value):
        raw = (json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
        if len(raw) + self.size > MAX_BYTES:
            raise ValueError("tactile artifact exceeds limit")
        self.stream.write(raw)
        self.digest.update(raw)
        self.size += len(raw)

    def sample(self, tick, robot, *, terminal=False):
        if self.stream is None or (tick != 1 and tick % STRIDE and not terminal):
            return
        if type(tick) is not int or tick <= self.last:
            raise ValueError("tactile ticks must increase")
        try:
            from .flexitac import sample_robot, unavailable
            value = sample_robot(robot,include_outline=True) if robot is not None else unavailable("logical robot unavailable")
        except Exception as exc:
            value = dict(schema="b1k_flexitac_taxels_v1", available=False, shape=[4, 12, 32],
                         reason=f"{type(exc).__name__}: {exc}"[:200])
        compact = {k: value[k] for k in FRAME_KEYS if k in value}
        if value.get("available") is True:
            compact["channels"] = {name: {k: pad[k] for k in PAD_KEYS if k in pad}
                                   for name, pad in value["channels"].items()}
        self._write(dict(event="sample", control_tick=tick, spatial_truth=dict(flexitac=compact)))
        self.frames += 1
        self.available += int(value.get("available") is True)
        self.last = tick

    def abort(self, error):
        self.error = str(error)[:240]
        if self.stream is not None:
            try:
                self.stream.close()
            except OSError:
                pass
            finally:
                self.stream = None
        try:
            self.tmp.unlink(missing_ok=True)
        except OSError:
            pass

    def finish(self, steps):
        if self.stream is None:
            return None
        try:
            expected = {1, *range(STRIDE, steps + 1, STRIDE), steps}
            if steps < 1 or self.last != steps or len(expected) != self.frames:
                raise ValueError("tactile samples do not span the completed rollout")
            self._write(dict(event="stop", steps=steps, frames=self.frames, available_frames=self.available))
            self.stream.close()
            self.stream = None
            self.tmp.replace(self.path)
            return dict(schema=SCHEMA, relative=self.relative, identity=self.identity, steps=steps,
                        stride=STRIDE, frames=self.frames, available_frames=self.available, sha256=self.digest.hexdigest())
        except (OSError, ValueError, TypeError) as exc:
            self.abort(exc)
            return None
