"""Read opt-in receipt statistics only for the selected native episode and slot."""
import hashlib
import json
import math
from pathlib import Path


def episode_receipts(output, keys, metrics, controls):
    gathered = []
    for key, metric in zip(keys, metrics):
        instance, rollout = metric.get("instance_id"), metric.get("rollout_id")
        row = dict(native_episode=key, instance_id=instance, rollout_id=rollout, status="unknown")
        gathered.append(row)
        parts = Path(key).parts
        if (type(instance) is not int or type(rollout) is not int or len(parts) not in (2,3)
                or parts[-2] != "json" or (len(parts)==3 and not
                    (parts[0].startswith("env") and parts[0][3:].isdigit()))):
            continue
        parent = Path(output).joinpath(*parts[:-2])
        path = parent / "task40_control_receipts" / f"{instance}_r{rollout}.json"
        try:
            if parent.is_symlink() or path.parent.is_symlink() or path.is_symlink() or path.stat().st_size>65536:
                continue
            raw = path.read_bytes()
            r = json.loads(raw)
            if (r.get("task40_controls") != controls or r.get("wb_avoidance_mode") != "v1"
                    or r.get("complete") is not True or r["total_ticks"] != metric.get("steps")
                    or r["native_applied_count"] != r["total_ticks"]
                    or (controls.get("task40_k16_ack") and r["ack_count"] != r["total_ticks"])
                    or not (0 <= r["accepted_ticks"] <= r["intervened_ticks"] <= r["total_ticks"])
                    or not all(math.isfinite(r[k]) for k in ("mean_elapsed_ms","max_correction_rated"))):
                continue
            fields = ("wb_avoidance_mode","total_ticks","intervened_ticks","accepted_ticks",
                      "mean_elapsed_ms","max_correction_rated","top_triggered_links","obstacle_count",
                      "rate_limited_nominal_ticks")
            stats = {k:r[k] for k in fields}
            for optional in ("contact_spec_version","max_rate_limit_rated","top_triggered_pairs","geometry_query_ms","solver_ms"):
                if optional in r:
                    stats[optional] = r[optional]
            row.update(stats,status="recorded",receipt=path.relative_to(output).as_posix(),
                       sha256=hashlib.sha256(raw).hexdigest())
        except (OSError,ValueError,KeyError,TypeError):
            continue
    return gathered
