"""Offline plots of native B1K-2026 stage traces. No simulator or GPU required."""
import argparse
import csv
import json
import hashlib
import shutil
from pathlib import Path

import numpy as np


def record_identity(record, planned_units):
    """Resolve older record fields only from the same frozen planned unit."""
    result = dict(record)
    planned = planned_units.get(record["unit_id"], {})
    for key in ("seed", "attempt"):
        if key in planned and key in record and planned[key] != record[key]:
            raise ValueError(f"record/plan {key} mismatch")
        if key not in result:
            if key not in planned:
                raise ValueError(f"missing {key} in record and frozen plan")
            result[key] = planned[key]
    return result


def vector(value, size, label):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f"invalid {label}: expected {size} finite values")
    return a


def read_trace(path, record):
    """Pair model_action at tick k-1 with step and measured state at tick k."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or rows[0]["event"] != "unit_start" or rows[-1]["event"] != "unit_stop" or rows[-1].get("paused"):
        raise ValueError("not a completed trace")
    start = rows[0]
    for key in ("unit_id", "seed", "attempt"):
        # Older traces omitted attempt. It must come from the frozen unit;
        # an explicit trace value must still agree. Seed/unit are never inferred.
        actual = start.get(key, record[key]) if key == "attempt" else start[key]
        if actual != record[key]:
            raise ValueError(f"trace/record {key} mismatch")
    predictions, commands, positions, velocities, ticks, elapsed = [], [], [], [], [], []
    pending = None
    initial = None
    for row in rows:
        event = row["event"]
        if event == "restored":
            if initial is not None or ticks:
                raise ValueError("unexpected multiple restores")
            initial = vector(row["physical_state"]["joint_positions"], 28, "initial qpos")
        elif event == "model_action":
            if pending is not None or row["control_tick"] != len(ticks):
                raise ValueError("unpaired model action")
            pending = vector(row["action"], 23, "prediction")
        elif event == "step":
            tick = row["control_tick"]
            if pending is None or initial is None or tick != len(ticks) + 1:
                raise ValueError("unpaired or non-contiguous step")
            state = row["physical_state"]
            if state["frame"] != tick:
                raise ValueError("physical state not aligned")
            predictions.append(pending)
            commands.append(vector(row["action"], 23, "submitted action"))
            positions.append(vector(state["joint_positions"], 28, "measured qpos"))
            velocities.append(vector(state["joint_velocities"], 28, "measured qvel"))
            ticks.append(tick)
            elapsed.append(float(row["monotonic_s"]) - float(start["monotonic_s"]))
            pending = None
    if pending is not None or not ticks or len(ticks) != record["steps"]:
        raise ValueError("incomplete step count")
    return dict(tick=np.array(ticks), wall_s=np.array(elapsed), prediction=np.stack(predictions),
                command=np.stack(commands), qpos=np.stack(positions), qvel=np.stack(velocities),
                initial_qpos=initial)


def read_mapping(path):
    """Use only a locally verified mapping, never assume 2025 equals 2026."""
    if path is None:
        return []
    rows = json.loads(path.read_text())["action_channels"]
    if sorted(r["action_index"] for r in rows) != list(range(23)):
        raise ValueError("mapping must cover 23 unique action indices")
    pairs = []
    for row in rows:
        if row["group"] not in ("torso", "left_arm", "right_arm"):
            continue
        indices = row["simulation_qpos_indices"]
        if (len(indices) != 1 or type(indices[0]) is not int or not 0 <= indices[0] < 28
                or row["physical_unit"] != "rad"
                or "absolute joint position" not in row["sim_control"]):
            raise ValueError("only verified absolute radian targets are comparable")
        pairs.append((row["action_index"], indices[0], row["group"], row["physical_joints"][0]))
    if len(pairs) != 18 or len({p[1] for p in pairs}) != 18:
        raise ValueError("expected 18 unique torso/arm target-state pairs")
    return pairs


def stats(a):
    a = np.asarray(a, dtype=float)
    if not a.size:
        return None
    return {"mean": float(np.mean(a)), "p95": float(np.quantile(a, .95)),
            "max": float(np.max(a))}


def export_unit(data, record, out, pairs, source, identity):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, out / "trace.jsonl")
    a, c, q, v = (data[k] for k in ("prediction", "command", "qpos", "qvel"))
    tick = data["tick"]
    # Simulation is 30 Hz for this native stage protocol. Wall time is separate.
    t = tick / 30.0
    header = ["control_tick", "sim_time_s", "wall_elapsed_s"]
    for label, values in (("prediction", a), ("submitted", c), ("qpos_after", q), ("qvel_after", v)):
        header.extend(f"{label}_{i:02d}" for i in range(values.shape[1]))
    with (out / "actions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(np.column_stack((tick, t, data["wall_s"], a, c, q, v)))
    np.savez_compressed(out / "actions.npz", **data, sim_time_s=t)
    pair_by_action = {p[0]: p for p in pairs}
    for group, ids in (("base", range(3)), ("torso", range(3, 7)), ("left_arm", range(7, 14)),
                       ("left_gripper", [14]), ("right_arm", range(15, 22)), ("right_gripper", [22])):
        ids = list(ids)
        fig, axes = plt.subplots(len(ids), 1, figsize=(11, 2.05 * len(ids)), sharex=True, squeeze=False)
        for axis, i in zip(axes[:, 0], ids):
            axis.plot(t, a[:, i], label="policy output", lw=1.0)
            axis.plot(t, c[:, i], label="submitted action", lw=.9, linestyle="--")
            if i in pair_by_action:
                _, j, _, name = pair_by_action[i]
                axis.plot(np.r_[0, t], np.r_[data["initial_qpos"][j], q[:, j]], label="measured qpos", lw=1.0)
                axis.set_ylabel(name + " (rad)", fontsize=8)
            else:
                axis.set_ylabel(f"action {i}", fontsize=8)
            axis.grid(alpha=.2)
        axes[0, 0].legend(loc="best", fontsize=8)
        axes[-1, 0].set_xlabel("simulation time (s)")
        label = group if pairs else f"{group} (reference channel grouping, not verified)"
        fig.suptitle(f"{label} | seed {record['seed']}")
        fig.tight_layout()
        fig.savefig(out / f"{group}.png", dpi=140)
        plt.close(fig)
    # Raw state curves remain available even without a verified target mapping.
    for start in range(0, 28, 7):
        fig, axes = plt.subplots(7, 1, figsize=(11, 13), sharex=True)
        for j, ax in enumerate(axes, start):
            ax.plot(np.r_[0, t], np.r_[data["initial_qpos"][j], q[:, j]])
            ax.set_ylabel(f"qpos {j}")
            ax.grid(alpha=.2)
        axes[-1].set_xlabel("simulation time (s)")
        fig.tight_layout()
        fig.savefig(out / f"measured_qpos_{start:02d}.png", dpi=120)
        plt.close(fig)
    summary = dict(unit_id=record["unit_id"], seed=record["seed"], steps=len(tick),
                   success=record.get("sequence_success"), stages=record.get("stages"),
                   checkpoint_sha256=identity.get("checkpoint_sha256"), source=str(source),
                   source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   attempt=record["attempt"],
                   prediction_vs_submitted_abs=stats(np.abs(a-c)),
                   channels=[dict(action_index=i, prediction_step_abs_delta=stats(np.abs(np.diff(a[:, i]))),
                                  submitted_step_abs_delta=stats(np.abs(np.diff(c[:, i]))))
                             for i in range(23)],
                   tracking=[dict(action_index=i, qpos_index=j, group=g, joint=n,
                                  abs_target_minus_q_after_rad=stats(np.abs(c[:, i]-q[:, j])),
                                  measured_step_abs_delta_rad=stats(np.abs(np.diff(np.r_[data["initial_qpos"][j], q[:, j]]))))
                             for i,j,g,n in pairs],
                   limitations=["Policy output is the native wrapper output, not raw diffusion chunks before ensemble.",
                                "Submitted action is the simulator API input, not internal actuator torque/target after clipping.",
                                "Tracking residual includes controller dynamics and is not imitation error.",
                                "No chunk boundary or end-effector position inferred from missing data.",
                                "Base velocity and gripper commands are not directly compared with joint position."])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary


def analyze(root, output, mapping=None, stage_id=None):
    pairs = read_mapping(mapping)
    children = sorted(p for p in root.glob("env*") if (p / "stage_diagnostics.json").is_file())
    candidates = children or [root]
    # Prefer native child traces over a merged parent summary.
    # Do not silently traverse interrupted attempts or infer identity by filename order.
    summaries, skipped = [], []
    for env in candidates:
        index = env / "stage_diagnostics.json"
        if not index.is_file():
            continue
        diagnostic = json.loads(index.read_text())
        planned_units = {u["unit_id"]: u for u in diagnostic["plan"]["units"]}
        for record in diagnostic["records"]:
            if not record["valid"]:
                continue
            if stage_id and [s["stage_id"] for s in record["stages"]] != [stage_id]:
                continue
            unit = record["unit_id"]
            attempt = record.get("attempt_index", 1)
            stem = unit + (f"-retry{attempt:03d}" if attempt > 1 else "")
            if Path(stem).name != stem:
                raise ValueError("invalid trace identity")
            path = env / "progress" / (stem + ".jsonl")
            try:
                record = record_identity(record, planned_units)
                data = read_trace(path, record)
                with path.open() as f:
                    identity = json.loads(f.readline())
                summaries.append(export_unit(data, record, output / env.name / stem, pairs, path, identity))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                skipped.append(dict(trace=str(path), reason=str(exc)))
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.json").write_text(json.dumps(dict(source=str(root), mapping=str(mapping) if mapping else None,
        completed_units=len(summaries), skipped=skipped, units=summaries), indent=2, allow_nan=False)+"\n")
    return len(summaries), skipped


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_root", type=Path, help="Existing evalNNN root or envNN directory")
    parser.add_argument("--output", type=Path, required=True, help="Dedicated diagnostics output")
    parser.add_argument("--verified-mapping", type=Path, help="Mapping verified against the pinned 2026 robot/controller; omit if unverified")
    parser.add_argument("--stage-id", help="Only analyze records containing this single stage")
    args = parser.parse_args()
    count, skipped = analyze(args.eval_root, args.output, args.verified_mapping, args.stage_id)
    print(f"Exported {count} units, skipped {len(skipped)}; {args.output / 'index.json'}")
    raise SystemExit(0 if count and not skipped else 1)
