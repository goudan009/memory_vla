"""Train009-only frozen-observation state-drift diagnostic, no new training/eval.

The existing native job lifecycle starts this mode; it performs a bounded
one-shot diagnostic before serving health and rejects policy connections.
It never edits data, weights, processors, actions or the simulator.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .visual_grounding_pair import array, fields, sha, _rng, _restore, _seed
from .visual_grounding_service import CHECKPOINT, SOURCE_CHECKPOINT, ANCHORS
from benchmarks.b1k2026.evaluation.decision_binding import make_tag
from benchmarks.b1k2026.stages.registry import StageRegistry

MODE = "train009-state-drift-v001"
PORT = 5588
ROOT = Path("/nvme3/projects/memory_vla")
DATA = Path("/nvme3/datasets/b1k2026-task0-task40")
SOURCE = ROOT / "Output/B1k2026/v0/v00/visual-grounding-diagnostic/native-pairs/4f9f8bad2abf41e39dfe77d8c16e69fc"
OUTPUT = ROOT / "Output/B1k2026/v0/v00/state-drift-diagnostic/native-pairs"
# Raw 61D positions and physical 23D action slices verified by the Train009
# native processor contract. Limits from the R1Pro USD channel table.
AXES = {
    "left_arm_joint2": ("left_arm", 1, 4, 8, -0.1745, 3.1416),
    "left_arm_joint4": ("left_arm", 3, 6, 10, -2.0944, 0.3491),
    "left_arm_joint6": ("left_arm", 5, 8, 12, -1.047198, 1.047198),
    "torso_joint4": ("torso", 3, 56, 6, -3.0543, 3.0543),
}
PROBE_AXES = ("left_arm_joint6", "torso_joint4")
GROUPS = {"base": (0, 3), "torso": (3, 7), "left_arm": (7, 14),
          "left_gripper": (14, 15), "right_arm": (15, 22), "right_gripper": (22, 23)}
HORIZON = 16
STATIC_RAD = math.radians(.1)
SEED = 42
TICKS = (0, 60)
OFFSETS = (-2., -.5, .5, 2.)
MAX_FORWARDS = 20


def _finite(value):
    a = np.asarray(value)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite diagnostic data")
    return a


def _write(path, result):
    path = Path(path)
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


def _check_wrapper(wrapper):
    policy = wrapper.policy
    if policy.model.training or policy.processor.training:
        raise ValueError("diagnostic requires eval mode")
    if wrapper.control_mode != "temporal_ensemble" or not wrapper.text_prompt:
        raise ValueError("unexpected native policy mode or task prompt")
    tag = policy.embodiment_tag.value
    proc = policy.processor.state_action_processor
    if not proc.use_relative_action or not proc.use_percentiles or not proc.clip_outliers:
        raise ValueError("unexpected Train009 native processing flags")
    action_keys = list(wrapper.robot["action"].modality_keys)
    if action_keys != list(GROUPS) or len(policy.modality_configs["action"].delta_indices) != HORIZON:
        raise ValueError("native action layout changed")
    for name, (lo, hi) in GROUPS.items():
        info = wrapper.modality_config["action"][name]
        if (info["start"], info["end"]) != (lo, hi):
            raise ValueError("action slice mismatch " + name)
    for name, (group, j, s, a, _, _) in AXES.items():
        spec = wrapper.modality_config["state"][group]
        if spec["start"] + j != s or GROUPS[group][0] + j != a:
            raise ValueError("state/action slice mismatch " + name)
        action_spec = proc.modality_configs[tag]["action"]
        config = action_spec.action_configs[action_keys.index(group)]
        if str(config.rep.value).lower() != "relative" or (config.state_key or group) != group:
            raise ValueError("unexpected relative reference " + name)
    return proc, tag


def _bounds(proc, tag, group, j):
    p = proc.norm_params[tag]["action"][group]
    lo, hi = _finite(p["min"]), _finite(p["max"])
    if lo.shape != hi.shape or lo.shape[0] != HORIZON or lo.ndim != 2:
        raise ValueError("relative normalization shape changed " + group)
    lo, hi = lo[:, j], hi[:, j]
    if np.any(hi <= lo):
        raise ValueError("degenerate joint normalization range " + group)
    return lo, hi


def _registry():
    candidates = (
        ROOT / "outputs/b1k2026-stage-audit-task040/task040.registry.json",
        ROOT / "outputs/b1k2026_stage_registry/task040.json",
    )
    for path in candidates:
        if not path.is_file():
            continue
        registry = StageRegistry.load(path)
        known = [o.stage_id for o in registry.episodes.get(8180, ())
                 if (o.start, o.end) == (1377, 1840)]
        if registry.task_id != 40 or len(known) != 1:
            continue
        selected = {e: [o for o in registry.episodes[e] if o.stage_id == known[0]]
                    for e in range(8000, 8200) if e in registry.episodes}
        selected = {e: o for e, o in selected.items() if o}
        if len(selected) != 199 or 8194 in selected or any(len(o) != 1 for o in selected.values()):
            raise ValueError("registry differs from the certified 199 Task40 grasp intervals")
        return path, registry, {e: (o[0].start, o[0].end) for e, o in selected.items()}, known[0]
    raise FileNotFoundError("certified Task40 registry not present on inference host")


def _episode_arrays(intervals):
    import pyarrow.parquet as pq
    files = sorted((DATA / "data/chunk-040").glob("file-*.parquet"))
    if not files:
        raise FileNotFoundError("Task40 parquet files absent on inference host")
    pieces = {}
    for path in files:
        table = pq.read_table(path, columns=["episode_index", "frame_index", "observation.state", "action"])
        eid = np.asarray(table["episode_index"].to_numpy())
        frame = np.asarray(table["frame_index"].to_numpy())
        q = np.stack(table["observation.state"].to_pylist()).astype(np.float32)
        a = np.stack(table["action"].to_pylist()).astype(np.float32)
        if q.shape != (len(eid), 61) or a.shape != (len(eid), 23):
            raise ValueError("unexpected real data shape")
        for e in np.unique(eid):
            e = int(e)
            if e not in intervals:
                continue
            start, end = intervals[e]
            mask = (eid == e) & (frame >= start) & (frame < end)
            if mask.any():
                pieces.setdefault(e, []).append((frame[mask], q[mask], a[mask]))
    if set(pieces) != set(intervals):
        raise ValueError("missing certified demonstration intervals")
    for e, values in sorted(pieces.items()):
        frame, q, a = [np.concatenate([x[i] for x in values]) for i in range(3)]
        order = np.argsort(frame)
        start, end = intervals[e]
        if not np.array_equal(frame[order], np.arange(start, end)):
            raise ValueError("missing or duplicate stage frames: " + str(e))
        yield e, start, _finite(q[order]), _finite(a[order])


def _distribution(value):
    v = _finite(value).reshape(-1)
    if not v.size:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
            "p05": float(np.quantile(v, .05)), "p95": float(np.quantile(v, .95)),
            "positive_fraction": float((v > 0).mean()),
            "negative_fraction": float((v < 0).mean())}


def _roundtrip(wrapper, proc, tag, q, a, eid, frame):
    states = {k: q[None, v["start"]:v["end"]].copy()
              for k, v in wrapper.modality_config["state"].items()}
    actions = {k: a[:, lo:hi].copy() for k, (lo, hi) in GROUPS.items()}
    encoded = proc.apply_action(actions, tag, state=states)
    decoded = proc.unapply_action(encoded, tag, state=states)
    evidence = {}
    for name, (g, j, s, ai, _, _) in AXES.items():
        lo, hi = _bounds(proc, tag, g, j)
        rel = a[:, ai] - q[s]
        clipped = np.clip(rel, lo, hi)
        norm = np.clip(2. * (rel - lo) / (hi - lo) - 1., -1., 1.)
        actual = _finite(decoded[g][:, j])
        evidence[name] = {
            "raw_roundtrip_max_rad": float(np.max(np.abs(actual-a[:, ai]))),
            "unclipped_expected_error_max_rad": float(np.max(np.abs(actual-(clipped+q[s])))),
            "native_encode_vs_formula_max": float(np.max(np.abs(encoded[g][:, j]-norm))),
            "clip_count": int(((rel < lo) | (rel > hi)).sum()),
        }
    return {"episode": eid, "frame": frame, "axes": evidence}


def audit_labels(wrapper, proc, tag):
    path, registry, intervals, stage = _registry()
    accum = {split: {name: [] for name in AXES} for split in ("train", "validation")}
    roundtrips = []
    for eid, start, q, a in _episode_arrays(intervals):
        if len(q) < HORIZON:
            raise ValueError("short certified stage " + str(eid))
        split = "train" if eid < 8180 else "validation"
        if split == "train" and len(roundtrips) < 3:
            i = (len(q)-HORIZON)//2
            roundtrips.append(_roundtrip(wrapper, proc, tag, q[i], a[i:i+HORIZON], eid, start+i))
        for name, (g, j, si, ai, _, _) in AXES.items():
            lo, hi = _bounds(proc, tag, g, j)
            target = np.lib.stride_tricks.sliding_window_view(a[:, ai], HORIZON)
            actual = np.lib.stride_tricks.sliding_window_view(q[:, si], HORIZON)
            # Fixed target and actually stationary joint, independently required.
            mask = (np.ptp(target, axis=1) <= STATIC_RAD) & (np.ptp(actual, axis=1) <= STATIC_RAD)
            rel = target - actual[:, :1]
            stationary = rel[mask]
            norm = np.clip(2. * (stationary-lo)/(hi-lo)-1., -1., 1.)
            clip = (stationary < lo) | (stationary > hi)
            accum[split][name].append((rel[:, 0].copy(), stationary.copy(), norm, clip,
                float(np.ptp(q[:, si])), float(np.ptp(a[:, ai]))))
    output = {}
    for split, group in accum.items():
        output[split] = {}
        for name, values in group.items():
            g, j, *_ = AXES[name]
            lo, hi = _bounds(proc, tag, g, j)
            raw = np.concatenate([v[0] for v in values])
            static = np.concatenate([v[1] for v in values])
            norm = np.concatenate([v[2] for v in values])
            clip = np.concatenate([v[3] for v in values])
            output[split][name] = {
                "episodes": len(values), "all_anchor_first_delta_rad": _distribution(raw),
                "static_anchor_first_delta_rad": _distribution(static[:, 0]),
                "static_all_horizon_delta_rad": _distribution(static),
                "static_normalized_first": _distribution(norm[:, 0]),
                "static_fraction": float(len(static)/len(raw)),
                "static_clip_fraction": float(clip.mean()) if clip.size else None,
                "episode_static_first_medians_rad": _distribution(
                    [float(np.median(v[1][:, 0])) for v in values if len(v[1])]),
                "median_q_ptp_rad": float(np.median([v[4] for v in values])),
                "median_command_ptp_rad": float(np.median([v[5] for v in values])),
                "norm_min_rad": lo.tolist(), "norm_max_rad": hi.tolist(),
                "norm_zero_unclipped": (2.*(-lo)/(hi-lo)-1.).tolist(),
                "physical_error_per_norm_0p01_rad": ((hi-lo)*.005).tolist(),
            }
    return {"status": "complete", "registry_path": str(path),
            "registry_sha256": registry.sha256, "stage_id": stage,
            "train_episodes": sum(e < 8180 for e in intervals),
            "validation_episodes": sum(e >= 8180 for e in intervals),
            "static_definition": "all 16 command and actual q ranges <= 0.1 degrees; per axis",
            "statistics": output, "native_roundtrip": roundtrips}


def load_anchor(tick):
    folder = SOURCE / ("tick%03d-seed42" % tick)
    evidence = json.loads((folder/"pair.json").read_text())
    identity = evidence["identity"]
    source = identity["source_request"]
    if identity["checkpoint_sha256"] != CHECKPOINT or identity["seed"] != SEED:
        raise ValueError("source diagnostic identity changed")
    rid = source["request_id"]
    if (ANCHORS.get(rid) != tick or source["identity"]["source_episode_id"] != 8187
            or source["identity"]["job_id"] != "28fe772f8f9d"
            or source["identity"]["checkpoint_sha256"] != SOURCE_CHECKPOINT):
        raise ValueError("source anchor is not the previously verified native input")
    with np.load(folder/"A_input.npz", allow_pickle=False) as f:
        obs = {k: f[k].copy() for k in f.files}
    _, actual = make_tag(obs, source["identity"])
    if actual != source or fields(obs) != evidence["evidence"]["A"]["input"]:
        raise ValueError("source observation fingerprint changed")
    return obs, source


def conditions(obs):
    prop = next(k for k in obs if k.endswith("::proprio"))
    q = np.asarray(obs[prop]).reshape(61)
    yield "A", None, 0., obs
    yield "A_repeat", None, 0., obs
    for name in PROBE_AXES:
        _, _, si, _, lo, hi = AXES[name]
        for degrees in OFFSETS:
            changed = {k: v.copy() for k, v in obs.items()}
            state = changed[prop].reshape(61)
            state[si] = q[si] + math.radians(degrees)
            if not lo <= float(state[si]) <= hi:
                raise ValueError("perturbed input outside known joint limit: " + name)
            if not np.array_equal(state[np.arange(61) != si], q[np.arange(61) != si]):
                raise ValueError("unexpected non-target state change")
            if any(not np.array_equal(changed[k], obs[k]) for k in obs if k != prop):
                raise ValueError("unexpected non-state observation change")
            yield name+"_%+.1f"%degrees, name, degrees, changed


def native_forward(wrapper, obs):
    """Read actual model input, normalized model output, native absolute chunk
    and first controller command in the same real forward, no re-decoding."""
    import torch
    policy = wrapper.policy
    old_model, old_decode, old_get = policy.model.get_action, policy.processor.decode_action, policy.get_action
    randn, like = torch.randn, torch.randn_like
    captures = {"noise": [], "state": [], "norm": [], "decoded": [], "reference": []}
    def model(*args, **kwargs):
        inputs = kwargs.get("inputs", args[0] if args else None)
        if inputs is None or "state" not in inputs:
            raise ValueError("native collated model inputs.state missing")
        captures["state"].append(array(inputs["state"]).copy())
        return old_model(*args, **kwargs)
    def decode(value, embodiment_tag, state=None):
        captures["norm"].append(_finite(value).copy())
        captures["reference"].append({k: array(v).copy() for k, v in state.items()})
        return old_decode(value, embodiment_tag, state)
    def get(*args, **kwargs):
        result = old_get(*args, **kwargs)
        captures["decoded"].append(np.concatenate([array(result[0][k]) for k in GROUPS], axis=-1))
        return result
    def capture(fn):
        def wrapped(*args, **kwargs):
            v = fn(*args, **kwargs)
            captures["noise"].append({"shape": list(v.shape), "dtype": str(v.dtype), "sha256": sha(array(v))})
            return v
        return wrapped
    wrapper.reset()
    _seed(SEED)
    with patch.object(policy.model, "get_action", side_effect=model), \
         patch.object(policy.processor, "decode_action", side_effect=decode), \
         patch.object(policy, "get_action", side_effect=get), \
         patch.object(torch, "randn", side_effect=capture(randn)), \
         patch.object(torch, "randn_like", side_effect=capture(like)):
        controller = _finite(array(wrapper.act(copy.deepcopy(obs)))).copy()
    if any(len(captures[k]) != 1 for k in ("state", "norm", "decoded", "reference")) or not captures["noise"]:
        raise ValueError("expected exactly one actual native forward")
    state = _finite(captures["state"][0])
    norm = captures["norm"][0]
    chunk = _finite(captures["decoded"][0])
    if chunk.shape != (1, HORIZON, 23) or norm.ndim != 3 or norm.shape[0] != 1 or norm.shape[1] < HORIZON or norm.shape[2] < 23:
        raise ValueError("native output layout changed")
    ref = captures["reference"][0]
    raw = obs[next(k for k in obs if k.endswith("::proprio"))].reshape(61)
    for name, (g, j, si, ai, _, _) in AXES.items():
        if abs(float(ref[g][0, -1, j])-float(raw[si])) > 1e-6:
            raise ValueError("native decode reference does not equal actual input: " + name)
    return {"model_state": state, "normalized": norm, "absolute": chunk,
            "controller": controller, "noise": captures["noise"], "raw": raw.copy()}


def probe_state(wrapper, output):
    rng_before = _rng()
    results = []
    forwards = 0
    try:
        for tick in TICKS:
            obs, source = load_anchor(tick)
            runs = {}
            for key, name, deg, condition in conditions(obs):
                if forwards >= MAX_FORWARDS:
                    raise ValueError("forward budget exhausted")
                forwards += 1
                row = native_forward(wrapper, condition)
                if runs and row["noise"] != runs["A"]["noise"]:
                    raise ValueError("native random draws changed")
                runs[key] = row
                np.savez_compressed(output / ("tick%03d-%s.npz"%(tick,key)),
                    **{k:v for k,v in row.items() if k != "noise"})
            a, repeat = runs["A"], runs["A_repeat"]
            repeat_error = {k: float(np.max(np.abs(a[k]-repeat[k])))
                            for k in ("model_state", "normalized", "absolute", "controller")}
            if max(repeat_error.values()) > 1e-6:
                raise ValueError("fixed-input repeat floor exceeded 1e-6")
            summaries = {}
            for name in PROBE_AXES:
                _, _, si, ai, _, _ = AXES[name]
                rows = []
                for degrees in OFFSETS:
                    row = runs[name+"_%+.1f"%degrees]
                    dx = float(row["raw"][si] - a["raw"][si])
                    dy = row["absolute"][0, :, ai]-a["absolute"][0, :, ai]
                    # relative action = native absolute chunk minus the exact
                    # perturbed reference. This is not controller velocity.
                    delta = dy-dx
                    rows.append({"offset_deg": degrees, "actual_offset_rad": dx,
                        "model_state_max_change": float(np.max(np.abs(row["model_state"]-a["model_state"]))),
                        "normalized_channel_first8_mae": float(np.abs(row["normalized"][0,:8,ai]-a["normalized"][0,:8,ai]).mean()),
                        "absolute_first8_change_rad": float(dy[:8].mean()),
                        "relative_first8_change_rad": float(delta[:8].mean()),
                        "controller_change_rad": float((row["controller"]-a["controller"]).reshape(23)[ai])})
                xs = np.array([r["actual_offset_rad"] for r in rows])
                ys = np.array([r["relative_first8_change_rad"] for r in rows])
                slope = float(np.dot(xs,ys)/np.dot(xs,xs))
                summaries[name] = {"baseline_q_rad": float(a["raw"][si]),
                    "baseline_relative_first8_rad": float(a["absolute"][0,:8,ai].mean()-a["raw"][si]),
                    "relative_slope_first8": slope, "absolute_slope_first8": slope+1.,
                    "rows": rows}
            results.append({"tick":tick, "source":source, "repeat_floor":repeat_error,
                "noise":a["noise"], "axes":summaries})
    finally:
        wrapper.reset()
        _restore(rng_before)
    return {"status":"complete","forwards":forwards,"anchors":results,
            "limitation":"state-only counterfactual with fixed RGB/poses and fresh TE; not a physical perturbation or closed-loop stability proof"}


def run(wrapper, output):
    output = Path(output)
    if output.parent.resolve() != OUTPUT.resolve() or not output.is_dir():
        raise ValueError("unregistered state drift output")
    proc, tag = _check_wrapper(wrapper)
    result = {"schema":"state-drift-v001", "checkpoint_sha256":CHECKPOINT, "mode":MODE}
    try:
        result["p0"] = audit_labels(wrapper,proc,tag)
    except Exception as exc:
        result["p0"] = {"status":"blocked","error":type(exc).__name__+": "+str(exc)[:500]}
    _write(output/"p0.json",result["p0"])
    if result["p0"]["status"]=="complete":
        stats=result["p0"]["statistics"]["train"]
        compact={k:{"n":v["static_anchor_first_delta_rad"]["n"],
                    "median":v["static_anchor_first_delta_rad"].get("median"),
                    "mean":v["static_anchor_first_delta_rad"].get("mean"),
                    "clip":v["static_clip_fraction"]} for k,v in stats.items()}
        print("STATE_DRIFT_P0 "+json.dumps({"status":"complete","train":compact,
            "roundtrip":result["p0"]["native_roundtrip"]},allow_nan=False),flush=True)
    else:
        print("STATE_DRIFT_P0 "+json.dumps(result["p0"]),flush=True)
    try:
        result["p1"] = probe_state(wrapper,output)
    except Exception as exc:
        result["p1"] = {"status":"blocked","error":type(exc).__name__+": "+str(exc)[:500]}
    _write(output/"result.json",result)
    p1=result["p1"]
    compact=({ "status":"complete","forwards":p1["forwards"],"anchors":[
        {"tick":a["tick"],"repeat_floor":a["repeat_floor"],"axes":a["axes"]} for a in p1["anchors"]]}
        if p1["status"]=="complete" else p1)
    print("STATE_DRIFT_P1 "+json.dumps(compact,allow_nan=False),flush=True)
    print("STATE_DRIFT_RESULT "+str(output/"result.json"),flush=True)
