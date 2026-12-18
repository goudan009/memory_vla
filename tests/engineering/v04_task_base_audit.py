"""Read-only Task40 training-trajectory screening for the optional task-base prior.
No model training, no deployment, no change to the existing V0.4 objective.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pyarrow.parquet as pq
import torch
from benchmarks.b1k2026.v04_velocity_margin import AugmentedR1Pro, minimum_demand

torch.set_num_threads(1)
root = Path(os.environ["MEMORY_VLA_INPUT_DIR"])
split = os.environ.get("MEMORY_VLA_DATA_SPLIT", "train")
assert split == "train", "prior calibration must only use training data"
manifest = json.loads((root / "data_manifest.json").read_text())
robot = AugmentedR1Pro(ROOT / "v2_1_preflight/robot_description/r1pro.urdf")
cap = robot.base_cap.numpy()
episodes = {}
for rel in sorted(manifest["views"][split]["files"]):
    if not rel.startswith("data/") or not rel.endswith(".parquet"):
        continue
    tab = pq.read_table(root / split / rel, columns=["episode_index", "frame_index", "observation.state"])
    ep = np.asarray(tab["episode_index"])
    frame = np.asarray(tab["frame_index"])
    # Registered native raw61 view. Keep full states for a few matched-q/v tests.
    state = np.asarray(tab["observation.state"].to_pylist(), dtype=np.float32)
    assert state.shape == (len(ep), 61) and np.isfinite(state).all()
    for e in np.unique(ep):
        mask = ep == e
        episodes.setdefault(int(e), []).append((frame[mask], state[mask]))
assert episodes
def ratio(state):
    # Exclude last row: no next frame in this trajectory interval.
    return np.max(np.abs(state[:-1, :3]) / cap, axis=1)
def window(r):
    padded = np.pad(r, (3, 3))
    return np.maximum.reduce([padded[i:i+len(r)] for i in range(7)])
def factor(r, scale):
    return 0.2 + 0.8 * np.minimum(1.0, r / scale)
def stats(a):
    a = np.asarray(a)
    return {k: float(v) for k, v in zip(("min", "p10", "p50", "p90", "max"), np.quantile(a, [0, .1, .5, .9, 1]))}
all_r, all_point, samples = [], [], []
rng = np.random.default_rng(42)
for e, parts in sorted(episodes.items()):
    frames = np.concatenate([x[0] for x in parts])
    state = np.concatenate([x[1] for x in parts])
    order = np.argsort(frames)
    state, frames = state[order], frames[order]
    assert np.all(np.diff(frames) == 1), f"non-contiguous or duplicate frames in {e}"
    if len(frames) < 17:
        continue
    p = ratio(state)
    all_point.append(p)
    all_r.append(window(p))
    # Two deterministic stratified anchors per episode; all 64 possible
    # demand pairs have positive sampling probability (seeded draws).
    for anchor in np.linspace(0, len(state)-17, 4, dtype=int)[1:3]:
        step = int(rng.integers(1, 9))
        offset = int(rng.integers(0, 8))
        samples.append((state[anchor:anchor+17].copy(), step, offset, e, int(frames[anchor])))
assert samples
rr = np.concatenate(all_r)
point = np.concatenate(all_point)
active = rr[rr > 0.01]
assert active.size, "no active base windows; candidate not calibrated"
scale = float(np.clip(np.quantile(active, .9), .05, 1.0))
aa = factor(rr, scale)
new_exclusion = int(np.sum((point <= 1.0) & (point > aa + 1e-6)))
assert not new_exclusion
raw = torch.tensor(np.stack([x[0] for x in samples]))
step = torch.tensor([x[1] for x in samples])
off = torch.tensor([x[2] for x in samples])
rows = torch.arange(len(samples))
with torch.no_grad():
    qr, _ = robot.observed_reference(raw)
    pref, _ = robot.fk_jac(qr)
    v = ((pref[:, 1:] - pref[:, :-1]) / robot.dt)[rows, step+off]
    a = torch.tensor([factor(window(ratio(x[0])), scale)[x[1]+x[2]] for x in samples], dtype=torch.float32)
q = qr[rows, step].detach().requires_grad_(True)
_, j = robot.fk_jac(q)
bp, bm = robot.bounds(q)
def scaled(b):
    return torch.cat((b[:, :3] * a[:, None], b[:, 3:]), dim=-1)
old = minimum_demand(j, bp, bm, v, velocity_tolerance=1e-4)
new = minimum_demand(j, scaled(bp), scaled(bm), v, velocity_tolerance=1e-4)
g0, = torch.autograd.grad(old.sum(), q, retain_graph=True)
g1, = torch.autograd.grad(new.sum(), q)
assert torch.isfinite(old).all() and torch.isfinite(new).all()
assert torch.isfinite(g0).all() and torch.isfinite(g1).all()
assert bool((new >= old - 1e-5).all()), "shrinking feasible set cannot reduce optimum"
assert torch.allclose(new[a == 1], old[a == 1], atol=1e-5, rtol=1e-5)
def arr(t): return t.detach().numpy()
delta = arr(new-old)
diff = arr((g1-g0).norm(dim=1))
report = dict(status="passed", scope="training raw measured states, demonstrated configuration and future velocity; not model predictions or closed-loop results",
              episodes=len(episodes), intervals=int(len(rr)), pairs=len(samples), scale=scale,
              scale_unclipped=float(np.quantile(active, .9)), r=stats(rr), alpha=stats(aa),
              alpha_floor_fraction=float(np.mean(aa <= .2+1e-6)),
              alpha_reduced_fraction=float(np.mean(aa < 1-1e-6)),
              raw_over_physical_count=int(np.sum(point > 1.0)), newly_excluded_physical_expert_count=new_exclusion,
              sampled_alpha=stats(arr(a)), old_cost=stats(arr(old)), new_cost=stats(arr(new)),
              cost_increase=stats(delta), increased_pair_fraction=float(np.mean(delta > 1e-5)),
              gradient_difference=stats(diff), changed_gradient_fraction=float(np.mean(diff > 1e-5)),
              zero_target_fraction=float(np.mean(arr(v.norm(dim=1)) < 1e-6)),
              parameters=dict(alpha_floor=.2, active_ratio=.01, half_window_frames=3, tolerance=1e-4, seed=42),
              limitation="Signal difference is necessary but not evidence of improved configuration, collision avoidance or task recovery.")
print("V04_TASK_BASE_AUDIT " + json.dumps(report, allow_nan=False), flush=True)
(Path(os.environ["MEMORY_VLA_RESULT_DIR"]) / "v04_task_base_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
