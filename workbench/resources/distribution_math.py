"""CPU action-distribution audit; never imported by training or inference.

Normalization is a *named diagnostic profile*: relative full-window NON_EEF
joint offsets under the project's relative-quantile adapter; absolute channels
use native percentile minmax. No data is written into the source dataset.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import numpy as np

from benchmarks.b1k2026.contracts import ACTION_GROUPS, STATE_GROUPS_2026
from benchmarks.b1k2026.relative_quantile import GROUPS, TAG, effective_statistics

BINS = 48
HORIZON = 16
MAX_WIDTH = 512
MAX_HORIZON = 128
RAD_STILL = np.deg2rad(0.1)


@dataclass
class Group:
    name: str
    start: int
    end: int
    state_start: int | None = None
    unit: str = "native"
    horizon: int = 1
    stats: dict | None = None
    source: str = "empirical_view"

    @property
    def relative(self):
        return self.state_start is not None

    @property
    def shape(self):
        return self.horizon, self.end - self.start

    def values(self, a, q):
        if not self.relative:
            return a[:, None, self.start:self.end]
        n = len(a) - self.horizon + 1
        if n < 1:
            return np.empty((0, *self.shape), dtype=np.float32)
        # The recorded qnext action already encodes t+1. Exactly one state
        # anchor for every k; no wrap, padding or second +1 shift.
        part = a[:, self.start:self.end].astype(np.float64, copy=False)
        chunks = np.lib.stride_tricks.sliding_window_view(
            part, self.horizon, axis=0).swapaxes(-1, -2)
        return chunks - q[:n, None, self.state_start:self.state_start+self.shape[1]].astype(np.float64, copy=False)


def _width(info, key):
    shape = info.get("features", {}).get(key, {}).get("shape")
    if (not isinstance(shape, list) or len(shape) != 1 or type(shape[0]) != int
            or not 0 < shape[0] <= MAX_WIDTH):
        raise ValueError(f"Unsupported or missing one-dimensional feature: {key}")
    return shape[0]


def _slices(modality, width):
    used = set()
    out = {}
    for key, spec in modality.items():
        if not isinstance(key, str) or not key or len(key) > 128 or not isinstance(spec, dict):
            raise ValueError("Invalid modality group")
        start, end = spec.get("start"), spec.get("end")
        if type(start) != int or type(end) != int or not 0 <= start < end <= width:
            raise ValueError(f"Invalid modality slice: {key}")
        if used.intersection(range(start, end)):
            raise ValueError("Overlapping modality slices")
        used.update(range(start, end))
        out[key] = (start, end)
    return out


def configure(info, modality, absolute_stats, relative_stats, *, native_source=False):
    """Explicit group mappings take precedence; never infer a robot from width alone."""
    aw = _width(info, "action")
    af = modality.get("action", {})
    sf = modality.get("state", {})
    if any(not isinstance(item, dict) for item in (af, sf, relative_stats, absolute_stats)):
        raise ValueError("Invalid modality/statistics object")
    # Raw explicitly registered challenge source predates meta/modality.json.
    # No other dataset without metadata gets this fallback.
    if native_source and not af and not sf:
        if aw != 23 or _width(info, "observation.state") != 61:
            raise ValueError("Native R1Pro input dimensions changed")
        af = {g: dict(start=i, end=j) for g, (i, j) in ACTION_GROUPS.items()}
        sf = {g: dict(start=i, end=j) for g, (i, j) in STATE_GROUPS_2026.items()}
    spans = _slices(af, aw)
    # An explicit catalog view may store a compact state layout (e.g. ACT).
    # Use the declared slice; object schema, not filesystem name, determines width.
    native = spans == ACTION_GROUPS and all(
        af[g].get("unit") in (None, "rad") and af[g].get("representation") in (None, "relative_joint") and
        isinstance(sf.get(g), dict) and sf[g].get("end", 0) - sf[g].get("start", 0) == d
        for g, d in GROUPS.items())
    covered = {i for lo, hi in spans.values() for i in range(lo, hi)}
    if not spans:
        spans = {"action": (0, aw)}
    else:
        for i in sorted(set(range(aw)) - covered):
            key = f"unmapped_{i}"
            if key in spans:
                raise ValueError("Ambiguous unmapped action index")
            spans[key] = i, i+1
    rel_keys = {key for key in relative_stats if not key.startswith("__")}
    if not rel_keys.issubset(spans):
        raise ValueError("Relative statistics do not match action modality")
    groups = []
    for name, (a, b) in sorted(spans.items(), key=lambda entry: entry[1][0]):
        spec = af.get(name, {})
        unit = spec.get("unit", "native")
        g = Group(name, a, b, unit=unit if unit in ("rad","deg","m","m/s","rad/s") else "native")
        rs = relative_stats.get(name)
        relative = (native and name in GROUPS) or name in rel_keys or spec.get("representation") == "relative_joint"
        if relative:
            if not (native and name in GROUPS) and spec.get("representation") != "relative_joint":
                # EEF rotation composition cannot be represented by subtraction.
                raise ValueError(f"Relative group {name} needs an explicit relative_joint representation")
            s = sf.get(spec.get("state_key", name), {})
            lo, hi = s.get("start"), s.get("end")
            if (type(lo) != int or type(hi) != int or hi-lo != b-a
                    or lo < 0 or hi > _width(info, "observation.state")):
                raise ValueError(f"Invalid matching state slice: {name}")
            g.state_start = lo
            if native and name in GROUPS:
                g.horizon, g.unit = HORIZON, "rad"
            else:
                k = spec.get("horizon", len((rs or {}).get("q01", [])) or HORIZON)
                if type(k) != int or not 1 <= k <= MAX_HORIZON:
                    raise ValueError("Invalid relative horizon")
                g.horizon = k
            if rs is not None and not isinstance(rs, dict):
                raise ValueError("Invalid relative statistics")
            if rs is not None:
                g.stats, g.source = rs, "meta/relative_stats.json"
        else:
            if "action" in absolute_stats:
                s = absolute_stats["action"]
                if not isinstance(s, dict):
                    raise ValueError("Invalid absolute action statistics")
                g.stats = {}
                for key in ("q01", "q99"):
                    if key in s:
                        value = np.asarray(s[key], dtype=np.float64)
                        if value.shape != (aw,):
                            raise ValueError(f"Incorrect absolute {key} width")
                        g.stats[key] = value[None, a:b]
                g.source = "meta/stats.json"
        qstats = g.stats or {}
        if ("q01" in qstats) != ("q99" in qstats):
            raise ValueError(f"Incomplete Q01/Q99: {name}")
        if "q01" not in qstats:
            g.stats, g.source = None, "empirical_view"
        else:
            x, y = (np.asarray(qstats[k], dtype=np.float64) for k in ("q01","q99"))
            if (x.shape != g.shape or x.shape != y.shape or not np.isfinite(x).all()
                    or not np.isfinite(y).all() or np.any(y < x)):
                raise ValueError(f"Invalid Q01/Q99: {name}")
            g.stats = {"q01": x, "q99": y}
        groups.append(g)
    return groups, native


def _matrix(array, width):
    import pyarrow as pa
    import pyarrow.compute as pc
    if not (pa.types.is_fixed_size_list(array.type) or pa.types.is_list(array.type)
            or pa.types.is_large_list(array.type)):
        raise ValueError("Expected a numeric vector parquet column")
    if array.null_count or not pc.all(pc.equal(pc.list_value_length(array), width)).as_py():
        raise ValueError("Invalid vector width or null vector")
    flat = pc.list_flatten(array)
    if flat.null_count or not (pa.types.is_floating(flat.type) or pa.types.is_integer(flat.type)):
        raise ValueError("Non-numeric or null action/state value")
    values = flat.to_numpy(zero_copy_only=False).reshape((-1, width))
    if values.dtype.kind in "iu":
        values = values.astype(np.float64)  # Never truncate normalized coordinates to integers.
    if not np.isfinite(values).all():
        raise ValueError("Non-finite action/state; no partial report published")
    return values


def episodes(files, aw, sw):
    """At most one scalar-action episode and one Arrow batch in memory.

    Read selected columns only; a contiguous episode may span batches or
    parquet shards. Do not silently reorder damaged or interleaved data.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    cols = ["episode_index","frame_index","action"] + (["observation.state"] if sw else [])
    seen, last, expected = set(), None, 0
    ap, sp = [], []
    for file in files:
        parquet = pq.ParquetFile(file)
        if not set(cols).issubset(parquet.schema_arrow.names):
            raise ValueError("Missing required parquet fields")
        for batch in parquet.iter_batches(batch_size=8192, columns=cols, use_threads=False):
            if not batch.num_rows:
                continue
            ids, frames = (batch.column(n) for n in cols[:2])
            if any(c.null_count or not pa.types.is_integer(c.type) for c in (ids, frames)):
                raise ValueError("Missing or non-integer episode/frame index")
            ids, frames = (c.to_numpy(zero_copy_only=False) for c in (ids, frames))
            a = _matrix(batch.column("action"), aw)
            q = _matrix(batch.column("observation.state"), sw) if sw else None
            ends = np.r_[np.flatnonzero(np.diff(ids)) + 1, len(ids)]
            start = 0
            for end in ends:
                eid = int(ids[start])
                if last != eid:
                    if last is not None:
                        yield last, np.concatenate(ap), np.concatenate(sp) if sw else None
                    if eid in seen:
                        raise ValueError("Noncontiguous repeated episode")
                    seen.add(eid)
                    ap, sp, last, expected = [], [], eid, 0
                size = end-start
                if not np.array_equal(frames[start:end], np.arange(expected, expected+size)):
                    raise ValueError("Invalid episode frame ordering")
                ap.append(a[start:end])
                if sw:
                    sp.append(q[start:end])
                expected += size
                start = end
    if last is not None:
        yield last, np.concatenate(ap), np.concatenate(sp) if sw else None


def _maps(groups, native):
    effective = {}
    if native and all(g.stats is not None for g in groups if g.name in GROUPS):
        # This is the actual pinned training-side bound adapter, not a
        # reimplementation of its epsilon or degenerate-range policy.
        data = {g.name: {k: v.tolist() for k, v in g.stats.items()} for g in groups if g.name in GROUPS}
        effective = effective_statistics({TAG: {"relative_action":data}})[TAG]["relative_action"]
    for g in groups:
        if g.stats is None:
            yield None
            continue
        low, high = g.stats["q01"], g.stats["q99"]
        if g.name in effective:
            low, high = (np.asarray(effective[g.name][key]) for key in ("min","max"))
        elif g.relative:
            # Adapter above is shape-locked to R1Pro. Use its unchanged
            # symmetric widening rule on explicitly declared other joint layouts.
            mid = (low + high) * .5
            half = np.maximum(5e-7, abs(mid)*2e-5)
            near = np.isclose(low, high)
            low, high = np.where(near, mid-half, low), np.where(near, mid+half, high)
        yield low, high


def _encode(x, low, high):
    """Match pinned normalize_values_minmax: divide, assign to input dtype, then 2*x-1.

    JointPose/JointActionChunk produce float64 offsets in the training processor;
    absolute inputs retain their original dtype. Relative *statistics generation*
    casts to float32 separately. Do not conflate those two paths.
    """
    mask = ~np.isclose(high, low)
    half_scaled = np.divide(x-low, high-low, where=mask, out=np.zeros_like(x, dtype=np.float64))
    scaled = (2 * half_scaled.astype(x.dtype) - 1).astype(x.dtype, copy=False)
    return np.where(mask, scaled, np.zeros((), dtype=x.dtype))


def _counts(values, edges):
    """Different edge vector per (step,channel), exact numpy bin ownership."""
    counts = np.zeros((*values.shape[1:], BINS), dtype=np.int64)
    for k, j in np.ndindex(values.shape[1:]):
        counts[k,j] = np.histogram(values[:,k,j], edges[k,j])[0]
    return counts


def compute(files, info, modality, absolute_stats, relative_stats, tempdir, *, native_source=False, expected=None):
    groups, native = configure(info, modality, absolute_stats, relative_stats, native_source=native_source)
    aw = _width(info, "action")
    sw = _width(info, "observation.state") if any(g.relative for g in groups) else None
    warnings = []
    if not modality and not native_source:
        warnings.append("No group mapping: showing the recorded action vector in absolute coordinates, not a model-specific profile")
    observed = {}
    nframes = neps = 0
    acc = [dict(min=np.full(g.shape,np.inf), max=np.full(g.shape,-np.inf),
                n=0, still=np.zeros(g.shape,np.int64)) for g in groups]
    with tempfile.TemporaryDirectory(prefix="distribution-quantiles-", dir=tempdir) as spill_dir:
        spill = [Path(spill_dir)/str(i) if g.stats is None else None for i,g in enumerate(groups)]
        for eid,a,q in episodes(files, aw, sw):
            if native:  # pinned sharded_single_step_dataset.extract_step_data
                a, q = a.astype(np.float32,copy=False), q.astype(np.float32,copy=False)
            observed[eid] = len(a)
            nframes += len(a)
            neps += 1
            for g, row, path in zip(groups,acc,spill):
                v = g.values(a,q)
                if not len(v):
                    continue
                if not np.isfinite(v).all():
                    raise ValueError("Non-finite relative offset")
                row["min"] = np.minimum(row["min"], v.min(0))
                row["max"] = np.maximum(row["max"], v.max(0))
                row["n"] += len(v)
                if "dtype" in row and row["dtype"] != v.dtype:
                    raise ValueError("Inconsistent scalar types between shards")
                row["dtype"] = v.dtype
                if g.relative and g.unit in ("rad","deg"):
                    row["still"] += (np.abs(v) < (RAD_STILL if g.unit=="rad" else .1)).sum(0)
                if path is not None:
                    with path.open("ab") as f:
                        np.ascontiguousarray(v, dtype=np.float32 if native else v.dtype).tofile(f)
        if not neps:
            raise ValueError("No data rows")
        if expected is not None and observed != expected:
            raise ValueError("Physical episode IDs or lengths differ from the registered view metadata")
        for field, actual in (("total_frames",nframes),("total_episodes",neps)):
            reported = info.get(field)
            if type(reported) is int and reported != actual:
                if expected is None and not native_source:
                    raise ValueError("Dataset row counts do not match meta/info.json")
                warnings.append(f"info.{field}={reported} differs from physical scoped data={actual}")
        source_count = absolute_stats.get("action",{}).get("count")
        if isinstance(source_count,list) and len(source_count)==1:
            source_count = source_count[0]
        if type(source_count) is int and source_count != nframes:
            warnings.append(f"Stored absolute statistics count={source_count}; physical rows in this view={nframes}")
        for g, row, path in zip(groups,acc,spill):
            if path is None:
                continue
            if row["n"]:
                # Exact empirical quantiles only when not registered in stats.
                # Column-by-column bounds peak RAM irrespective of channel count.
                mm = np.memmap(path, mode="r", dtype=np.float32 if native else row["dtype"],
                               shape=(row["n"],*g.shape))
                low,high = np.empty(g.shape),np.empty(g.shape)
                for k,j in np.ndindex(g.shape):
                    low[k,j],high[k,j] = np.quantile(mm[:,k,j], [.01,.99])
                del mm
                g.stats = dict(q01=low,q99=high)
            warnings.append(f"{g.name}: no stored percentile bounds; empirical view only, not training calibration")
        for g,row,bounds in zip(groups,acc,_maps(groups,native)):
            row["bounds"] = bounds
            if not row["n"]:
                warnings.append(f"{g.name}: no episode has a complete {g.horizon}-step window; no sample metrics")
            low = np.minimum(row["min"], 0) if row["n"] else np.zeros(g.shape)
            high = np.maximum(row["max"], 0) if row["n"] else np.zeros(g.shape)
            if g.stats is not None:
                low = np.minimum(low,g.stats["q01"])
                high = np.maximum(high,g.stats["q99"])
            constant = low == high
            pad = np.maximum(np.abs(low)*1.e-4, 1.e-6)
            row["edges"] = np.linspace(np.where(constant,low-pad,low), np.where(constant,high+pad,high),
                                       BINS+1,axis=-1)
            row["physical"] = np.zeros((*g.shape,BINS),np.int64)
            row["normalized"] = np.zeros((*g.shape,BINS),np.int64)
            row["below"],row["above"] = np.zeros(g.shape,np.int64),np.zeros(g.shape,np.int64)
        standard = np.linspace(-1.,1.,BINS+1)
        for _,a,q in episodes(files,aw,sw):
            if native:
                a, q = a.astype(np.float32,copy=False), q.astype(np.float32,copy=False)
            for g,row in zip(groups,acc):
                v = g.values(a,q)
                if not len(v):
                    continue
                row["physical"] += _counts(v,row["edges"])
                if row["bounds"] is None:
                    continue
                raw = _encode(v,*row["bounds"])
                row["below"] += (raw < -1).sum(0)
                row["above"] += (raw > 1).sum(0)
                normal = np.clip(raw,-1,1)
                row["normalized"] += _counts(normal,np.broadcast_to(standard,(*g.shape,BINS+1)))
    channels = []
    names = info["features"]["action"].get("names")
    for g,row in zip(groups,acc):
        n = row["n"]
        if not np.all(row["physical"].sum(-1)==n) or not np.all(row["normalized"].sum(-1)==n):
            raise ValueError("Input changed between distribution passes")
        low,high = row["bounds"] if row["bounds"] is not None else (None,None)
        z = None if low is None else _encode(np.zeros(g.shape,row.get("dtype",np.float64)),low,high)
        for j in range(g.shape[1]):
            channel_id = f"{g.name}.{j}"
            name = names[g.start+j] if isinstance(names,list) and len(names)==aw else None
            ch = dict(id=channel_id,name=name if isinstance(name,str) and name else channel_id,
                      group=g.name,unit=g.unit,group_index=j,action_index=g.start+j,
                      mode="relative" if g.relative else "absolute",bounds_source=g.source,steps=[])
            if native and g.name in ("base", "left_gripper", "right_gripper"):
                ch["unit_note"] = "recorded controller input; not joint displacement or SI velocity"
            for k in range(g.horizon):
                quant = g.stats
                q1,q99 = (float(quant[f][k,j]) for f in ("q01","q99")) if quant else (None,None)
                pos,neg = (max(q99,0),max(-q1,0)) if quant else (0,0)
                one = min(pos,neg)==0 and max(pos,neg)>0
                ratio = max(pos,neg)/min(pos,neg) if min(pos,neg)>0 else None
                raw = float(z[k,j]) if z is not None else None
                zero = float(np.clip(raw,-1,1)) if raw is not None else None
                below,above = (float(row[key][k,j]/n) if n else None for key in ("below","above"))
                clip = float((row["below"][k,j]+row["above"][k,j])/n) if n else None
                flags = []
                if zero is not None and abs(zero)>=.7: flags.append("zero_wall")
                if one or (ratio is not None and ratio>=10): flags.append("range_imbalance")
                if clip is not None and clip>=.05: flags.append("clipping")
                ch["steps"].append(dict(
                    k=k if g.relative else None,count=n,q01=q1,q99=q99,
                    midpoint=(q1+q99)*.5 if quant else None,
                    effective_min=float(low[k,j]) if low is not None else None,
                    effective_max=float(high[k,j]) if high is not None else None,
                    zero_normalized_raw=raw,zero_normalized=zero,range_ratio=ratio,one_sided=one,
                    still_fraction=float(row["still"][k,j]/n) if n and g.relative and g.unit in ("rad","deg") else None,
                    clip_fraction=clip,clip_low_fraction=below,clip_high_fraction=above,flags=flags,
                    physical_hist=dict(edges=row["edges"][k,j].tolist(),counts=row["physical"][k,j].tolist()),
                    normalized_hist=dict(edges=standard.tolist(),counts=row["normalized"][k,j].tolist())))
            channels.append(ch)
    return dict(schema_version=1,horizon=max(g.horizon for g in groups),frame_count=nframes,
                episode_count=neps,channels=channels,warnings=warnings,
                profile="relative_quantile_v1" if native else "joint_or_absolute_percentile_diagnostic",
                population="relative: complete contiguous chunks within each episode; absolute: every recorded row once",
                reference_scope="Bounds come from this view's named statistics or labeled empirical fallback; this does not identify a checkpoint's processor",
                coverage="verified episode IDs and lengths" if expected is not None else "physical parquet rows; no episode manifest",
                clipping="strict normalized overflow before clamping, not mass in endpoint bins")
