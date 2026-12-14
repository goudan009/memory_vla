"""Read-only global demonstration configuration novelty diagnostic.

Uses a published train-only calibration receipt. Not a stage-conditioned
out-of-distribution classifier, collision detector or policy input.
"""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

SCHEMA="task40-global-configuration-reference-v1"
REFERENCE=Path(__file__).with_name("task40_configuration_reference.json")
NAMES=tuple(f"torso_joint{i}" for i in range(1,5))+tuple(
    f"{side}_arm_joint{i}" for side in ("left","right") for i in range(1,8))

def finite(x):
    return type(x) in (int,float) and math.isfinite(x)

def vector(x,n):
    return isinstance(x,(tuple,list)) and len(x)==n and all(finite(v) for v in x)

@lru_cache(maxsize=1)
def load_reference():
    raw=REFERENCE.read_bytes()
    data=json.loads(raw)
    n=len(NAMES)
    if data.get("schema")!=SCHEMA or tuple(data.get("joint_names",[]))!=NAMES:
        raise ValueError("configuration reference identity mismatch")
    for key in ("center_rad","scale_rad","normalized_mean","q01_rad","q99_rad"):
        if not vector(data.get(key),n):raise ValueError("invalid reference "+key)
    if min(data["scale_rad"])<=0 or not finite(data.get("calibration_q99")) or data["calibration_q99"]<=0:
        raise ValueError("invalid configuration scale/threshold")
    matrix=data.get("precision")
    if not isinstance(matrix,list) or len(matrix)!=n or not all(vector(row,n) for row in matrix):
        raise ValueError("invalid configuration precision")
    if any(not math.isclose(matrix[i][j],matrix[j][i],abs_tol=1e-7,rel_tol=1e-7) for i in range(n) for j in range(n)):
        raise ValueError("configuration precision not symmetric")
    if not data.get("fit_episodes") or not data.get("calibration_episodes") or set(data["fit_episodes"])&set(data["calibration_episodes"]):
        raise ValueError("configuration fit/calibration overlap")
    return dict(data,reference_sha256=hashlib.sha256(raw).hexdigest())

def score(q, reference):
    if not vector(q,len(NAMES)):return None
    z=[(v-c)/s-m for v,c,s,m in zip(q,reference["center_rad"],reference["scale_rad"],reference["normalized_mean"])]
    value=sum(x*sum(a*b for a,b in zip(row,z)) for x,row in zip(z,reference["precision"]))
    return math.sqrt(max(0.,value)) if finite(value) else None

def diagnose(samples, controls, provenance, *, minimum_ticks=15, max_gap=8, reference=None):
    if not controls:
        return {"available":False,"reason":"joint state mapping unavailable"},[]
    try:
        ref=reference or load_reference()
    except (OSError,ValueError,KeyError,TypeError) as e:
        return {"available":False,"reason":str(e)},[]
    mapping={c["id"]:c["state_indices"][0] for c in controls
             if c.get("kind")=="angle" and len(c.get("state_indices",[]))==1}
    if not all(k in mapping for k in NAMES):
        return {"available":False,"reason":"18-joint reference mapping unavailable"},[]
    ids=[mapping[k] for k in NAMES]
    threshold=ref["calibration_q99"]
    peak=None;count=above=0;run=None;intervals=[]
    def close():
        if run is not None and run["end_tick"]-run["start_tick"]>=minimum_ticks:
            intervals.append(dict(run))
    for sample in samples:
        q=sample.get("q")
        if not vector(q,28):continue
        angles=[q[i] for i in ids]
        v=score(angles,ref)
        if v is None:continue
        tick=sample["tick"];count+=1
        if peak is None or v>peak["score"]:
            peak=dict(tick=tick,score=v)
        if v<=threshold:
            close();run=None;continue
        above+=1
        if run is not None and (tick-run["end_tick"]>max_gap or sample.get("stage")!=run["stage"]):
            close();run=None
        if run is None:
            run=dict(start_tick=tick,end_tick=tick,stage=sample.get("stage"),peak_score=v,peak_tick=tick,samples=1)
        else:
            run["end_tick"]=tick;run["samples"]+=1
            if v>run["peak_score"]:run.update(peak_score=v,peak_tick=tick)
    close()
    return dict(available=bool(count),scope=ref["scope"],reference_sha256=ref.get("reference_sha256"),
        manifest_sha256=ref.get("manifest_sha256"),joint_mapping=provenance,threshold=threshold,
        fit_episodes=len(ref["fit_episodes"]),calibration_episodes=len(ref["calibration_episodes"]),
        samples=count,above_threshold_samples=above,above_threshold_fraction=above/count if count else None,
        peak=peak,persistent_intervals=len(intervals),
        limitation="Global configuration novelty only; not a phase-conditioned or object-relative OOD result, not a causal error."),intervals
