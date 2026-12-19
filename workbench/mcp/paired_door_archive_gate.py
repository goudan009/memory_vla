
"""Fixed archived Task40 numeric input. No external file or command parameters."""
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import stat

from workbench.artifacts import paired_door_trace_summary as saved

DATA_ID="task40_paired_door_archive"
RECIPE="task40_paired_door_solver"
ENTRY="tests/engineering/task40_paired_door_archive_solver.py"
ARTIFACT="task40_archive_solver.json"
TIMEOUT=120
ROOT=Path(__file__).resolve().parents[2]
PINS={
    "tests/engineering/task40_paired_door_archive_solver.py": "69dab81cdb095134699ffbbf6f9a18c78088c585ce3fa301da51e46314e59aa7",
    "workbench/artifacts/paired_door_focus_core.py": "d01f83ec9eb8373bc2f29a62e721b485f376ba73fde16a2007d13ef2186d8cdd",
    "workbench/artifacts/paired_door_trace_summary.py": "b08f6ee757824faf655da7638282e4fc6247ff979c9f0a21fcdd0ceebf84e54e",
    "benchmarks/b1k2026/evaluation/recovery_controller.py": "57bfeceb56760fdea91cbfb57d3de354d544e8fd3472117ffdb90562352d209a",
    "benchmarks/b1k2026/simulation/paired_door_speed.py": "398137e098d4f12876fe0d15dddf536860375f693fb62e2b6c3ba97fbbddfbc8",
    "benchmarks/b1k2026/simulation/p1_recovery.py": "c56448ce96944fba55c05d55952f000807fc4f815e3fb746a4b047b219ccb9c7",
    "src/v2_1_groot_memoryvla/assets/r1pro.json": "ea8cb9724b3eafec0ad24c160bf003bb293ea5f7e54992b782c91ff3b79a9c27"
}
_RESULT_LIMIT=16384
_REPORT_LIMIT=65536

def _canonical_json(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read(path,maximum):
    path=Path(path)
    if not path.is_absolute() or ".." in path.parts or path.anchor!="/":
        raise ValueError("fixed descriptor identity")
    flags=os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC
    with ExitStack() as stack:
        fd=os.open("/",flags)
        stack.callback(os.close,fd)
        for element in path.parts[1:-1]:
            fd=os.open(element,flags,dir_fd=fd)
            stack.callback(os.close,fd)
        item=os.open(path.name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC,dir_fd=fd)
        with os.fdopen(item,"rb") as stream:
            meta=os.fstat(stream.fileno())
            if not stat.S_ISREG(meta.st_mode) or not 0<meta.st_size<=maximum:
                raise ValueError("invalid fixed descriptor size")
            raw=stream.read(maximum+1)
    if not 0<len(raw)<=maximum:
        raise ValueError("invalid fixed input length")
    return raw


def _json(data):
    return json.loads(data,object_pairs_hook=saved._unique,parse_constant=saved._reject_nonfinite)


def _archive(root):
    """Verify fixed terminal receipt and return only three snapshot bytes packets."""
    layout=Path(root)/"outputs/benchmarks/web"/saved.FIXED_JOB
    r=_json(_read(layout/"restore.json",_REPORT_LIMIT))
    ps=_json(_read(layout/"plan.json",_REPORT_LIMIT))
    state=_json(_read(layout/"state.json",2048))
    stages=ps["stages"]
    saved.require(ps["id"]==saved.FIXED_JOB and
        isinstance(stages,list) and len(stages)==1 and stages[0]["report"]=="restore.json"
        and state["status"]=="complete" and state["completed"]==state["total"]==1,
        "fixed benchmark did not complete")
    conf=ps["config"]
    job=dict(id=ps["id"],mode=conf["mode"],kind="benchmark",device="local",
             benchmark_kind=conf["kind"],state=state["status"],active=False,
             config=conf,reports=[{"data":r}])
    d=saved._terminal(job)
    saved.require(d["pair"]["pull_window"]==[197,395],"fixed scoring window identity")
    names=("start_q","all_channel_peak","all_channel_max_p95",
           "joint_peak","joint_max_p95","peak_position_m")
    results={}
    for phase in ("primary","alternate"):
        native=d["results"][phase]
        saved.require(saved.vector(native["start_q"],21)
           and all(saved.finite(native[n]) and native[n]>=0 for n in names[1:]),
           "fixed numeric receipt values")
        results[phase]={n:native[n] for n in names}
    terminal={k:d[k] for k in ("phase","trace_sha256","snapshot_sha256","control_steps","actual_physics")}
    terminal.update(pair=dict(pull_window=[197,395]),results=results,reference={
        k:d["reference"][k] for k in ("capture_job","measured_two_tcp_reference_sha256")})
    packet=_canonical_json(dict(job_id=saved.FIXED_JOB,urdf_sha256=saved.URDF_SHA,terminal=terminal))
    trace=_read(layout/saved.TRACE,saved.MAX_BYTES)
    urdf=_read(saved.URDF,256*1024)
    saved.require(_sha(trace)==saved.TRACE_SHA and _sha(urdf)==saved.URDF_SHA,"fixed trace or URDF changed")
    return {"trace.jsonl":trace,"r1pro.urdf":urdf,"receipt.json":packet}


def identity(branch,commit,tests,profile,entry,args,artifacts,seconds,background,split,gpu,*,root=None):
    if not (branch=="main" and tests is None and profile=="service" and entry==ENTRY
            and args in (None,[]) and artifacts==[ARTIFACT] and seconds==TIMEOUT
            and background is True and split is None and gpu is None):
        raise ValueError("fixed archive recipe requires registered CPU entry, no caller arguments")
    try:
        return _identity(_archive(ROOT if root is None else root))
    except (OSError,ValueError,KeyError,TypeError,ArithmeticError):
        raise ValueError("fixed archive numeric receipt unavailable") from None


def _identity(packets):
    return dict(data_id=DATA_ID,job_id=saved.FIXED_JOB,
                files_sha256={k:_sha(v) for k,v in packets.items()},
                source_manifest_sha256=_sha(_canonical_json(PINS)))


def prepare(root,checkout,scratch,expected):
    """Stage approved local bytes under a 0700 scratch folder; no caller directory."""
    source={}
    for path,digest in PINS.items():
        raw=_read(Path(checkout)/path,256*1024)
        if _sha(raw)!=digest:
            raise ValueError("fixed numeric source identity changed")
        source[path]=raw
    packets=_archive(root)
    if _identity(packets)!=expected:
        raise ValueError("fixed numeric inputs changed after preview")
    # The solver cannot import Python code from the arbitrary checked-out tree.
    code=Path(scratch)/"archive_fixed_source"
    data=Path(scratch)/"archive_fixed_input"
    code.mkdir(mode=0o700)
    data.mkdir(mode=0o700)
    for name,raw in packets.items():
        (data/name).write_bytes(raw)
        (data/name).chmod(0o400)
    for name,raw in source.items():
        target=code/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(raw)
        for parent in target.parents:
            if parent==code:
                break
            (parent/"__init__.py").touch()
    return code,tuple((data/name,"/inputs/"+name) for name in ("trace.jsonl","receipt.json","r1pro.urdf"))


def _small_vector(values,high):
    if not saved.vector(values,2) or any(not 0<=v<=high for v in values):
        raise ValueError("invalid diagnostic aggregate vector")
    return values


def _check_finite_numbers(obj):
    # Only called after closed schema below; no unrecognized object can escape.
    if isinstance(obj,dict):
        for v in obj.values():
            _check_finite_numbers(v)
    elif isinstance(obj,list):
        for v in obj:
            _check_finite_numbers(v)
    elif type(obj) in (float,int) and (not math.isfinite(obj) or abs(obj)>10000):
        raise ValueError("invalid diagnostic aggregate number")



_FRAME_PHASES=("expert","primary","alternate")
_FRAME_SCOPES={"full":(0,429),"pull":(197,395)}
_COMPONENTS=("common","vertical_common","horizontal_common","differential","separation_lower_bound")
_EEF_USD_SHA="6029617cdd3aefce981428058a1c82cffe6af20ae61dc5be1da7334342c3bc52"


def _mm(x):
    if not saved.finite(x) or not 0<=x<=10000.:
        raise ValueError("invalid fixed archive position aggregate")
    return x


def _exact_keys(value,keys):
    if not isinstance(value,dict) or set(value)!=set(keys):
        raise ValueError("unrecognized fixed archive diagnostic fields")
    return value


def _frame_diagnostics(value):
    clean={}
    for phase,row in _exact_keys(value,_FRAME_PHASES).items():
        output={}
        for part,w in _exact_keys(row,_FRAME_SCOPES).items():
            a,b=_FRAME_SCOPES[part]
            _exact_keys(w,("samples","orientation_before_peak_rad","orientation_after_peak_rad","components_mm","hands",
                           "common_rotation_lower_bound_rad"))
            if type(w["samples"]) is not int or w["samples"]!=b-a:
                raise ValueError("fixed archive diagnostic sample count")
            out={k:_small_vector(w[k],math.pi+1.e-8) for k in
                 ("orientation_before_peak_rad","orientation_after_peak_rad")}
            rotation=_exact_keys(w["common_rotation_lower_bound_rad"],("peak","p95","peak_tick"))
            lo,hi=_small_vector([rotation["p95"],rotation["peak"]],math.pi/2+1.e-8)
            peak_tick=rotation["peak_tick"]
            if lo>hi+1.e-8 or type(peak_tick) is not int or not a<=peak_tick<b:
                raise ValueError("invalid common orientation lower-bound aggregate")
            out.update(samples=b-a,components_mm={},hands={},
                       common_rotation_lower_bound_rad=dict(p95=lo,peak=hi,peak_tick=peak_tick))
            for key,m in _exact_keys(w["components_mm"],_COMPONENTS).items():
                _exact_keys(m,("p95","peak"))
                lo,hi=_mm(m["p95"]),_mm(m["peak"])
                if lo>hi+1.e-8:
                    raise ValueError("invalid P95 above peak")
                out["components_mm"][key]=dict(p95=lo,peak=hi)
            for hand,m in _exact_keys(w["hands"],("left","right")).items():
                _exact_keys(m,("peak_tick","peak_mm","components_at_peak_mm"))
                if type(m["peak_tick"]) is not int or not a<=m["peak_tick"]<b:
                    raise ValueError("invalid fixed-window peak tick")
                out["hands"][hand]=dict(peak_tick=m["peak_tick"],peak_mm=_mm(m["peak_mm"]),
                    components_at_peak_mm={k:_mm(u) for k,u in
                        _exact_keys(m["components_at_peak_mm"],_COMPONENTS).items()})
            output[part]=out
        clean[phase]=output
    return clean


def publish(result,clean):
    value=_json(_read(Path(result)/ARTIFACT,_RESULT_LIMIT))
    if not isinstance(value,dict):
        raise ValueError("invalid diagnostic result envelope")
    state=value.get("state")
    out=dict(state=state,source_trace_sha256=saved.TRACE_SHA,source_urdf_sha256=saved.URDF_SHA,
             job_id=saved.FIXED_JOB,position_limit_mm=15.,wrist_limit_rad=.08,
             collision_evidence=False,authorize_simulation_followup=False)
    expected={"state"}
    if state in ("coordinate_mismatch","screen_rejected","kinematic_candidate_only"):
        expected|={"expert_fk_mm","expert_fk_rad","frame_diagnostics","eef_transform_usd_sha256"}
        if value.get("eef_transform_usd_sha256")!=_EEF_USD_SHA:
            raise ValueError("invalid archived EEF source")
        out.update(expert_fk_mm=_small_vector(value.get("expert_fk_mm"),10000.),
                   expert_fk_rad=_small_vector(value.get("expert_fk_rad"),math.pi+1.e-8),
                   eef_transform_usd_sha256=_EEF_USD_SHA,
                   frame_diagnostics=_frame_diagnostics(value.get("frame_diagnostics")))
        expert=out["frame_diagnostics"]["expert"]["full"]
        if out["expert_fk_mm"]!=[expert["hands"][h]["peak_mm"] for h in ("left","right")] \
                or out["expert_fk_rad"]!=expert["orientation_after_peak_rad"]:
            raise ValueError("fixed EEF sample aggregate inconsistent")
        passed=max(out["expert_fk_mm"])<=15. and max(out["expert_fk_rad"])<=.08
        if passed!=(state!="coordinate_mismatch"):
            raise ValueError("invalid archived coordinate gate result")
    if state in ("screen_rejected","kinematic_candidate_only"):
        expected.add("focus")
        focus=value.get("focus")
        if not isinstance(focus,dict):
            raise ValueError("invalid numeric focus result")
        # Re-project the audited child's already-curated schema independently.
        clean_focus=saved._public_focus(dict(focus,release=False),saved.CHANNELS)
        for name in ("body_endpoint_interval_m","body_endpoint_feasible","spline_max_offset_m","spline_status_code"):
            x=focus.get(name)
            if name=="body_endpoint_interval_m" and saved.vector(x,2):
                clean_focus[name]=x
            elif name=="body_endpoint_feasible" and type(x) is bool:
                clean_focus[name]=x
            elif name=="spline_max_offset_m" and saved.finite(x) and 0<=x<=.0800001:
                clean_focus[name]=x
            elif name=="spline_status_code" and type(x) is int and 0<=x<=4:
                clean_focus[name]=x
        if clean_focus!=focus or focus.get("state")!=state or focus.get("expert_fk_coordinate_gate") is not True:
            raise ValueError("unexpected archived focus keys or decision")
        _check_finite_numbers(clean_focus)
        out["focus"]=clean_focus
    elif state not in ("coordinate_mismatch","numeric_runtime_unavailable","numeric_screen_unavailable"):
        raise ValueError("unexpected numeric state")
    if set(value)!=expected:
        raise ValueError("unexpected fields in archived numeric summary")
    clean.mkdir(mode=0o700)
    (clean/ARTIFACT).write_bytes(_canonical_json(out)+b"\n")
