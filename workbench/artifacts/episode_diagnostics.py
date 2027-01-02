"""Read-only, lazy episode diagnostics for the existing result inspector.

Only a registered, validated terminal stage record can select a trace.
Optional richer artifacts are published beside that same trace, never by
episode ordinal, source demonstration number alone, or an arbitrary path.
"""
import hashlib
import json
import math
import os
import re
from pathlib import Path

SCHEMA = "workbench-episode-diagnostics-v1"
SAFE = re.compile(r"[A-Za-z0-9_.-]{1,220}\Z")
SHA = re.compile(r"[0-9a-f]{64}\Z")
MAX_TRACE = 32 * 1024 * 1024
MAX_MANIFEST = 1024 * 1024
MAX_PNG = 8 * 1024 * 1024
MAX_POINTS = 600
MAX_FRAMES = 2048  # bounded 96 decision samples × 21 verified images


def _safe_name(name):
    if not isinstance(name,str) or not SAFE.fullmatch(name) or name in (".",".."):
        raise ValueError("invalid diagnostic artifact identity")
    return name


def _file(root, relative, limit, *, optional=False):
    root=Path(root).resolve(strict=True)
    parts=Path(relative).parts
    if not parts or Path(relative).is_absolute() or any(p in (".","..") for p in parts):
        raise ValueError("invalid diagnostic relative path")
    path=root
    for part in parts:
        path=path/_safe_name(part)
        if path.is_symlink():
            raise ValueError("diagnostic symlink is forbidden")
    if not path.exists() and optional:
        return None
    if not path.is_file() or not path.resolve().is_relative_to(root) or path.stat().st_size>limit:
        raise ValueError("missing or oversized diagnostic file")
    return path


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"),
                      parse_constant=lambda v: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _terminal(directory, row, *, trace_reader=None):
    """Native stage rows are validated by episode_artifacts.resolve upstream."""
    if row.get("valid") is not True or not row.get("unit_id"):
        return None
    unit=_safe_name(row["unit_id"])
    attempt_index=row.get("attempt_index",1)
    if type(attempt_index) is not int or not 1<=attempt_index<=1000:
        raise ValueError("invalid diagnostic attempt index")
    stem=unit+(f"-retry{attempt_index:03d}" if attempt_index>1 else "")
    root=Path(directory).resolve(strict=True)
    # For parallel jobs, the validated terminal video path carries the env
    # scope. Without that evidence, accept only a single unambiguous trace.
    video=row.get("video_ref")
    candidates=[]
    if isinstance(video,str):
        parts=Path(video).parts
        if len(parts)==3 and parts[0].startswith("env") and parts[1]=="videos":
            candidates=[Path(_safe_name(parts[0]))/"progress"/(stem+".jsonl")]
        elif len(parts)==2 and parts[0]=="videos":
            candidates=[Path("progress")/(stem+".jsonl")]
        else:
            raise ValueError("invalid native terminal video scope")
    else:
        candidates=[Path("progress")/(stem+".jsonl")]
        candidates.extend(p.relative_to(root)/"progress"/(stem+".jsonl")
                          for p in sorted(root.glob("env*")) if p.is_dir() and not p.is_symlink())
    traces=[p for rel in candidates if (p:=_file(root,rel,MAX_TRACE,optional=True)) is not None]
    if not traces:
        return None
    if len(traces)!=1:
        raise ValueError("ambiguous diagnostic trace")
    path=traces[0]
    job=_json(_file(root,"job.json",MAX_MANIFEST))
    checkpoint=job.get("checkpoint_sha256")
    if not isinstance(checkpoint,str) or not SHA.fullmatch(checkpoint):
        raise ValueError("missing validated checkpoint hash")
    expected={"unit_id":unit,"seed":row.get("seed"),"attempt":row.get("attempt"),
              "checkpoint_sha256":checkpoint}
    # First and last event + physics ticks are verified by analyze().
    if trace_reader is None:
        with path.open(encoding="utf-8") as f:
            start=json.loads(f.readline())
        digest=_sha(path)
    else:
        start,digest=trace_reader(path)
    if any(start.get(k)!=v or v is None for k,v in expected.items()):
        raise ValueError("diagnostic trace identity differs from terminal record")
    identity=dict(expected,attempt_index=attempt_index,source_episode_id=row.get("source_episode_id"),
                  state_ref=row.get("state_ref"),trace_sha256=digest)
    return path,stem,identity


def _door_goal_contract(directory,row):
    """Existing frozen plan is the source of the calibrated door goal."""
    from .failure_timeline import number
    job=_json(_file(directory,"job.json",MAX_MANIFEST))
    plan=job.get("stage_plan")
    if not isinstance(plan,dict) or not isinstance(plan.get("units"),list):return None
    # The parallel parent copies the first child's calibration. Use only the
    # unique selected child's frozen plan (another child may open another door).
    if plan.get("environments"):
        matches=[]
        for child in plan["environments"]:
            candidate=child.get("plan") if isinstance(child,dict) else None
            if (isinstance(candidate,dict) and isinstance(candidate.get("units"),list)
                    and any(isinstance(u,dict) and u.get("unit_id")==row.get("unit_id") for u in candidate["units"])):
                matches.append(child)
        if len(matches)!=1:return None
        video=row.get("video_ref")
        if isinstance(video,str) and len(Path(video).parts)==3 and Path(video).parts[0]!=matches[0].get("output"):
            return None
        plan=matches[0]["plan"]
    units=[u for u in plan["units"] if isinstance(u,dict) and u.get("unit_id")==row.get("unit_id")]
    calibration=plan.get("door_completion")
    if (len(units)!=1 or any(units[0].get(k)!=row.get(k) for k in ("seed","source_episode_id","state_ref"))
            or not isinstance(calibration,dict) or calibration.get("protocol")!="demonstrated-door-angle-v1"
            or calibration.get("source_episode_id")!=row.get("source_episode_id")):return None
    initial,target,tol=(calibration.get(k) for k in ("start_rad","target_rad","tolerance_rad"))
    if not all(number(v) for v in (initial,target,tol)) or not 0<=tol<abs(target-initial):return None
    direction=1 if target>initial else -1
    # The configured hold and historical backend implementation must be known.
    # Do not silently assign current code's minimum hold to older runs.
    backend="benchmarks/b1k2026/evaluation/isaac_stage_backend.py"
    source=plan.get("source_sha256") or {}
    hold=units[0].get("hold_steps")
    required=None
    if (type(hold) is int and hold>0 and isinstance(source,dict)
            and source.get(backend)==_sha(Path(__file__).resolve().parents[2]/backend)):
        from benchmarks.b1k2026.evaluation.isaac_stage_backend import DOOR_HOLD_TICKS
        required=max(hold,DOOR_HOLD_TICKS)
    return dict(target_rad=target,threshold_rad=target-direction*tol,direction=direction,required_hold_ticks=required)


class _StageRead:
    """One request-local stage snapshot, never retained across requests."""
    def __init__(self,directory,row):
        self.path=None
        self.records=None
        self.binding=_terminal(directory,row,trace_reader=self._read)

    @staticmethod
    def _signature(stat):
        return (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)

    def _read(self,path):
        # Bound actual reads even if a file grows after the path size check.
        with path.open("rb") as handle:
            before=self._signature(os.fstat(handle.fileno()))
            raw=handle.read(MAX_TRACE+1)
            after=self._signature(os.fstat(handle.fileno()))
        if len(raw)>MAX_TRACE or before!=after or len(raw)!=before[2]:
            raise ValueError("diagnostic trace changed during read or exceeded size budget")
        self.path=path
        self.signature=after
        self.records=[json.loads(line) for line in raw.splitlines() if line.strip()]
        if not self.records:
            raise ValueError("missing unit_start")
        self.check_current()
        return self.records[0],hashlib.sha256(raw).hexdigest()

    def terminal(self,directory,row):
        # Only used by the modules in this same registered episode request.
        return self.binding

    def check_current(self):
        if self.path is not None and (self.path.is_symlink() or
                self.path.resolve(strict=True)!=self.path or
                self._signature(self.path.stat())!=self.signature):
            raise ValueError("diagnostic trace changed during analysis")


def _finite(value):
    if value is None:
        return None
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError("expected finite measured number or null")
    return value


def _manifest(trace,stem,identity):
    path=_file(trace.parent.parent,Path("diagnostics")/stem/"manifest.json",
               MAX_MANIFEST,optional=True)
    if path is None:
        return None,None
    data=_json(path)
    if data.get("schema")!=SCHEMA or data.get("identity")!=identity:
        raise ValueError("diagnostic manifest identity mismatch")
    hz=_finite(data.get("control_hz"))
    if hz is not None and (hz<=0 or not data.get("control_hz_evidence")):
        raise ValueError("missing verified control frequency evidence")
    frames=data.get("frames",[])
    if not isinstance(frames,list) or len(frames)>MAX_FRAMES:
        raise ValueError("invalid diagnostic frame count")
    ids=set()
    for frame in frames:
        ident=_safe_name(frame["id"])
        if ident in ids or type(frame["control_tick"]) is not int or frame["control_tick"]<0:
            raise ValueError("invalid diagnostic frame identity")
        ids.add(ident)
        file=_safe_name(frame["file"])
        if not file.endswith(".png") or not SHA.fullmatch(frame.get("sha256","")):
            raise ValueError("invalid published diagnostic PNG")
        if frame.get("kind") not in ("attention","residual"):
            raise ValueError("invalid diagnostic image kind")
        if not isinstance(frame.get("label"),str) or len(frame["label"])>100:
            raise ValueError("invalid diagnostic image label")
    return path.parent,data


def _presentation(manifest, frames, last_tick):
    """Optional structured visualization. Older composite PNGs remain valid.
    IDs refer exclusively to the already validated episode frame registry.
    """
    entries=(manifest or {}).get("presentation",[])
    if not isinstance(entries,list) or len(entries)>96:
        raise ValueError("invalid diagnostic presentation")
    by_id={f["id"]:f for f in frames}
    groups=("base","torso","left_arm","left_gripper","right_arm","right_gripper")
    cameras=("head","left_wrist","right_wrist")
    seen=set()
    def image_id(value,tick):
        if value not in by_id or by_id[value]["control_tick"]!=tick:
            raise ValueError("presentation image is not bound to this decision")
        return value
    result=[]
    for item in entries:
        tick=item["control_tick"]
        if type(tick) is not int or not 0<=tick<last_tick or tick in seen:
            raise ValueError("invalid presentation tick")
        seen.add(tick)
        raw=item["original"]
        if set(raw)!=set(cameras):
            raise ValueError("expected three measured cameras")
        original={k:image_id(raw[k],tick) for k in cameras}
        queries={}
        for query,views in item["queries"].items():
            if query not in ("global","left_arm","right_arm","left_gripper","right_gripper"):
                raise ValueError("unknown diagnostic query")
            queries[query]={}
            for mode,value in views.items():
                if mode not in ("semantic","fused") or set(value["images"])!=set(cameras) or set(value["camera_mass"])!=set(cameras):
                    raise ValueError("invalid camera view")
                mass={k:_finite(value["camera_mass"][k]) for k in cameras}
                if any(v is None or not 0<=v<=1.01 for v in mass.values()) or sum(mass.values())>1.01:
                    raise ValueError("invalid measured attention mass")
                scale=_finite(value["scale_max"])
                if scale is None or scale<=0:
                    raise ValueError("invalid attention scale")
                queries[query][mode]=dict(images={k:image_id(value["images"][k],tick) for k in cameras},
                                          camera_mass=mass,scale_max=scale)
        net=item.get("network")
        network=None
        if net is not None:
            network={}
            for kind in ("raw_delta","effective_delta","native_velocity"):
                rows=net[kind]
                if set(rows)!=set(groups):
                    raise ValueError("invalid flow group set")
                result_rows={k:[_finite(v) for v in rows[k]] for k in groups}
                lengths={len(v) for v in result_rows.values()}
                if len(lengths)!=1 or not 1<=next(iter(lengths))<=256 or any(v is None or v<0 for r in result_rows.values() for v in r):
                    raise ValueError("invalid flow RMS matrix")
                network[kind]=result_rows
            if len({len(v["base"]) for v in network.values()})!=1:
                raise ValueError("flow matrix step count mismatch")
        result.append(dict(control_tick=tick,original=original,queries=queries,network=network))
    return sorted(result,key=lambda x:x["control_tick"])


def _downsample(values, indices):
    return [values[i] for i in indices]


def motion_variation(velocities, ticks, control_hz=None, max_bins=100):
    """Peak absolute change of measured joint velocity, per channel, per bin.

    Computed before display downsampling. Not an anomaly score or a jitter
    classifier: intentional acceleration can also cause a large variation.
    Without verified frequency use native velocity change per step.
    """
    if len(velocities)!=len(ticks) or len(ticks)<2:
        return None
    count=len(velocities[0])
    if count<1 or any(len(v)!=count for v in velocities):
        raise ValueError("inconsistent joint velocity shape")
    hz=control_hz if control_hz is not None else 1
    if not math.isfinite(hz) or hz<=0:
        raise ValueError("invalid motion sampling frequency")
    n=len(ticks)-1
    width=max(1,math.ceil(n/max_bins))
    bins=[]
    for start in range(1,len(ticks),width):
        stop=min(start+width,len(ticks))
        if any(ticks[i]-ticks[i-1]!=1 for i in range(start,stop)):
            raise ValueError("motion variation requires consecutive control samples")
        peak_indices=[max(range(start,stop),key=lambda i:abs(velocities[i][j]-velocities[i-1][j])) for j in range(count)]
        peaks=[abs(velocities[i][j]-velocities[i-1][j])*hz for j,i in enumerate(peak_indices)]
        bins.append(dict(start_tick=ticks[start],end_tick=ticks[stop-1],values=peaks,peak_ticks=[ticks[i] for i in peak_indices]))
    return dict(kind="peak_abs_measured_acceleration" if control_hz else "peak_abs_measured_velocity_change",
                unit="native_velocity_per_second" if control_hz else "native_velocity_per_control_step",
                channel_count=count,bins=bins,thresholds=None)


def _validated_common_motion(parent, native, receipt, *, project=None):
    """Trust only a hash-bound artifact referenced by this native terminal result."""
    from benchmarks.b1k2026.evaluation.common_motion import SCHEMA as MOTION_SCHEMA
    if not isinstance(receipt,dict) or receipt.get("schema")!=MOTION_SCHEMA:
        raise ValueError("invalid common motion receipt")
    identity=dict(instance_id=native.get("instance_id"),rollout_id=native.get("rollout_id"))
    steps=native.get("steps")
    actual_identity=receipt.get("identity")
    if (not isinstance(actual_identity,dict) or actual_identity!=identity or
            any(type(actual_identity.get(k)) is not type(v) for k,v in identity.items()) or
            type(receipt.get("steps")) is not int or receipt.get("steps")!=steps):
        raise ValueError("common motion terminal identity mismatch")
    relative=receipt.get("relative","")
    if not re.fullmatch(r"diagnostics/common/[0-9a-f]{32}\.jsonl",relative):
        raise ValueError("invalid common motion artifact path")
    # Projected reports discard high-dimensional fields per line. Large full-task
    # traces therefore need not be loaded as a whole or mistaken for no data.
    path=_file(parent,relative,512*1024*1024 if project else MAX_TRACE)
    digest=hashlib.sha256()
    rows=[]
    with path.open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            if not raw.strip():
                continue
            row=json.loads(raw)
            if 0 < len(rows) <= steps:
                if row.get("event")!="step" or type(row.get("tick")) is not int or row["tick"]!=len(rows):
                    raise ValueError("invalid common motion control tick")
                if project:
                    row=project(row)
            rows.append(row)
            if len(rows)>steps+2:
                raise ValueError("extra common motion records")
    if digest.hexdigest()!=receipt.get("sha256"):
        raise ValueError("common motion content mismatch")
    if len(rows)!=steps+2 or rows[0]!=dict(event="start",schema=MOTION_SCHEMA,identity=identity) or rows[-1]!=dict(event="stop",steps=steps):
        raise ValueError("incomplete common motion trace")
    return rows


def _read_common_motion(parent, native, receipt, *, failure_context=None):
    rows=_validated_common_motion(parent,native,receipt)
    steps=native["steps"]
    def finite_vector(v):
        return isinstance(v,list) and bool(v) and all(type(x) in (float,int) and math.isfinite(x) for x in v)
    actions=[];q=[];dq=[];layout=None
    for tick,record in enumerate(rows[1:-1],1):
        a=record.get("action");p=record.get("joint_positions");v=record.get("joint_velocities")
        if record.get("event")!="step" or type(record.get("tick")) is not int or record.get("tick")!=tick or not finite_vector(a):
            raise ValueError("invalid common motion sample")
        if not ((p is None and v is None) or (finite_vector(p) and finite_vector(v) and len(p)==len(v))):
            raise ValueError("invalid common joint sample")
        shape=(len(a),len(p) if p is not None else None)
        if layout is None:layout=shape
        if layout!=shape:raise ValueError("common motion layout changed")
        actions.append(a)
        if p is not None:q.append(p);dq.append(v)
    ticks=list(range(1,steps+1))
    if failure_context is not None:
        # A full-task pose can use only this rollout's verified runtime DOF
        # ordering. Some old traces have commands/positions but no names.
        if q:
            names=(rows[1].get("spatial_truth") or {}).get("joint_names")
            if (isinstance(names,list) and len(names)==layout[1]
                    and all(isinstance(n,str) and n for n in names) and len(set(names))==len(names)):
                failure_context["joint_names"]=names
        from .failure_timeline import from_full_records
        from .episode_query_index import contact_summary_from_records
        failure_context["contact_coverage"] = contact_summary_from_records(rows[1:-1], "full")
        if failure_context.get("collect_flow"):
            failure_context["motion_rows"]=rows[1:-1]
        try:
            failure_context["timeline"]=from_full_records(rows[1:-1],native,failure_context.get("legacy_rows",[]))
        except (ValueError,TypeError,KeyError,AttributeError,OverflowError) as exc:
            failure_context["error"]=str(exc)
    ids=set(round(i*(steps-1)/max(1,min(steps,MAX_POINTS)-1)) for i in range(min(steps,MAX_POINTS)))
    # Keep exact event boundaries and representative evidence ticks in the
    # otherwise display-downsampled curve. Bounded to 300 additional points.
    if failure_context is not None:
        timeline=failure_context.get("timeline") or {}
        anchors=[]
        for e in timeline.get("events",[]):
            if e.get("severity")=="warning":continue
            evidence=e.get("evidence") or {}
            anchors.extend([e.get("start_tick"),e.get("end_tick"),evidence.get("peak_tick"),
                            evidence.get("window_start_tick"),evidence.get("window_end_tick")])
        anchors.extend(m.get("tick") for m in timeline.get("execution_milestones",[]))
        extra=sorted({t-1 for t in anchors if type(t) is int and 1<=t<=steps}-ids)
        if len(extra)>300:
            extra=[extra[round(i*(len(extra)-1)/299)] for i in range(300)]
        ids.update(extra)
    ids=sorted(ids)
    curves=dict(action_control_tick=[ticks[i] for i in ids],applied_physical_action=[actions[i] for i in ids])
    if q:
        curves.update(control_tick=[ticks[i] for i in ids],joint_positions=[q[i] for i in ids],joint_velocities=[dq[i] for i in ids])
    from .recorded_spatial import vector, quaternion, mapping, target_poses
    if ids:
        pose_rows=rows[1:-1]
        native_pose=[mapping(r.get("robot_pose")) for r in pose_rows]
        direct_pose=[mapping(mapping(r.get("spatial_truth")).get("robot_pose")) for r in pose_rows]
        base=[vector(d.get("position"),3) or vector(v.get("position"),3) for d,v in zip(direct_pose,native_pose)]
        quat=[quaternion(d.get("quaternion")) or quaternion(v.get("quaternion")) for d,v in zip(direct_pose,native_pose)]
        if any(v is not None for v in base):curves["recorded_base_world_m"]=[base[i] for i in ids]
        if any(v is not None for v in quat):curves["recorded_base_quaternion_xyzw"]=[quat[i] for i in ids]
        for arm in ("left","right"):
            positions=[vector(mapping(r.get("eef_world_m")).get(arm),3) for r in pose_rows]
            direct=[mapping(mapping(mapping(r.get("spatial_truth")).get("eef_poses")).get(arm)) for r in pose_rows]
            positions=[vector(v.get("position"),3) or positions[i] for i,v in enumerate(direct)]
            orientation=[quaternion(v.get("quaternion")) for v in direct]
            if any(v is not None for v in positions):
                curves[arm+"_eef_world_m"]=[positions[i] for i in ids]
            if any(v is not None for v in orientation):
                curves[arm+"_eef_quaternion_xyzw"]=[orientation[i] for i in ids]
        targets=[target_poses(mapping(r.get("spatial_truth")).get("targets")) for r in pose_rows]
        if any(targets):curves["candidate_targets"]=[targets[i] for i in ids]
        if any(k in curves for k in ("recorded_base_world_m","recorded_base_quaternion_xyzw","left_eef_world_m","right_eef_world_m","left_eef_quaternion_xyzw","right_eef_quaternion_xyzw","candidate_targets")):
            curves["spatial_control_tick"]=[ticks[i] for i in ids]
    return curves,motion_variation(dq,ticks) if dq else None,layout


def _full_tactile_artifact(parent, native, receipt, *, decode=True):
    """Read only the trace bound to this terminal result; never synthesize taxels."""
    from benchmarks.b1k2026.evaluation.full_task_tactile import SCHEMA as TACTILE_SCHEMA, STRIDE, MAX_BYTES
    identity = dict(instance_id=native["instance_id"], rollout_id=native["rollout_id"])
    steps = native["steps"]
    expected = sorted({1, *range(STRIDE, steps + 1, STRIDE), steps})
    if (not isinstance(receipt,dict) or receipt.get("schema") != TACTILE_SCHEMA
            or receipt.get("identity") != identity or receipt.get("steps") != steps
            or receipt.get("stride") != STRIDE or receipt.get("frames") != len(expected)
            or type(receipt.get("available_frames")) is not int
            or not 0 <= receipt["available_frames"] <= len(expected)
            or not re.fullmatch(r"diagnostics/full-tactile/[0-9a-f]{32}\.jsonl",receipt.get("relative",""))
            or not re.fullmatch(r"[0-9a-f]{64}",receipt.get("sha256",""))):
        raise ValueError("invalid full-task tactile receipt")
    path=_file(parent,receipt["relative"],MAX_BYTES)
    raw=path.read_bytes()
    if len(raw)>MAX_BYTES or hashlib.sha256(raw).hexdigest()!=receipt["sha256"]:
        raise ValueError("full-task tactile artifact hash mismatch")
    if not decode:
        return receipt["available_frames"] > 0
    rows=[json.loads(line) for line in raw.decode("utf-8").splitlines()]
    if (len(rows)!=len(expected)+2
            or rows[0]!=dict(event="start",schema=TACTILE_SCHEMA,identity=identity,stride=STRIDE)
            or rows[-1]!=dict(event="stop",steps=steps,frames=len(expected),available_frames=receipt["available_frames"])
            or any(r.get("event")!="sample" or type(r.get("control_tick")) is not int or r["control_tick"]!=tick
                   for tick,r in zip(expected,rows[1:-1]))):
        raise ValueError("full-task tactile tick identity mismatch")
    from .flexitac_diagnostics import recover
    result=recover(rows[1:-1],steps,full_task=True)
    if (result is None or result["summary"]["recorded_samples"]!=len(expected)
            or result["summary"]["available_frames"]!=receipt["available_frames"]):
        raise ValueError("full-task tactile sample coverage mismatch")
    result["sample_stride"]=STRIDE
    return result


def _native_action_hz(extra):
    clock = extra.get("action_clock")
    if not isinstance(clock, dict) or clock.get("source") != "omnigibson_sim_step_dt":
        return None
    sec = clock.get("seconds_per_tick")
    return (1 / sec if type(sec) in (int, float) and .001 <= sec <= 1 else None)


def _full_result_binding(directory,row):
    """Exact full native result relative identity, shared by diagnostics and anchors."""
    key=row.get("key","")
    if not isinstance(key,str) or not key.startswith("native:"):
        raise ValueError("missing native result identity")
    rel=Path(key[len("native:"):])
    if not ((len(rel.parts)==2 and rel.parts[0]=="json") or
            (len(rel.parts)==3 and re.fullmatch(r"env[0-9]+",rel.parts[0]) and rel.parts[1]=="json")) or rel.suffix!=".json":
        raise ValueError("invalid full-task result identity")
    result_path=_file(directory,rel,MAX_MANIFEST)
    native=_json(result_path)
    for k in ("instance_id","rollout_id","steps","success"):
        if type(native.get(k)) is not type(row.get(k)) or native.get(k)!=row.get(k):
            raise ValueError("full-task result identity changed")
    if type(native.get("success")) is not bool or any(type(native.get(k)) is not int or native[k]<0 for k in ("instance_id","rollout_id")):
        raise ValueError("invalid full-task result identity types")
    return result_path,native


def _require_full_validity(result_path,native):
    """Reject invalid/unknown native results, including contradictory validity flags."""
    from benchmarks.b1k2026.evaluation.progress import derive_task40_validity
    workbench=native.get("workbench") or {}
    if not isinstance(workbench,dict):
        raise ValueError("native result validity is unavailable")
    flags=(native.get("valid"),workbench.get("valid"))
    if not any(isinstance(v,bool) for v in flags):
        _file(result_path.parent.parent,"initial-scene-checks.jsonl",MAX_TRACE)
    if (type(native.get("steps")) is not int or native["steps"]<1
            or any(v is False for v in flags)
            or derive_task40_validity(native,result_path.parent.parent) is not True):
        raise ValueError("native result validity is unavailable or disagrees with terminal registry")


def _full_episode(directory, row, *, flow_only=False, include_diagnosis=False, collision_only=False):
    """Resolve official full-task diagnostics from the native result identity.

    Historical condition transitions are observed goal predicates, not inferred
    semantic stages, causal evidence, or a replacement success score.
    Never attach a stage trace or sibling environment's artifacts to a result.
    """
    result_path,native=_full_result_binding(directory,row)
    key=row["key"]
    steps=native.get("steps")
    if type(steps) is not int or steps<1:
        return dict(schema=SCHEMA,available=False,reason="完整任务缺少有效终态控制步")
    extra=native.get("workbench") or {}
    if "action_steps" in extra and (type(extra["action_steps"]) is not int or extra["action_steps"]!=steps):
        raise ValueError("full-task terminal control steps differ")
    summary=dict(control_steps=steps)
    identity=dict(key=key,instance_id=native.get("instance_id"),rollout_id=native.get("rollout_id"),
                  result_sha256=_sha(result_path))
    conditions=extra.get("task_conditions") or []
    def normalize(items):
        if not isinstance(items,list):
            raise ValueError("invalid native condition list")
        out={}
        for c in items:
            i=c["id"]
            if type(i) is not int or i<0 or i in out or not isinstance(c["label"],str):
                raise ValueError("invalid native condition identity")
            if type(c["satisfied"]) is not bool or type(c["ever_satisfied"]) is not bool:
                raise ValueError("invalid native predicate state")
            if c["satisfied"] and not c["ever_satisfied"]:
                raise ValueError("inconsistent native predicate state")
            out[i]=dict(id=i,label=c["label"],satisfied=c["satisfied"],ever_satisfied=c["ever_satisfied"])
        return out
    final=normalize(conditions)
    timeline=extra.get("progress_timeline")
    events=[];legacy_rows=[]
    timeline_status="未记录条件变化时间轴"
    if timeline:
        # The producer names this file using the actual instance and rollout;
        # the result's directory, not the job root or source instance alone,
        # selects the environment. Fail closed for overwritten/resumed logs.
        expected=f"progress/{native.get('instance_id')}_{native.get('rollout_id')}.jsonl"
        if timeline!=expected:
            timeline_status="条件日志身份不一致"
        else:
            parent=result_path.parent.parent
            trace=_file(parent,timeline,MAX_TRACE,optional=True)
            if trace is not None:
                previous=-1
                prior={}
                valid=True
                for line in trace.read_text(encoding="utf-8").splitlines():
                    if not line.strip():continue
                    e=json.loads(line)
                    t=e.get("action_steps")
                    if type(t) is not int or not previous<t<=steps:
                        valid=False;break
                    previous=t
                    legacy_rows.append(e)
                    current=normalize(e.get("task_conditions") or [])
                    if not current:
                        # Unknown observation is not an unsatisfied predicate.
                        continue
                    if set(current)!=set(final) or any(current[i]["label"]!=final[i]["label"] for i in current):
                        valid=False;break
                    if any(prior[i]["ever_satisfied"] and not current[i]["ever_satisfied"] for i in prior):
                        valid=False;break
                    changes=[dict(id=i,satisfied=c["satisfied"],ever_satisfied=c["ever_satisfied"])
                             for i,c in current.items() if not prior or any(c[k]!=prior[i][k] for k in ("satisfied","ever_satisfied"))]
                    if changes:events.append(dict(tick=t,conditions=changes))
                    prior=current
                if valid and prior==final and final and previous==steps:
                    timeline_status="已核对终态的原生条件变化日志"
                    identity["progress_sha256"]=_sha(trace)
                else:
                    events=[];legacy_rows=[]
                    timeline_status="条件日志与终态不一致或缺少可核对记录"
    # Native progress is a diagnostic clue only; do not infer temporal order
    # from BDDL condition ordering or give credit for invalid conditions.
    if flow_only or collision_only:
        from .task40_flow import analyze
        from .task40_collision import project_motion, episode
        motion=[]
        if extra.get("common_motion"):
            try:
                motion=_validated_common_motion(result_path.parent.parent,native,extra["common_motion"],
                    **({"project":project_motion} if collision_only else {}))[1:-1]
                if any(r.get("event")!="step" or type(r.get("tick")) is not int or r["tick"]!=i
                       for i,r in enumerate(motion,1)):
                    raise ValueError("native motion tick identity mismatch")
            except (OSError,ValueError,KeyError,TypeError,AttributeError,OverflowError):
                motion=[]
        flow=analyze(legacy_rows,motion,steps=steps,
                    success=native["success"],legacy_progress=extra.get("legacy_task_progress"),
                    control_hz=_native_action_hz(extra), collision_edges=collision_only)
        if collision_only:
            return episode(steps, flow, motion)
        if extra.get("full_task_tactile"):
            try:
                tactile=_full_tactile_artifact(result_path.parent.parent,native,extra["full_task_tactile"],decode=False)
                flow["evidence"]["tactile"]=tactile
            except (OSError,ValueError,TypeError,AttributeError):
                pass
        if include_diagnosis:
            from .task40_flow import compact_diagnosis
            from .failure_timeline import from_full_records
            try:
                timeline = from_full_records(motion,native,legacy_rows)
                flow["diagnosis"] = compact_diagnosis(timeline)
            except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError):
                flow["diagnosis"] = None
                timeline = None
            from .task40_operations import analyze as operation_analyze
            if motion:
                identity["motion_sha256"] = extra["common_motion"]["sha256"]
            try:
                flow["operation_mvp"] = operation_analyze(motion,steps=steps,flow=flow,timeline=timeline,source=identity)
            except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError):
                flow["operation_mvp"] = None
        return dict(available=True,flow=flow)
    curves={};variation=None
    failure_context={"legacy_rows":legacy_rows,"collect_flow":row.get("task_id")==40}
    notes=["原生任务条件不等同于任务阶段；条件变化不证明错误原因。"]
    if extra.get("common_motion"):
        try:
            curves,variation,layout=_read_common_motion(result_path.parent.parent,native,extra["common_motion"],failure_context=failure_context)
            summary["physical_joint_count"]=layout[1]
            from .episode_query_index import apply_contact_summary
            apply_contact_summary(summary,failure_context["contact_coverage"])
            if failure_context.get("joint_names"):
                summary["joint_mapping"]=[dict(name=name,index=index) for index,name in enumerate(failure_context["joint_names"])]
            # Generic channel indices only: the raw command and measured joint
            # layout are separate unless verified metadata is published.
            summary["physical_action_groups"]={"native":dict(indices=list(range(layout[0])))}
            identity["motion_sha256"]=extra["common_motion"]["sha256"]
        except (ValueError,OSError,KeyError,TypeError,OverflowError) as exc:
            notes.append("动作时序身份未核验："+str(exc))
    else:notes.append("该回合未记录通用动作时序。")
    if row.get("task_id")==40:
        from .task40_flow import analyze
        summary["task40_flow"]=analyze(legacy_rows,failure_context.get("motion_rows",[]),
             steps=steps,success=native["success"],legacy_progress=extra.get("legacy_task_progress"),
                    control_hz=_native_action_hz(extra))
    from .failure_timeline import from_full_records
    failure=failure_context.get("timeline")
    if failure is None and "error" not in failure_context:
        failure=from_full_records([],native,legacy_rows)
    tactile={}
    if extra.get("full_task_tactile"):
        try:
            tactile["flexitac"]=_full_tactile_artifact(result_path.parent.parent,native,extra["full_task_tactile"])
            identity["tactile_sha256"]=extra["full_task_tactile"]["sha256"]
        except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError) as exc:
            tactile["flexitac_error"]=str(exc)[:240]
    elif extra.get("full_task_tactile_error"):
        tactile["flexitac_error"]=str(extra["full_task_tactile_error"])[:240]
    return dict(schema=SCHEMA,available=True,scope="full_task",identity=identity,failure_timeline=failure,**tactile,
                failure_timeline_error=failure_context.get("error"),
                summary=summary,curves=curves,motion_variation=variation,held_events=[],frames=[],presentation=[],video_sync=None,
                task_conditions=list(final.values()),condition_events=events,
                condition_timeline_status=timeline_status,notes=notes)


# Bound cache size; validated raw files remain the canonical source. A cache hit
# requires unchanged native terminal/sidecar metadata and reader version.
from collections import OrderedDict as _FlowOrderedDict
from threading import RLock as _FlowLock
_FLOW_CACHE = _FlowOrderedDict()
_FLOW_LOCK = _FlowLock()


def _flow_stat(path):
    try:
        if path.is_symlink():
            return None
        st = path.stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    except OSError:
        return None


def _flow_file(directory, row):
    key = row.get("key","")
    if not re.fullmatch(r"native:(?:env[0-9]+/)?json/[A-Za-z0-9_.-]+[.]json", key):
        raise ValueError("invalid full-task result identity")
    return _file(directory, key[7:], MAX_MANIFEST)


def _flow_fingerprint(directory,row):
    f = _flow_file(directory,row)
    e = (_json(f).get("workbench") or {})
    parent = f.parent.parent
    probes = [(str(f), _flow_stat(f)), ("initial-scene-checks.jsonl", _flow_stat(parent / "initial-scene-checks.jsonl"))]
    for kind in ("common_motion", "full_task_tactile", "progress_timeline"):
        value = e.get(kind)
        raw = value.get("relative") if isinstance(value,dict) else value
        if isinstance(raw,str) and re.fullmatch(
                r"(?:diagnostics/(?:common|full-tactile)/[a-f0-9]{32}|progress/[0-9]+_[0-9]+)[.]jsonl",raw):
            p = parent / raw
            safe = not any(x.is_symlink() for x in (p,*p.parents) if x != parent and x.is_relative_to(parent))
            probes.append((raw, _flow_stat(p) if safe else None))
    return tuple(probes)


def _flow_cache_key(directory, row, include_diagnosis, stamp):
    from .task40_flow import MATRIX_VERSION
    from .task40_operations import RULE_FINGERPRINT
    shape = tuple(row.get(k) for k in ("key","instance_id","rollout_id","steps","success","valid"))
    return (MATRIX_VERSION, RULE_FINGERPRINT, str(directory), shape, bool(include_diagnosis), stamp)


def _read_cached_flow(directory, row, include_diagnosis):
    stamp = _flow_fingerprint(directory,row)
    key = _flow_cache_key(directory,row,include_diagnosis,stamp)
    with _FLOW_LOCK:
        value = _FLOW_CACHE.get(key)
        if value is not None:
            _FLOW_CACHE.move_to_end(key)
            return value
    value = _full_episode(directory,row,flow_only=True,include_diagnosis=include_diagnosis).get("flow")
    if stamp != _flow_fingerprint(directory,row):
        raise ValueError("episode source changed during read")
    if value is not None:
        with _FLOW_LOCK:
            _FLOW_CACHE[key] = value
            while len(_FLOW_CACHE)>256:
                _FLOW_CACHE.popitem(last=False)
    return value


def read_task40_batch(directory, rows, *, offset=0, limit=20, include_diagnosis=False):
    """Registered B1K2026 full-task rows; one validated pagination contract."""
    from .task40_flow import batch, research_matrix, MATRIX_VERSION
    from .task40_operations import RULE_FINGERPRINT
    if type(offset) is not int or offset<0 or type(limit) is not int or not 1<=limit<=30:
        raise ValueError("invalid Task40 report page")
    if not rows or any(row.get("task_id")!=40 or row.get("unit_id") for row in rows):
        raise ValueError("需要 Task40 完整任务的原生回合")
    keys = [row.get("key") for row in rows]
    if not all(isinstance(k,str) and k for k in keys) or len(set(keys)) != len(keys):
        raise ValueError("原生回合索引重复或缺失")
    anchors = []
    for row in rows:
        try:
            anchors.append(_flow_fingerprint(directory,row))
        except (OSError,ValueError,TypeError,KeyError,AttributeError):
            anchors.append(None)
    revision = hashlib.sha256(json.dumps([MATRIX_VERSION,RULE_FINGERPRINT,keys,anchors,[
        [r.get(k) for k in ("instance_id","rollout_id","steps","success","valid")] for r in rows]],
        ensure_ascii=True,separators=(",",":")).encode()).hexdigest()
    items=[]
    page={r["key"]:r for r in rows[offset:offset+limit]}
    for row in page.values():
        item={k:row.get(k) for k in ("key","episode_index","instance_id","rollout_id","seed","steps","success","valid")}
        if row.get("valid") is False:
            item["reason"]="评估回合无效"
        else:
            try:
                item["flow"]=_read_cached_flow(directory,row,include_diagnosis)
                if not item["flow"]:item["reason"]="缺少可核验的流程记录"
            except (OSError,ValueError,KeyError,TypeError,AttributeError,OverflowError):
                item["reason"]="回合产物缺失或身份校验未通过"
        items.append(item)
    report=batch(items,total=len(rows))
    # Do not blow the per-page I/O budget to populate a job aggregate. A full
    # exact-revision count becomes available when all pages have been read.
    # Earlier pages can always be merged by their common revision.
    page_items={row["key"]:row for row in items}
    exact=[]
    pending=0
    with _FLOW_LOCK:
        for row,stamp in zip(rows,anchors):
            if row["key"] in page_items:
                exact.append(page_items[row["key"]])
            elif row.get("valid") is False or stamp is None:
                exact.append(row)
            else:
                cached=_FLOW_CACHE.get(_flow_cache_key(directory,row,include_diagnosis,stamp))
                if cached is None:
                    pending += 1
                else:
                    exact.append(dict(row,flow=cached))
    aggregate=dict(research_matrix(exact),scope="job",total=len(rows)) if not pending else None
    return dict(report,offset=offset,next_offset=offset+len(items) if offset+len(items)<len(rows) else None,
                revision=revision,research_matrix=research_matrix(items),
                job_research_matrix=aggregate,aggregate_remaining=pending)


def _read_without_r1pro_view(directory,row,*,stage_read=None):
    if not row.get("unit_id") and str(row.get("key","")).startswith("native:"):
        return _full_episode(directory,row)

    stage_read=stage_read if stage_read is not None else _StageRead(directory,row)
    binding=stage_read.binding
    if binding is None:
        return {"schema":SCHEMA,"available":False,"reason":"本回合未采集可验证的诊断数据"}
    trace,stem,identity=binding
    _,manifest=_manifest(trace,stem,identity)
    from benchmarks.b1k2026.evaluation.behavior_diagnostics import analyze_records
    data=analyze_records(stage_read.records,identity["trace_sha256"],control_hz=manifest.get("control_hz") if manifest else None)
    if data["trace_sha256"]!=identity["trace_sha256"] or data["summary"]["control_steps"]!=row.get("steps"):
        raise ValueError("diagnostic trace changed or terminal tick count differs")
    curves=data["curves"]; summary=data["summary"]
    from .episode_query_index import apply_contact_summary, contact_summary_from_records
    apply_contact_summary(summary,contact_summary_from_records(stage_read.records,"stage"))
    state_ticks=curves["control_tick"]; n=len(state_ticks)
    control_steps=summary["control_steps"]
    def display_indices(count):
        return (sorted(set(round(i*(count-1)/min(count-1,MAX_POINTS-1))
                           for i in range(min(count,MAX_POINTS)))) if count>1 else [0])
    indices=display_indices(n)
    # Do not hide brief contact/held events via sampled curve averages:
    # retain exact event ticks separately. Curves are display-only samples.
    held=curves["held"]
    events=[i for i in range(n) if i==0 or held[i]!=held[i-1]]
    sampled={k:_downsample(curves[k],indices) for k in ("control_tick","bag_lift_m","held")}
    # State t follows execution of action t-1. Preserve the distinct time
    # axes instead of assigning state and command samples the same identity.
    for k in ("joint_positions","joint_velocities"):
        sampled[k]=_downsample(curves[k],indices)
    action_ticks=curves.get("action_control_tick")
    actions=curves["applied_physical_action"]
    if not isinstance(action_ticks,list) or len(action_ticks)!=len(actions):
        raise ValueError("action control tick axis differs")
    # Keep the usual command curve samples and the exact commands paired
    # with displayed physical states. The union is bounded by 2*MAX_POINTS.
    # Do not fill missing action ticks or invent a command at reset tick 0.
    pose_ticks=set(sampled["control_tick"])
    action_indices=sorted(set(display_indices(len(actions))) |
                          {i for i,tick in enumerate(action_ticks) if tick in pose_ticks})
    sampled["action_control_tick"]=[action_ticks[i] for i in action_indices]
    sampled["applied_physical_action"]=[actions[i] for i in action_indices]
    # Joint-state ordering and action-channel ordering are not interchangeable.
    # Action-group indices are supplied by the existing native action analyzer.
    # Do not infer joint names, physical limits or a predicted action chunk.
    door=data.get("door_readback",{})
    door_ticks=door.get("control_tick",[])
    if door_ticks:
        door_indices=set(display_indices(len(door_ticks)))
        angles=door["angle_rad"]
        door_indices.update((min(range(len(angles)),key=angles.__getitem__),
                             max(range(len(angles)),key=angles.__getitem__)))
        door_indices=sorted(door_indices)
        sampled["door_control_tick"]=[door_ticks[i] for i in door_indices]
        sampled["door_angle_rad"]=[angles[i] for i in door_indices]
        paired=door["paired_states"]
        if paired:
            pair_indices=set(display_indices(len(paired)))
            pair_indices.update((min(range(len(paired)),key=lambda i:paired[i]["door_angle_rad"]),
                                 max(range(len(paired)),key=lambda i:paired[i]["door_angle_rad"])))
            sampled["door_paired_states"]=[paired[i] for i in sorted(pair_indices)]
    geometry=curves.get("grasp_reference")
    if isinstance(geometry,list) and len(geometry)==n:
        sampled["grasp_distance_m"]=[geometry[i]["distance_m"] if geometry[i] is not None else None for i in indices]
        sampled["grasp_angle_deg"]=[geometry[i]["angle_deg"] if geometry[i] is not None else None for i in indices]
        sampled["grasp_object_frame_error_m"]=[geometry[i]["object_frame_error_m"] if geometry[i] is not None else None for i in indices]
    frames=[{k:f[k] for k in ("id","kind","control_tick","label")}
            for f in (manifest or {}).get("frames",[])]
    if any(f["control_tick"]>control_steps for f in frames):
        raise ValueError("diagnostic frame outside actual terminal control range")
    # No guessed TCP or contact value; additional fields are only provided
    # by a validated publisher with per-episode provenance.
    variation=(motion_variation(curves["joint_velocities"],state_ticks,summary.get("control_hz"))
               if n>1 and all(b-a==1 for a,b in zip(state_ticks,state_ticks[1:])) else None)
    from .failure_timeline import from_stage_records
    failure=None;failure_error=None
    try:
        failure=from_stage_records(stage_read.records,data,row,door_goal_contract=_door_goal_contract(directory,row))
    except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError) as exc:
        failure_error=str(exc)
    stage_read.check_current()
    return dict(schema=SCHEMA,available=True,identity=identity,failure_timeline=failure,
                failure_timeline_error=failure_error,
                motion_variation=variation,
                summary=summary,curves=sampled,held_events=[dict(tick=state_ticks[i],held=held[i]) for i in events],
                frames=frames,presentation=_presentation(manifest,frames,control_steps),video_sync=None,
                notes=data["warnings"]+["显示曲线已按控制步稀疏采样；原始日志保持不变。"])


def image(directory,row,frame_id):
    binding=_terminal(directory,row)
    if binding is None:
        raise ValueError("no bound diagnostic trace")
    trace,stem,identity=binding
    parent,manifest=_manifest(trace,stem,identity)
    frame_id=_safe_name(frame_id)
    frames=[f for f in (manifest or {}).get("frames",[]) if f["id"]==frame_id]
    if len(frames)!=1:
        raise ValueError("unknown diagnostic frame")
    frame=frames[0]
    if frame["control_tick"]>row.get("steps",-1):
        raise ValueError("diagnostic image outside terminal control range")
    path=_file(parent,frame["file"],MAX_PNG)
    body=path.read_bytes()
    if not body.startswith(b"\x89PNG\r\n\x1a\n") or hashlib.sha256(body).hexdigest()!=frame["sha256"]:
        raise ValueError("diagnostic PNG content mismatch")
    return body


def _grouped_registered_job(directory, row, job_id):
    """Load the canonical evaluation job/row before reading native journals."""
    root = Path(directory).resolve(strict=True)
    job = _json(_file(root, "job.json", MAX_MANIFEST))
    if job.get("job_id") != job_id:
        raise ValueError("journal identity mismatch")
    output = job.get("output")
    if not isinstance(output, str) or Path(output).resolve(strict=True) != root:
        raise ValueError("registered evaluation output identity mismatch")
    checkpoint = job.get("checkpoint_sha256")
    if not isinstance(checkpoint, str) or not SHA.fullmatch(checkpoint):
        raise ValueError("registered checkpoint identity unavailable")
    policy = job.get("policy_identity") or {}
    if policy.get("checkpoint_sha256") not in (None,checkpoint):
        raise ValueError("registered policy/checkpoint identity mismatch")
    if row.get("checkpoint_sha256") not in (None, checkpoint):
        raise ValueError("registered checkpoint identity mismatch")

    from .episodes import native_rows
    canonical = []
    if job.get("stage_protocol") == "diagnostic-stage-v1":
        # Read terminal stage results through their frozen plan. Never promote
        # launch units to valid results merely because they were scheduled.
        from benchmarks.b1k2026.evaluation.stage_artifacts import read_stage_artifact
        plan=job.get("stage_plan")
        if not isinstance(plan,dict):
            raise ValueError("registered stage plan is unavailable")
        artifact=read_stage_artifact(root,plan,include_records=True)
        if artifact is None:
            raise ValueError("registered terminal stage results unavailable")
        canonical=native_rows({**job,"stage_records":artifact["records"]})
    else:
        # job.json is a launch receipt, not a terminal episode registry.
        # Workbench seals native_episode_keys and metrics into evaluation.json.
        evaluation = _json(_file(root,"evaluation.json",MAX_MANIFEST))
        if (evaluation.get("schema") != "b1k2026-evaluation-v1"
                or evaluation.get("benchmark") != "b1k2026"
                or evaluation.get("workbench_job_id") != job_id
                or evaluation.get("checkpoint_sha256") != checkpoint
                or evaluation.get("protocol") != "b1k2026_websocket"
                or evaluation.get("protocol") != job.get("protocol")
                or evaluation.get("state") not in ("complete","completed","failed")
                or evaluation.get("stage_protocol") == "diagnostic-stage-v1"):
            raise ValueError("registered terminal evaluation identity mismatch")
        if (evaluation.get("task") is not None and isinstance(job.get("task_id"),str)
                and evaluation["task"] != job["task_id"]):
            raise ValueError("registered terminal evaluation task mismatch")
        keys=evaluation.get("native_episode_keys")
        metrics=evaluation.get("metrics")
        if evaluation.get("native_metrics") is not None:
            other=evaluation["native_metrics"]
            if metrics is not None and metrics!=other:
                raise ValueError("ambiguous terminal evaluation metrics")
            metrics=other
        if (not isinstance(keys,list) or not all(isinstance(k,str) for k in keys)
                or len(set(keys))!=len(keys) or not isinstance(metrics,list)
                or not all(isinstance(m,dict) for m in metrics) or len(keys)!=len(metrics)):
            raise ValueError("registered terminal episode registry unavailable or ambiguous")
        canonical=native_rows({**evaluation,"task_id":evaluation.get("task") or job.get("task_id"),
                               "native_metrics":metrics})
    matches = [item for item in canonical if item.get("key") == row.get("key")]
    if len(matches) != 1:
        raise ValueError("registered episode identity mismatch")
    registered = matches[0]
    if registered.get("valid") is not True:
        raise ValueError("registered episode is not a valid terminal result")
    if not registered.get("unit_id"):
        result_path,native=_full_result_binding(root,registered)
        _require_full_validity(result_path,native)
    for key in ("unit_id", "source_episode_id", "seed", "attempt", "steps", "state_ref", "instance_id", "rollout_id", "valid", "success"):
        if row.get(key) is not None and (type(registered.get(key)) is not type(row.get(key)) or registered.get(key)!=row.get(key)):
            raise ValueError("registered episode row identity mismatch")
    return root, job, registered


def read_grouped_offline(directory, row, *, job_id):
    """Run the grouped offline screen in the Workbench runtime, not MCP."""
    from .grouped_offline_screen import screen_episode
    directory, job, row = _grouped_registered_job(directory, row, job_id)
    failure = read_failure(directory, row)
    if not failure.get("available") or not failure.get("timeline"):
        return dict(available=False, reason=failure.get("reason") or "failure timeline unavailable")
    return dict(available=True, **screen_episode(
        job_id=job_id, episode_key=row["key"], row=row,
        timeline=failure["timeline"], output=directory, job=job))


def _attach_action_mux(data, directory, row):
    """Read only the selected episode's opt-in application artifact."""
    if not data.get("available"):
        return data
    if row.get("unit_id"):
        stem = _safe_name(row["unit_id"])
        attempt = row.get("attempt_index", 1)
        if type(attempt) is not int or not 1 <= attempt <= 1000:
            raise ValueError("invalid Action Mux attempt")
        if attempt > 1:
            stem += f"-retry{attempt:03d}"
        video = Path(row.get("video_ref") or "videos/unused.mp4")
        prefix = Path(video.parts[0]) if len(video.parts) == 3 and re.fullmatch(r"env[0-9]+", video.parts[0]) else Path()
    else:
        key = row.get("key", "")
        if not key.startswith("native:"):
            return data
        result = Path(key[len("native:"):])
        if result.parent.name != "json" or result.is_absolute() or ".." in result.parts:
            raise ValueError("invalid Action Mux native identity")
        prefix = result.parent.parent
        stem = f'{row["instance_id"]}_r{row["rollout_id"]}'
    relative = prefix / "action_mux_applied" / (stem + ".jsonl")
    try:
        path = _file(directory, relative, MAX_TRACE, optional=True)
        if path is None:
            return data
        def records(file):
            with file.open(encoding="utf-8") as stream:
                return [json.loads(line) for line in stream if line.strip()]
        applied = records(path)
        if not applied or any(r.get("event") != "action_mux_applied" for r in applied):
            raise ValueError("empty or invalid Action Mux application artifact")
        from .failure_timeline import action_mux_markers, vec, number
        markers = action_mux_markers(applied, steps=data["summary"]["control_steps"])
        for item in applied:
            if (not vec(item.get("a_vla"), 23) or not vec(item.get("a_final"), 23)
                    or not vec(item.get("measured_q_actual"), 61)
                    or not number(item.get("client_monotonic_ns"))
                    or not vec(item.get("left_gripper_opening"), 2)
                    or not vec(item.get("right_gripper_opening"), 2)):
                raise ValueError("missing measured Action Mux state/action fields")
        status = "client_applied_server_log_unavailable"
        server_path = _file(directory, prefix / "action_mux_server" / (stem + ".jsonl"), MAX_TRACE, optional=True)
        if server_path is not None:
            from benchmarks.b1k2026.evaluation.action_mux_client import align_action_mux_records
            server = [item for item in records(server_path) if "tick" in item]
            joined = align_action_mux_records(server, applied)
            for pair in joined:
                actual, sent = pair["applied"], pair["server"]
                if any(actual.get(key) != sent.get(key) for key in ("source", "a_vla", "a_final", "rule_reason")):
                    raise ValueError("Action Mux server/application payload differs")
                actual["clear_te"] = sent.get("clear_te", False)
                actual["clear_te_status"] = sent.get("clear_te_status", "unconfirmed")
            markers = action_mux_markers(applied, steps=data["summary"]["control_steps"])
            status = "exact_server_client_alignment"
        data["action_mux"] = dict(status=status, records=applied, markers=markers,
                                  applied_sha256=_sha(path),
                                  server_sha256=_sha(server_path) if server_path else None)
        if any(isinstance(item.get("rule_detail"), dict) and "arms" in item["rule_detail"]
               for item in applied):
            curves = dict(control_tick=[item["control_tick"] for item in applied])
            for group in ("left_arm", "right_arm"):
                values = []
                for item in applied:
                    detail = item.get("rule_detail") or {}
                    error = detail.get("arms", {}).get(group, {}).get("max_arm_err_deg")
                    values.append(error if number(error) else None)
                curves[group + "_err_deg"] = values
            data["action_mux"]["arm_tracking_curves"] = curves
        timeline = data.get("failure_timeline")
        if timeline is not None:
            timeline["execution_milestones"] = [*timeline.get("execution_milestones", []), *markers]
            timeline["action_mux"] = dict(status=status, applied_ticks=len(applied))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        data["action_mux_error"] = str(exc)[:300]
    return data


def read(directory,row,*,profile="full"):
    """Keep the complete contract by default; behavior skips optional network evidence."""
    if profile == "grouped_offline":
        return read_grouped_offline(directory, row, job_id=row.get("job_id", ""))
    if profile not in ("behavior","full"):
        raise ValueError("unknown diagnostic profile")
    from .r1pro_control_pose import attach
    from .recorded_spatial import attach_spatial
    stage_read=_StageRead(directory,row) if row.get("unit_id") else None
    terminal=stage_read.terminal if stage_read is not None else _terminal
    data=attach_spatial(attach(_read_without_r1pro_view(directory,row,stage_read=stage_read),row),
                        directory,row,terminal,records=stage_read.records if stage_read is not None else None)
    data = _attach_action_mux(data, directory, row)
    if stage_read is not None and data.get("available"):
        from .flexoelectric_diagnostics import recover
        try:
            tactile=recover(stage_read.records,data["summary"]["control_steps"])
            if tactile is not None: data["flexoelectric"]=tactile
        except (ValueError,TypeError,KeyError,AttributeError,OverflowError) as exc:
            data["flexoelectric_error"]=str(exc)[:300]
    if stage_read is not None and data.get("available"):
        from .flexitac_diagnostics import recover as recover_taxels
        try:
            maps=recover_taxels(stage_read.records,data["summary"]["control_steps"])
            if maps is not None: data["flexitac"]=maps
        except (ValueError,TypeError,KeyError,AttributeError,OverflowError) as exc:
            data["flexitac_error"]=str(exc)[:300]
    if profile=="behavior":
        # Explicitly deferred, not missing or uncollected evidence.
        data["diagnostic_profile"]="behavior"
        if stage_read is not None:stage_read.check_current()
        return data
    from .target_mask_publish import read_target
    from .native_inference_diagnostics import attach as attach_native
    from .l2_evidence import attach as attach_l2
    result=attach_l2(attach_native(read_target(data,directory,row,terminal=terminal),directory,row,terminal))
    if stage_read is not None:stage_read.check_current()
    return result


def _read_stage_failure(directory,row):
    """Validate the native stage trace without importing the plotting/NumPy stack."""
    from .failure_timeline import from_stage_records, vec, number
    stage_read=_StageRead(directory,row)
    binding=stage_read.binding
    if binding is None:
        return dict(available=False,reason="本回合未采集可验证的诊断数据")
    _,_,identity=binding
    records=stage_read.records
    if not records or records[0].get("event")!="unit_start" or records[-1].get("event")!="unit_stop" or records[-1].get("paused") is not False:
        raise ValueError("stage failure trace is not finalized")
    if any(r.get("event")=="backend_error" for r in records):
        raise ValueError("backend error is not a valid model failure")
    restored=[r for r in records if r.get("event")=="restored"]
    steps=[r for r in records if r.get("event")=="step"]
    n=row.get("steps")
    if type(n) is not int or n<1 or len(steps)!=n or [r.get("control_tick") for r in steps]!=list(range(1,n+1)):
        raise ValueError("stage control ticks differ from terminal record")
    if len(restored)!=1 or restored[0].get("control_tick")!=0 or "physical_state" not in restored[0]:
        raise ValueError("missing verified restoration state")
    if not all(vec(r.get("action"),23) for r in steps):
        raise ValueError("invalid native stage action")
    measured=[r for r in steps if "physical_state" in r]
    start=records[0]
    if start.get("quick_video") is True:
        stride=start.get("trace_stride")
        if type(stride) is not int or not 1<=stride<=8:
            raise ValueError("invalid stage sampling stride")
        expected={1}|set(range(stride,n+1,stride))
    else:
        expected=set(range(1,n+1))
    if {r["control_tick"] for r in measured}!=expected:
        raise ValueError("physical sample coverage differs from native protocol")
    for r in [restored[0],*measured]:
        state=r["physical_state"]
        if not isinstance(state,dict) or state.get("frame")!=r["control_tick"]:
            raise ValueError("physical state tick mismatch")
    # Same independent, exact-tick hinge readback rule as behavior_diagnostics.
    door={}
    for r in records:
        if r.get("event")!="door_goal_readback":continue
        t,a=r.get("control_tick"),r.get("angle_rad")
        if type(t) is int and 0<=t<=n and number(a):
            door.setdefault(t,set()).add(float(a))
    angles={t:next(iter(v)) for t,v in sorted(door.items()) if len(v)==1}
    data=dict(summary=dict(control_steps=n),door_readback=dict(control_tick=list(angles),angle_rad=list(angles.values())))
    timeline=from_stage_records(records,data,row,door_goal_contract=_door_goal_contract(directory,row))
    stage_read.check_current()
    return dict(available=True,identity=identity,timeline=timeline)


def _failure_uncached(directory,row):
    """Raw authoritative failure path used on a cache miss or invalidation."""
    if row.get("valid") is False or row.get("termination_reason") in ("invalid","cancelled"):
        return dict(available=False,reason="非有效科研回合")
    if row.get("unit_id"):
        return _read_stage_failure(directory,row)
    data=_read_without_r1pro_view(directory,row)
    if not data.get("available"):
        return dict(available=False,reason=data.get("reason"))
    if data.get("failure_timeline") is None:
        return dict(available=False,identity=data.get("identity"),reason=data.get("failure_timeline_error") or "未生成错误时间线")
    return dict(available=True,identity=data.get("identity"),timeline=data["failure_timeline"])


def read_failure(directory,row):
    """Prefer a verified query sidecar, otherwise preserve the raw fallback."""
    from .episode_query_index import cached_failure, request_lazy_build
    cached=cached_failure(directory,row)
    result = cached if cached is not None else _failure_uncached(directory,row)
    if cached is None and result.get("available"):
        request_lazy_build(directory,row)
    if result.get("available"):
        # Mux files can arrive after the finalized native diagnostic cache.
        # Attach their current validated projection without caching it there.
        timeline = dict(result["timeline"])
        projection = _attach_action_mux(dict(available=True, failure_timeline=timeline,
            summary=dict(control_steps=timeline["control_steps"])), directory, row)
        additions = {key: projection[key] for key in ("action_mux", "action_mux_error") if key in projection}
        if additions:
            result = dict(result, timeline=timeline, **additions)
    return result

# The ordered report is a derived artifact, never an evaluation result rewrite.
# One async worker is shared by the persistent reaper and explicit historical reads.
_REPORT_NAME = "task40_ordered_report.json"
_REPORT_LOCK = _FlowLock()
_REPORT_RUNNING = set()
_REPORT_DONE = _FlowOrderedDict()
_REPORT_RETRY = _FlowOrderedDict()
_REPORT_WATCHED = _FlowOrderedDict()
_REPORT_STOP = False
_REPORT_THREAD = None
_REPORT_CUTOFF = {}


def _report_revision(directory, rows):
    from .task40_flow import ORDERED_REPORT_SCHEMA, MATRIX_VERSION
    anchors = []
    for row in rows:
        try:
            stamp = _flow_fingerprint(directory, row)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            stamp = None
        anchors.append(([row.get(k) for k in ("key", "episode_index", "instance_id", "rollout_id", "seed", "steps", "valid", "success")], stamp))
    return hashlib.sha256(json.dumps([ORDERED_REPORT_SCHEMA, MATRIX_VERSION, _flow_stat(directory / "evaluation.json"), anchors],
            ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def _selected_report_indices(record):
    """Terminal manifest can retain discarded attempts; registry rows use its sealed projection."""
    keys = record.get("native_episode_keys")
    if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
        raise ValueError("invalid native episode keys")
    projection = record.get("episode_projection")
    if projection is None:
        return list(range(len(keys)))
    selected = projection.get("selected") if isinstance(projection, dict) else None
    if (not isinstance(selected, list) or any(type(i) is not int or not 0 <= i < len(keys) for i in selected)
            or selected != sorted(set(selected))):
        raise ValueError("invalid terminal episode projection")
    return selected


def _report_args(directory, rows):
    directory = Path(directory).resolve(strict=True)
    record = _json(_file(directory, "evaluation.json", MAX_MANIFEST))
    if record.get("state") not in ("complete", "completed", "failed", "cancelled", "canceled", "stopped", "exited", "interrupted"):
        raise ValueError("完整任务尚未结束")
    if (record.get("stage_protocol") == "diagnostic-stage-v1" or record.get("task_id") not in
            (None, 40, "make_microwave_popcorn") or not rows or any(r.get("task_id")!=40 or r.get("unit_id") for r in rows)):
        raise ValueError("需要 Task40 完整任务的原生回合")
    keys = [r.get("key") for r in rows]
    if not all(isinstance(k, str) for k in keys) or len(set(keys)) != len(keys):
        raise ValueError("原生回合身份缺失或重复")
    record_keys = record.get("native_episode_keys")
    selected = _selected_report_indices(record)
    if keys != ["native:"+record_keys[i] for i in selected]:
        raise ValueError("报告与终态原生回合身份不一致")
    base = directory / "diagnostics"
    if base.is_symlink() or (base.exists() and not base.is_dir()):
        raise ValueError("非法诊断目录")
    return directory, base / _REPORT_NAME


def _ordered_report_read(path, revision):
    from .task40_flow import ORDERED_REPORT_SCHEMA
    try:
        record = _json(_file(path.parent, path.name, MAX_TRACE))
        if record.get("revision") == revision and record.get("schema") == ORDERED_REPORT_SCHEMA:
            return record
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    return None


def build_ordered_report(directory, rows):
    """Publish once for an unchanged terminal revision; advisory lock is cross-process."""
    import fcntl
    import tempfile
    from .task40_flow import ordered_report
    directory, path = _report_args(directory, rows)
    path.parent.mkdir(exist_ok=True)
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError("非法报告路径")
    lockpath = path.parent / ".task40_ordered_report.lock"
    fd = os.open(lockpath, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        revision = _report_revision(directory, rows)
        cached = _ordered_report_read(path, revision)
        if cached is not None:
            return cached
        items = []
        for row in rows:
            if _REPORT_STOP:
                raise ValueError("报告服务正在停止")
            item = dict(row)
            if row.get("valid") is True:
                try:
                    result_path, native = _full_result_binding(directory, row)
                    _require_full_validity(result_path, native)
                except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
                    item["valid"] = None
                    item["reason"] = "回合有效性或身份无法核验"
                else:
                    try:
                        item["flow"] = _read_cached_flow(directory, row, False)
                    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
                        item["reason"] = "阶段记录缺失或身份校验未通过"
            items.append(item)
        terminal = _json(_file(directory, "evaluation.json", MAX_MANIFEST))
        engineering = terminal.get("engineering_smoke") is True or terminal.get("research_denominator_eligible") is False
        report = dict(ordered_report(items), revision=revision, status="complete",
                      scope="engineering" if engineering else "registered_full_task")
        # Resume/append or source replacement during build must never publish a stale report.
        _report_args(directory, rows)
        if _REPORT_STOP or _report_revision(directory, rows) != revision:
            raise ValueError("完整任务报告来源已变化")
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                             prefix=".ordered-report-", delete=False) as f:
                tmp = Path(f.name)
                json.dump(report, f, ensure_ascii=False, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        return report


def request_ordered_report(directory, rows, *, identity=None, collision_only=False):
    global _REPORT_THREAD
    import threading
    import time
    directory, path = _report_args(directory, rows)
    key = str(directory)
    with _REPORT_LOCK:
        if _REPORT_STOP or _REPORT_RUNNING:
            return False
        if _REPORT_RETRY.get(key, 0) > time.monotonic():
            return False
        _REPORT_RUNNING.add(key)
    def run():
        try:
            # One bounded worker for terminal publication and explicit backfills.
            # An unreadable ordered report must not suppress collision publication.
            try:
                if not collision_only:
                    build_ordered_report(directory, rows)
            finally:
                if identity is not None or collision_only:
                    from .task40_collision_report import build
                    build(directory, rows)
            if identity is not None:
                with _REPORT_LOCK:
                    _REPORT_DONE[key] = identity
                    _REPORT_WATCHED.pop(key, None)
                    while len(_REPORT_DONE) > 1024:
                        _REPORT_DONE.popitem(last=False)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
            with _REPORT_LOCK:
                _REPORT_RETRY[key] = time.monotonic() + 60
                while len(_REPORT_RETRY)>1024:
                    _REPORT_RETRY.popitem(last=False)
        finally:
            with _REPORT_LOCK:
                _REPORT_RUNNING.discard(key)
    with _REPORT_LOCK:
        _REPORT_THREAD = threading.Thread(target=run, name="task40-ordered-report", daemon=True)
        _REPORT_THREAD.start()
    return True


def get_ordered_report(directory, rows):
    """Fast read: no raw trajectory parse. Historical misses request one async build."""
    directory, path = _report_args(directory, rows)
    revision = _report_revision(directory, rows)
    cached = _ordered_report_read(path, revision)
    if cached is not None:
        return cached
    import time
    with _REPORT_LOCK:
        failed = _REPORT_RETRY.get(str(directory), 0) > time.monotonic()
    request_ordered_report(directory, rows)
    return dict(status="unknown" if failed else "pending", revision=revision,
                reason="阶段报告暂不可用；后台有界重试" if failed else "阶段报告尚未生成；后台有界重试")


def _ordered_report_cutoff(root):
    """Keep the deployment epoch across restarts; do not queue old history."""
    import time
    key = str(root)
    with _REPORT_LOCK:
        if key in _REPORT_CUTOFF:
            return _REPORT_CUTOFF[key]
    parent = root / "outputs" / "shared" / "web_launch"
    if not parent.is_dir() or parent.resolve() != parent:
        raise ValueError("缺少正式评估管理目录")
    path = parent / ".task40_ordered_report_cutoff"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(str(time.time_ns() - 180_000_000_000))
            f.flush()
            os.fsync(f.fileno())
    except FileExistsError:
        pass
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "r") as f:
        cutoff = int(f.read(64))
    if not 0 < cutoff <= time.time_ns():
        raise ValueError("阶段报告起始时间无效")
    with _REPORT_LOCK:
        _REPORT_CUTOFF[key] = cutoff
    return cutoff


def observe_ordered_reports(root, jobs):
    """Called by the persistent workbench reaper; only fresh terminal Task40 jobs.

    One worker, no queue flood. Existing historical reports are backfilled only
    on request; the 180-second terminal window also catches a recent restart.
    """
    import time
    from .episodes import native_rows
    root = Path(root).resolve()
    cutoff = _ordered_report_cutoff(root)
    for job in jobs:
        if (job.get("kind") != "b1k2026_websocket" or job.get("task_id") != "make_microwave_popcorn"
                or job.get("stage_protocol") == "diagnostic-stage-v1"):
            continue
        try:
            directory = Path(job["output"]).resolve(strict=True)
            record_path = directory / "evaluation.json"
            if not directory.is_relative_to(root) or record_path.is_symlink():
                continue
            key = str(directory)
            stamp = _flow_stat(record_path)
            if job.get("state") in ("starting", "running", "loading"):
                with _REPORT_LOCK:
                    _REPORT_WATCHED[key] = True
                    while len(_REPORT_WATCHED)>256:
                        _REPORT_WATCHED.popitem(last=False)
                continue
            if job.get("state") not in ("complete", "failed", "cancelled", "stopped") or not stamp:
                continue
            with _REPORT_LOCK:
                if _REPORT_DONE.get(key) == stamp:
                    continue
                if key not in _REPORT_WATCHED and stamp[3] < cutoff:
                    continue
                _REPORT_WATCHED[key] = True
                while len(_REPORT_WATCHED)>256:
                    _REPORT_WATCHED.popitem(last=False)
            if request_ordered_report(directory, native_rows(job), identity=stamp):
                continue
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue


def close_ordered_reports():
    global _REPORT_STOP
    with _REPORT_LOCK:
        _REPORT_STOP = True
        thread = _REPORT_THREAD
    if thread is not None:
        thread.join(timeout=1)
