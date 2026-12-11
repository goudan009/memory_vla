"""Build an object-relative grasp reference from existing verified demo reports.

Read-only analysis. No invented grasp point, no simulation, no model training.
Only native, successful TRAIN replays are eligible to fit the reference.
Evaluation traces and validation demos are never used for fitting.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from benchmarks.b1k2026.evaluation.behavior_diagnostics import (
    array, relative_pose, rotation, reference_distances, load_trace, write_report,
)

from benchmarks.b1k2026.data.manifest import digest
from benchmarks.b1k2026.data.control_scope_sources import GRASP as STAGE, registry_rows


def quaternion(matrix):
    """Return a unit xyzw quaternion from a rotation matrix, including pi."""
    r = array(matrix, (3, 3))
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(r), 1):
        raise ValueError("not a proper rotation")
    # Largest component eigenvector of Davenport's symmetric matrix.
    a = r
    k = np.array([
        [a[0,0]-a[1,1]-a[2,2], a[0,1]+a[1,0], a[0,2]+a[2,0], a[2,1]-a[1,2]],
        [a[0,1]+a[1,0], a[1,1]-a[0,0]-a[2,2], a[1,2]+a[2,1], a[0,2]-a[2,0]],
        [a[0,2]+a[2,0], a[1,2]+a[2,1], a[2,2]-a[0,0]-a[1,1], a[1,0]-a[0,1]],
        [a[2,1]-a[1,2], a[0,2]-a[2,0], a[1,0]-a[0,1], np.trace(a)],
    ])
    q = np.linalg.eigh(k)[1][:,-1]
    return (q if q[3] >= 0 else -q).tolist()


def arm_held(state, arm):
    # The audited capture stringifies the IsGraspingState enum. Never infer
    # a particular arm from the any-arm held flag.
    value = state.get("grasp_by_arm", {}).get(arm)
    # Python 3.11 IntEnum.__str__ returns numeric text; earlier versions
    # return the qualified enum name. Pinned post2 values: -1/0/1.
    if value is True or value in ("IsGraspingState.TRUE", "TRUE", "1") or type(value) is int and value == 1:
        return True
    if value is False or value in ("IsGraspingState.FALSE", "FALSE", "-1") or type(value) is int and value == -1:
        return False
    return None


def pose_sample(state, arm, object_key="bag"):
    grasp = state.get("grasp_frames", {}).get(arm)
    if not grasp or not grasp.get("frame_id"):
        raise ValueError("missing measured grasp frame")
    p, r = relative_pose(state["object_poses"][object_key], grasp)
    return {"position": p.tolist(), "quaternion": quaternion(r),
            "frame_id": grasp["frame_id"]}


def extract(report, registry, arm="right", split="train"):
    """One first confirmed hold per distinct demonstration, no frame pooling."""
    source = report["source"]
    episode = source["episode"]
    row = registry[episode]
    if source.get("split") != split or row.get("split") != split:
        raise ValueError("source split mismatch")
    if source.get("raw") != row.get("raw_hdf5"):
        raise ValueError("raw source identity mismatch")
    occ = source["occurrence"]
    matches = [v for v in row["occurrences"] if v.get("stage_id") == STAGE]
    if len(matches) != 1 or occ != matches[0]:
        raise ValueError("grasp occurrence mismatch")
    if report.get("passed") is not True or report.get("restore_verified") is not True:
        raise ValueError("not a verified successful native replay")
    if not np.isclose(report.get("runtime_dt", {}).get("control", 0), 1/30, atol=1e-9, rtol=0):
        raise ValueError("not verified native control rate")
    samples = report["samples"]
    frames = [int(s["frame"]) for s in samples]
    if not frames or any(b != a+1 for a,b in zip(frames,frames[1:])):
        raise ValueError("missing/repeated replay frame")
    if frames[0] != occ["start"]+1 or frames[-1] > occ["end"]:
        raise ValueError("replay does not start at registered stage boundary")
    states = [s["physical_state"] for s in samples]
    values = [arm_held(s,arm) for s in states]
    # Require a witnessed false -> true transition; not an already-held start.
    event = next((i for i in range(1,len(values))
                  if values[i-1] is False and values[i] is True
                  and i+2 < len(values) and all(v is True for v in values[i:i+3])),None)
    if event is None:
        raise ValueError("no confirmed three-tick grasp onset for selected arm")
    pose = pose_sample(states[event],arm)
    pre = pose_sample(states[event-1],arm)
    if pre["frame_id"] != pose["frame_id"]:
        raise ValueError("grasp frame changed across onset")
    return {"episode":episode,"split":split,"frame":frames[event],
            "pre_hold_frame":frames[event-1],"pre_hold_pose":pre,
            **pose}


def trajectory(report, registry, *, arm="right", object_key="bag"):
    """Cache complete available object-relative trajectories, not only hold onset.

    The recorded-state readback and certified native replay are separate
    evidence populations; only native replay enters fit(). A recorded-state
    sample includes the existing playback propagation, not exact raw state.
    """
    source=report["source"]
    episode=source["episode"]
    row=registry[episode]
    if source["split"] not in ("train","validation") or source["split"]!=row["split"]:
        raise ValueError("trajectory source split mismatch")
    if source["raw"]!=row["raw_hdf5"]:
        raise ValueError("trajectory raw identity mismatch")
    occ=source["occurrence"]
    if occ not in row["occurrences"] or occ["stage_id"]!=STAGE:
        raise ValueError("trajectory occurrence mismatch")
    semantics=report.get("semantics","")
    if report.get("passed") is not True or report.get("errors"):
        raise ValueError("incomplete or failed trajectory report")
    if report.get("restore_verified") is True and np.isclose(
            report.get("runtime_dt",{}).get("control",0),1/30,atol=1e-9,rtol=0):
        mode="certified_native"
        first,last=occ["start"]+1,occ["end"]
    elif semantics.startswith("official recorded-state playback;"):
        mode="recorded_state_readback"
        first,last=occ["start"],occ["end"]-1
    else:
        raise ValueError("unrecognized trajectory provenance")
    samples=report["samples"]
    frames=[s["frame"] for s in samples]
    if not frames or frames[0]!=first or frames[-1]>last or any(b!=a+1 for a,b in zip(frames,frames[1:])):
        raise ValueError("unaligned trajectory frames")
    if mode=="recorded_state_readback" and frames[-1]!=last:
        raise ValueError("incomplete recorded-state readback")
    positions=[]; quaternions=[]; frame_ids=[]; held=[]; gaps=[]
    for sample in samples:
        state=sample["physical_state"]
        held.append(arm_held(state,arm))
        grasp=state.get("grasp_frames",{}).get(arm)
        try:
            pose=pose_sample(state,arm,object_key)
        except (ValueError,KeyError,TypeError) as exc:
            positions.append(None);quaternions.append(None);frame_ids.append(None)
            gaps.append(dict(frame=sample["frame"],reason=str(exc)))
        else:
            positions.append(pose["position"]);quaternions.append(pose["quaternion"])
            frame_ids.append(pose["frame_id"])
    if len({v for v in frame_ids if v is not None})>1:
        raise ValueError("mixed measured grasp frame identity")
    return dict(episode=episode,split=source["split"],mode=mode,
        source_semantics=semantics,arm=arm,object_key=object_key,
        occurrence_id=occ["occurrence_id"],start=occ["start"],end_exclusive=occ["end"],
        frames=frames,position_m=positions,quaternion_xyzw=quaternions,
        frame_id=next((v for v in frame_ids if v is not None),None),
        held=held,measured_frames=sum(v is not None for v in positions),
        missing_geometry=gaps)


def fit(samples, position_scale_m, angle_scale_rad, min_demos=5):
    """Explicit scales are diagnostic tolerances, not certified success bounds."""
    if len(samples) < min_demos or min_demos < 2:
        raise ValueError("insufficient independent train demonstrations")
    if any(s["split"] != "train" for s in samples):
        raise ValueError("non-train reference data")
    if len({s["episode"] for s in samples}) != len(samples):
        raise ValueError("duplicate demo")
    if len({s["frame_id"] for s in samples}) != 1:
        raise ValueError("mixed grasp frame definitions")
    if not np.isfinite([position_scale_m,angle_scale_rad]).all() or min(position_scale_m,angle_scale_rad)<=0:
        raise ValueError("positive explicit diagnostic tolerances required")
    return dict(schema="task40-grasp-reference-v1",source="successful_train_demos",
        frame_id=samples[0]["frame_id"],arm="right",
        position_scale_m=float(position_scale_m),angle_scale_rad=float(angle_scale_rad),
        object_from_grasp=[dict(position=s["position"],quaternion=s["quaternion"])
                           for s in samples],
        source_episodes=[s["episode"] for s in samples],
        tolerance_semantics="user-supplied diagnostic tolerance, not grasp-success guarantee")


def calibrate(samples, min_demos=5, quantile=.90):
    """Exploratory leave-one-demo-out tolerances, never fit to evaluation."""
    if len(samples)<min_demos or min_demos<2:
        raise ValueError("insufficient independent train demonstrations")
    p=array([s["position"] for s in samples],(len(samples),3))
    r=np.stack([rotation(s["quaternion"]) for s in samples])
    d=np.linalg.norm(p[:,None,:]-p[None,:,:],axis=-1)
    angle=np.arccos(np.clip((np.einsum("ijk,ljk->il",r,r)-1)/2,-1,1))
    off=~np.eye(len(samples),dtype=bool)
    pd=float(np.median(d[off])); ad=float(np.median(angle[off]))
    if min(pd,ad)<=1e-9:
        raise ValueError("degenerate demo variation: cannot calibrate both scales")
    score=(d/pd)**2+(angle/ad)**2
    np.fill_diagonal(score,np.inf)
    nearest=np.argmin(score,axis=1)
    ii=np.arange(len(samples))
    ps=float(np.quantile(d[ii,nearest],quantile))
    a_s=float(np.quantile(angle[ii,nearest],quantile))
    ref=fit(samples,ps,a_s,min_demos)
    ref.update(tolerance_semantics="exploratory marginal quantiles of paired leave-one-demo-out neighbors; not certified grasp-success bounds",
               calibration_quantile=quantile, calibration_count=len(samples))
    return ref


def describe(samples):
    if not samples:
        return None
    p = array([s["position"] for s in samples],(len(samples),3))
    r=np.stack([rotation(s["quaternion"]) for s in samples])
    angles=np.arccos(np.clip((np.einsum("ijk,ljk->il",r,r)-1)/2,-1,1))
    medoid=int(np.argmin(angles.sum(axis=1)))
    return dict(n=len(samples), rotation_medoid_xyzw=samples[medoid]["quaternion"],
                rotation_deviation_p95_deg=float(np.degrees(np.quantile(angles[medoid],.95))),
                median_m=np.median(p,axis=0).tolist(),
                p05_m=np.quantile(p,.05,axis=0).tolist(),
                p95_m=np.quantile(p,.95,axis=0).tolist(),
                std_m=np.std(p,axis=0).tolist())


def compare(states, reference, actions=None):
    distances=reference_distances(states,reference)
    measured=[(i,v) for i,v in enumerate(distances) if v is not None]
    nearest=min(measured,key=lambda x:(x[1]["distance_m"]/reference["position_scale_m"])**2
                +(np.radians(x[1]["angle_deg"])/reference["angle_scale_rad"])**2,default=None)
    entries=[i for i,v in measured if v["in_reference_region"]]
    held=[arm_held(s,reference["arm"]) for s in states]
    onset=next((i for i in range(1,len(held)) if held[i-1] is False and held[i] is True),None)
    # A closing command is an observable controller event, not physical contact.
    # The verified native R1Pro physical23 trace uses right gripper index 22;
    # only negative crossing from nonnegative is reported, no hold inference.
    close_ticks=[]
    if actions is not None:
        a=array(actions,(len(states)-1,23))[:,22]
        close_ticks=[i+1 for i in range(1,len(a)) if a[i-1]>=0 and a[i]<0]
    return dict(measured_frames=len(measured),total_frames=len(states),
                closing_command_ticks=close_ticks if actions is not None else None,
                at_closing_command=[dict(tick=i,geometry=distances[i]) for i in close_ticks] if actions is not None else None,
                nearest=dict(tick=nearest[0],**nearest[1]) if nearest else None,
                first_region_tick=entries[0] if entries else None,
                entered_region=True if entries else (False if len(measured)==len(states) else None),
                first_confirmed_hold_tick=onset,
                at_hold_onset=distances[onset] if onset is not None else None,
                ever_held=True if True in held else (False if all(v is False for v in held) else None),
                curves=distances)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry",type=Path,required=True)
    p.add_argument("--reports-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--position-scale-m",type=float)
    p.add_argument("--angle-scale-deg",type=float)
    p.add_argument("--min-demos",type=int,default=5)
    p.add_argument("--trace",type=Path,action="append",default=[])
    p.add_argument("--trajectory-output",type=Path,help="optional complete available trajectory cache, separate by evidence mode")
    a=p.parse_args()
    payload=json.loads(a.registry.read_text())
    _,by_split=registry_rows(payload)
    registry={e["source_episode_id"]:e for e in payload["episodes"]}
    eligible={r["episode"]:split for split,rows in by_split.items() for r in rows}
    chosen={}; rejected=[]
    for path in sorted(a.reports_root.rglob("native-*.json")):
        try:
            report=json.loads(path.read_text())
            source=report["source"]
            split=source["split"]
            if split not in ("train","validation"):
                raise ValueError("unknown split")
            sample=extract(report,registry,split=split)
            sample.update(report=str(path),report_sha256=digest(path))
            ep=sample["episode"]
            if ep in chosen:
                raise ValueError("duplicate source episode; earlier eligible report retained")
            chosen[ep]=sample
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
            rejected.append(dict(path=str(path),reason=str(exc)))
    if a.trajectory_output:
        cached={}; cache_rejected=[]
        paths=set(a.reports_root.rglob("native-*.json"))|set(a.reports_root.rglob("train-*.json"))|set(a.reports_root.rglob("source-readback.json"))
        for path in sorted(paths):
            try:
                item=trajectory(json.loads(path.read_text()),registry)
                key=(item["mode"],item["episode"])
                if key in cached:
                    raise ValueError("duplicate episode in evidence mode")
                item.update(report=str(path),report_sha256=digest(path))
                cached[key]=item
            except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
                cache_rejected.append(dict(path=str(path),reason=str(exc)))
        coverage={mode:{split:sum(k[0]==mode and v["split"]==split and v["measured_frames"]>0 for k,v in cached.items()) for split in by_split}
                  for mode in ("certified_native","recorded_state_readback")}
        write_report(a.trajectory_output,dict(schema="task40-object-relative-trajectories-v1",
            registry_sha256=digest(a.registry),eligible_counts={s:len(v) for s,v in by_split.items()},
            coverage=coverage,trajectories=list(cached.values()),rejected=cache_rejected,
            warning="recorded-state playback geometry is not certified native contact truth; do not pool modes"))
    train=[v for v in chosen.values() if v["split"]=="train"]
    val=[v for v in chosen.values() if v["split"]=="validation"]
    ref=None; reason=None
    if a.position_scale_m is not None and a.angle_scale_deg is not None:
        try: ref=fit(train,a.position_scale_m,np.radians(a.angle_scale_deg),a.min_demos)
        except ValueError as exc: reason=str(exc)
    elif a.position_scale_m is None and a.angle_scale_deg is None:
        try: ref=calibrate(train,a.min_demos)
        except ValueError as exc: reason=str(exc)
    else: reason="supply both explicit tolerances or neither"
    validation_distances=[]
    if ref:
        for sample in val:
            if sample["frame_id"]!=ref["frame_id"]:
                validation_distances.append(dict(episode=sample["episode"],error="frame mismatch"));continue
            p=array([v["position"] for v in ref["object_from_grasp"]]);r=np.stack([rotation(v["quaternion"]) for v in ref["object_from_grasp"]])
            d=np.linalg.norm(p-array(sample["position"]),axis=1)
            a=np.arccos(np.clip((np.einsum("ijk,jk->i",r,rotation(sample["quaternion"]))-1)/2,-1,1))
            i=int(np.argmin((d/ref["position_scale_m"])**2+(a/ref["angle_scale_rad"])**2))
            validation_distances.append(dict(episode=sample["episode"],distance_m=float(d[i]),angle_deg=float(np.degrees(a[i])),in_reference_region=bool(d[i]<=ref["position_scale_m"] and a[i]<=ref["angle_scale_rad"])))
    evaluations=[]
    for path in a.trace:
        try:
            identity,states,actions,_=load_trace(path)
            evaluations.append(dict(path=str(path),trace_sha256=digest(path),identity=identity,
                result=compare(states,ref,actions) if ref else None,reason=reason if not ref else None))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            evaluations.append(dict(path=str(path),error=str(exc)))
    write_report(a.output,dict(schema="task40-grasp-reference-audit-v1",
        registry_sha256=digest(a.registry),eligible_counts={s:sum(v==s for v in eligible.values())
            for s in ("train","validation")},observed_counts=dict(train=len(train),validation=len(val)),
        missing_episodes=sorted(set(eligible)-set(chosen)),rejected=rejected,
        train_statistics=describe(train),validation_statistics=describe(val),
        samples=list(chosen.values()),reference=ref,reference_unavailable_reason=reason,
        validation_distances=validation_distances,evaluations=evaluations))


if __name__=="__main__":
    main()
