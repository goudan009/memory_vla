"""Compact, verified Task40 pre-grasp pose rows from immutable full-task traces."""
import math
from pathlib import Path
import re

from .episode_diagnostics import _file, _json, _validated_common_motion, MAX_MANIFEST
from .r1pro_control_pose import NAMES


def _vec(value,size):
    return isinstance(value,list) and len(value)==size and all(type(x) in (int,float) and math.isfinite(x) for x in value)


def _pose(record,names):
    sp=record.get("spatial_truth") or {}
    base=sp.get("robot_pose") or record.get("robot_pose") or {}
    q=record.get("joint_positions")
    return dict(base_world_m=base.get("position") if _vec(base.get("position"),3) else None,
                base_quaternion_xyzw=base.get("quaternion") if _vec(base.get("quaternion"),4) else None,
                joints=dict(zip(names,q)) if names and _vec(q,len(names)) else None)


def summarize(rows):
    """Common observable candidate, not inferred intent or exact handle contact.

    The first close command crossing -0.5 near a registered object origin is
    the attempt proxy. Pose is the *preceding* tick, not the accepted command.
    Confirmed grip onset is returned separately and never used as an attempt.
    """
    names=None
    done={"door":None,"bag":None}
    first_held={"door":None,"bag":None}
    coverage=dict(door=0,bag=0)
    old=None
    for row in rows:
        sp=row.get("spatial_truth") or {}
        candidate=sp.get("joint_names")
        if isinstance(candidate,list) and len(candidate)==len(NAMES) and all(isinstance(x,str) for x in candidate) and set(candidate)==set(NAMES):
            if names is None:names=candidate
            elif names!=candidate:raise ValueError("runtime joint mapping changed")
        tt=sp.get("task40_interaction") or {}
        t=row["tick"]
        for phase,flag in (("door","microwave_held_by_arm"),("bag","bag_held_by_arm")):
            arms=[side for side,val in (tt.get(flag) or {}).items() if side in ("left","right") and val is True]
            if arms and first_held[phase] is None and tt.get("inside") is False and (phase=="bag" or tt.get("open") is False):
                before=old if old is not None else row
                first_held[phase]=dict(tick=t,arms=arms,pose_tick=before["tick"],pose=_pose(before,names))
        if old is None:
            old=row;continue
        aa,bb=old.get("action"),row.get("action")
        if not (_vec(aa,23) and _vec(bb,23)):
            old=row;continue
        eefs=sp.get("eef_poses") or {}
        simple=row.get("eef_world_m") or {}
        targets=sp.get("targets") or {}
        for side,i in (("left",14),("right",22)):
            ee=(eefs.get(side) or {}).get("position") or simple.get(side)
            if not _vec(ee,3):
                continue
            for phase,obj,threshold in (("bag","bag",.12),("door","microwave",.25)):
                target=targets.get(obj) or {}
                pos=target.get("position")
                if target.get("reference")!="object_origin" or not _vec(pos,3):
                    continue
                if phase=="door" and (tt.get("open") is not False or tt.get("inside") is not False):
                    continue
                if phase=="bag" and (tt.get("held") is not False or tt.get("inside") is not False):
                    continue
                coverage[phase]+=1
                distance=math.dist(ee,pos)
                if done[phase] is None and aa[i]>-.5>=bb[i] and distance<=threshold:
                    done[phase]=dict(tick=t,pose_tick=old["tick"],arm=side,origin_distance_m=distance,
                        marker="closure_near_registered_object_origin",pose=_pose(old,names))
        old=row
    return dict(attempts=done,first_observed_grip=first_held,eligible_arm_ticks=coverage)


def read(directory,row):
    key=row.get("key","")
    p=Path(key.removeprefix("native:"))
    if (not key.startswith("native:") or p.suffix!=".json" or
            not (len(p.parts)==2 and p.parts[0]=="json" or len(p.parts)==3 and
                 re.fullmatch(r"env[0-9]+",p.parts[0]) and p.parts[1]=="json")):
        raise ValueError("invalid full-task result identity")
    path=_file(directory,p,MAX_MANIFEST)
    native=_json(path)
    if any(type(native.get(k)) is not type(row.get(k)) or native.get(k)!=row.get(k)
           for k in ("instance_id","rollout_id","steps","success")):
        raise ValueError("result identity mismatch")
    rows=_validated_common_motion(path.parent.parent,native,(native.get("workbench") or {}).get("common_motion"))[1:-1]
    if any(r.get("event")!="step" or type(r.get("tick")) is not int or r["tick"]!=i for i,r in enumerate(rows,1)):
        raise ValueError("motion trace tick mismatch")
    return dict(episode_key=key,instance_id=native["instance_id"],**summarize(rows))
