
"""Recover recorded spatial evidence only from the already bound terminal trace."""
import json
import math
import hashlib

def vector(v,n):
    if not isinstance(v,list) or len(v)!=n or any(type(x) not in (float,int) or not math.isfinite(x) for x in v):
        return None
    return v

def recover_spatial(trace,identity,ticks,steps):
    raw=trace.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=identity["trace_sha256"]:
        raise ValueError("spatial trace hash changed")
    rows=[json.loads(s) for s in raw.splitlines() if s.strip()]
    records=[r for r in rows if r.get("event") in ("restored","step")]
    if [r.get("control_tick") for r in records]!=list(range(steps+1)):
        raise ValueError("spatial trace ticks differ")
    if any(r.get("physical_state",{}).get("frame")!=i for i,r in enumerate(records)):
        raise ValueError("spatial state frame differs")
    if any(type(t) is not int or not 0<=t<=steps for t in ticks):
        raise ValueError("invalid spatial display tick")
    bag=[vector(r["physical_state"].get("object_poses",{}).get("bag",{}).get("position"),3) for r in records]
    base=[vector(r["physical_state"].get("robot_pose",{}).get("position"),3) for r in records]
    out={"reference":"recorded bag object origin; not a demonstrated grasp pose",
         "ticks":ticks,"arms":{}}
    for name,series in (("bag_world_m",bag),("base_world_m",base)):
        if series[0] is not None and any(v is not None for v in series):
            out[name]=[series[t] for t in ticks]
            out[name.replace("world_m","displacement_m")]=[
                math.dist(series[t],series[0]) if series[t] is not None else None for t in ticks]
    for arm in ("left","right"):
        samples=[]
        for i,r in enumerate(records):
            g=r.get("grasp_kinematics") or {}
            if g.get("reference")!="bag object origin, not a demonstrated grasp contact target" or g.get("robot_axes")!="base frame: +x forward, +y left, +z up":
                samples.append(None);continue
            a=(g.get("arms") or {}).get(arm) or {}
            p=vector(a.get("eef_world_m"),3)
            err=vector(a.get("eef_minus_bag_robot_m"),3)
            if p is None or err is None or bag[i] is None:
                samples.append(None);continue
            dist=math.dist(p,bag[i])
            if not math.isclose(math.sqrt(sum(v*v for v in err)),dist,abs_tol=1e-4,rel_tol=1e-4):
                samples.append(None);continue
            samples.append(dict(distance_m=dist,base_error_m=err,eef_world_m=p))
        good=[(i,v) for i,v in enumerate(samples) if v is not None]
        if not good:continue
        nearest=min(good,key=lambda x:x[1]["distance_m"])
        out["arms"][arm]=dict(
            distance_m=[samples[t]["distance_m"] if samples[t] else None for t in ticks],
            base_error_m=[samples[t]["base_error_m"] if samples[t] else None for t in ticks],
            eef_world_m=[samples[t]["eef_world_m"] if samples[t] else None for t in ticks],
            valid_samples=len(good),total_samples=len(samples),
            nearest_tick=nearest[0],min_distance_m=nearest[1]["distance_m"],
            final_distance_m=samples[-1]["distance_m"] if samples[-1] else None)
    return out

def attach_spatial(data,directory,row,terminal):
    if not data.get("available") or data.get("scope")=="full_task":return data
    try:
        binding=terminal(directory,row)
        if binding is None:return data
        trace,_,identity=binding
        if identity!=data.get("identity"):raise ValueError("episode identity changed")
        data["recorded_spatial"]=recover_spatial(trace,identity,data["curves"]["control_tick"],data["summary"]["control_steps"])
    except (ValueError,TypeError,KeyError,OSError,OverflowError) as exc:
        data["recorded_spatial_error"]=str(exc)
    return data
