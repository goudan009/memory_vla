
"""Recover recorded spatial evidence only from the already bound terminal trace."""
import json
import math
import hashlib

def vector(v,n):
    if not isinstance(v,list) or len(v)!=n or any(type(x) not in (float,int) or not math.isfinite(x) for x in v):
        return None
    return v

def mapping(value):
    return value if isinstance(value,dict) else {}

def quaternion(value):
    q=vector(value,4)
    return q if q is not None and math.isclose(math.sqrt(sum(x*x for x in q)),1.0,abs_tol=1e-3) else None

def target_poses(value):
    """Keep only finite, explicitly recorded positions and valid orientations."""
    out={}
    for key,item in mapping(value).items():
        item=mapping(item)
        pos=vector(item.get("position"),3)
        q=quaternion(item.get("quaternion"))
        if not isinstance(key,str) or len(key)>160 or (pos is None and q is None):continue
        entry=dict(position=pos,quaternion=q)
        for name in ("reference","object_name"):
            if isinstance(item.get(name),str):entry[name]=item[name]
        out[key]=entry
    return out

def target_in_robot_frame(target, base, quat):
    """Use the same xyzw base-frame convention as stage_native.grasp_kinematics."""
    target, base, quat = vector(target,3), vector(base,3), vector(quat,4)
    if target is None or base is None or quat is None:
        return None
    norm=math.sqrt(sum(v*v for v in quat))
    if not math.isclose(norm,1.0,abs_tol=1e-3):
        return None
    x,y,z,w=[v/norm for v in quat]
    rotation=((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)),
              (2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)),
              (2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)))
    delta=[a-b for a,b in zip(target,base)]
    return [sum(rotation[j][i]*delta[j] for j in range(3)) for i in range(3)]

def recover_spatial(trace,identity,ticks,steps,stages=None):
    raw=trace.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=identity["trace_sha256"]:
        raise ValueError("spatial trace hash changed")
    rows=[json.loads(s) for s in raw.splitlines() if s.strip()]
    return _recover_spatial_records(rows,ticks,steps,stages)


def _recover_spatial_records(rows,ticks,steps,stages=None):
    all_records=[r for r in rows if r.get("event") in ("restored","step")]
    if [r.get("control_tick") for r in all_records]!=list(range(steps+1)):
        raise ValueError("spatial trace ticks differ")
    if any("physical_state" in r and r["physical_state"].get("frame")!=r.get("control_tick")
           for r in all_records):
        raise ValueError("spatial state frame differs")
    records=[r for r in all_records if "physical_state" in r]
    measured_ticks=[r["control_tick"] for r in records]
    if (not measured_ticks or measured_ticks[0]!=0
            or len(measured_ticks)!=len(set(measured_ticks))):
        raise ValueError("spatial measured state ticks differ")
    if any(type(t) is not int or not 0<=t<=steps for t in ticks):
        raise ValueError("invalid spatial display tick")
    position={tick:i for i,tick in enumerate(measured_ticks)}
    if any(t not in position for t in ticks):
        raise ValueError("spatial display tick was not measured")
    bag=[vector(r["physical_state"].get("object_poses",{}).get("bag",{}).get("position"),3) for r in records]
    base=[vector(r["physical_state"].get("robot_pose",{}).get("position"),3) for r in records]
    out={"reference":"recorded bag object origin; not a demonstrated grasp pose",
         "ticks":ticks,"arms":{}}
    def valid_quat(record):
        q=vector(record["physical_state"].get("robot_pose",{}).get("quaternion"),4)
        if q is None or not math.isclose(math.sqrt(sum(x*x for x in q)),1.0,abs_tol=1e-3):
            return None
        return q
    quats=[valid_quat(r) for r in records]
    if base[0] is not None and quats[0] is not None:
        out["initial_base_world_m"]=base[0]
        out["initial_base_quaternion_xyzw"]=quats[0]
    if any(v is not None for v in quats):
        out["base_quaternion_xyzw"]=[quats[position[t]] for t in ticks]
    for name,series in (("bag_world_m",bag),("base_world_m",base)):
        if any(v is not None for v in series):
            out[name]=[series[position[t]] for t in ticks]
            if series[0] is not None:
                out[name.replace("world_m","displacement_m")]=[
                    math.dist(series[position[t]],series[0]) if series[position[t]] is not None else None for t in ticks]
    local=[target_in_robot_frame(bag[i],base[i],records[i]["physical_state"].get("robot_pose",{}).get("quaternion"))
           for i in range(len(records))]
    if any(v is not None for v in local):
        out["bag_base_m"]=[local[position[t]] for t in ticks]
        out["target_region"]={"kind":"approximate_bag_origin_neighborhood",
            "radius_m":0.10,"frame":"robot_base_local",
            "note":"Illustrative 10 cm radius around the recorded bag origin (stage proximity event threshold); not object extent or calibrated grasp tolerance."}
    # Object origin only, never imply an exact door handle or button contact.
    from benchmarks.b1k2026.evaluation.task40_predicates import STAGE_IDS
    target_keys=("microwave","microwave","bag","bag","microwave","microwave","microwave","microwave")
    stage_labels=("导航至微波炉","开门","导航至袋子","抓袋","搬运至微波炉","放入","关门","开机")
    bounds=[]
    end=0
    for stage in stages or []:
        count=stage.get("steps")
        stage_id=stage.get("stage_id")
        if type(count) is not int or count<0 or stage_id not in STAGE_IDS:
            bounds=[];break
        if count:
            i=STAGE_IDS.index(stage_id)
            bounds.append((end,end+count,target_keys[i],stage_labels[i]))
        end+=count
    if end==steps and bounds:
        targets=[]
        for t in ticks:
            b=next((v for v in bounds if v[0]<=t<v[1]),bounds[-1] if t==steps else None)
            if b is None:
                targets.append(None);continue
            key,label=b[2:]
            record=records[position[t]]
            obj=record["physical_state"].get("object_poses",{}).get(key,{})
            truth=mapping(mapping(record.get("spatial_truth")).get("stage_target"))
            actual=truth.get("operation_pose") if truth.get("key")==key and truth.get("operation")=="toggle" and label=="开机" else None
            if isinstance(actual,dict) and actual.get("reference")=="simulator_toggle_marker":
                obj=actual
            pos=vector(obj.get("position"),3)
            index=position[t]
            local=target_in_robot_frame(pos,base[index],quats[index])
            targets.append(dict(key=key,stage=label,world_m=pos,base_m=local,
                quaternion_xyzw=quaternion(obj.get("quaternion")),reference=obj.get("reference","object_origin"),
                operation_pose_status="simulator_marker" if obj.get("reference")=="simulator_toggle_marker" else "unregistered"))
        out["stage_targets"]=targets
    for arm in ("left","right"):
        samples=[]
        direct=[mapping(mapping(mapping(r.get("spatial_truth")).get("eef_poses")).get(arm)) for r in records]
        direct_p=[vector(v.get("position"),3) for v in direct]
        direct_q=[quaternion(v.get("quaternion")) for v in direct]
        for i,r in enumerate(records):
            g=mapping(r.get("grasp_kinematics"))
            if g.get("reference")!="bag object origin, not a demonstrated grasp contact target" or g.get("robot_axes")!="base frame: +x forward, +y left, +z up":
                samples.append(None);continue
            a=mapping(mapping(g.get("arms")).get(arm))
            p=vector(a.get("eef_world_m"),3)
            err=vector(a.get("eef_minus_bag_robot_m"),3)
            if p is None or err is None or bag[i] is None:
                samples.append(None);continue
            dist=math.dist(p,bag[i])
            if not math.isclose(math.sqrt(sum(v*v for v in err)),dist,abs_tol=1e-4,rel_tol=1e-4):
                samples.append(None);continue
            samples.append(dict(distance_m=dist,base_error_m=err,eef_world_m=p))
        good=[(i,v) for i,v in enumerate(samples) if v is not None]
        if not good:
            if any(v is not None for v in direct_p):
                out["arms"][arm]=dict(eef_world_m=[direct_p[position[t]] for t in ticks],
                    eef_quaternion_xyzw=[direct_q[position[t]] for t in ticks],
                    valid_samples=sum(v is not None for v in direct_p),total_samples=len(records))
            continue
        nearest=min(good,key=lambda x:x[1]["distance_m"])
        out["arms"][arm]=dict(
            distance_m=[samples[position[t]]["distance_m"] if samples[position[t]] else None for t in ticks],
            base_error_m=[samples[position[t]]["base_error_m"] if samples[position[t]] else None for t in ticks],
            eef_world_m=[direct_p[position[t]] if direct_p[position[t]] is not None
                         else samples[position[t]]["eef_world_m"] if samples[position[t]] else None for t in ticks],
            eef_quaternion_xyzw=[direct_q[position[t]] for t in ticks],
            valid_samples=len(good),total_samples=len(samples),
            nearest_tick=measured_ticks[nearest[0]],min_distance_m=nearest[1]["distance_m"],
            final_distance_m=(samples[-1]["distance_m"] if measured_ticks[-1]==steps and samples[-1] else None))
    targets=[target_poses(mapping(r.get("spatial_truth")).get("targets")) for r in records]
    if any(targets):out["candidate_targets"]=[targets[position[t]] for t in ticks]
    return out

def attach_spatial(data,directory,row,terminal,*,records=None):
    if not data.get("available"):return data
    if data.get("scope")=="full_task":
        c=data.get("curves") or {}
        ticks=c.get("spatial_control_tick") or c.get("control_tick") or []
        if not ticks:return data
        def series(key,convert):
            raw=c.get(key)
            return [convert(v) for v in raw] if isinstance(raw,list) and len(raw)==len(ticks) else [None]*len(ticks)
        base=series("recorded_base_world_m",lambda v:vector(v,3))
        quat=series("recorded_base_quaternion_xyzw",quaternion)
        arms={}
        for arm in ("left","right"):
            pos=series(arm+"_eef_world_m",lambda v:vector(v,3))
            ori=series(arm+"_eef_quaternion_xyzw",quaternion)
            if any(v is not None for v in pos+ori):arms[arm]=dict(eef_world_m=pos,eef_quaternion_xyzw=ori)
        targets=series("candidate_targets",target_poses)
        if any(v is not None for v in base+quat) or arms or any(targets):
            data["recorded_spatial"]=dict(ticks=ticks,base_world_m=base,base_quaternion_xyzw=quat,
                reference="first recorded executed control tick; not pre-action reset",
                arms=arms,candidate_targets=targets)
            if base[0] is not None and quat[0] is not None:
                data["recorded_spatial"].update(initial_base_world_m=base[0],initial_base_quaternion_xyzw=quat[0])
        return data
    try:
        binding=terminal(directory,row)
        if binding is None:return data
        trace,_,identity=binding
        if identity!=data.get("identity"):raise ValueError("episode identity changed")
        args=(data["curves"]["control_tick"],data["summary"]["control_steps"],row.get("stages"))
        data["recorded_spatial"]=(_recover_spatial_records(records,*args) if records is not None
                                  else recover_spatial(trace,identity,*args))
    except (ValueError,TypeError,KeyError,OSError,OverflowError) as exc:
        data["recorded_spatial_error"]=str(exc)
    return data
