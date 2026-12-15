"""Read-only R1Pro 23-control diagnostic view and URDF kinematic model.

Fixed controller configuration: OmniGibson a8247a8 / GR00T ace36d9.
Runtime DOF order and limits were verified in two v109 traces (2026-12-07).
Historical native stage traces use the fixed benchmark topology, not a
per-episode runtime joint metadata receipt. Keep this distinction explicit.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import math
import xml.etree.ElementTree as ET

ASSET = Path("/nvme3/datasets/b1k2026-assets/data/omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf")
BASE = tuple("base_footprint_"+x+"_joint" for x in ("x","y","z","rx","ry","rz"))
TORSO = tuple("torso_joint"+str(i) for i in range(1,5))
ARMS = tuple(side+"_arm_joint"+str(i) for i in range(1,8) for side in ("left","right"))
FINGERS = tuple(side+"_gripper_finger_joint"+str(i) for side in ("left","right") for i in (1,2))
NAMES = BASE+TORSO+ARMS+FINGERS
# Fixed reference limits from the actual runtime joint-map receipt.
TL = [(-1.1345,1.8326),(-2.7925,2.5307),(-1.8326,1.5708),(-3.0543,3.0543)]
AL = [(-4.4506,1.309),None,(-2.3561957,2.3561957),(-2.0943997,.3491),
      (-2.3561957,2.3561957),(-1.0471981,1.0471981),(-1.5708,1.5708)]

def layout(state_names=NAMES):
    if len(state_names)!=len(NAMES) or set(state_names)!=set(NAMES):
        raise ValueError("unsupported R1Pro joint names")
    result=[]
    def append(key,group,label,unit,indices,lo,hi,kind):
        result.append(dict(index=len(result),id=key,group=group,label=label,
             unit=unit,state_indices=indices,lower=lo,upper=hi,kind=kind))
    for i,label in enumerate(("前后速度","横移速度","转向角速度")):
        scale=.75 if i<2 else 1.
        append(("vx","vy","wz")[i],"base",label,"m/s" if i<2 else "rad/s",
               [],-scale,scale,"base_velocity")
    for i,n in enumerate(TORSO):
        append(n,"torso","J"+str(i+1),"°",[state_names.index(n)],
               *[math.degrees(x) for x in TL[i]],"angle")
    for side in ("left","right"):
        group=side+"_arm"
        for i in range(7):
            n=group+"_joint"+str(i+1)
            lim=AL[i] if i!=1 else ((-.1745,3.1416) if side=="left" else (-3.1416,.1745))
            append(n,group,"J"+str(i+1),"°",[state_names.index(n)],
                   *[math.degrees(x) for x in lim],"angle")
        ns=[state_names.index(side+"_gripper_finger_joint"+str(i)) for i in (1,2)]
        append(side+"_gripper",group,"夹爪","mm",ns,0.,50.,"finger_target")
    assert len(result)==23
    return result

INTERLEAVED_NAMES=BASE+TORSO+tuple(side+"_arm_joint"+str(i) for i in range(1,8) for side in ("left","right"))+FINGERS
GROUPED_NAMES=BASE+TORSO+tuple(side+"_arm_joint"+str(i) for side in ("left","right") for i in range(1,8))+FINGERS

def historical_layout(samples):
    """Conservative two-hypothesis audit, never a runtime joint identity.
    Use motion-rich samples to distinguish documented grouped and observed
    alternating layouts. Do not select an arbitrary permutation by error.
    """
    rows=[s for s in samples if isinstance(s.get("q"),list) and len(s["q"])==28
          and isinstance(s.get("action"),list) and len(s["action"])==23]
    if len(rows)<100:return None,None
    rows=rows[::max(1,len(rows)//600)]
    results=[]
    for names in (GROUPED_NAMES,INTERLEAVED_NAMES):
        controls=layout(names)
        channels=[]
        for c in controls:
            if c["kind"]!="angle" or c["group"]=="torso":continue
            a=[min(c["upper"],max(c["lower"],math.degrees(s["action"][c["index"]]))) for s in rows]
            q=[math.degrees(s["q"][c["state_indices"][0]]) for s in rows]
            if max(a)-min(a)<8:continue
            errors=sorted(abs(x-y) for x,y in zip(a,q))
            channels.append(dict(joint=c["id"],group=c["group"],median_error_deg=errors[len(errors)//2],
                q75_error_deg=errors[int(.75*(len(errors)-1))],command_span_deg=max(a)-min(a)))
        if not channels:continue
        results.append(dict(names=names,channels=channels,median=sum(x["median_error_deg"] for x in channels)/len(channels)))
    if len(results)!=2:return None,None
    results.sort(key=lambda x:x["median"])
    best,other=results
    good=[c for c in best["channels"] if c["q75_error_deg"]<=3.]
    audit=dict(candidate_layout="interleaved" if best["names"]==INTERLEAVED_NAMES else "grouped",
        samples=len(rows),mean_channel_median_error_deg=best["median"],alternative_error_deg=other["median"],
        channels=best["channels"],status="unverified")
    if (len(good)>=4 and {c["group"] for c in good}=={"left_arm","right_arm"}
        and len(good)>=.65*len(best["channels"]) and best["median"]<=3.
        and other["median"]>=max(5.,3*best["median"])):
        audit["status"]="candidate_supported"
        return layout(best["names"]),audit
    return None,audit

def _xyz(text, default):
    v=[float(x) for x in (text or default).split()]
    if len(v)!=3 or not all(math.isfinite(x) for x in v):
        raise ValueError("invalid URDF vector")
    return v

@lru_cache(maxsize=2)
def _pose_model(path, mtime_ns, size):
    raw=Path(path).read_bytes()
    root=ET.fromstring(raw)
    joints={j.attrib["name"]:j for j in root.findall("joint")}
    by_child={j.find("child").attrib["link"]:j for j in joints.values()}
    needed=set()
    for name in TORSO+ARMS+FINGERS:
        if name not in joints:
            raise ValueError("URDF missing "+name)
        j=joints[name]
        seen=set()
        while j is not None:
            n=j.attrib["name"]
            if n in seen:raise ValueError("URDF cycle")
            seen.add(n);needed.add(n)
            j=by_child.get(j.find("parent").attrib["link"])
    records=[]
    for n in sorted(needed):
        j=joints[n];kind=j.attrib["type"]
        if kind not in ("fixed","revolute","continuous","prismatic"):
            raise ValueError("unsupported moving joint "+n)
        if kind!="fixed" and n not in NAMES:
            raise ValueError("unmapped moving joint "+n)
        origin=j.find("origin");axis=j.find("axis")
        a=_xyz(axis.get("xyz") if axis is not None else None,"1 0 0")
        if kind!="fixed":
            norm=math.sqrt(sum(v*v for v in a))
            if norm<1e-12:raise ValueError("invalid joint axis")
            a=[v/norm for v in a]
        records.append(dict(name=n,kind=kind,parent=j.find("parent").attrib["link"],
            child=j.find("child").attrib["link"],
            xyz=_xyz(origin.get("xyz") if origin is not None else None,"0 0 0"),
            rpy=_xyz(origin.get("rpy") if origin is not None else None,"0 0 0"),
            axis=a,index=NAMES.index(n) if n in NAMES and n not in BASE else -1))
    roots={j["parent"] for j in records}-{j["child"] for j in records}
    if len(roots)!=1:raise ValueError("unexpected URDF roots")
    known=set(roots);ordered=[]
    while records:
        ready=[j for j in records if j["parent"] in known]
        if not ready:raise ValueError("disconnected URDF")
        for j in ready:
            known.add(j["child"]);ordered.append(j);records.remove(j)
    return dict(root=next(iter(roots)),joints=ordered,sha256=hashlib.sha256(raw).hexdigest(),
                frame="robot_base_local",source="actual R1Pro URDF")

def _matrix(v,n):
    return isinstance(v,list) and bool(v) and all(isinstance(row,list) and len(row)==n
        and all(type(x) in (int,float) and math.isfinite(x) for x in row) for row in v)

def attach(data,row):
    if not data.get("available"):return data
    c=data.get("curves") or {};summary=data.get("summary") or {}
    actions=c.get("applied_physical_action");q=c.get("joint_positions")
    stage=bool(row.get("unit_id"))
    full=data.get("scope")=="full_task" and bool((data.get("identity") or {}).get("motion_sha256"))
    if not (stage or full) or not _matrix(actions,23):return data
    mapping=summary.get("joint_mapping")
    names=[j.get("name") for j in mapping] if isinstance(mapping,list) else None
    exact=bool(names) and len(names)==len(NAMES) and set(names)==set(NAMES)
    audit=(data.get("failure_timeline") or {}).get("joint_mapping_audit") or {}
    candidate=(full and mapping is None and audit.get("status")=="candidate_supported"
               and audit.get("candidate_layout") in ("interleaved","grouped"))
    if mapping is not None and not exact:
        data["r1pro_control_error"]="本回合实际关节名称与固定 R1Pro 拓扑不一致，拒绝套用映射。"
        return data
    if exact:
        names=tuple(names)
    elif candidate:
        names=INTERLEAVED_NAMES if audit["candidate_layout"]=="interleaved" else GROUPED_NAMES
    else:
        names=NAMES
    state_ok=_matrix(q,28) and (exact or stage or candidate)
    provenance="runtime_joint_names" if exact else "historical_layout_candidate" if candidate else "fixed_r1pro_benchmark_topology" if stage else "action_only"
    note=("历史完整任务：关节顺序得到指令/实测一致性支持，未取得运行时名称回执；实测对照和三维姿态均为候选映射，不等同于已确认碰撞。"
          if candidate else "历史阶段回合按固定 R1Pro 拓扑映射，不是逐回合运行时名称回执。" if stage and not exact else "")
    result=dict(controls=layout(names),state_names=list(names) if state_ok else None,
       provenance=provenance,state_available=state_ok,note=note)
    if state_ok:
        try:
            stat=ASSET.stat()
            model=_pose_model(str(ASSET),stat.st_mtime_ns,stat.st_size)
            # Cached model uses canonical indices; remap a fresh copy only.
            result["pose_model"]={**model,"joints":[{**j,"index":names.index(j["name"]) if j["index"]>=0 else -1} for j in model["joints"]]}
        except (OSError,ValueError,KeyError,AttributeError,ET.ParseError) as exc:
            result["pose_error"]="URDF 姿态不可用："+str(exc)
    data["r1pro_control"]=result
    return data
