"""Read-only stage-conditioned R1Pro velocity manipulability audit.
Equal progress anchors, actual measured q, pinned native URDF, no model or simulator.
Symmetric speed ellipsoid, not collision-aware workspace or exact box-constrained LP.
"""
import argparse, hashlib, json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks.b1k2026.stages.registry import StageRegistry
from benchmarks.b1k2026.kinematic_geometry_inputs import urdf_origin, axis_rotation
import xml.etree.ElementTree as ET

GROUPS = {"torso": (53,57), "left_arm": (3,10), "right_arm": (28,35)}
NAMES = [f"torso_joint{i}" for i in range(1,5)] + [f"{s}_arm_joint{i}" for s in ("left","right") for i in range(1,8)]
INDICES = [*range(53,57),*range(3,10),*range(28,35)]
PROGRESS = (0., .25, .5, .75, .9)
HORIZON = .25
BASE_CAP = np.array([.75,.75,1.]) # native nominal command range, not measured achievable velocity
URDF_SHA = "b0d76760cbedfbcbe1ddc280380dd5f497bbca380313bc096d7239a2c50dae61"

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def chain(robot, side):
    incoming={j.find("child").attrib["link"]:j for j in robot.findall("joint")}
    link=side+"_gripper_link"; out=[]
    while link!="base_link":
        j=incoming[link]; link=j.find("parent").attrib["link"]
        kind=j.attrib["type"]; name=j.attrib["name"]
        axis=np.array([float(x) for x in j.find("axis").get("xyz","1 0 0").split()]) if j.find("axis") is not None else np.array([1.,0,0])
        if kind=="fixed":
            out.append((urdf_origin(j.find("origin")),np.zeros(3),None,None,None,None)); continue
        norm=np.linalg.norm(axis)
        if not np.isfinite(norm) or norm<1e-12:raise ValueError("invalid active joint axis "+name)
        axis=axis/norm
        if kind!="revolute" or name not in NAMES:
            raise ValueError("unsupported active TCP joint "+name)
        lim=j.find("limit").attrib
        lo,hi,vel=map(float,(lim["lower"],lim["upper"],lim["velocity"]))
        if not np.isfinite([lo,hi,vel]).all() or not lo<hi or vel<=0:raise ValueError("invalid URDF limit "+name)
        out.append((urdf_origin(j.find("origin")),axis,NAMES.index(name),lo,hi,vel))
    out.reverse()
    ids=[x[2] for x in out if x[2] is not None]
    if ids != list(range(4))+list(range(4 if side=="left" else 11,11 if side=="left" else 18)):
        raise ValueError("unexpected TCP chain "+side)
    return out

def fk_jac(chain,q):
    T=np.eye(4); joints=[]
    for origin,axis,i,lo,hi,vel in chain:
        T=T@origin
        if i is None:continue
        joints.append((T[:3,:3]@axis,T[:3,3].copy(),i,lo,hi,vel))
        T[:3,:3]=T[:3,:3]@axis_rotation(axis,float(q[i]))
    p=T[:3,3]+T[:3,:3]@np.array([0.,0.,-.06])
    J=np.stack([np.cross(a,p-o) for a,o,*_ in joints],axis=1)
    ids=np.array([x[2] for x in joints])
    limits=np.array([x[3:] for x in joints])
    # instantaneous body-frame planar base columns
    B=np.array([[1.,0.,-p[1]],[0.,1.,p[0]],[0.,0.,0.]])
    return p,J,ids,limits,B

def stat(x):
    x=np.asarray(x,dtype=float); x=x[np.isfinite(x)]
    if not len(x):return None
    return dict(n=len(x),q05=float(np.quantile(x,.05)),q50=float(np.median(x)),q95=float(np.quantile(x,.95)))

def radial(M,d):
    ev,U=np.linalg.eigh(M); a=U.T@d; keep=ev>max(ev[-1]*1e-10,1e-14)
    if np.linalg.norm(a[~keep])>1e-6 or not keep.any():return 0.
    return float(1/np.sqrt(np.sum(a[keep]**2/ev[keep])))

def summarize(rows):
    q=np.stack([r["q"] for r in rows]); center=np.median(q,axis=0)
    joint_spread=np.quantile(q,.95,axis=0)-np.quantile(q,.05,axis=0)
    out={"n":len(rows),"joint_q95_q05_deg":dict(zip(NAMES,np.rad2deg(joint_spread).tolist())),
         "joint_rms_from_median_deg":stat(np.rad2deg(np.sqrt(np.mean((q-center)**2,axis=1)))),"sides":{}}
    for side in ("left","right"):
        out["sides"][side]={}
        # Same direction for all episodes at this progress; report coherence and
        # also evaluate each episode's own demonstrated instantaneous direction.
        dirs=[r[side]["d"] for r in rows if r[side]["d"] is not None]
        mean=np.mean(dirs,axis=0) if dirs else np.zeros(3)
        coherence=float(np.linalg.norm(mean))
        common=mean/coherence if coherence>=.5 else None
        for scope in ("arm","torso_arm","whole"):
            mats=np.stack([r[side][scope][0] for r in rows])
            constrained=np.stack([r[side][scope][1] for r in rows])
            ev=np.sqrt(np.maximum(np.linalg.eigvalsh(mats),0.))
            ref=np.median(mats,axis=0)
            diff=np.linalg.norm(mats-ref,axis=(1,2))/max(np.linalg.norm(ref),1e-12)
            own=[radial(m,r[side]["d"]) for m,r in zip(constrained,rows) if r[side]["d"] is not None]
            out["sides"][side][scope]=dict(axis_min=stat(ev[:,0]),axis_mid=stat(ev[:,1]),axis_max=stat(ev[:,2]),
                volume=stat(4*np.pi/3*np.prod(ev,axis=1)),relative_matrix_difference=stat(diff),
                own_direction_limited=stat(own), common_direction_limited=stat([radial(m,common) for m in constrained]) if common is not None else None,
                direction_coherence=coherence,direction_n=len(dirs),
                common_direction=common.tolist() if common is not None else None,
                min_joint_margin_rad=stat([r[side]["margin"] for r in rows]))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--split",choices=["train","validation"],required=True);a=p.parse_args()
    root=Path(os.environ["MEMORY_VLA_INPUT_DIR"]);view=(root/a.split).resolve(strict=True)
    manifest=root/"data_manifest.json"; meta=json.loads(manifest.read_text()); info=meta["views"][a.split]
    if info["tasks"]!=[40]:raise ValueError("Task40 only")
    registry=StageRegistry.load(root/"stage_registry.json")
    if registry.task_id!=40:raise ValueError("registry task mismatch")
    if sha(root/"r1pro.urdf")!=URDF_SHA:raise ValueError("URDF differs from verified FK reference")
    def file(rel):
        f=(view/rel).resolve(strict=True)
        if not f.is_relative_to(view) or sha(f)!=info["files"][rel]:raise ValueError("source mismatch "+rel)
        return f
    modality=json.loads(file("meta/modality.json").read_text())
    for name,(lo,hi) in GROUPS.items():
        if modality["state"][name]!={"start":lo,"end":hi}:raise ValueError("state modality mismatch "+name)
    robot=ET.parse(root/"r1pro.urdf").getroot(); chains={s:chain(robot,s) for s in ("left","right")}
    groups=defaultdict(list); seen=set(); total=0; fd_error=0.
    for rel in sorted(info["files"]):
        if not rel.startswith("data/") or not rel.endswith(".parquet"):continue
        t=pq.read_table(file(rel),columns=["episode_index","frame_index","observation.state"])
        eid=np.asarray(t["episode_index"]); ticks=np.asarray(t["frame_index"]); x=np.asarray(t["observation.state"].to_pylist(),dtype=float)
        if x.shape!=(len(eid),61) or not np.isfinite(x).all():raise ValueError("invalid raw state")
        for e in np.unique(eid):
            e=int(e); mask=eid==e; raw=x[mask]; n=len(raw)
            if e in seen or n!=registry.lengths[e] or not np.array_equal(ticks[mask],np.arange(n)):raise ValueError("episode frame identity mismatch")
            seen.add(e); total+=n
            for o in registry.episodes[e]:
                for k,f in enumerate(PROGRESS):
                    t0=o.start+int(round((o.end-o.start-1)*f));t1=min(t0+8,o.end-1)
                    q=raw[t0,INDICES];row={"q":q}
                    for side,c in chains.items():
                        pos,J,ids,lim,B=fk_jac(c,q)
                        if len(seen)==1:
                            for j,i in enumerate(ids):
                                qp=q.copy();qm=q.copy();qp[i]+=1e-5;qm[i]-=1e-5
                                fd=(fk_jac(c,qp)[0]-fk_jac(c,qm)[0])/2e-5
                                fd_error=max(fd_error,float(np.max(np.abs(fd-J[:,j]))))
                        lo,hi,v=lim.T
                        margin=np.minimum(q[ids]-lo,hi-q[ids])
                        # Conservative symmetric budget; exact one-sided set is larger.
                        vc=np.minimum(v,np.maximum(margin,0)/HORIZON)
                        direction=None
                        if t1>t0:
                            dt=(t1-t0)/30.
                            # instantaneous first-order observed motion direction in the base frame
                            d=J@((raw[t1,INDICES][ids]-q[ids])/dt)+B@np.mean(raw[t0:t1,:3],axis=0)
                            if np.linalg.norm(d)>.01:direction=d/np.linalg.norm(d)
                        def matrix(j,weights):
                            a=j*weights[None,:];return a@a.T
                        row[side]={"d":direction,"margin":float(margin.min()),
                          "arm":(matrix(J[:,4:],v[4:]),matrix(J[:,4:],vc[4:])),
                          "torso_arm":(matrix(J,v),matrix(J,vc)),
                          "whole":(matrix(np.column_stack([B,J]),np.r_[BASE_CAP,v]),matrix(np.column_stack([B,J]),np.r_[BASE_CAP,vc]))}
                    groups[(o.stage_id,k)].append(row)
    if seen!=set(info["episodes"]) or total!=info["rows"] or fd_error>1e-6:raise ValueError("coverage or analytic Jacobian finite difference mismatch")
    stages=[]
    for s in registry.stages:
        stages.append(dict(stage_id=s.stage_id,label=s.label,anchors=[dict(progress=f,**summarize(groups[(s.stage_id,k)])) for k,f in enumerate(PROGRESS) if groups[(s.stage_id,k)]]))
    out=dict(schema="task40-stage-motion-space-v1",split=a.split,episodes=len(seen),frames=total,registry_sha256=registry.sha256,
        manifest_sha256=sha(manifest),urdf_sha256=URDF_SHA,fd_max_error=fd_error,horizon_s=HORIZON,stages=stages,
        limits="URDF joint velocity; base nominal native command caps; symmetric local joint-limit budget; no collisions, dynamics, contact or orientation constraints",
        direction="first-order realized q difference plus mean raw body base velocity over up to 8 frames; common direction only if coherence >=0.5",
        units="axis and directional speed m/s; volume (m/s)^3; matrix relative difference dimensionless")
    (Path(os.environ["MEMORY_VLA_RESULT_DIR"])/"stage_motion_space.json").write_text(json.dumps(out,allow_nan=False))
    compact=[]
    for s in stages:
        z=s["anchors"][2]; side="left" if "close door" in s["label"] else "right"
        m=z["sides"][side]["torso_arm"]; compact.append(dict(stage=s["label"],side=side,n=z["n"],joint_rms=z["joint_rms_from_median_deg"],volume=m["volume"],min_axis=m["axis_min"],matrix_difference=m["relative_matrix_difference"],direction=m["common_direction_limited"],coherence=m["direction_coherence"]))
    print(json.dumps(dict(episodes=len(seen),frames=total,fd_max_error=fd_error,midpoint=compact),ensure_ascii=False),flush=True)

if __name__=="__main__":main()
