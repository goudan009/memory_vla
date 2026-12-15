"""Match actual demonstration states by stage, progress, TCP position and velocity.
No model changes; local base axes, not object-frame or global-pose alignment.
"""
import argparse,json,os
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import xml.etree.ElementTree as ET
from task40_stage_motion_space import (StageRegistry, chain, fk_jac, sha, GROUPS,
    INDICES, URDF_SHA, HORIZON, BASE_CAP, radial, stat)

def main():
    p=argparse.ArgumentParser();p.add_argument("--split",choices=["train","validation"],required=True);a=p.parse_args()
    root=Path(os.environ["MEMORY_VLA_INPUT_DIR"]);view=(root/a.split).resolve(strict=True)
    mf=root/"data_manifest.json"; info=json.loads(mf.read_text())["views"][a.split]
    registry=StageRegistry.load(root/"stage_registry.json")
    assert registry.task_id==40 and info["tasks"]==[40] and sha(root/"r1pro.urdf")==URDF_SHA
    def file(rel):
        f=(view/rel).resolve(strict=True)
        if not f.is_relative_to(view) or sha(f)!=info["files"][rel]:raise ValueError("source mismatch "+rel)
        return f
    modality=json.loads(file("meta/modality.json").read_text())
    for n,(lo,hi) in GROUPS.items():assert modality["state"][n]=={"start":lo,"end":hi}
    robot=ET.parse(root/"r1pro.urdf").getroot(); chains={s:chain(robot,s) for s in ("left","right")}
    labels={s.stage_id:s.label for s in registry.stages}
    groups=defaultdict(list); seen=set(); total=0
    for rel in sorted(info["files"]):
        if not rel.startswith("data/") or not rel.endswith(".parquet"):continue
        t=pq.read_table(file(rel),columns=["episode_index","frame_index","observation.state"])
        eid=np.asarray(t["episode_index"]);ticks=np.asarray(t["frame_index"]);x=np.asarray(t["observation.state"].to_pylist(),dtype=float)
        if x.shape!=(len(eid),61) or not np.isfinite(x).all():raise ValueError("invalid raw state")
        for e in np.unique(eid):
            e=int(e);m=eid==e;raw=x[m];n=len(raw)
            assert e not in seen and n==registry.lengths[e] and np.array_equal(ticks[m],np.arange(n))
            seen.add(e);total+=n
            for o in registry.episodes[e]:
                side="left" if "close door" in labels[o.stage_id] else "right"
                c=chains[side]
                for k,f in enumerate(np.arange(.05,1.,.1)):
                    t0=o.start+int(round((o.end-o.start-1)*f));lo=max(t0-2,o.start);hi=min(t0+2,o.end-1)
                    if hi<=lo:continue
                    q=raw[t0,INDICES];pos,J,ids,lim,B=fk_jac(c,q)
                    qdot=(raw[hi,INDICES][ids]-raw[lo,INDICES][ids])*30/(hi-lo)
                    v=J@qdot+B@raw[t0,:3]
                    if np.linalg.norm(v)<.03:continue
                    l,h,cap=lim.T; margin=np.minimum(q[ids]-l,h-q[ids]);vc=np.minimum(cap,np.maximum(margin,0)/HORIZON)
                    def mat(j,w):
                        z=j*w[None,:];return z@z.T
                    groups[o.stage_id,k].append((e,q[ids],pos,v,mat(J,cap),mat(J,vc),mat(J[:,4:],vc[4:]),mat(np.column_stack([B,J]),np.r_[BASE_CAP,vc])))
    assert seen==set(info["episodes"]) and total==info["rows"]
    stages=[]
    for s in registry.stages:
        collected=[]
        for k in range(10):
            rows=groups[s.stage_id,k]
            if len(rows)<2:continue
            p=np.stack([r[2] for r in rows]);v=np.stack([r[3] for r in rows]);speed=np.linalg.norm(v,axis=1)
            for tol in (1,2):
                pd=np.linalg.norm(p[:,None]-p[None,:],axis=2);vd=np.linalg.norm(v[:,None]-v[None,:],axis=2)
                cos=(v@v.T)/(speed[:,None]*speed[None,:])
                # strict: 3 cm TCP, 2 cm/s vector and 15 degrees, <=20% of mean speed
                pt=.03*tol;vt=.02*tol;angle=15*tol
                ok=np.triu((pd<=pt)&(vd<=vt)&(vd<=.2*tol*(speed[:,None]+speed[None,:])/2)&(cos>=np.cos(np.deg2rad(angle))),1)
                ix,iy=np.where(ok)
                order=np.argsort(pd[ix,iy]/pt+vd[ix,iy]/vt);used=set()
                for idx in order:
                    i,j=int(ix[idx]),int(iy[idx]);r,t=rows[i],rows[j]
                    if i in used or j in used or r[0]==t[0]:continue
                    used.update((i,j));d=(r[3]+t[3]);d/=np.linalg.norm(d)
                    # compare same direction and shape; limits approximated by symmetric budget.
                    def rr(m,n):
                        x,y=radial(m,d),radial(n,d)
                        return max(x,y)/min(x,y) if min(x,y)>1e-8 else None
                    diff=np.linalg.norm(r[4]-t[4])/max((np.linalg.norm(r[4])+np.linalg.norm(t[4]))/2,1e-12)
                    collected.append(dict(tol=tol,k=k,e=[r[0],t[0]],q_rms=float(np.rad2deg(np.sqrt(np.mean((r[1]-t[1])**2)))),q_max=float(np.rad2deg(np.max(np.abs(r[1]-t[1])))),p=float(pd[i,j]),v=float(vd[i,j]),speed=float((speed[i]+speed[j])/2),shape=float(diff),torso_ratio=rr(r[5],t[5]),arm_ratio=rr(r[6],t[6]),whole_ratio=rr(r[7],t[7])))
        summary={}
        for tol in (1,2):
            rows=[r for r in collected if r["tol"]==tol]
            def stats(key):return stat([r[key] for r in rows if r[key] is not None])
            summary[str(tol)]={"pairs":len(rows),"unique_episodes":len({e for r in rows for e in r["e"]}),"q_rms":stats("q_rms"),"q_max":stats("q_max"),"position_m":stats("p"),"velocity_diff":stats("v"),"speed":stats("speed"),"shape":stats("shape"),"arm_ratio":stats("arm_ratio"),"torso_ratio":stats("torso_ratio"),"whole_ratio":stats("whole_ratio"),"q_rms_ge_10":sum(r["q_rms"]>=10 for r in rows),"torso_ratio_ge_1_5":sum(r["torso_ratio"] is not None and r["torso_ratio"]>=1.5 for r in rows),"joint_and_capacity":sum(r["q_rms"]>=10 and r["torso_ratio"] is not None and r["torso_ratio"]>=1.5 for r in rows)}
        stages.append(dict(stage=s.label,summary=summary,examples=sorted([r for r in collected if r["tol"]==1],key=lambda r:r["q_rms"],reverse=True)[:3]))
    out=dict(split=a.split,episodes=len(seen),frames=total,stages=stages,limits="local base axes, TCP position and linear velocity only; no orientation, collision, object alignment; repeated episodes across progress bins; thresholds exploratory")
    (Path(os.environ["MEMORY_VLA_RESULT_DIR"])/"matched_velocity.json").write_text(json.dumps(out,allow_nan=False))
    print(json.dumps(dict(episodes=len(seen),frames=total,stages=[dict(stage=s["stage"],strict=s["summary"]["1"]) for s in stages]),ensure_ascii=False),flush=True)
if __name__=="__main__":main()
