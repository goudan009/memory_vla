"""Audit actual Task40 joint configurations, train-only fit/calibration.

This is a global configuration-novelty reference, not a phase-conditioned OOD
classifier. Only recorded absolute position modalities are compared, never
base velocities, gripper commands or normalized action targets.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

GROUPS={"torso":(53,57),"left_arm":(3,10),"right_arm":(28,35)}
GROUP_SLICES={"torso":(0,4),"left_arm":(4,11),"right_arm":(11,18)}
NAMES=[f"torso_joint{i}" for i in range(1,5)]+[f"{side}_arm_joint{i}" for side in ("left","right") for i in range(1,8)]
# Physical angular std floor (2.0 deg): matches R1Pro position-tracking noise
# scale (stationary_span=1 deg, candidate tracking error=2.5 deg) and prevents
# near-zero-variance joints (e.g. torso_joint4 demo span 0.12 deg, std 0.03 deg)
# from dominating Mahalanobis precision weights (~1834x inflation).
MIN_JOINT_STD_DEG=2.0
MIN_JOINT_STD_RAD=float(np.deg2rad(MIN_JOINT_STD_DEG))

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["train"],required=True)
    a=p.parse_args()
    root=Path(os.environ["MEMORY_VLA_INPUT_DIR"]).resolve(strict=True)
    manifest=root/"data_manifest.json";meta=json.loads(manifest.read_text())
    view=(root/a.split).resolve(strict=True);info=meta["views"][a.split]
    if info.get("tasks")!=[40]:raise ValueError("Task40-only manifest required")
    def file(rel):
        path=(view/rel).resolve(strict=True)
        if not path.is_relative_to(view) or sha(path)!=info["files"][rel]:
            raise ValueError("manifest file mismatch "+rel)
        return path
    modality=json.loads(file("meta/modality.json").read_text())
    for name,(lo,hi) in GROUPS.items():
        if modality["state"][name]!={"start":lo,"end":hi}:raise ValueError("state modality mismatch "+name)
    names=[k for k in sorted(info["files"]) if k.startswith("data/") and k.endswith(".parquet")]
    episodes=set(info["episodes"])
    calibration=set(sorted(episodes,key=lambda x:hashlib.sha256(f"joint-novelty-v1:{x}".encode()).hexdigest())[:max(1,len(episodes)//5)])
    fit=episodes-calibration
    if len(fit)<2:raise ValueError("too few fit episodes")
    blocks={"fit":[],"calibration":[]};counts={};frames=0
    cols=[i for lo,hi in GROUPS.values() for i in range(lo,hi)]
    for rel in names:
        source=pq.ParquetFile(file(rel));rows=0
        for batch in source.iter_batches(batch_size=2048,columns=["episode_index","frame_index","observation.state"]):
            eid=np.asarray(batch.column(0).to_pylist(),dtype=np.int64)
            tick=np.asarray(batch.column(1).to_pylist(),dtype=np.int64)
            x=np.asarray(batch.column(2).to_pylist(),dtype=np.float64)
            if x.shape!=(len(eid),61) or not np.isfinite(x).all():raise ValueError("invalid state")
            for e,n in zip(*np.unique(eid,return_counts=True)):counts[int(e)]=counts.get(int(e),0)+int(n)
            chosen=x[:,cols]
            # Fixed stride limits temporal redundancy. Fit and calibration use disjoint demos.
            mask=np.isin(eid,list(calibration))
            take=tick%6==0
            blocks["fit"].append(chosen[take&~mask]);blocks["calibration"].append(chosen[take&mask])
            rows+=len(x)
        if rows!=source.metadata.num_rows:raise ValueError("incomplete parquet")
        frames+=rows
    if set(counts)!=episodes or frames!=info["rows"]:raise ValueError("incomplete split coverage")
    x,y=(np.concatenate(blocks[k]) for k in ("fit","calibration"))
    center=np.median(x,axis=0)
    q01,q99=np.quantile(x,[.01,.99],axis=0)
    # Physical angular floor in radian space prevents singular precision weights
    # on almost-fixed joints (Mahalanobis distance is scale-invariant, so a floor
    # on scale alone does not bound precision when covariance is inverted).
    scale=np.maximum(q99-q01,MIN_JOINT_STD_RAD)
    zx=(x-center)/scale;zy=(y-center)/scale
    mean=zx.mean(axis=0);cov=np.cov(zx,rowvar=False)
    floor_z=MIN_JOINT_STD_RAD/scale
    # Shrinkage + physical angular variance floor stabilizes whole-body covariance.
    cov=.9*cov+.1*np.diag(np.diag(cov))+np.diag(floor_z**2)
    precision=np.linalg.inv(cov)
    def scores(z,mat):
        d=z-mean if mat.shape[0]==len(cols) else z
        return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n",d,mat,d),0))
    fit_scores,cal_scores=scores(zx,precision),scores(zy,precision)
    dx,dy=zx-mean,zy-mean
    group_precisions={};group_cal_q99={};group_cal_q95={};group_cal_max={};group_cal_scores={}
    for g,(lo,hi) in GROUP_SLICES.items():
        sub_p=np.linalg.inv(cov[lo:hi,lo:hi])
        group_precisions[g]=sub_p.tolist()
        gs=scores(dy[:,lo:hi],sub_p)
        group_cal_scores[g]=gs
        group_cal_q99[g]=float(np.quantile(gs,.99))
        group_cal_q95[g]=float(np.quantile(gs,.95))
        group_cal_max[g]=float(gs.max())
    global_cal_q99=float(np.quantile(cal_scores,.99))
    # Joint family-wise q99 calibration keeps overall false-alarm rate at 1% on
    # held-out calibration demos across global + per-control-group checks.
    cal_max_ratio=np.maximum.reduce(
        [cal_scores/global_cal_q99]+[group_cal_scores[g]/group_cal_q99[g] for g in GROUP_SLICES]
    )
    joint_scale=float(np.quantile(cal_max_ratio,.99))
    joint_thresholds={"global":global_cal_q99*joint_scale,**{g:group_cal_q99[g]*joint_scale for g in GROUP_SLICES}}
    out=dict(schema="task40-global-configuration-reference-v1",scope="global train demonstration configuration; not stage-conditioned",
        manifest_sha256=sha(manifest),modality_sha256=info["files"]["meta/modality.json"],source_files={k:info["files"][k] for k in names},
        frames=frames,fit_episodes=sorted(fit),calibration_episodes=sorted(calibration),
        fit_samples=len(x),calibration_samples=len(y),stride=6,joint_names=NAMES,
        min_joint_std_deg=MIN_JOINT_STD_DEG,min_joint_std_rad=MIN_JOINT_STD_RAD,
        regularization="0.9*cov + 0.1*diag(cov) + diag((min_joint_std_rad/scale_rad)^2)",
        center_rad=center.tolist(),scale_rad=scale.tolist(),normalized_mean=mean.tolist(),precision=precision.tolist(),
        group_joints={g:NAMES[lo:hi] for g,(lo,hi) in GROUP_SLICES.items()},
        group_precisions=group_precisions,
        q01_rad=q01.tolist(),q99_rad=q99.tolist(),
        calibration_q99=global_cal_q99,calibration_q95=float(np.quantile(cal_scores,.95)),
        fit_q99=float(np.quantile(fit_scores,.99)),calibration_max=float(cal_scores.max()),
        group_calibration_q99=group_cal_q99,group_calibration_q95=group_cal_q95,group_calibration_max=group_cal_max,
        joint_calibration_scale=joint_scale,joint_thresholds=joint_thresholds,
        limitations=["global Gaussian approximation to multimodal demonstrations; candidate diagnostic only",
            "calibrated on disjoint training episodes, not validation or model rollouts",
            "no object-relative geometry or stage reference; cannot infer collision or causal failure"])
    (Path(os.environ["MEMORY_VLA_RESULT_DIR"])/"configuration_reference.json").write_text(json.dumps(out,allow_nan=False))
    print(json.dumps({k:out[k] for k in ("schema","frames","fit_samples","calibration_samples","min_joint_std_deg","calibration_q99","fit_q99","calibration_max","joint_thresholds")}))

if __name__=="__main__":
    main()
