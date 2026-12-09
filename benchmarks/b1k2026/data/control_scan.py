"""Read-only candidate scan of verified native v3 split and stage registry.

No simulator, no model, no rewriting action labels, no claim of replay validity.
Each complete semantic occurrence is tested; never shorten to a near-contact tail.
Thresholds are conservative exploratory bounds in native units, not safety limits.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile
from collections import Counter, defaultdict
import numpy as np

from .control_scope import ControlScope, PRESETS, PARTS, EXPECTED_ACTION, EXPECTED_STATE
from .manifest import digest, verify_manifest
from benchmarks.b1k2026.stages.registry import StageRegistry

DEFAULTS = dict(base_command=.02, base_qvel=.02, joint_state=.02,
                joint_command_error=.03, gripper_state=.002, gripper_command=.02)
HORIZON = 16

def validate_thresholds(thresholds):
    if set(thresholds) != set(DEFAULTS) or any(
        isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or v <= 0
        for v in thresholds.values()):
        raise ValueError("positive finite native-unit thresholds required")
    return dict(thresholds)

def slice_group(a, mapping, name):
    lo,hi=mapping[name]
    return a[:,lo:hi]

def measure(action,state):
    action=np.asarray(action,dtype=np.float64)
    state=np.asarray(state,dtype=np.float64)
    if (action.ndim!=2 or state.ndim!=2 or action.shape[1]!=23 or state.shape[1]!=61
            or len(action)!=len(state) or not len(action)
            or not np.isfinite(action).all() or not np.isfinite(state).all()):
        raise ValueError("finite physical23/raw61 aligned rows required")
    out={"base":dict(base_command=float(np.abs(action[:,:3]).max()),
                    base_qvel=float(np.abs(state[:,:3]).max()))}
    for part in ("torso","left","right"):
        group=PARTS[part][0]
        q=slice_group(state,EXPECTED_STATE,group)
        cmd=slice_group(action,EXPECTED_ACTION,group)
        # Include both drift relative to the first measured state and command
        # disagreement with that same state; native commands are absolute.
        row=dict(joint_state=float(np.abs(q-q[:1]).max()),
                 joint_command_error=float(np.abs(cmd-q[:1]).max()))
        if part!="torso":
            g=PARTS[part][1]
            gs=slice_group(state,EXPECTED_STATE,g)
            ga=slice_group(action,EXPECTED_ACTION,g)
            row.update(gripper_state=float(np.abs(gs-gs[:1]).max()),
                       gripper_command=float(np.abs(ga-ga[:1]).max()))
        out[part]=row
    return out

def classify(metrics, scope, thresholds):
    return [f"{part}.{metric}" for part in scope.fixed
            for metric,value in metrics[part].items() if value>thresholds[metric]]

def scan(manifest_path, registry_path, thresholds=None):
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    thresholds=validate_thresholds(DEFAULTS if thresholds is None else thresholds)
    manifest_path,registry_path=map(lambda p:Path(p).resolve(strict=True),(manifest_path,registry_path))
    manifest=verify_manifest(manifest_path)
    payload=json.loads(registry_path.read_text())
    registry=StageRegistry(payload)
    by_ep={r["source_episode_id"]:r for r in payload["episodes"]}
    scopes={name:ControlScope.preset(name) for name in PRESETS}
    summary=defaultdict(lambda:dict(occurrences=0,candidates=0,windows=0,
                                     candidate_episodes=set(), rejected=Counter()))
    records=[]
    all_seen=set()
    for split in ("train","validation"):
        view=manifest["views"][split]
        if view["tasks"] != [registry.task_id]:
            raise ValueError("split task differs from registry")
        expected=set(view["episodes"])
        if expected != {eid for eid,ep in by_ep.items() if ep["split"]==split}:
            raise ValueError("registry/source split mismatch")
        seen=set()
        for relative in sorted(view["files"]):
            if not relative.startswith("data/") or not relative.endswith(".parquet"):
                continue
            table=pq.read_table(Path(view["path"])/relative,columns=[
                "episode_index","task_index","frame_index","timestamp","observation.state","action"])
            for eid in sorted(set(table["episode_index"].to_pylist())):
                if eid in seen or eid in all_seen or eid not in expected:
                    raise ValueError("duplicate or unknown physical episode")
                seen.add(eid)
                all_seen.add(eid)
                ep=table.filter(pc.equal(table["episode_index"],eid))
                n=registry.lengths[eid]
                if (len(ep)!=n or ep["frame_index"].to_pylist()!=list(range(n))
                        or set(ep["task_index"].to_pylist())!={registry.task_id}
                        or not np.allclose(ep["timestamp"].to_pylist(),np.arange(n)/30,rtol=0,atol=2e-5)):
                    raise ValueError(f"native frame identity mismatch: {eid}")
                action=np.asarray(ep["action"].to_pylist())
                state=np.asarray(ep["observation.state"].to_pylist())
                for o in registry.episodes[eid]:
                    metrics=measure(action[o.start:o.end],state[o.start:o.end])
                    # Every action of the native 16-step window must be present.
                    windows=max(0,o.end-o.start-HORIZON+1)
                    outcomes={}
                    for name,scope in scopes.items():
                        reasons=classify(metrics,scope,thresholds)
                        if not windows:
                            reasons.append("shorter_than_native_horizon")
                        c=summary[(split,o.stage_id,name)]
                        c["occurrences"]+=1
                        if not reasons:
                            c["candidates"]+=1
                            c["windows"]+=windows
                            c["candidate_episodes"].add(eid)
                        else:
                            c["rejected"].update(reasons)
                        outcomes[name]=dict(candidate=not reasons,reasons=reasons)
                    records.append(dict(split=split,source_episode_id=eid,
                        stage_id=o.stage_id,occurrence_id=o.occurrence_id,
                        start=o.start,end_exclusive=o.end,native_windows=windows,
                        metrics=metrics,scopes=outcomes))
        if seen!=expected:
            raise ValueError("physical episode coverage mismatch")
    if all_seen!=set(registry.episodes):
        raise ValueError("incomplete registry coverage")
    rows=[]
    for (split,stage_id,scope),c in sorted(summary.items()):
        rows.append(dict(split=split,stage_id=stage_id,scope=scope,occurrences=c["occurrences"],
            candidates=c["candidates"],windows=c["windows"],candidate_episodes=len(c["candidate_episodes"]),
            rejected=dict(c["rejected"])))
    return dict(schema="physical23-candidate-scan-v1",task_id=registry.task_id,
        registry_sha256=registry.sha256,manifest_sha256=digest(manifest_path),
        scanner_sha256=digest(__file__),scope_sha256=digest(Path(__file__).with_name("control_scope.py")),
        thresholds=thresholds,threshold_units="native controller/state units; exploratory not certified",
        stage_options=registry.options()["stages"],scopes={k:v.as_dict() for k,v in scopes.items()},
        source_episodes=len(all_seen),native_horizon=HORIZON,
        records=records,summary=rows,execution_verified=False,training_ready=False,
        limitations=["complete annotated occurrences only; no forced cropping or action rewriting",
                     "base state is velocity not global pose; residual drift and reachability require replay",
                     "gripper constancy is not a certified hold command",
                     "no contact or initial target-distance certification; expert replay required"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--registry",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--thresholds-json",default=None)
    args=p.parse_args()
    if args.output.exists():
        p.error("refuse to overwrite an existing report")
    report=scan(args.manifest,args.registry,None if args.thresholds_json is None else json.loads(args.thresholds_json))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile("w",dir=args.output.parent,delete=False,encoding="utf8") as f:
        json.dump(report,f,ensure_ascii=False,allow_nan=False)
        temp=Path(f.name)
    try:
        os.link(temp,args.output)
    finally:
        temp.unlink()
    print(json.dumps({k:v for k,v in report.items() if k!="records"},ensure_ascii=False))

if __name__=="__main__":
    main()
