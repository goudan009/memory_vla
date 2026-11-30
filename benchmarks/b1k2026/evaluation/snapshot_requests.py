"""Generate exact held-out raw replay requests from an audited registry.

This is an input manifest, not a simulator state or a restoration receipt.
The native adapter must establish state-before-action indexing with actual
replay; never assume old serialized arrays are compatible with the new scene.
"""
import argparse
import json
from pathlib import Path
from benchmarks.b1k2026.stages.registry import StageRegistry


def requests(payload,episode_ids):
    registry=StageRegistry(payload)
    by_id={ep["source_episode_id"]:ep for ep in payload["episodes"]}
    if not episode_ids or len(set(episode_ids))!=len(episode_ids):
        raise ValueError("explicit unique validation episode IDs required")
    result=[]
    for eid in episode_ids:
        ep=by_id.get(eid)
        if not ep or ep.get("split")!="validation":
            raise ValueError(f"not a held-out validation episode: {eid}")
        raw=ep["raw_hdf5"]
        for occurrence in registry.episodes[eid]:
            result.append(dict(source_episode_id=eid,raw_episode_id=ep["raw_episode_id"],
                task_instance_id=ep["task_instance_id"],raw_path=raw["path"],raw_sha256=raw["sha256"],
                raw_group=raw["group"],stage_id=occurrence.stage_id,
                occurrence_id=occurrence.occurrence_id,start_action_index=occurrence.start,
                end_action_index_exclusive=occurrence.end,
                source_action_length=registry.lengths[eid],
                state_frame_convention="unverified_requires_native_replay",
                restore_verified=False))
    return dict(schema_version=1,task_id=registry.task_id,registry_sha256=registry.sha256,
        split="validation",requests=result,execution_verified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry",required=True,type=Path)
    p.add_argument("--episode",required=True,type=int,action="append")
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    payload=requests(json.loads(a.registry.read_text()),a.episode)
    with a.output.open("x",encoding="utf-8") as stream:
        json.dump(payload,stream,ensure_ascii=False,indent=2)


if __name__=="__main__":
    main()
