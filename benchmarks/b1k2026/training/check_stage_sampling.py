"""Run real native CPU sharding checks, without loading weights or starting jobs.

Use the existing pinned native Python and registered split manifest on the
target training host. Recipe JSON is a native workbench request, not a job.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def verify(registry_path,manifest_path,upstream,recipe_path):
    from benchmarks.b1k2026.stages import StageRegistry,training_anchors
    from benchmarks.b1k2026.data.manifest import verify_manifest,digest
    from benchmarks.b1k2026.contracts import inspect_upstream
    from benchmarks.b1k2026.training.worker import native_config
    inspect_upstream(Path(upstream))
    registry=StageRegistry.load(registry_path)
    manifest=verify_manifest(manifest_path)
    request=json.loads(Path(recipe_path).read_text())
    config,_=native_config(Path("."),dict(upstream=str(upstream),request=request),manifest)
    import numpy as np
    from gr00t.data.embodiment_tags import EmbodimentTag
    from benchmarks.b1k2026.training.sampling import ObservationStrideDataset
    from benchmarks.b1k2026.training.stage_sampling import StageFilteredDataset
    from benchmarks.b1k2026.training.stage_binding import stage_dataset_factory, freeze_stage_binding
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
    tag=EmbodimentTag.NEW_EMBODIMENT
    mods=config.data.modality_configs["new_embodiment"]
    offsets=[int(x) for x in mods["action"].delta_indices]
    if offsets!=list(range(16)):
        raise ValueError("native action offset audit changed")
    report=dict(registry_sha256=registry.sha256,data_manifest_sha256=digest(manifest_path),
        upstream_revision=manifest["upstream_revision"],action_offsets=offsets,splits={})
    def collect(dataset):
        out={}
        for shard,length in zip(dataset.sharded_episodes,dataset.shard_lengths):
            if sum(len(a) for _,a in shard)!=int(length):
                raise ValueError("native shard length mismatch")
            for ordinal,anchors in shard:
                eid=int(dataset.episode_loader.episodes_metadata[ordinal]["episode_index"])
                out.setdefault(eid,[]).extend(int(x) for x in anchors)
        return {eid:sorted(a) for eid,a in out.items()}
    for split,view in manifest["views"].items():
        if view["tasks"]!=[registry.task_id]:
            raise ValueError("wrong native task")
        kwargs=dict(dataset_path=view["path"],embodiment_tag=tag,modality_configs=mods,
            video_backend=config.data.video_backend,shard_size=config.data.shard_size,
            episode_sampling_rate=config.data.episode_sampling_rate,seed=config.data.seed,
            allow_padding=config.data.allow_padding,decode_only_used_frames=config.data.decode_only_used_frames)
        native=ObservationStrideDataset(**kwargs)
        # Compare order and RNG, not only the sorted coverage. Full selection
        # must bypass filtering, including every native random draw.
        full_request=dict(request,stage_selection=dict(stage_ids=list(registry.ids),
            execution="continuous",language="task",registry_sha256=registry.sha256))
        full_factory=stage_dataset_factory(full_request,manifest,digest(manifest_path),
            binding=freeze_stage_binding(full_request,json.loads(Path(registry_path).read_text()),
                                         manifest,digest(manifest_path)))
        full=full_factory(**kwargs)
        original=ShardedSingleStepDataset(**kwargs)
        def same_shards(left,right):
            return (np.array_equal(left.shard_lengths,right.shard_lengths)
                and len(left.sharded_episodes)==len(right.sharded_episodes)
                and all(len(a)==len(b) and all(eid==other and np.array_equal(x,y)
                    for (eid,x),(other,y) in zip(a,b))
                    for a,b in zip(left.sharded_episodes,right.sharded_episodes))
                and left.rng.bit_generator.state==right.rng.bit_generator.state)
        if not same_shards(native,original) or not same_shards(full,original):
            raise ValueError("full-task native order/shard/RNG bypass changed")
        rows=native.sampling_summary()["episodes"]
        by_id={r["source_episode_id"]:r for r in rows}
        if set(by_id)!=set(view["episodes"]):
            raise ValueError("native source IDs changed")
        for eid,row in by_id.items():
            if registry.lengths.get(eid)!=row["raw_frames"]:
                raise ValueError("native source episode length changed")
        cases=[]
        picks=[[s] for s in registry.ids]+[list(registry.ids[2:5]),list(registry.ids[::2])]
        for stride in (1,2,4,8):
            native=ObservationStrideDataset(**kwargs,observation_stride=stride)
            expected_native={eid:list(range(0,row["valid_length"],stride)) for eid,row in by_id.items()}
            if collect(native)!={k:v for k,v in expected_native.items() if v}:
                raise ValueError("native full domain changed")
            for ids in picks:
                selection=registry.select(ids)
                filtered=StageFilteredDataset(**kwargs,observation_stride=stride,
                    stage_registry=registry,stage_selection=selection)
                expected={eid:list(training_anchors(registry,selection,eid,
                    valid_length=row["valid_length"],action_offsets=offsets,stride=stride))
                    for eid,row in by_id.items()}
                if collect(filtered)!={k:v for k,v in expected.items() if v}:
                    raise ValueError("native filtered domain/sharding mismatch")
                summary=filtered.sampling_summary()
                if summary["effective_anchors"]!=sum(map(len,expected.values())):
                    raise ValueError("filtered window count mismatch")
                cases.append(dict(stage_ids=ids,stride=stride,effective_anchors=summary["effective_anchors"],
                    shard_count=summary["shard_count"],anchor_sha256=summary["stage_anchor_sha256"]))
        report["splits"][split]=dict(episodes=len(rows),cases=cases,
            full_task_order_shards_rng_exact=True)
    if set(manifest["views"]["train"]["episodes"])&set(manifest["views"]["validation"]["episodes"]):
        raise ValueError("native split overlap")
    report["source_sha256"]={p:digest(Path(__file__).resolve().parents[3]/p) for p in (
        "benchmarks/b1k2026/training/stage_sampling.py","benchmarks/b1k2026/stages/planning.py",
        "benchmarks/b1k2026/stages/registry.py","benchmarks/b1k2026/training/sampling.py")}
    report["cpu_native_sharding_verified"]=True
    report["execution_verified"]=False
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("registry","manifest","upstream","recipe","output"):
        p.add_argument("--"+name,required=True)
    a=p.parse_args()
    output=Path(a.output)
    if output.exists():
        raise ValueError("use a new report path; do not overwrite evidence")
    report=verify(a.registry,a.manifest,a.upstream,a.recipe)
    with output.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2)
    print(json.dumps(dict(output=str(output),cpu_native_sharding_verified=True,
                          execution_verified=False)))


if __name__=="__main__":
    main()
