"""Read-only registry discovery and split-aware preview; never enables jobs."""
import json
import os
from pathlib import Path
from .registry import StageRegistry
from .planning import training_anchors


def _load(project, task, device):
    if type(task) is not int or not 0 <= task < 100 or device not in ("local","a100","a6000"):
        raise ValueError("invalid stage scope")
    root = Path(os.environ.get("B1K2026_STAGE_REGISTRY_ROOT",
                str(Path(project)/"outputs/b1k2026_stage_registry"))).resolve()
    path = root / f"task{task:03d}.json"
    if not path.is_file():
        return root, None
    if not path.resolve().is_relative_to(root) or path.stat().st_size > 64*1024*1024:
        raise ValueError("invalid registry file")
    registry = StageRegistry.load(path)
    if registry.task_id != task:
        raise ValueError("registry task mismatch")
    return root, registry


def registry_options(project, task, device):
    root, registry = _load(project, task, device)
    if registry is None:
        return dict(available=False, task_id=task, device=device, reason="尚无真实阶段索引")
    routes=dict(train=False,eval=False)
    certified=[]
    source_episode=None
    evaluation_blocker=None
    available_stages=[]
    stage_blockers={}
    snapshot_source_episode=None
    if device=="a100":
        try:
            path=root/f"task{task:03d}.a100.sampling.json"
            audit=json.loads(path.read_text())
            if audit.get("provenance")=="target_device_native_cpu_and_raw_action_video_audit":
                preview_from_audit(registry,list(registry.ids),audit,device,1)
                routes["train"]=True
        except (ValueError,OSError,TypeError,KeyError):
            pass
    if device=="local" and task==40:
        try:
            from benchmarks.b1k2026.evaluation.stage_bundle import selected_bundle
            bundle=selected_bundle(project,registry,verify_files=False)
            certified=[row["stage_id"] for row in bundle["certified"].values()]
            source_episode=bundle["bundle"]["source_episode_id"]
        except (ValueError,OSError,TypeError,KeyError):
            pass
        try:
            from benchmarks.b1k2026.evaluation.stage_bundle import selected_capture, validate_capture_entry
            capture=selected_capture(project,registry,verify_files=False)
            for oid,row in capture['available'].items():
                try:
                    validate_capture_entry(row['stage_id'],capture['bundle']['entries'][oid]['truth'])
                    available_stages.append(row['stage_id'])
                except ValueError as error:
                    stage_blockers[row['stage_id']]=str(error)
            snapshot_source_episode=capture['bundle']['source_episode_id']
            # A validated continuous native replay can supply stages absent
            # from a raw playback capture. Check each missing stage separately.
            for stage_id in registry.ids:
                if stage_id in available_stages:
                    continue
                try:
                    selected_capture(project, registry, snapshot_source_episode,
                                     stage_ids=(stage_id,), verify_files=False)
                    available_stages.append(stage_id)
                    stage_blockers.pop(stage_id, None)
                except (ValueError, OSError, TypeError, KeyError) as error:
                    stage_blockers.setdefault(stage_id, str(error))
            routes['eval']=bool(available_stages)
        except (ValueError,OSError,TypeError,KeyError) as error:
            evaluation_blocker=str(error)
    return dict(registry.options(),available=True,device=device,stage_routes=routes,
                evaluation_blocker=evaluation_blocker,
                certified_stage_ids=certified,certified_source_episode_id=source_episode,
                available_stage_ids=available_stages,snapshot_source_episode_id=snapshot_source_episode,
                stage_blockers=stage_blockers,
                expert_replay_required=False,
                stage_capabilities=dict(train=False,eval=False,
                    train_skill_language=False,eval_skill_language=False))


def preview_from_audit(registry, ids, audit, device, stride):
    if type(stride) is not int or stride not in (1,2,4,8):
        raise ValueError("invalid stride")
    if (audit.get("schema_version") != 1 or audit.get("registry_sha256") != registry.sha256
            or audit.get("task_id") != registry.task_id or audit.get("device") != device):
        raise ValueError("sampling audit identity mismatch")
    manifest = audit.get("data_manifest_sha256")
    if not isinstance(manifest,str) or len(manifest)!=64 or any(c not in "0123456789abcdef" for c in manifest):
        raise ValueError("missing manifest digest")
    offsets=audit["action_offsets"]
    if not isinstance(offsets,list) or not offsets or any(type(v) is not int for v in offsets):
        raise ValueError("native action offsets required")
    selection=registry.select(ids)
    splits=audit["splits"]
    if not isinstance(splits,dict) or set(splits)!={"train","validation"}:
        raise ValueError("explicit native split required")
    seen=set()
    result={}
    for name,rows in splits.items():
        if not isinstance(rows,list) or not rows:
            raise ValueError("empty split")
        total=effective=covered=0
        for row in rows:
            eid=row["source_episode_id"]
            if type(eid) is not int or eid in seen or eid not in registry.lengths:
                raise ValueError("duplicate or unknown source episode")
            seen.add(eid)
            if row["length"]!=registry.lengths[eid]:
                raise ValueError("episode length mismatch")
            valid=row["valid_length"]
            count=len(training_anchors(registry,selection,eid,valid_length=valid,
                action_offsets=offsets,stride=stride))
            effective+=count
            total+=len(range(0,valid,stride))
            covered+=int(count>0)
        result[name]=dict(episodes=len(rows),selected_episodes=covered,
                          effective_anchors=effective,native_anchors=total)
    if seen!=set(registry.episodes):
        raise ValueError("split audit must account for all registry episodes")
    return dict(available=True,registry_sha256=registry.sha256,
                data_manifest_sha256=manifest,stage_ids=list(selection.stage_ids),
                observation_stride=stride,splits=result,execution_verified=False)


def sampling_preview(project,task,device,ids,sha,stride):
    root,registry=_load(project,task,device)
    if registry is None or registry.sha256!=sha:
        raise ValueError("stage registry unavailable or changed")
    path=root/f"task{task:03d}.{device}.sampling.json"
    if not path.is_file():
        return dict(available=False,reason="尚无该设备的真实 split / 动作窗口审计")
    if not path.resolve().is_relative_to(root) or path.stat().st_size>64*1024*1024:
        raise ValueError("invalid sampling audit file")
    return preview_from_audit(registry,ids,json.loads(path.read_text()),device,stride)
