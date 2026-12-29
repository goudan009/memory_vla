"""Fixed held-out N1.7 validation, executed by the shared Benchmark worker.

No optimizer, training iterator, statistics fitting or checkpoint writes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

PROTOCOL = 'n17-heldout-five-anchors-v1'
SEED = 42


FIXED_MODE = 'fixed_heldout'
FIXED_TRAIN_EPISODES = list(range(8000, 8180))
FIXED_VALIDATION_EPISODES = list(range(8180, 8200))


def verify_fixed_split(manifest):
    """The Task40 180/20 split is fixed, not any arbitrary 20 episodes."""
    views = manifest.get('views', {})
    for name, expected in [('train', FIXED_TRAIN_EPISODES),
                           ('validation', FIXED_VALIDATION_EPISODES)]:
        view = views.get(name) or {}
        ids = view.get('episodes')
        if (view.get('tasks') != [40] or not isinstance(ids, list)
                or any(type(i) is not int for i in ids) or sorted(ids) != expected):
            raise ValueError('fixed Task40 train/validation split changed')


def processor_hashes(checkpoint):
    """Bind the checkpoint processor, never refit statistics on held-out data."""
    from benchmarks.b1k2026.data.manifest import digest
    checkpoint = Path(checkpoint)
    root = checkpoint if (checkpoint/'processor_config.json').is_file() else checkpoint/'processor'
    return {name: digest(root/name) for name in ('processor_config.json', 'statistics.json')}


def verify_fixed_identity(plan, identity, manifest):
    if (identity.get('run_id') != plan['training_run']
            or identity.get('optimizer_step') != plan['step']
            or identity.get('checkpoint_sha256') != plan['checkpoint_sha256']
            or identity.get('data_manifest_sha256') != plan['data_manifest_sha256']
            or identity.get('tasks') != [40]):
        raise ValueError('fixed validation checkpoint/training identity changed')
    verify_fixed_split(manifest)
    if processor_hashes(plan['checkpoint']) != plan['processor_sha256']:
        raise ValueError('fixed validation processor changed')


def anchors(length, delta_indices):
    import numpy as np
    first, last = max(0, -min(delta_indices)), length - 1 - max(0, max(delta_indices))
    if last < first:
        raise ValueError('validation episode shorter than modality window')
    return np.unique(np.linspace(first,last,5,dtype=int)).tolist()


def sample_seed(seed, episode, frame):
    return int.from_bytes(hashlib.sha256(f'{seed}:{episode}:{frame}'.encode()).digest()[:4], 'big')


def predict_without_labels(model, inputs):
    # N1.7 treats an action in get_action input as an RTC previous chunk.
    # Keep ground truth exclusively for scoring, never for generation.
    observations = {k:v for k,v in inputs.items() if k not in ('action','action_mask')}
    return model.get_action(observations)['action_pred']


class ErrorTotals:
    def __init__(self): self.values = {}
    def add(self, group, error, mask):
        import numpy as np
        error, mask = np.asarray(error,dtype=np.float64), np.asarray(mask,dtype=np.float64)
        valid = mask > 0
        values = error[valid]
        if not np.isfinite(values).all(): raise ValueError('nonfinite validation error')
        row = self.values.setdefault(group,[0.,0.,0])
        row[0] += np.abs(values).sum().item()
        row[1] += np.square(values).sum().item()
        row[2] += valid.sum().item()
    def result(self):
        return {k:dict(mae=a/n if n else None,mse=b/n if n else None,count=n)
                for k,(a,b,n) in self.values.items()}


def run(plan, output):
    from benchmarks.b1k2026.training.stage_submission import require_native_validation_plan
    stage_plan = plan.get('stage_training_plan')
    if stage_plan is None:
        require_native_validation_plan(plan)
    import numpy as np
    from unittest.mock import patch
    from benchmarks.b1k2026.contracts import inspect_training_checkpoint, checkpoint_digest
    from benchmarks.b1k2026.data.manifest import verify_manifest, digest
    identity = inspect_training_checkpoint(plan['checkpoint'])
    if (identity['run_id'] != plan['training_run'] or
            checkpoint_digest(plan['checkpoint']) != plan['checkpoint_sha256']):
        raise ValueError('validation checkpoint identity changed')
    if Path(plan['checkpoint']).resolve().parent.parent != Path(plan['training_output']).resolve():
        raise ValueError('validation output does not belong to checkpoint training')
    manifest = verify_manifest(plan['data_manifest'])
    if digest(plan['data_manifest']) != plan['data_manifest_sha256']:
        raise ValueError('validation dataset changed')
    if plan.get('mode') == FIXED_MODE:
        verify_fixed_identity(plan, identity, manifest)
        source = Path(__file__).resolve().parents[3]
        if not plan.get('source_sha256') or any(digest(source/name) != sha for name, sha in plan['source_sha256'].items()):
            raise ValueError('fixed validation source changed')
        if 'source_snapshot_sha256' in plan:
            snapshot = json.loads((source/'web_source_manifest.json').read_text())
            if (snapshot.get('digest') != plan['source_snapshot_sha256']
                    or snapshot.get('source_commit') != plan['source_commit']):
                raise ValueError('fixed validation immutable source snapshot changed')
    if stage_plan is not None:
        from benchmarks.b1k2026.training.stage_validation import verify_validation_binding, PROTOCOL as STAGE_PROTOCOL
        if plan.get('protocol') != STAGE_PROTOCOL or stage_plan['data_manifest_sha256'] != plan['data_manifest_sha256']:
            raise ValueError('stage validation protocol/data binding changed')
        verify_validation_binding(stage_plan, manifest, identity, Path(__file__).resolve().parents[3])
    sys.path.insert(0,plan['upstream'])
    import torch
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.data.types import EmbodimentTag, MessageType
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from workbench.jobs.benchmarks import atomic_json
    tag = EmbodimentTag.NEW_EMBODIMENT
    from benchmarks.b1k2026.training import action_zscore
    b_contract = action_zscore.activate_checkpoint(plan['checkpoint'])
    policy = Gr00tPolicy(tag,plan['checkpoint'],device='cuda:0')
    model, processor = policy.model, policy.processor
    if b_contract is not None:
        action_zscore.verify_loaded_processor(processor,b_contract)
    model.eval(); processor.eval()
    mods = policy.modality_configs
    loader = LeRobotEpisodeLoader(manifest['views']['validation']['path'],mods,video_backend=plan['video_backend'])
    if set(int(e['episode_index']) for e in loader.episodes_metadata) != set(manifest['views']['validation']['episodes']):
        raise ValueError('validation episode identities changed')
    statistics_file = Path(plan['checkpoint'])/'processor/statistics.json'
    if not statistics_file.is_file(): statistics_file = Path(plan['checkpoint'])/'statistics.json'
    if plan.get('mode') == FIXED_MODE and (Path(plan['checkpoint'])/'processor_config.json').is_file():
        statistics_file = Path(plan['checkpoint'])/'statistics.json'
    expected = json.loads(statistics_file.read_text())
    # The pretrained processor already contains TRAIN statistics. Never call
    # ShardedMixtureDataset.merge_statistics on the validation split.
    statistics_sha256 = hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()
    flow = {}; normalized, physical = ErrorTotals(), ErrorTotals()
    samples, randomness = [], hashlib.sha256()
    def selected_anchors(eid, length):
        offsets = [d for m in mods.values() for d in m.delta_indices]
        if stage_plan is not None:
            from benchmarks.b1k2026.training.stage_validation import stage_anchors
            return stage_anchors(stage_plan, eid, length, offsets, list(mods['action'].delta_indices))
        return anchors(length, offsets)
    total = sum(len(selected_anchors(int(e['episode_index']), int(e['length'])))
                for e in loader.episodes_metadata)
    if plan.get('mode') == FIXED_MODE and total != 100:
        raise ValueError('fixed validation requires exactly 100 valid anchors')
    if not total:
        raise ValueError('selected stages have no held-out validation anchors')
    started = time.monotonic()
    progress = output.with_suffix('.progress.json')
    def save_progress(**extra):
        atomic_json(progress,dict(state='running',completed=len(samples),total=total,
            elapsed_seconds=time.monotonic()-started,**extra))
    def tensor_bytes(t): return t.detach().float().cpu().contiguous().numpy().tobytes()
    with torch.inference_mode():
        for ordinal, meta in enumerate(loader.episodes_metadata):
            eid = int(meta['episode_index'])
            # Use the actual parquet length, not only possibly stale metadata.
            length = min(int(meta['length']),len(loader._load_parquet_data(eid)))
            selected = selected_anchors(eid, length)
            if not selected:
                continue
            needed = {frame+d for frame in selected for d in mods['video'].delta_indices}
            data = loader.load_episode(ordinal,needed_video_indices=needed)
            for frame in selected:
                vla = extract_step_data(data,frame,mods,tag,False)
                seed = sample_seed(SEED,eid,frame)
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                features = processor([{'type':MessageType.EPISODE_STEP.value,'content':vla}])
                inputs = processor.collator([features])['inputs']
                original_randn, original_time = torch.randn, model.action_head.sample_time
                def observed_noise(*args,**kwargs):
                    value = original_randn(*args,**kwargs); randomness.update(tensor_bytes(value)); return value
                def observed_time(*args,**kwargs):
                    value = original_time(*args,**kwargs); randomness.update(tensor_bytes(value)); return value
                with patch.object(torch,'randn',side_effect=observed_noise), patch.object(model.action_head,'sample_time',side_effect=observed_time):
                    with torch.autocast('cuda',dtype=torch.bfloat16): result = model(inputs)
                loss, mask = result['action_loss'].float().cpu().numpy(), result['action_mask'].float().cpu().numpy()
                start = 0
                keys = mods['action'].modality_keys
                dims = [int(processor.state_action_processor.norm_params[tag.value]['action'][k]['dim'].item()) for k in keys]
                for key,dim in [('total',sum(dims)),*zip(keys,dims)]:
                    begin = 0 if key == 'total' else start
                    end = begin+dim
                    value = flow.setdefault(key,[0.,0.])
                    value[0] += float(loss[...,begin:end].sum()); value[1] += float(mask[...,begin:end].sum())
                    if key != 'total': start = end
                # Independent fixed initial rollout noise; this is actual
                # integrated action error, never a velocity error relabelled MAE.
                torch.manual_seed(seed ^ 0x5A5A5A5A); torch.cuda.manual_seed_all(seed ^ 0x5A5A5A5A)
                with torch.autocast('cuda',dtype=torch.bfloat16): predicted = predict_without_labels(model,inputs)
                predicted = predicted.float().cpu().numpy()
                target = inputs['action'].float().cpu().numpy()
                if predicted.shape != target.shape: raise ValueError('action horizon or dimension mismatch')
                start = 0
                for key,dim in zip(keys,dims):
                    normalized.add(key,(predicted-target)[...,start:start+dim],mask[...,start:start+dim]); start += dim
                normalized.add('total',(predicted-target)[...,:sum(dims)],mask[...,:sum(dims)])
                # Native inverse handles both normalization and relative actions
                # using this very sample's current robot state.
                state = {k:np.asarray(v)[None] for k,v in vla.states.items()}
                pred_physical = processor.decode_action(predicted,tag,state=state)
                for key in keys:
                    error = np.asarray(pred_physical[key])-np.asarray(vla.actions[key])[None]
                    physical.add(key,error,np.ones_like(error))
                samples.append(dict(episode=eid,frame=frame,seed=seed))
                save_progress(episode=eid,frame=frame)
                print(json.dumps(dict(step=len(samples),steps=total,episode=eid,
                    loss=flow['total'][0]/flow['total'][1])),flush=True)
    if not samples or flow['total'][1] <= 0: raise ValueError('empty validation')
    report = dict(passed=True,benchmark='b1k2026',protocol=plan.get('protocol', PROTOCOL),training_run=plan['training_run'],
        step=identity['optimizer_step'],checkpoint=plan['checkpoint'],checkpoint_sha256=plan['checkpoint_sha256'],
        workbench_job_id=output.parent.name,
        data_manifest_sha256=plan['data_manifest_sha256'],statistics_sha256=statistics_sha256,
        sample_plan_sha256=hashlib.sha256(json.dumps(samples,sort_keys=True).encode()).hexdigest(),
        noise_time_sha256=randomness.hexdigest(),seed=SEED,episodes=len(loader.episodes_metadata),samples=len(samples),
        sample_plan=samples,validation_loss=flow['total'][0]/flow['total'][1],
        flow_loss={k:v[0]/v[1] if v[1] else None for k,v in flow.items()},
        normalized_action_error=normalized.result(),physical_action_error=physical.result(),
        action_mae=normalized.result()['total']['mae'],elapsed_seconds=time.monotonic()-started,
        cuda_peak_bytes=torch.cuda.max_memory_allocated(),
        definition='Five evenly spaced valid anchors per held-out episode. Mask-weighted flow velocity MSE; integrated normalized action MAE/MSE and native inverse prediction versus raw physical ground truth per joint group. Mixed physical units are never averaged across groups.')
    if plan.get('mode') == FIXED_MODE:
        if len(samples) != 100 or sorted({r['episode'] for r in samples}) != FIXED_VALIDATION_EPISODES:
            raise ValueError('fixed validation anchor coverage changed')
        report.update(mode=FIXED_MODE, processor_sha256=plan['processor_sha256'],
                      validation_episodes=FIXED_VALIDATION_EPISODES,
                      interpretation='100 fixed uniform anchors measure aggregate held-out errors, not release-stage acceptance. Compare physical error against each frozen manifest target; different raw/QNEXT labels are not a common-target model comparison.')
    if stage_plan is not None:
        report.update(stage_binding_sha256=stage_plan['stage_binding']['binding_sha256'],
            stage_selection=stage_plan['stage_binding']['stage_selection'],
            selected_episodes=len({row['episode'] for row in samples}),
            definition='Up to five evenly spaced eligible anchors per held-out episode in the frozen selected stages, stride and action window. Missing stages contribute no samples. ' + report['definition'])
    atomic_json(output,report)
    archive=Path(plan['training_output'])/'validation'
    archive.mkdir(exist_ok=True)
    atomic_json(archive/(output.parent.name+'.json'),report)
    atomic_json(progress,dict(state='complete',completed=len(samples),total=total,elapsed_seconds=report['elapsed_seconds']))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--spec',type=Path,required=True); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(json.loads(args.spec.read_text()),args.output)


if __name__ == '__main__': main()
