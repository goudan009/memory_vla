"""Narrow, evidence-bound recovery of an exited qnext FK publication failure.

No arbitrary path or recipe changes. No mutation during preview. A recovery
receipt distinguishes reconstructed publication metadata from an original save.
Other failures remain under the existing native recovery gates.
"""
import hashlib
import json
import math
import re
from pathlib import Path
import zipfile

from benchmarks.b1k2026.contracts import (
    TRAINING_STATE_FILES, checkpoint_digest, file_sha256,
    inspect_checkpoint, inspect_training_checkpoint, model_files,
)

KNOWN_ERROR = 'saved relative quantile bounds differ from train-only reference'
PREFIX = 'benchmarks/b1k2026/'
REPAIR_FILES = {
    PREFIX+'training/worker.py',
    PREFIX+'training/v02_fk_submission.py',
    PREFIX+'v02_fk_runtime.py',
    PREFIX+'training/remote_workbench.py',
}
SELF = PREFIX+'training/publication_recovery.py'
# Exact reviewed registry-only migrations; no changes to model/optimizer,
# normalization, geometry, sampling or the requested training recipe.
REGISTRY_REPAIRS = {
    PREFIX+'artifact_paths.py': ('807968f87cd472f024712ebf90a6d11a890dbdeb2c51eded05e02c5da8b82c5b','4b716e416cacc4f0566ba6374b3d039e73650b9e845af29f2393e7fcd370f06f'),
    PREFIX+'contracts.py': ('cecf49ab9172639b11a7463bf059e108cbe9d9ed97125a86180ad5aca894c91c','580cc27a1223bf6963a885d68cbc2ce519e7963d73d469c86e358d9b530e4353'),
    PREFIX+'identity.py': ('f5a7d8401e2bb0b1068fdf29dc27b1b6eec22b60e01feef8bd35534c33bb7f72','b289e45a090c03196f2758ca7e14b364ab8d57c7512b7ad0a5dd4f544442ff40'),
    PREFIX+'training/workbench.py': ('0ce6ae87899c2359081d7daf01d5dd912d08e02f4d404bf2743d29cfcab59755','07ce2c4685856eb1b561e13475973cc5c03463e884eb0f053d3bf1e6ea877347'),
    'train/run_identity.py': ('c68530b0217a46754b53b2773379235081f04032559489dfdec2cacde4da075f','7886dd51d2bbb57ef684e59803c93ec9d5c80ac479de27b230b0b8b9a3c2bf67'),
}
REGISTRY_SHA = 'e10c432923dfcc1686e915795661b454528f8ae4739fdd87b8c39c9d0c9d9d12'


def read(path):
    return json.loads(path.read_text())


def eligible(plan, state):
    request = plan.get('request', {})
    return (plan.get('version') == 'V_0_2'
            and plan.get('formal_training') is True
            and request.get('whole_body_fk', {}).get('recipe') == 'generic_fk_realized_qnext_v1'
            and not plan.get('continuation') and not plan.get('stage_binding')
            and plan.get('batch', {}).get('world_size') == 1
            and state.get('state') == 'failed'
            and state.get('worker_alive') is False
            and not (state.get('queue') or {}).get('supervisor_alive')
            and state.get('error') == KNOWN_ERROR
            and type(state.get('step')) is int
            and 0 < state['step'] < plan.get('optimizer_steps', 0)
            and state['step'] in request.get('checkpoint_steps', []))


def source_map(manager, plan):
    previous = plan['adapter_source_sha256']
    old = Path(plan['adapter_root']).resolve(strict=True)
    current = Path(manager.device['control_root']).resolve(strict=True)
    old_manifest = read(old/'web_source_manifest.json')
    new_manifest = read(current/'web_source_manifest.json')
    for root, manifest in ((old, old_manifest), (current, new_manifest)):
        if root.parent.name != 'b1k2026_snapshots' or root.name != manifest.get('digest'):
            raise ValueError('recovery requires immutable published source snapshots')
    names = set(previous) | {SELF, PREFIX+'data/realized_a100.py', PREFIX+'version_registry.py'}
    result = {}
    for name in sorted(names):
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('unsafe adapter identity')
        if name in previous:
            if (old_manifest['files'].get(name) != previous[name]
                    or file_sha256(old/name) != previous[name]):
                raise ValueError('original training source mismatch: '+name)
        sha = file_sha256(current/name)
        if new_manifest['files'].get(name) != sha:
            raise ValueError('current published source mismatch: '+name)
        if name == PREFIX+'version_registry.py' and sha != REGISTRY_SHA:
            raise ValueError('unreviewed registry source change')
        if (name in previous and previous[name] != sha and name not in REPAIR_FILES
                and REGISTRY_REPAIRS.get(name) != (previous[name], sha)):
            raise ValueError('unreviewed training source change: '+name+' '+previous[name]+' -> '+sha)
        result[name] = sha
    return current, result


def verify_shards(checkpoint):
    index = read(checkpoint/'model.safetensors.index.json')['weight_map']
    if not isinstance(index, dict) or not index:
        raise ValueError('missing native sharded model index')
    found = {}
    for name in model_files(checkpoint):
        path = checkpoint/name
        if path.is_symlink():
            raise ValueError('native shard symlink')
        size = path.stat().st_size
        with path.open('rb') as stream:
            n = int.from_bytes(stream.read(8), 'little')
            if not 0 < n <= min(size-8, 64*1024*1024):
                raise ValueError('invalid safetensors header length')
            header = json.loads(stream.read(n))
        spans = []
        for key, entry in header.items():
            if key == '__metadata__':
                continue
            start, end = entry['data_offsets']
            if key in found or type(start) is not int or type(end) is not int or not 0 <= start <= end <= size-8-n:
                raise ValueError('invalid safetensors tensor extent')
            found[key] = name
            spans.append((start,end))
        cursor = 0
        for start, end in sorted(spans):
            if start != cursor:
                raise ValueError('safetensors overlapping or missing payload')
            cursor = end
        if cursor != size-8-n:
            raise ValueError('incomplete safetensors payload')
    if found != index:
        raise ValueError('native model index and actual tensor headers differ')
    return len(found)


def inspect_candidate(manager, job, plan, state, *, full_hash=False):
    if manager.device_id != 'a100' or not eligible(plan, state):
        raise ValueError('not an eligible exited qnext publication failure')
    request = plan['request']
    step = state['step']
    if (Path(plan['output']) != job or request['run_id'] != plan['run_id']
            or hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest() != plan['recipe_sha256']):
        raise ValueError('original training recipe identity changed')
    current, sources = source_map(manager, plan)
    raw = job/'native'/f'checkpoint-{step}'
    canonical = job/f'step{step:06d}'/'checkpoint'
    if (not raw.is_dir() or raw.is_symlink() or raw.parent.is_symlink()
            or canonical.exists() or canonical.is_symlink()
            or (job/'checkpoint_index.json').exists()
            or list(job.glob('step*/checkpoint/b1k2026_training.json'))):
        raise ValueError('recovery requires exactly one unpublished native checkpoint')
    if list((job/'native').glob('checkpoint-*')) != [raw]:
        raise ValueError('ambiguous native save; inspect before recovery')
    files = tuple(TRAINING_STATE_FILES)+('config.json','processor_config.json','statistics.json','model.safetensors.index.json')
    for name in files:
        p=raw/name
        if p.is_symlink() or not p.is_file() or p.stat().st_size == 0:
            raise ValueError('missing native training state: '+name)
    from benchmarks.b1k2026.training.v02_fk_submission import (
        certify_qnext_statistics, verify_saved_qnext_processor, initialization, verify_data,
    )
    from benchmarks.b1k2026.contracts import FORK_REVISION
    manifest_path=Path(request['data_manifest'])
    manifest=read(manifest_path)
    if (file_sha256(manifest_path) != plan['data_manifest_sha256']
            or read(job/'data_manifest.json') != manifest
            or manifest.get('upstream_revision') != FORK_REVISION
            or plan['source_revision'] != FORK_REVISION
            or manifest['views']['train']['tasks'] != plan['tasks']):
        raise ValueError('original dataset/lineage mismatch')
    norm=certify_qnext_statistics(plan['data_manifest_sha256'],read(raw/'statistics.json'))
    norm['processor']=verify_saved_qnext_processor(read(raw/'processor_config.json'))
    inspect_checkpoint(raw,role='trained_2026')
    count=verify_shards(raw)
    # Exact optimizer boundary and consumed samples; do not infer from filename.
    trainer=read(raw/'trainer_state.json')
    cursor=read(raw/'dataset_state.json')
    metrics=[json.loads(line) for line in (job/'metrics.jsonl').read_text().splitlines()]
    if (trainer.get('global_step') != step or trainer.get('max_steps') != plan['optimizer_steps']
            or [m.get('step') for m in metrics] != list(range(1,step+1))
            or not any(any(type(v) in (int,float) and math.isfinite(v) and v>0
                           for v in m.get('parameter_delta',{}).values()) for m in metrics)
            or cursor.get('schema') != 'b1k2026-cursor-v1'
            or cursor.get('seed') != request['seed'] or cursor.get('world_size') != 1
            or cursor.get('rank') != 0 or cursor.get('sampling_protocol') != 'global-permutation-rank-v2'
            or {k:v for k,v in cursor['cursor'].items() if k!='order'} != metrics[-1].get('dataset_cursor')
            or cursor['cursor']['samples'] != step*plan['batch']['effective']
            or not isinstance(cursor.get('rng'),dict)):
        raise ValueError('native trainer/cursor/optimizer boundary evidence mismatch')
    # PyTorch archive structure; worker performs actual state reload verification.
    for name in ('optimizer.pt','scheduler.pt','rng_state.pth'):
        with zipfile.ZipFile(raw/name) as archive:
            if not archive.namelist() or not any(n.endswith('/data.pkl') for n in archive.namelist()):
                raise ValueError('invalid native torch state archive: '+name)
    calibration=read(job/'v02_fk_calibration.json')
    if (calibration.get('target_ratio') != request['whole_body_fk']['target_ratio']
            or calibration.get('parent_sha256') != request['base_sha256']
            or calibration.get('recipe') != request['whole_body_fk']['recipe']
            or calibration.get('effective_bounds_sha256') != norm['effective_bounds_sha256']
            or not math.isfinite(float(calibration['weight'])) or calibration['weight'] <= 0):
        raise ValueError('saved FK calibration lineage mismatch')
    log=(job/'train.log').read_text(errors='replace')[-32000:]
    if 'PublishCheckpoint' not in log and 'on_save' not in log:
        raise ValueError('no original publication traceback')
    if KNOWN_ERROR not in log:
        raise ValueError('original publication failure evidence missing')
    names=tuple(files)+tuple(model_files(raw))
    fingerprint={name:[(raw/name).stat().st_size,(raw/name).stat().st_mtime_ns] for name in sorted(names)}
    result=dict(step=step,checkpoint=str(canonical),native_checkpoint=str(raw),
                source_root=str(current),adapter_source_sha256=sources,
                checkpoint_files=fingerprint,model_tensor_count=count,
                data_manifest_sha256=plan['data_manifest_sha256'],
                recipe_sha256=plan['recipe_sha256'],action_normalization=norm,
                verified_boundary_samples=cursor['cursor']['samples'])
    if full_hash:
        verify_data(plan)
        hashes={name:file_sha256(raw/name) for name in TRAINING_STATE_FILES}
        sha=checkpoint_digest(raw)
        identity=dict(benchmark='b1k2026',version=plan['version'],display_version=plan['display_version'],
            method_family=plan['method_family'],run_id=request['run_id'],test_id=plan['test_id'],
            experiment_id=plan['experiment_id'],artifact_path=plan['artifact_path'],optimizer_step=step,
            tasks=manifest['views']['train']['tasks'],source_revision=plan['source_revision'],
            base_sha256=request['base_sha256'],adapter_source_sha256=plan['adapter_source_sha256'],
            data_manifest_sha256=plan['data_manifest_sha256'],recipe_sha256=plan['recipe_sha256'],
            language_mode=manifest['language_mode'],task_prompts=manifest['views']['train']['task_prompts'],
            training_state_sha256=hashes,checkpoint_sha256=sha,complete=True,world_size=1,batch=plan['batch'],
            rank_update_verified=[0],parameter_update_verified=True,
            weight_initialization=dict(initialization(request),fk_calibration=calibration),
            action_normalization=norm,recovered_publication='qnext-fk-legacy-bounds-v1')
        result['identity']=identity
    return result


def augment_detail(manager, payload, detail):
    state=detail.get('job',{})
    if (state.get('resume') or {}).get('available') or not eligible(detail.get('configuration',{}),state):
        return detail
    try:
        job,plan=manager._job(payload)
        candidate=inspect_candidate(manager,job,plan,state)
        state['resume']=dict(available=True,step=candidate['step'],checkpoint=candidate['checkpoint'],
            native_checkpoint=candidate['native_checkpoint'],default_enqueue=False,unsaved_steps=0,
            publication_recovery=True,source_revision_changed=True,
            reason='已定位旧分位数发布异常；恢复前重新校验完整训练状态，不改变配方',
            recovery_confirmation=dict(expected_checkpoint=candidate['checkpoint'],
                expected_adapter_source_sha256=candidate['adapter_source_sha256'],
                reason='Recover certified qnext publication at exact optimizer boundary'))
    except (OSError,ValueError,KeyError,TypeError,zipfile.BadZipFile,ImportError) as error:
        state['resume']=dict(available=False,reason='原生断点恢复校验未通过: '+str(error))
    return detail


def resume_if_eligible(manager, payload):
    """Return None for ordinary resumes; otherwise seal and use native worker."""
    job,plan=manager._job(payload)
    if plan.get('version')!='V_0_2':
        return None
    with manager.lock,manager._dispatch_lock():
        state=next(row for row in manager.snapshot()['jobs'] if row['run']==payload['run'])
        if not eligible(plan,state) or (job/'checkpoint_index.json').exists():
            return None
        if payload.get('enqueue') or payload.get('discard_unsaved_steps') or payload.get('hardware_resume') is not None:
            raise ValueError('publication recovery retains exact original training topology and budget')
        candidate=inspect_candidate(manager,job,plan,state,full_hash=payload.get('preview') is not True)
        if (payload.get('expected_checkpoint')!=candidate['checkpoint']
                or payload.get('expected_adapter_source_sha256')!=candidate['adapter_source_sha256']
                or not isinstance(payload.get('reason'),str) or not payload['reason'].strip()):
            raise ValueError('publication recovery requires native advertised identity and source hashes')
        if Path(candidate['source_root'])!=manager.root:
            raise ValueError('recovery worker must use published repair snapshot')
        manager._capacity(plan['request'])
        receipt=dict(state='preview',run=plan['run_id'],optimizer_step=candidate['step'],
            checkpoint=candidate['checkpoint'],adapter_source_sha256=candidate['adapter_source_sha256'],
            engineering_revision=True,discarded_unsaved_steps=0,enqueue=False,
            publication_recovery={k:v for k,v in candidate.items() if k!='identity'})
        if payload.get('preview') is True:
            return receipt
        if payload.get('preview') is not False:
            raise ValueError('publication recovery requires explicit submission')
        from benchmarks.b1k2026.training.worker import publish_checkpoint_files,write_json
        identity=candidate['identity']
        manifest=dict(schema='b1k2026-checkpoint-v1',benchmark='b1k2026',run_id=plan['run_id'],
            checkpoint_id=f"{plan['run_id']}__step{candidate['step']:06d}",optimizer_step=candidate['step'],
            tasks=identity['tasks'],checkpoint_sha256=identity['checkpoint_sha256'],
            data_manifest_sha256=identity['data_manifest_sha256'],source_revision=identity['source_revision'],
            full_training_state=True,training_state_sha256=identity['training_state_sha256'],
            workbench_job_id=plan.get('workbench_job_id',plan['run_id']),
            recovered_publication='qnext-fk-legacy-bounds-v1')
        recovery_record=dict(schema='b1k2026-publication-recovery-v1',original_plan=plan,
            original_status=read(job/'status.json'),candidate=candidate,reason=payload['reason'],
            state='verified_before_publication',optimizer_reload_verified=False)
        record=job/f"publication-recovery-step{candidate['step']:06d}.json"
        if record.exists():
            raise ValueError('prior recovery record exists; inspect before retry')
        write_json(record,recovery_record)
        checkpoint=publish_checkpoint_files(job,Path(candidate['native_checkpoint']),identity,manifest)
        inspect_training_checkpoint(checkpoint)
        updated=dict(plan,adapter_root=candidate['source_root'],
                     adapter_source_sha256=candidate['adapter_source_sha256'])
        write_json(job/'job.json',updated)
        recovery_record.update(state='published',checkpoint=str(checkpoint))
        write_json(record,recovery_record)
        with (job/'resume_attempts.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(previous_state=recovery_record['original_status'],
                checkpoint=str(checkpoint),optimizer_step=candidate['step'],
                training_state_sha256=identity['training_state_sha256'],reason=payload['reason'],
                previous_adapter_source_sha256=plan['adapter_source_sha256'],
                adapter_source_sha256=updated['adapter_source_sha256']))+'\n')
        result=manager._spawn(job,updated,checkpoint)
        return dict(result,resume_step=candidate['step'],steps=plan['optimizer_steps'],
                    recovered_publication=True,checkpoint=str(checkpoint))
