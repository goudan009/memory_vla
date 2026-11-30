"""Formal partial-stage gate. Only real completed preflight and validation count.

The owning training manager resolves the existing job; never accept a client
receipt, filesystem path or capability boolean. Keep the preflight checkpoint
until this protocol has an independently verified archival implementation.
"""
import hashlib
import json
import math
from pathlib import Path
from .config import fingerprint


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _sha(path):
    from benchmarks.b1k2026.data.manifest import digest
    return digest(path)


def _valid_report(report, plan, identity, checkpoint):
    from .stage_validation import PROTOCOL
    binding=plan['stage_binding']
    return (report.get('passed') is True
        and report.get('protocol') == PROTOCOL
        and report.get('training_run') == plan['request']['accept_preflight']
        and report.get('checkpoint') == str(checkpoint)
        and report.get('checkpoint_sha256') == identity['checkpoint_sha256']
        and report.get('step') == identity['optimizer_step']
        and report.get('stage_binding_sha256') == binding['binding_sha256']
        and report.get('stage_selection') == binding['stage_selection']
        and report.get('data_manifest_sha256') == plan['data_manifest_sha256']
        and type(report.get('samples')) is int and report['samples'] > 0
        and type(report.get('selected_episodes')) is int and report['selected_episodes'] > 0
        and type(report.get('validation_loss')) in (int,float)
        and math.isfinite(report['validation_loss'])
        and type(report.get('action_mae')) in (int,float)
        and math.isfinite(report['action_mae']))


def collect_stage_acceptance(plan, preflight_output, *, verify_weights=True, validation_file=None):
    """Recompute proof from an existing manager-resolved engineering job."""
    root=Path(preflight_output).resolve(strict=True)
    previous=_read(root/'job.json')
    request=previous['request']
    run=plan['request']['accept_preflight']
    if (previous.get('run_id')!=run or request.get('engineering_only') is not True
            or request.get('preflight_only') is not True
            or previous.get('formal_training') is True
            or previous.get('training_protocol')!=plan.get('training_protocol')
            or fingerprint(previous)!=fingerprint(plan)):
        raise ValueError('formal stage training requires exact matching stage preflight recipe')
    status=_read(root/'status.json')
    index=_read(root/'checkpoint_index.json')
    checkpoint=Path(index['checkpoint']).resolve(strict=True)
    if (checkpoint.parent.parent!=root or checkpoint.name!='checkpoint'
            or status.get('state')!='complete'
            or status.get('step')!=request.get('stop_after_steps')):
        raise ValueError('stage preflight has not completed its approved budget')
    identity=_read(checkpoint/'b1k2026_training.json')
    if verify_weights:
        from benchmarks.b1k2026.contracts import inspect_training_checkpoint
        checked=inspect_training_checkpoint(checkpoint)
        if checked!=identity:
            raise ValueError('stage preflight checkpoint identity changed')
    binding=plan['stage_binding']
    world=len(plan['request'].get('gpus') or [plan['request'].get('gpu_index')])
    if (identity.get('complete') is not True or identity.get('parameter_update_verified') is not True
            or identity.get('run_id')!=run or identity.get('optimizer_step')!=status['step']
            or identity.get('world_size')!=world or identity.get('rank_update_verified')!=list(range(world))
            or identity.get('training_protocol')!=plan.get('training_protocol')
            or identity.get('stage_binding_sha256')!=binding['binding_sha256']
            or identity.get('data_manifest_sha256')!=plan['data_manifest_sha256']
            or identity.get('adapter_source_sha256')!=plan['adapter_source_sha256']):
        raise ValueError('stage preflight checkpoint identity/update evidence mismatch')
    events_path=root/'resume_events.jsonl'
    events=[json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
    pause=request['pause_after_steps']
    if {e['rank'] for e in events if e.get('step')==pause and e.get('optimizer_max_step')==pause}!=set(range(world)):
        raise ValueError('stage preflight must restore optimizer on every rank at the approved pause')
    reports=[]
    if validation_file is not None and (not isinstance(validation_file,str) or Path(validation_file).name!=validation_file or not validation_file.endswith('.json')):
        raise ValueError('invalid frozen validation report name')
    for path in sorted((root/'validation').glob('*.json')):
        if validation_file is not None and path.name!=validation_file:
            continue
        if path.is_symlink():
            continue
        report=_read(path)
        if _valid_report(report,plan,identity,checkpoint):
            reports.append(path)
    if not reports:
        raise ValueError('matching final-stage held-out validation report required')
    report=reports[-1]
    return dict(schema_version=1,preflight_run=run,preflight_output=str(root),
        fingerprint=fingerprint(plan),stage_binding_sha256=binding['binding_sha256'],
        checkpoint=str(checkpoint),checkpoint_sha256=identity['checkpoint_sha256'],
        validation_file=report.name,validation_sha256=_sha(report),
        preflight_job_sha256=_sha(root/'job.json'),resume_events_sha256=_sha(events_path),
        checkpoint_identity_sha256=_sha(checkpoint/'b1k2026_training.json'))


def verify_stage_acceptance(plan, *, verify_weights=False):
    proof=plan.get('stage_acceptance')
    if not isinstance(proof,dict) or proof.get('schema_version')!=1:
        raise ValueError('formal stage production execution has not been accepted')
    actual=collect_stage_acceptance(plan,proof['preflight_output'],verify_weights=verify_weights,
        validation_file=proof['validation_file'])
    if actual!=proof:
        raise ValueError('formal stage preflight or held-out evidence changed')
    return proof
