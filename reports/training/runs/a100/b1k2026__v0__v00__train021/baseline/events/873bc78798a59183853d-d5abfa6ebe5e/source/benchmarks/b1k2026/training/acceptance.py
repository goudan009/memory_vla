"""Small acceptance receipts survive disposal of engineering tensors."""
import datetime
import hashlib
import json
from pathlib import Path

from benchmarks.b1k2026.training.config import fingerprint, require_preflight
from benchmarks.b1k2026.artifact_paths import artifact_root_from_output, project_root_from_output


def receipt_path(training, run, *, project_root=None):
    if not isinstance(run, str) or '/' in run or '..' in run or '__preflight' not in run:
        raise ValueError('exact engineering preflight identity required')
    root = Path(project_root) if project_root is not None else Path(training).parent
    from benchmarks.b1k2026.artifact_paths import version_artifact_root
    return version_artifact_root(root,run) / 'preflight_evidence' / (run + '.json')


def validate_receipt(evidence):
    identity, events = evidence['identity'], evidence['resume_events']
    world_size = identity.get('world_size')
    expected_ranks = set(range(world_size)) if type(world_size) is int and world_size in (1, 2, 4) else set()
    if (evidence.get('accepted') is not True
            or identity.get('run_id') != evidence['run_id']
            or identity.get('optimizer_step') != evidence['optimizer_step']
            or identity.get('complete') is not True
            or identity.get('parameter_update_verified') is not True
            or not expected_ranks or identity.get('rank_update_verified') != sorted(expected_ranks)
            or not events or {e['rank'] for e in events} != expected_ranks
            or any(e['step'] >= evidence['optimizer_step'] or e['optimizer_max_step'] != e['step'] for e in events)):
        raise ValueError('archived preflight evidence does not match this recipe/source/data')
    return {k: evidence[k] for k in ('run_id', 'optimizer_step', 'fingerprint')} | {'archived': True}


def accepted_preflight(plan, training, verify_weights=True):
    run = plan['request'].get('accept_preflight')
    training = Path(training)
    output = plan.get('output')
    artifact_root = (artifact_root_from_output(output) if output else
                     training.parent / 'Output/B1k2026/v0/v00')
    markers = list(artifact_root.glob('train*/preflight*/job.json')) if artifact_root.is_dir() else []
    new_runs = [marker.parent for marker in markers
                if json.loads(marker.read_text()).get('run_id') == run]
    if len(new_runs) > 1:
        raise ValueError('duplicate preflight identity exists in B1K-2026 artifact paths')
    project_root = project_root_from_output(output) if output else None
    archive_target = receipt_path(training, run, project_root=project_root)
    target = new_runs[0] / 'preflight_acceptance.json' if new_runs else archive_target
    if not target.is_file() and archive_target.is_file():
        target = archive_target
    if not target.is_file():
        legacy_target = training / 'preflight_evidence' / (run + '.json')
        if legacy_target.is_file():
            target = legacy_target
    # Existing output must still pass the original checks; never hide a changed
    # or incomplete checkpoint behind a receipt.
    if new_runs or (training / run).exists():
        return require_preflight(plan, training, verify_weights=verify_weights)
    evidence = json.loads(target.read_text())
    if plan.get('stage_binding') is not None:
        # Stage receipts never use the historical full-task source-map
        # compatibility path. Every stage worker, cursor and validation source
        # must be the exact frozen implementation that produced this proof.
        binding = plan['stage_binding']['binding_sha256']
        identity = evidence.get('identity', {})
        if (evidence.get('source_sha256') != plan['adapter_source_sha256']
                or identity.get('stage_binding_sha256') != binding
                or identity.get('training_protocol') != plan.get('training_protocol')
                or evidence.get('run_id') != run
                or evidence.get('fingerprint') != fingerprint(plan)):
            raise ValueError('stage preflight binding/execution source differs')
        return validate_receipt(evidence)
    # Older accepted receipts fingerprinted every adapter file, including
    # Workbench routing/path glue.  Those files can change without changing
    # the actual training execution.  The caller separately verifies the
    # recorded hashes for PREFLIGHT_EXECUTION_FILES; recompute the historical
    # fingerprint with the receipt's original full source map so the recipe,
    # manifest and upstream revision remain exact.
    historical_plan = dict(plan)
    if isinstance(evidence.get('source_sha256'), dict):
        from benchmarks.b1k2026.training.workbench import PREFLIGHT_EXECUTION_FILES, LEGACY_SOURCE_PATHS
        recorded, current = evidence['source_sha256'], plan['adapter_source_sha256']
        for name in PREFLIGHT_EXECUTION_FILES:
            old = recorded.get(name, recorded.get(LEGACY_SOURCE_PATHS.get(name, '')))
            new = current.get(name, current.get(LEGACY_SOURCE_PATHS.get(name, '')))
            if not old or old != new:
                raise ValueError('archived preflight training execution source changed')
        historical_plan['adapter_source_sha256'] = evidence['source_sha256']
    if (evidence['run_id'] != run
            or evidence['fingerprint'] not in {fingerprint(plan), fingerprint(historical_plan)}):
        raise ValueError('archived preflight evidence does not match this recipe/source/data')
    return validate_receipt(evidence)


def archive_preflight(plan, training):
    """Validate the real checkpoint before writing any accepted receipt."""
    request = dict(plan['request'], accept_preflight=plan['run_id'])
    checked = require_preflight(dict(plan, request=request), training)
    job = Path(plan['output'])
    index = json.loads((job / 'checkpoint_index.json').read_text())
    identity = json.loads((Path(index['checkpoint']) / 'b1k2026_training.json').read_text())
    evidence = dict(checked, accepted=True, identity=identity,
        resume_events=[json.loads(line) for line in (job / 'resume_events.jsonl').read_text().splitlines()],
        source_sha256=plan['adapter_source_sha256'],
        recorded_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    target = receipt_path(training, plan['run_id'],
                          project_root=project_root_from_output(plan['output']))
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.pending')
    temporary.write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
    temporary.replace(target)
    return dict(path=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest())
