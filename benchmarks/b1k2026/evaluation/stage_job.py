"""Single-writer diagnostic execution for an already frozen Workbench job.

Called only after manager validation of checkpoint, registry, snapshots, goals,
seed and source identity. Does not allocate jobs, load policies or enable a
capability. Terminal units survive pause/restart without duplicate sampling.
"""
import json
import copy
import time
from pathlib import Path
from .stage_artifacts import PROTOCOL, read_stage_artifact, write_stage_artifact
from .stage_runner import run_stage_unit


def execute_stage_plan(output, plan, backend, *, initialize_unit, finalize_unit,
                       cancelled=lambda: False, record_extra=None, source_part=None):
    if plan.get('protocol') != PROTOCOL:
        raise ValueError('diagnostic stage protocol required')
    root = Path(output).resolve(strict=True)
    # Seed/attempt belong to the frozen job unit, not the resume call. The
    # native owner installs the seed and opens/closes its real video writer.
    for unit in plan['units']:
        if (type(unit.get('seed')) is not int or not 0 <= unit['seed'] < 2**32
                or type(unit.get('attempt')) is not int or unit['attempt'] < 1):
            raise ValueError('explicit frozen seed/attempt required per stage unit')
    summary = read_stage_artifact(root, plan)
    records = []
    wrote_terminal_record = False
    if summary is not None:
        records = json.loads((root/'stage_diagnostics.json').read_text())['records']
    else:
        write_stage_artifact(root, plan, [])  # validate before touching physics
    finished = {row['unit_id'] for row in records if row['valid'] or not plan.get('valid_unit_budget')}
    # One invalid zero-tick initialization may be stochastic. Two matching
    # initial-state failures for the same snapshot are enough to stop this
    # worker instead of repeatedly restoring it for every seed.
    entry_failures = {}
    units=(plan['units'] if source_part is None else plan['source_parts'][source_part]['plan']['units'])
    for unit in units:
        if unit['unit_id'] in finished:
            continue
        if cancelled():
            break
        previous = next((r for r in records if r['unit_id'] == unit['unit_id']), None)
        history = []
        if previous is not None:
            previous = copy.deepcopy(previous)
            history = previous.pop('invalid_attempt_history', []) + [previous]
        attempt_index = len(history)+1
        unit = copy.deepcopy(unit)
        unit['attempt'] += attempt_index-1
        if attempt_index > 1:
            unit['attempt_artifact_id'] = unit['unit_id']+f'-retry{attempt_index:03d}'
            if unit.get('video_ref'):
                video_path = Path(unit['video_ref'])
                unit['video_ref'] = str(video_path.with_name(video_path.stem+f'-retry{attempt_index:03d}'+video_path.suffix))
        started = time.monotonic()
        try:
            initialize_unit(unit)
            record = run_stage_unit(unit, backend, execution=unit['execution'],
                budgets=unit['budgets'], hold_steps=unit['hold_steps'])
            record.update(seed=unit['seed'], attempt=unit['attempt'], attempt_index=attempt_index,
                invalid_attempt_history=history)
            if record_extra is not None:
                extra = record_extra(unit)
                if extra:
                    record.update(extra)
        finally:
            finalize_unit(unit)
        # Wall time for this terminal attempt, including setup, snapshot restore,
        # inference, simulator steps and video finalization. Interrupted attempts
        # never reach this point and must not become terminal result records.
        record['duration_s'] = time.monotonic() - started
        # Video identities are supplied by the owning native job, never guessed
        # from episode ordinals or files outside its authorized artifact root.
        if unit.get('video_ref'):
            video = root / unit['video_ref']
            if video.is_symlink() or not video.resolve().is_relative_to(root):
                raise ValueError('unauthorized actual unit video')
            if video.is_file() and video.stat().st_size:
                record['video_ref'] = unit['video_ref']
            elif record['valid']:
                raise ValueError('missing actual unit video')
        records = [r for r in records if r['unit_id'] != unit['unit_id']] + [record]
        write_stage_artifact(root, plan, records)
        wrote_terminal_record = True
        if not record['valid']:
            reason = record.get('invalid_reason', 'unknown')
            print('STAGE_INVALID '+json.dumps(dict(unit_id=unit['unit_id'],seed=unit['seed'],
                  steps=record['steps'],state_ref=unit['state_ref'],reason=reason),
                  ensure_ascii=False),flush=True)
            if record['steps'] == 0:
                key = (unit['state_ref'], reason)
                entry_failures[key] = entry_failures.get(key, 0) + 1
                if entry_failures[key] >= 2:
                    print('STAGE_INVALID_STOP '+json.dumps(dict(state_ref=unit['state_ref'],
                          reason=reason,matching_failures=entry_failures[key]),
                          ensure_ascii=False),flush=True)
                    break
    if source_part is not None:
        finished={r['unit_id'] for r in records if r['valid'] or not plan.get('valid_unit_budget')}
        return dict(remaining_units=sum(u['unit_id'] not in finished for u in units))
    terminal_summary = read_stage_artifact(root, plan)
    if terminal_summary.get('remaining_units') == 0:
        artifact_path = root/'stage_diagnostics.json'
        try:
            payload = json.loads(artifact_path.read_text(encoding='utf-8'))
        except (OSError, ValueError, TypeError):
            payload = {}
        existing = payload.get('execution_summary') if isinstance(payload, dict) else None
        if wrote_terminal_record or not (
                isinstance(existing, dict)
                and existing.get('schema') == 'b1k2026-execution-summary-v1'):
            try:
                if plan.get('stage_chunk_ack') is True:
                    from .execution_summary_adapter import summarize_stage_diagnostics
                    execution_summary = summarize_stage_diagnostics(artifact_path)
                else:
                    execution_summary = dict(
                        schema='b1k2026-execution-summary-v1', status='incomplete',
                        coverage=dict(listed_episodes=len(records), complete_episodes=0),
                        episodes=[], unknown=['stage_action_evidence_not_recorded'])
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                execution_summary = dict(
                    schema='b1k2026-execution-summary-v1', status='incomplete',
                    coverage=dict(listed_episodes=len(records), complete_episodes=0),
                    episodes=[], unknown=['terminal_execution_evidence_unavailable'])
            write_stage_artifact(root, plan, records, execution_summary=execution_summary)
    return read_stage_artifact(root, plan)
