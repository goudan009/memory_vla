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
                       cancelled=lambda: False):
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
    if summary is not None:
        records = json.loads((root/'stage_diagnostics.json').read_text())['records']
    else:
        write_stage_artifact(root, plan, [])  # validate before touching physics
    finished = {row['unit_id'] for row in records if row['valid'] or not plan.get('valid_unit_budget')}
    for unit in plan['units']:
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
    return read_stage_artifact(root, plan)
