"""Single-writer diagnostic execution for an already frozen Workbench job.

Called only after manager validation of checkpoint, registry, snapshots, goals,
seed and source identity. Does not allocate jobs, load policies or enable a
capability. Terminal units survive pause/restart without duplicate sampling.
"""
import json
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
    finished = {row['unit_id'] for row in records}
    for unit in plan['units']:
        if unit['unit_id'] in finished:
            continue
        if cancelled():
            break
        try:
            initialize_unit(unit)
            record = run_stage_unit(unit, backend, execution=unit['execution'],
                budgets=unit['budgets'], hold_steps=unit['hold_steps'])
        finally:
            finalize_unit(unit)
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
        records.append(record)
        write_stage_artifact(root, plan, records)
    return read_stage_artifact(root, plan)
