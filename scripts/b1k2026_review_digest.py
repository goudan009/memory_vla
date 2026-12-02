"""Compact, CPU-only review of existing native B1K-2026 stage traces.
No model, video decoding, new evaluations, or automatic failure labels.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def joint_evidence(data, pairs, bounds):
    """Pairs come from the existing verified mapping reader, not guessed indices."""
    rows = []
    for i, j, group, name in pairs:
        p, c, q = (data['prediction'][:, i], data['command'][:, i], data['qpos'][:, j])
        tick = data['tick']
        lo, hi = bounds[i]
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError('invalid joint limits')
        clipped = np.clip(c, lo, hi)
        overshoot = np.abs(c-clipped)
        predicted_overshoot = np.abs(p-np.clip(p, lo, hi))
        def roughness(x):
            return float(np.quantile(np.abs(np.diff(x, n=2)), .95)) if len(x) >= 3 else None
        k = int(np.argmax(overshoot))
        rows.append(dict(joint=name, group=group, samples=len(c),
            prediction_command_max_rad=float(np.max(np.abs(p-c))),
            prediction_outside_steps=int(np.count_nonzero(predicted_overshoot > 1e-5)),
            command_outside_steps=int(np.count_nonzero(overshoot > 1e-5)),
            max_overshoot_rad=float(overshoot[k]),
            peak_overshoot_tick=int(tick[k]) if overshoot[k] > 1e-5 else None,
            near_limit_at_overshoot_steps=int(np.count_nonzero((overshoot > 1e-5) & (np.abs(q-clipped) <= .001))),
            raw_residual_mae_rad=float(np.mean(np.abs(c-q))),
            clipped_reference_mae_rad=float(np.mean(np.abs(clipped-q))),
            prediction_second_diff_p95_rad=roughness(p), command_second_diff_p95_rad=roughness(c),
            measured_second_diff_p95_rad=roughness(q)))
    return rows


def recommend(units, count=6):
    """Diverse review candidates, never a random sample or prevalence estimate."""
    available = [u for u in units if u.get('video')]
    chosen = []
    def add(pool, reason, key=None):
        pool = [u for u in pool if not any(x['id'] == u['id'] for x in chosen)]
        if len(chosen) < count and pool:
            u = max(pool, key=key) if key else pool[0]
            chosen.append(dict(id=u['id'], seed=u['seed'], video=u['video'], reason=reason))
    def severity(u):
        return max((j.get('max_overshoot_rad') or 0 for j in u['joints']), default=0)
    for stage in sorted({u['stage'] for u in available}):
        failures = sorted([u for u in available if u['stage'] == stage and not u['success']], key=severity)
        if failures:
            add([failures[len(failures)//2]], 'median_overshoot_failure_example')
    add([u for u in available if u['success']], 'success_comparison')
    for field, reason in [('max_overshoot_rad', 'large_limit_violation'),
                          ('measured_second_diff_p95_rad', 'large_measured_second_difference'),
                          ('clipped_reference_mae_rad', 'large_reference_residual')]:
        pool = [u for u in available if any((j.get(field) or 0) > 0 for j in u['joints'])]
        add(pool, reason, lambda u: max((j.get(field) or 0) for j in u['joints']))
    for u in available:
        add([u], 'additional_example')
    return chosen


def aggregate(units):
    """Keep different stage/checkpoint populations separate; no inferred diagnoses."""
    grouped = defaultdict(list)
    for u in units:
        grouped[(u['checkpoint_sha256'], u['stage'])].append(u)
    groups = []
    for (checkpoint, stage), members in sorted(grouped.items()):
        joints = defaultdict(list)
        for u in members:
            for j in u['joints']:
                joints[j['joint']].append((u, j))
        rows = []
        for name, items in sorted(joints.items()):
            samples = sum(j['samples'] for _, j in items)
            peak_u, peak = max(items, key=lambda item: item[1]['max_overshoot_rad'])
            rows.append(dict(joint=name, group=peak['group'], samples=samples,
                affected_units=sum(j['command_outside_steps'] > 0 for _, j in items),
                analyzed_units=len(items),
                command_outside_steps=sum(j['command_outside_steps'] for _, j in items),
                prediction_outside_steps=sum(j['prediction_outside_steps'] for _, j in items),
                near_limit_at_overshoot_steps=sum(j['near_limit_at_overshoot_steps'] for _, j in items),
                max_overshoot_rad=peak['max_overshoot_rad'],
                peak_unit=peak_u['id'] if peak['peak_overshoot_tick'] is not None else None,
                peak_tick=peak['peak_overshoot_tick'],
                raw_residual_mae_rad=sum(j['raw_residual_mae_rad']*j['samples'] for _, j in items)/samples,
                clipped_reference_mae_rad=sum(j['clipped_reference_mae_rad']*j['samples'] for _, j in items)/samples,
                median_unit_measured_second_diff_p95_rad=median_available(
                    [j['measured_second_diff_p95_rad'] for _, j in items]),
                median_unit_prediction_second_diff_p95_rad=median_available(
                    [j['prediction_second_diff_p95_rad'] for _, j in items])))
        groups.append(dict(checkpoint_sha256=checkpoint, stage=stage,
            analyzed_units=len(members), success_among_analyzed=sum(u['success'] for u in members),
            joints=rows))
    return groups


def median_available(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def digest(root, mapping):
    # Reuse the production trace parser and mapping contract; no plotting.
    try:
        from .plot_b1k2026_stage_actions import read_trace, record_identity, read_mapping
    except ImportError:
        from plot_b1k2026_stage_actions import read_trace, record_identity, read_mapping
    pairs = read_mapping(mapping)
    channels = json.loads(mapping.read_text())['action_channels']
    bounds = {r['action_index']: r['joint_position_limits_rad'] for r in channels if r['group'] in ('torso', 'left_arm', 'right_arm')}
    units, missing = [], []
    total_valid = invalid = 0
    children = sorted(p for p in root.glob('env*') if (p/'stage_diagnostics.json').is_file())
    for env in children or [root]:
        d = json.loads((env/'stage_diagnostics.json').read_text())
        plan = d['plan']
        planned = {u['unit_id']: u for u in plan['units']}
        for original in d['records']:
            if not original['valid']:
                invalid += 1
                continue
            total_valid += 1
            unit = original['unit_id']
            attempt = original.get('attempt_index', 1)
            stem = unit + (f'-retry{attempt:03d}' if attempt > 1 else '')
            ident = env.name+'/'+stem
            try:
                if Path(stem).name != stem:
                    raise ValueError('invalid unit identity')
                record = record_identity(original, planned)
                path = env/'progress'/(stem+'.jsonl')
                with path.open() as f:
                    start = json.loads(f.readline())
                if not plan.get('checkpoint_sha256') or start.get('checkpoint_sha256') != plan['checkpoint_sha256']:
                    raise ValueError('checkpoint identity mismatch')
                data = read_trace(path, record)
                ref = record.get('video_ref')
                video = None
                if ref:
                    candidate = (env/ref).resolve()
                    if candidate.is_relative_to(env.resolve()) and candidate.is_file():
                        video = str(candidate.relative_to(root.resolve()))
                units.append(dict(id=ident, seed=record['seed'], success=record['sequence_success'],
                    stage='+'.join(s['stage_id'] for s in record['stages']), steps=record['steps'],
                    checkpoint_sha256=plan['checkpoint_sha256'], video=video,
                    trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), joints=joint_evidence(data, pairs, bounds)))
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                missing.append(dict(id=ident, reason=str(exc)))
    return dict(schema='b1k2026-stage-review-v1', source=str(root), valid_records=total_valid,
        invalid_records=invalid, analyzed_records=len(units), missing=missing,
        mapping_sha256=hashlib.sha256(mapping.read_bytes()).hexdigest(),
        groups=aggregate(units), units=units, review_examples=recommend(units), limitations=[
            'Second difference is descriptive, not a calibrated jitter classification.',
            'Clipped reference is calculated, not the actual controller internal target.',
            'Raw diffusion chunks and exact video frame mapping are not inferred.',
            'Review examples are deliberately selected, not representative statistics.',
            'Group success counts describe analyzed traces only; use official records for success rates.',
            'Median unit P95 is not pooled P95; missing traces are not counted as clean.',
            'No causal failure labels or official success criteria are changed.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('eval_root', type=Path)
    parser.add_argument('--verified-mapping', type=Path, required=True)
    args = parser.parse_args()
    report = digest(args.eval_root, args.verified_mapping)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    raise SystemExit(0 if report['analyzed_records'] and not report['missing'] else 1)
