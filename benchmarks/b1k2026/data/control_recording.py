"""Verify synchronized physical recordings without rerunning the simulator.

A recording certificate is not a training dataset or a training authorization.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np

JOB = re.compile(r'\d{8}-\d{6}-[a-f0-9]{8}')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def regular(path):
    require(path.is_file() and not path.is_symlink(), 'missing/nonregular artifact: ' + path.name)
    return path


def audit(project, job_id):
    require(isinstance(job_id, str) and JOB.fullmatch(job_id), 'invalid native job ID')
    project = Path(project).resolve(strict=True)
    directory = project / 'outputs/benchmarks/web' / job_id
    require(directory.resolve(strict=True) == directory and directory.is_dir(), 'invalid job directory')
    report_path = regular(directory / 'control-scope.json')
    spec_path = regular(directory / 'control-scope-spec.json')
    trace_path = regular(directory / 'control-scope.jsonl')
    video_path = regular(directory / 'control-scope.mp4')
    report, spec = (json.loads(p.read_text()) for p in (report_path, spec_path))
    require(report.get('protocol') == spec.get('mode') == 'control_scope_replay', 'wrong replay mode')
    require(report.get('spec') == spec, 'report/spec mismatch')
    require(all(report.get(k) is True for k in ('passed','valid','success','execution_verified'))
            and report.get('errors') == [], 'replay did not pass')
    require(report.get('training_ready') is False, 'unexpected training authorization')
    n = report.get('actual_control_actions')
    require(type(n) is int and 16 <= n <= 1200 and report.get('goal_hold', 0) >= 3
            and report.get('stop_reason') == 'goal_hold3', 'invalid terminal result')
    for key, low, high in [('initial_clearance_m', .2, .3),
                           ('max_frozen_joint_drift_rad', 0, .03),
                           ('max_base_drift_m', 0, .02),
                           ('max_base_rotation_rad', 0, math.radians(2))]:
        v = report.get(key)
        require(type(v) in (int,float) and math.isfinite(v) and low <= v <= high,
                'physical gate failed: ' + key)
    require(report.get('trace_sha256') == digest(trace_path)
            and report.get('video_sha256') == digest(video_path)
            and video_path.stat().st_size > 0, 'trace/video identity mismatch')
    candidate = spec['candidate']
    require(type(candidate['control_steps']) is int and n <= candidate['control_steps'] <= 1200,
            'candidate budget mismatch')
    for pk, sk in [('path','sha256'), ('source_report','source_report_sha256')]:
        path = Path(candidate[pk])
        require(path.is_absolute() and path.resolve(strict=True) == path
                and path.is_relative_to(project), 'source escapes project')
        require(digest(regular(path)) == candidate[sk], 'source identity changed')
    c = json.loads(Path(candidate['path']).read_text())
    require(c.get('source_episode_id') == 8000 and c.get('kinematic_candidate') is True,
            'unsupported pilot source')
    recording = report.get('recording', {})
    require(recording.get('frame_count') == n and recording.get('directory') == 'recorded-frames',
            'recording count mismatch')
    frames = directory / 'recorded-frames'
    require(frames.is_dir() and not frames.is_symlink(), 'invalid recording directory')
    paths = sorted(frames.iterdir())
    require([p.name for p in paths] == [f'{i:06d}.npz' for i in range(n)], 'frame sequence mismatch')
    rows = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
    terminal = rows[-1] if rows else {}
    require(len(rows) == n+1 and terminal.get('event') == 'terminal'
            and terminal.get('control_tick') == n and terminal.get('valid') is True
            and terminal.get('success') is True, 'invalid terminal trace')
    entries, shapes = [], None
    for i, path in enumerate(paths):
        regular(path)
        require(path.stat().st_size <= 32*1024*1024, 'oversized frame')
        row = rows[i]
        require(row.get('event') == 'step' and row.get('control_tick') == i+1,
                'trace/frame index mismatch')
        with np.load(path, allow_pickle=False) as data:
            rgb = sorted(k for k in data.files if k.startswith('rgb.'))
            require(len(rgb) == 3 and set(data.files) == {'observation.state','action',*rgb},
                    'frame feature mismatch')
            q, a = data['observation.state'], data['action']
            require(q.shape == (61,) and a.shape == (23,)
                    and np.issubdtype(q.dtype, np.floating) and np.issubdtype(a.dtype, np.floating)
                    and np.isfinite(q).all() and np.isfinite(a).all(), 'invalid state/action')
            expected = np.asarray(row.get('action'), dtype=float)
            require(expected.shape == (23,) and np.array_equal(a.astype(float), expected),
                    'recorded action differs from executed action')
            require(np.allclose(a[:3],0,rtol=0,atol=1e-7), 'nonzero base action')
            current = {}
            for key in rgb:
                image = data[key]
                require(image.dtype == np.uint8 and image.ndim == 3 and image.shape[-1] == 3
                        and min(image.shape[:2]) > 0, 'invalid RGB')
                current[key] = list(image.shape)
            if shapes is None:
                shapes = current
            require(current == shapes, 'camera identity/shape changed')
        entries.append(dict(frame_index=i,file=path.name,sha256=digest(path)))
    require(all(r.get('goal') is True for r in rows[n-3:n]), 'terminal goal not sustained')
    return dict(schema='control-scope-recording-certificate-v1',job_id=job_id,
                report_sha256=digest(report_path),spec_sha256=digest(spec_path),
                trace_sha256=report['trace_sha256'],video_sha256=report['video_sha256'],
                source_episode_id=c['source_episode_id'],scope='right_only',frame_count=n,
                native_horizon=16,windows=n-15,camera_shapes=shapes,action_dim=23,state_dim=61,
                timing='pre-step observation/action; post-step physical trace',
                frames=entries,execution_verified=True,recording_verified=True,training_ready=False,
                limitations=['one pilot; split provenance and dataset publication not certified',
                             'training camera-feature mapping and video decode not certified'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--job-id',required=True)
    a = p.parse_args()
    certificate = audit(a.project,a.job_id)
    output = a.project.resolve()/'outputs/benchmarks/web'/a.job_id/'control-scope-recording-certificate.json'
    # Write once; no overwrite of prior evidence.
    with tempfile.NamedTemporaryFile('w',dir=output.parent,delete=False,encoding='utf8') as f:
        json.dump(certificate,f,allow_nan=False,ensure_ascii=False,indent=2)
        tmp = Path(f.name)
    try:
        os.link(tmp,output)
    finally:
        tmp.unlink()
    print(json.dumps({k:v for k,v in certificate.items() if k!='frames'},ensure_ascii=False))


if __name__ == '__main__':
    main()
