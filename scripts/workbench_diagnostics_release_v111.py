"""Bounded read-only release evidence and exact backups; no job controls."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/workbench/diagnostics-v111'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    evidence = {}
    for name, route in {
        'services': '/api/services',
        'evaluation': '/api/launch/jobs?device=local&benchmark=b1k2026',
        'benchmarks': '/api/benchmarks/jobs',
        'training-a100': '/api/training/jobs?device=a100&benchmark=b1k2026',
        'inference-a100': '/api/inference/jobs?device=a100&benchmark=b1k2026',
        'inference-local': '/api/inference/jobs?device=local&benchmark=b1k2026',
        'auto': '/api/training/auto-evaluation',
    }.items():
        with urlopen('http://127.0.0.1:8765' + route, timeout=60) as response:
            raw = response.read()
        (OUT / (name + '-before.json')).write_bytes(raw)
        data = json.loads(raw)
        rows = data.get('jobs', [])
        active = [r for r in rows if r.get('state', r.get('status')) in
                  ('running','starting','queued','loading','ready','stopping','submitting','waiting')]
        paused = [r for r in rows if r.get('id') == '2978a76a4f85']
        evidence[name] = dict(count=len(rows), active=[{k:r.get(k) for k in
            ('id','state','status','pid','process_start','output','folder')} for r in active], paused=paused)
        if name == 'services': evidence[name] = data
    service = subprocess.check_output(['systemctl','--user','show','memory-vla-web-8765.service',
        '--property=MainPID,ExecStart,KillMode,ActiveState,SubState,FragmentPath,ControlGroup'], text=True)
    evidence['service'] = service
    paths = ['workbench/api/server.py','workbench/ui/result_viewer.html',
             'workbench/artifacts/episode_diagnostics.py','workbench/ui/workbench_adapters.js',
             'workbench/ui/benchmark_workbench.js',
             'outputs/shared/web_launch/evaluation_jobs.json',
             'outputs/shared/web_launch/inference_jobs.json']
    paused_root = ROOT / 'Output/B1k2026/v0/v01/train001/step020000/eval/task040/eval012'
    paths += [str(p.relative_to(ROOT)) for p in paused_root.rglob('*') if p.is_file() and
              (p.suffix in ('.json','.jsonl') or p.name.endswith('.pid'))]
    manifest = []
    for relative in paths:
        src = ROOT / relative
        if not src.is_file(): continue
        dst = OUT / 'backup' / relative
        if dst.exists(): raise FileExistsError(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        sha = hashlib.sha256(src.read_bytes()).hexdigest()
        assert sha == hashlib.sha256(dst.read_bytes()).hexdigest()
        manifest.append(dict(file=relative, size=src.stat().st_size, sha256=sha))
    evidence['backup_manifest'] = manifest
    (OUT / 'preflight.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+'\n')
    for name, item in evidence.items():
        if name not in ('backup_manifest', 'services'): print(name, json.dumps(item, ensure_ascii=False)[:5000])
    print('services', json.dumps(evidence['services'], ensure_ascii=False))
    print('verified backup files', len(manifest))


if __name__ == '__main__':
    main()
