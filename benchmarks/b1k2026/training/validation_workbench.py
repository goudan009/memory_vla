"""N1.7 plans/results adapted to the existing shared Benchmark job lifecycle."""
import hashlib
import json
import re
import os
from pathlib import Path
import shlex
import subprocess

from benchmarks.b1k2026.training.validation import (PROTOCOL, SEED, FIXED_MODE, FIXED_VALIDATION_EPISODES,
    verify_fixed_split, processor_hashes, verify_fixed_identity)

SOURCES = ['benchmarks/b1k2026/training/validation.py',
    'benchmarks/b1k2026/training/validation_workbench.py',
    'benchmarks/b1k2026/training/stage_submission.py',
    'benchmarks/b1k2026/stages/catalog.py','benchmarks/b1k2026/stages/registry.py',
    'benchmarks/b1k2026/stages/request.py','benchmarks/b1k2026/stages/planning.py',
    'benchmarks/b1k2026/data/manifest.py','benchmarks/b1k2026/data/audit.py','benchmarks/b1k2026/contracts.py',
    'workbench/jobs/benchmarks.py','workbench/jobs/benchmark_worker.py']


def shared_manager(training):
    from workbench.jobs.benchmarks import BenchmarkManager
    manager=BenchmarkManager(training.root)
    manager.training_adapter=training
    manager.runs=training.experiment_root/'outputs/benchmarks/web'
    return manager


def prepare(manager, request):
    from workbench.jobs.benchmarks import local_gpus
    from benchmarks.b1k2026.data.manifest import digest
    allowed={'kind','run','checkpoint','gpu','notes','expected_checkpoint_sha256'}
    strict = request.get('mode') == FIXED_MODE
    if strict:
        allowed = {'kind','mode','run','step','gpu','notes','expected_checkpoint_sha256',
                   'expected_data_manifest_sha256'}
        if (set(request) not in (allowed, allowed | {'expected_validation_sha256'})
                or not re.fullmatch(r'b1k2026__v0__v(?:00|01|02|03|04)__train[0-9]{3,}', str(request['run']))
                or type(request['step']) is not int or request['step'] < 1
                or type(request['gpu']) is not int or request['gpu'] not in range(4)
                or not all(isinstance(request[k], str) and re.fullmatch(r'[0-9a-f]{64}', request[k])
                           for k in ('expected_checkpoint_sha256', 'expected_data_manifest_sha256'))):
            raise ValueError('fixed validation requires registered run, step, checkpoint and manifest SHA')
    elif set(request)-allowed: raise ValueError('不支持的固定验证参数')
    training=manager.training_adapter
    job, plan=training._job({'run':request.get('run')})
    from benchmarks.b1k2026.training.stage_submission import require_native_validation_plan
    stage_plan = plan if plan.get('stage_binding') is not None else None
    if stage_plan is None or not plan.get('training_protocol'):
        require_native_validation_plan(plan)
    checkpoints=training._checkpoints(job,plan)
    if strict:
        require_native_validation_plan(plan)
        if plan['run_id'] != request['run']:
            raise ValueError('fixed validation training identity mismatch')
        candidates = [c for c in checkpoints if c['step'] == request['step'] and c['sha'] == request['expected_checkpoint_sha256']]
        checkpoint = candidates[0] if len(candidates) == 1 else None
    else:
        checkpoint=next((c for c in checkpoints if c['path']==request.get('checkpoint')),None)
    if checkpoint is None: raise ValueError('请选择该训练已发布的完整 checkpoint')
    if request.get('expected_checkpoint_sha256') not in (None,checkpoint['sha']):
        raise ValueError('checkpoint摘要已变化，请重新检查配置')
    manifest_path=Path(plan['request']['data_manifest'])
    manifest=json.loads(manifest_path.read_text())
    if strict:
        if (digest(manifest_path) != plan.get('data_manifest_sha256')
                or plan.get('data_manifest_sha256') != request['expected_data_manifest_sha256']):
            raise ValueError('fixed validation manifest differs from frozen training manifest')
        verify_fixed_split(manifest)
    if stage_plan is not None:
        from benchmarks.b1k2026.training.stage_submission import validate_stage_training_plan
        validate_stage_training_plan(stage_plan, manifest)
    # Like training preview, use the registered native environment for Arrow
    # dataset checks; the control server intentionally has no model dependencies.
    subprocess.check_call([str(training.python),'-c',
        'import sys;from benchmarks.b1k2026.data.manifest import verify_manifest;verify_manifest(sys.argv[1])',
        str(manifest_path)],env={**os.environ,'PYTHONPATH':os.pathsep.join((str(training.root),str(training.root/'src')))},timeout=120)
    if len(manifest['views']['validation']['episodes']) != 20:
        raise ValueError('固定验证必须使用原20条预留Episode')
    gpu=request.get('gpu',0)
    if type(gpu) is not int or gpu<0: raise ValueError('GPU编号不正确')
    device=next((g for g in local_gpus() if g['index']==gpu),None)
    if device is None: raise ValueError('验证GPU不存在')
    notes=request.get('notes','N1.7固定验证集：20 Episode × 5位置，seed42')
    if not isinstance(notes,str) or len(notes)>500: raise ValueError('验证备注最多500字')
    spec=dict(protocol=PROTOCOL,training_run=plan['run_id'],training_output=str(job),checkpoint=checkpoint['path'],
        checkpoint_sha256=checkpoint['sha'],data_manifest=plan['request']['data_manifest'],
        data_manifest_sha256=digest(plan['request']['data_manifest']),upstream=str(training.upstream),
        video_backend=plan['request'].get('video_backend','torchcodec'),seed=SEED)
    if strict:
        from benchmarks.b1k2026.contracts import inspect_inference_checkpoint
        identity = inspect_inference_checkpoint(checkpoint['path'])
        spec.update(mode=FIXED_MODE, step=checkpoint['step'],
                    processor_sha256=processor_hashes(checkpoint['path']))
        if spec['data_manifest_sha256'] != request['expected_data_manifest_sha256']:
            raise ValueError('fixed validation manifest changed during verification')
        verify_fixed_identity(spec, identity, manifest)
    source_files = SOURCES
    if stage_plan is not None:
        from benchmarks.b1k2026.training.stage_submission import STAGE_SOURCE_FILES
        from benchmarks.b1k2026.training.stage_validation import PROTOCOL as STAGE_PROTOCOL
        spec.update(protocol=STAGE_PROTOCOL, stage_training_plan={key:stage_plan[key] for key in
            ('training_protocol', 'stage_binding', 'adapter_source_sha256', 'request', 'data_manifest_sha256', 'source_revision')})
        if stage_plan.get('stage_acceptance') is not None:
            spec['stage_training_plan']['stage_acceptance'] = stage_plan['stage_acceptance']
        if stage_plan.get('continuation'):
            for key in ('continuation','run_id','version','batch','optimizer_steps','recipe_sha256'):
                spec['stage_training_plan'][key] = stage_plan[key]
        source_files = sorted(set(SOURCES) | set(STAGE_SOURCE_FILES))
        if plan['request'].get('paired_baseline') is not None:
            from .paired_baseline import SOURCE
            source_files = sorted(set(source_files) | {SOURCE})
    from benchmarks.b1k2026.training import action_zscore
    if plan['request'].get('paired_baseline') == action_zscore.RECIPE:
        source_files = sorted(set(source_files) | {action_zscore.SOURCE})
    config=dict(kind='n17_validation',benchmark='b1k2026',gpu=gpu,notes=notes,
        training_run=plan.get('workbench_job_id',plan['run_id']),checkpoint=checkpoint['path'],checkpoint_sha256=checkpoint['sha'],
        step=checkpoint['step'],protocol=PROTOCOL,seed=SEED,episodes=20,anchors_per_episode=5)
    if stage_plan is not None:
        config.update(protocol=spec['protocol'], stage_binding_sha256=stage_plan['stage_binding']['binding_sha256'])
    argv=[str(training.python),'-m','benchmarks.b1k2026.training.validation',
        '--spec','{run}/validation-spec.json','--output','{run}/validation.json']
    stages=[dict(name='N1.7固定验证',argv=argv,report='validation.json',
                 spec_file='validation-spec.json',spec=spec)]
    if strict:
        source_files = sorted(set(source_files) | {'benchmarks/b1k2026/training/workbench.py'})
        config.update(mode=FIXED_MODE, data_manifest_sha256=spec['data_manifest_sha256'],
                      validation_episodes=FIXED_VALIDATION_EPISODES, processor_sha256=spec['processor_sha256'])
        spec['source_sha256'] = {name: digest(training.root/name) for name in source_files}
        if training.device.get('device_id') == 'a100':
            snapshot = json.loads((training.root/'web_source_manifest.json').read_text())
            if (not re.fullmatch(r'[0-9a-f]{64}', str(snapshot.get('digest', '')))
                    or not re.fullmatch(r'[0-9a-f]{40}', str(snapshot.get('source_commit', '')))
                    or any(snapshot['files'].get(name) != sha for name, sha in spec['source_sha256'].items())):
                raise ValueError('fixed validation immutable source snapshot mismatch')
            spec.update(source_snapshot_sha256=snapshot['digest'], source_commit=snapshot['source_commit'])
        binding = hashlib.sha256(json.dumps(dict(config=config, stages=stages), sort_keys=True,
                            ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        if 'expected_validation_sha256' in request and request['expected_validation_sha256'] != binding:
            raise ValueError('fixed validation preview changed; obtain a fresh preview')
        config['validation_sha256'] = binding
    return dict(config=config,title='N1.7 · 固定验证 · step'+str(checkpoint['step']),
        stages=stages,gpu=device,required_free_mb=20000,ready=device['free_mb']>=20000,
        commands=[shlex.join(argv)],source_files=source_files,
        environment=dict(HF_HUB_CACHE='/nvme3/models/.hf-cache/hub',
            GROOT_HF_LOCAL_FIRST='1',GROOT_PATCH_MISTRAL='1',
            **training.device.get('environment',{})))


# Only trusted, fixed contract error messages and narrow traceback locations
# are exposed through the exact registered remote-job diagnostic readback.
_GROUPED_ERRORS = {
    'registered source model/control identity is incomplete',
    'registered A100 checkpoint identity changed', 'invalid pinned processor path',
    'pinned N1.7 processor source hash mismatch', 'source language.text_prompt unavailable',
    'target checkpoint does not implement the registered 1x16 temporal contract',
    'grouped repeats missing or inconsistent', 'NPZ changed immediately before native decode',
    'transferred NPZ differs from exact native observation fingerprint', 'invalid grouped repeat',
    'official native decoder returned incomplete action groups',
    'official native decoder returned invalid physical action interface',
    'official native decoder action group shape/finite contract failed',
    'published grouped manifest file hash mismatch', 'invalid bounded grouped anchor manifest',
    'grouped source evaluation identity mismatch', 'grouped exact observation request identity mismatch',
    'remote grouped NPZ hash/size mismatch', 'remote grouped NPZ total size mismatch',
    'grouped input differs from exact preview manifest',
}


def safe_validation_log(log):
    lines = []
    for line in str(log)[-32000:].splitlines():
        if re.fullmatch(r'[a-zA-Z0-9_.-]{1,100}\.py:\d{1,7}',line):
            lines.append(line)
            continue
        match = re.fullmatch(r'\s*File "[^"\n]*/([a-zA-Z0-9_.-]{1,100}\.py)", line (\d{1,7})(?:, in [a-zA-Z0-9_<>]+)?', line)
        if match:
            lines.append(f'{match[1]}:{match[2]}')
            continue
        match = re.fullmatch(r'(?:[a-zA-Z0-9_.]+\.)?([a-zA-Z][a-zA-Z0-9_]*(?:Error|Exception)):\s*(.*)', line)
        if not match: continue
        name,message=match.groups()
        if message in _GROUPED_ERRORS or (name=='ModuleNotFoundError' and
                re.fullmatch(r"No module named '[a-zA-Z0-9_.]{1,120}'", message)):
            lines.append(name+': '+message)
        elif 'CUDA out of memory' in message:
            lines.append(name+': CUDA out of memory')
        else:
            lines.append(name+': [detail omitted]')
    return '\n'.join(lines[-30:])[-4000:]


def safe_grouped_job(row):
    config=row.get('config') or {}
    value={k:row[k] for k in ('id','kind','status','created_at','returncode','completed','total') if k in row}
    value['config']={k:config[k] for k in ('kind','mode','benchmark','run_id','step','gpu',
                                          'checkpoint_sha256','input_manifest_sha256') if k in config}
    if row.get('stage') == '独立观测锚点 GR00T N1.7 解码':
        value['stage']=row['stage']
    value['validation_log_tail']=safe_validation_log(row.get('validation_log_tail',''))
    return value


def records(training, run):
    manager=shared_manager(training)
    rows, results, logs, grouped_rows, grouped_results = [], [], [], [], []
    # Do not scan legacy benchmark reports or load unrelated model resources.
    for path in manager.runs.glob('*/plan.json'):
        plan=json.loads(path.read_text())
        config = plan.get('config') or {}
        is_grouped = config.get('kind') == 'b1k2026_grouped_remote'
        bound_run = config.get('training_run') or config.get('run_id')
        if config.get('kind') not in ('n17_validation', 'b1k2026_grouped_remote') or bound_run != run:
            continue
        detail=manager.detail({'run':path.parent.name})
        row=detail['job']
        if is_grouped:
            row = dict(row, validation_log_tail=safe_validation_log(detail['log']))
        progress=path.parent/'validation.progress.json'
        if progress.is_file(): row=dict(row,progress=json.loads(progress.read_text()))
        (grouped_rows if is_grouped else rows).append(row)
        for report in detail['reports']:
            if report['data'].get('passed') is True:
                (grouped_results if is_grouped else results).append(dict(report['data'],job_id=row['id']))
        logs.append(row['id']+' · '+row['status']+'\n'+detail['log'])
    return dict(jobs=sorted(rows,key=lambda r:r['created_at'],reverse=True),
                results=sorted(results,key=lambda r:r['step']),
                grouped_jobs=sorted(grouped_rows,key=lambda r:r['created_at'],reverse=True),
                grouped_results=grouped_results, log_tail='\n'.join(logs)[-16000:])
