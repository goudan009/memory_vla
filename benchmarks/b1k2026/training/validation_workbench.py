"""N1.7 plans/results adapted to the existing shared Benchmark job lifecycle."""
import json
import os
from pathlib import Path
import shlex
import subprocess

from benchmarks.b1k2026.training.validation import PROTOCOL, SEED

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
    if set(request)-allowed: raise ValueError('不支持的固定验证参数')
    training=manager.training_adapter
    job, plan=training._job({'run':request.get('run')})
    from benchmarks.b1k2026.training.stage_submission import require_native_validation_plan
    stage_plan = plan if plan.get('stage_binding') is not None else None
    if stage_plan is None or not plan.get('training_protocol'):
        require_native_validation_plan(plan)
    checkpoints=training._checkpoints(job,plan)
    checkpoint=next((c for c in checkpoints if c['path']==request.get('checkpoint')),None)
    if checkpoint is None: raise ValueError('请选择该训练已发布的完整 checkpoint')
    if request.get('expected_checkpoint_sha256') not in (None,checkpoint['sha']):
        raise ValueError('checkpoint摘要已变化，请重新检查配置')
    manifest_path=Path(plan['request']['data_manifest'])
    manifest=json.loads(manifest_path.read_text())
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
    return dict(config=config,title='N1.7 · 固定验证 · step'+str(checkpoint['step']),
        stages=stages,gpu=device,required_free_mb=20000,ready=device['free_mb']>=20000,
        commands=[shlex.join(argv)],source_files=source_files,
        environment=dict(HF_HUB_CACHE='/nvme3/models/.hf-cache/hub',
            GROOT_HF_LOCAL_FIRST='1',GROOT_PATCH_MISTRAL='1',
            **training.device.get('environment',{})))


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
