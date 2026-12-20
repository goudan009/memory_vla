"""Native artifact mapping for the shared, CPU-only archive timer."""
import json
import math
from pathlib import Path


def trainer_loss_summary(data):
    """Retain the native Trainer's original reporting scale, including old runs."""
    groups = {}
    for line in data.splitlines():
        row = json.loads(line)
        if not isinstance(row.get('step'), int) or not isinstance(row.get('loss'), (int, float)):
            continue
        if not math.isfinite(row['loss']):
            continue
        groups.setdefault(max(0, row['step']-1)//1000, []).append(row)
    return dict(windows=[dict(range=f'{k*1000+1}–{(k+1)*1000}',records=len(rows),
        mean_loss=sum(r['loss'] for r in rows)/len(rows),
        complete=rows[0]['step'] == k*1000+10 and rows[-1]['step'] == (k+1)*1000 and len(rows) == 100)
        for k,rows in sorted(groups.items())])


def scan_training(common, args, root, device, state, archived, errors):
    try:
        rows = common.api(args.workbench, 'training/jobs', device='a100', benchmark='b1k2026')['jobs']
        for raw in rows:
            requested_engineering = (raw.get('category') == 'engineering_test'
                and raw.get('run') in getattr(args, 'refresh_run', []))
            if raw.get('category') not in ('formal_training', 'additive_training') and not requested_engineering:
                continue
            job = dict(raw, status=raw['state'])
            key = 'a100/'+common.safe(job['run'])+'/'+common.safe(job['arm'])
            previous = state['jobs'].get(key)
            current = common.fingerprint(job)
            if job['status'] in common.TERMINAL and (previous != current or job['run'] in getattr(args, 'refresh_run', [])):
                try:
                    detail = common.api(args.workbench, 'training/detail', device='a100',
                                        benchmark='b1k2026', run=job['run'])
                    plan = detail['configuration']
                    request = plan['request']
                    job['source'] = plan['adapter_root']
                    job['source_digest'] = Path(plan['adapter_root']).name
                    values = {**request, **request['finetune'],
                              **{'training.'+k: v for k, v in request.get('training', {}).items()}}
                    phase = plan.get('continuation')
                    initial = (dict(path=phase['parent_checkpoint'], sha256=phase['parent_checkpoint_sha256'],
                        initialization='additive phase; optimizer/RNG/cursor retained; explicit new scheduler',
                        lineage=phase) if phase else dict(path=request['base_checkpoint'], sha256=request['base_sha256'],
                        initialization='independent generic base; optimizer/scheduler reset'))
                    detail = dict(detail, training_parameters=dict(values=values, sources=['job.json','effective_config.yaml']),
                        initial_weights=initial)
                    common.archive(root, 'a100', device, job, detail)
                    archived.append(key)
                except Exception as error:
                    errors[key] = repr(error)
                    continue
            state['jobs'][key] = current
    except Exception as error:
        errors['b1k2026_training'] = repr(error)


def archive_evaluations(common, root, jobs):
    """Archive native terminal records and raw per-episode JSON, not videos."""
    by_output = {j.get('output'): j for j in jobs}
    artifacts = root/'Output/B1k2026/v0/v00'
    # Official checkpoints use train_official but have no training run identity.
    # Only numbered training runs belong in the per-training evidence archive.
    markers = list(artifacts.glob('train[0-9]*/step*/eval/task*/eval*/evaluation.json'))
    markers += list(artifacts.glob('train[0-9]*/continuations/append*/step*/eval/task*/eval*/evaluation.json'))
    markers += list(artifacts.glob('train[0-9]*/continuations/correction*/step*/eval/task*/eval*/evaluation.json'))
    for marker in markers:
        metadata = common.load(marker)
        job = by_output.get(str(marker.parent), {})
        if (job.get('state') and job['state'] not in common.EVALUATION_TERMINAL
                or metadata.get('state') not in common.EVALUATION_TERMINAL):
            continue
        run = common.safe(metadata['run_id'])
        checkpoint = metadata['checkpoint_id']
        if not checkpoint.startswith(run+'__step') or not metadata.get('checkpoint_sha256'):
            raise ValueError('native evaluation checkpoint identity missing')
        key = common.sha(marker.relative_to(root).as_posix().encode())[:16]
        destination = root/common.REPORT/'runs/a100'/run/'baseline/native_evaluations'/key
        names = [marker, marker.parent/'job.json', marker.parent/'runner.json']
        names += [marker.parent/'stage_diagnostics.json']
        names += sorted(marker.parent.glob('json/*.json'))
        names += sorted(marker.parent.glob('progress/*.jsonl'))
        names += sorted(marker.parent.glob('env*/stage_diagnostics.json'))
        names += sorted(marker.parent.glob('env*/runner.json'))
        names += sorted(marker.parent.glob('env*/json/*.json'))
        names += sorted(marker.parent.glob('env*/progress/*.jsonl'))
        save = getattr(common, 'write_report_evidence', None)
        def archive_write(path, data):
            return common.write(path, data) if save is None else save(root, path, data)
        manifest = {}
        for path in names:
            if path.is_file() and not path.is_symlink():
                data = path.read_bytes()
                name = path.relative_to(marker.parent).as_posix()
                archive_write(destination/name, data)
                manifest[name] = dict(path=str(path), bytes=len(data), sha256=common.sha(data))
        archive_write(destination/'MANIFEST.json', common.encoded(dict(
            run_id=run, checkpoint_id=checkpoint, checkpoint_sha256=metadata['checkpoint_sha256'],
            workbench_job_id=metadata['workbench_job_id'], files=manifest)))


def report_evaluations(directory, fmt, *, entries=None, read_json=None):
    lines = ['', '### N1.7 原生闭环（按确切 checkpoint 归档）', '',
             '| Checkpoint | 作业 | 状态 | 有效回合 | 成功 | 平均 Q |',
             '| --- | --- | --- | ---: | ---: | ---: |']
    found = False
    notes = []
    results = directory/'native_evaluations'
    markers = sorted(results.glob('*/evaluation.json')) if entries is None else entries(results, '*/evaluation.json')
    for marker in markers:
        value = json.loads(marker.read_text()) if read_json is None else read_json(marker)
        if value.get('stage_protocol') == 'diagnostic-stage-v1':
            summary = value.get('stage_summary') or {}
            units = summary.get('units', [])
            valid = sum(u['valid'] for u in units)
            success = sum(u['success'] for u in units)
            invalid = summary.get('invalid_attempts', sum(u['invalid'] for u in units))
            smoke = value.get('engineering_smoke') is True
            label = '阶段诊断 · 工程冒烟，不入科研分母' if smoke else '阶段诊断（非完整任务成绩）'
            lines.append('| '+' | '.join(fmt(v) for v in (value['checkpoint_id'],value['workbench_job_id'],
                value.get('state'),valid,success,'不适用（'+label+'）'))+' |')
            notes += ['', f"作业 {value['workbench_job_id']}，{label}：成功 {success}/{valid} 有效；无效 {invalid}；未到达 "+
                      str(sum(s['not_reached'] for s in summary.get('stages',[])))+'。', '']
            found = True
            continue
        # Official metrics are only emitted for completed evaluator episodes.
        rows = [r for r in (value.get('metrics') or []) if isinstance(r.get('success'), bool)]
        scores = [r['q_score'] for r in rows if isinstance(r.get('q_score'), (int, float))]
        lines.append('| '+' | '.join(fmt(v) for v in (value['checkpoint_id'], value['workbench_job_id'],
            value.get('state'), len(rows), sum(r['success'] for r in rows),
            sum(scores)/len(scores) if scores else None))+' |')
        found = True
    if not found:
        lines.append('| 尚无终态闭环归档 | 未记录 | 待完成 | 未记录 | 未记录 | 未记录 |')
    lines += notes
    lines += ['', '固定验证集归一化/物理动作误差、动作抖动和关键阶段：只报告真实记录；缺失时为待完成，不能用训练 Loss 或 Q 推算。']
    return lines
