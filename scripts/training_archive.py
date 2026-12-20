"""Deterministic, read-only training evidence archive and optional Git publishing.

Run --once from a systemd timer. The initial scan baselines historical terminal
jobs; --backfill RUN explicitly imports an old run. New jobs and subsequent
stop/resume/finish events are captured automatically. No GPU actions or LLM calls.
"""
import argparse
import base64
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import fcntl
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REPORT = Path('reports/training')  # historical, already-reviewed archive
LOCAL_REPORT = Path('outputs/shared/training_archive/evidence')
# Live telemetry and patrol journals are not formal experiment evidence.
PUBLISH_PATHS = (str(REPORT),
                 ':(top,exclude)reports/training/device_status.json',
                 ':(top,exclude)reports/training/device_status.md',
                 ':(top,exclude)reports/training/sync_status.json',
                 ':(top,exclude,glob)reports/training/night-*/**')
STATE = Path('outputs/shared/training_archive/state.json')
TERMINAL = {'complete', 'completed', 'stopped', 'paused', 'failed', 'cancelled'}
EVALUATION_TERMINAL = TERMINAL | {'finished', 'interrupted', 'aborted', 'canceled'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == data:
        return
    pending = path.with_name(path.name+'.pending')
    pending.write_bytes(data)
    pending.replace(path)


def load(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def structured_history(root):
    if REPORT != Path('reports/training') or not (root/REPORT/'structured_evidence.json').is_file():
        return None
    from workbench.artifacts import historical_evidence_index
    return historical_evidence_index


def report_entries(root, directory, pattern):
    history = structured_history(root)
    if history is None:
        return sorted(directory.glob(pattern))
    return sorted(history.list_entries(root, directory, pattern))


def report_bytes(root, path, expected=None, linked_archive=None):
    if path.is_file():
        return path.read_bytes()
    history = structured_history(root)
    if history is not None:
        catalog_ref = history.pinned_reference(root, path)
        if catalog_ref is not None:
            return history.read_missing(root, path, expected)
    if linked_archive is not None:
        return linked_archive.read_missing(path, expected)
    raise FileNotFoundError('No registered report payload: ' + str(path))


def report_json(root, path, default=None):
    history = structured_history(root)
    if path.is_file() or (history is not None and history.pinned_reference(root, path) is not None):
        return json.loads(report_bytes(root, path))
    return default


def report_href(root, path, relative):
    history = structured_history(root)
    if path.is_file() or history is None:
        return relative
    reference = history.pinned_reference(root, path)
    if reference is None:
        return relative
    from urllib.parse import quote
    commit, original = reference
    pinned = quote(original, safe='/')
    return f'https://github.com/goudan009/memory_vla/blob/{commit}/{pinned}'


def write_report_evidence(root, path, data):
    history = structured_history(root)
    if history is not None and history.pinned_reference(root, path) is not None:
        archived = history.read_missing(root, path)
        if path.name == 'latest.json' and (archived != data or path.is_file()):
            # A new actual terminal capture may update the live pointer, not
            # the original indexed historical bytes.
            write(path, data)
            return
        if archived != data:
            raise ValueError('Cannot replace an immutable historical record: ' + str(path))
        if path.is_file() and path.read_bytes() != data:
            raise ValueError('Local report conflicts with the immutable historical record: ' + str(path))
        return
    write(path, data)


def safe(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+', value) or value in {'.', '..'}:
        raise ValueError('Invalid recorded path component: '+repr(value))
    return value


def api(base, action, *, _timeout=90, **query):
    url = base.rstrip('/')+'/api/'+action
    if query:
        url += '?'+urlencode(query)
    try:
        with build_opener(ProxyHandler({})).open(url, timeout=_timeout) as response:
            value = json.load(response)
    except HTTPError as error:
        body = error.read().decode(errors='replace')
        try:
            body = json.loads(body).get('error', body)
        except ValueError:
            pass
        raise RuntimeError(f'{action}: {body}') from error
    if value.get('error'):
        raise ValueError(value['error'])
    return value


def fingerprint(job):
    # Exclude ETA, process liveness and display fields that change each poll.
    return sha(encoded({k: job.get(k) for k in ('run', 'arm', 'status', 'step', 'max_steps',
        'source_digest', 'training_complete', 'checkpoint_interval', 'stop_after_step', 'resume','validation_revision')}))[:20]


def remote_snapshot(device, job):
    request = dict(output=job['output'], arm=safe(job['arm']), source=job.get('source'))
    if job.get('benchmark') == 'b1k2026':
        request['benchmark'] = 'b1k2026'
    script = 'REQUEST='+repr(request)+'\n'+(ROOT/'scripts/training_archive_remote.py').read_text()
    data = subprocess.check_output(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
        device['host'], 'python3 -'], input=script.encode(), timeout=240)
    packet = json.loads(gzip.decompress(data))
    files = {name: base64.b64decode(content) for name, content in packet['files'].items()}
    for name, data in files.items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Invalid collector path: '+name)
        if sha(data) != packet['origins'][name]['sha256']:
            raise ValueError('Collector checksum mismatch: '+name)
    manifest = json.loads(files.get('source/web_source_manifest.json', b'{}'))
    if manifest.get('digest') and job.get('source_digest') and manifest['digest'] != job['source_digest']:
        raise ValueError('Source snapshot does not match workbench source_digest')
    for name, expected in manifest.get('files', {}).items():
        if 'source/'+name in files and sha(files['source/'+name]) != expected:
            raise ValueError('Source file does not match frozen manifest: '+name)
    return files, packet['origins']


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def statistics(data, parameters):
    rows, incomplete = [], 0
    lines = data.splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            if i == len(lines)-1 and not data.endswith(b'\n'):
                incomplete += 1
                continue
            raise ValueError(f'Malformed metric record at line {i+1}')
        if row.get('kind') in (None, 'train') and isinstance(row.get('step'), int):
            rows.append(row)
    def loss(row):
        if 'loss' in row:
            return row['loss']
        if numeric((row.get('flow_loss') or {}).get('total')):
            return row['flow_loss']['total']
        if parameters.get('recipe') == 'native_random_v2' and numeric(row.get('fm')):
            return row['fm']
        weight = parameters.get('state_weight')
        if numeric(row.get('fm')) and numeric(row.get('state')) and numeric(weight):
            return row['fm']+weight*row['state']
        return None
    def mean(values):
        finite = [v for v in values if numeric(v)]
        return sum(finite)/len(finite) if finite else None
    steps = [r['step'] for r in rows]
    unique = sorted(set(steps))
    values = [loss(r) for r in rows]
    fields = defaultdict(list)
    epochs = defaultdict(list)
    for row in rows:
        epochs[str(row.get('epoch', 'unrecorded'))].append(loss(row))
        for key, value in row.items():
            if key in {'loss', 'fm', 'state', 'seconds', 'learning_rate', 'lr', 'gradient_norm',
                       'gradient_norm_after_clip', 'grad_norm', 'peak_allocated_gib', 'decisions_per_second_end_to_end',
                       'lr_used','global_gradient_norm','cuda_peak_bytes','samples_per_second','step_seconds'}:
                fields[key].append(value)
            elif isinstance(value, dict) and ('grad' in key or key in ('body_flow_mse', 'part_loss','flow_loss')):
                for sub, v in value.items():
                    fields[key+'.'+sub].append(v)
    coverage = {}
    for key, field in sorted(fields.items()):
        finite = [v for v in field if numeric(v)]
        coverage[key] = dict(finite=len(finite), zero=sum(v == 0 for v in finite),
            missing_or_nonfinite=len(rows)-len(finite), mean=mean(finite),
            minimum=min(finite) if finite else None, maximum=max(finite) if finite else None)
    return dict(records=len(rows), unique_steps=len(unique), first_step=min(steps) if steps else None,
        last_step=max(steps) if steps else None, duplicate_steps=len(steps)-len(unique),
        nonincreasing_transitions=sum(b <= a for a,b in zip(steps, steps[1:])),
        interior_missing_steps=sum(max(0,b-a-1) for a,b in zip(unique, unique[1:])),
        incomplete_tail_records=incomplete, finite_loss=sum(numeric(v) for v in values),
        loss_first100=mean(values[:100]), loss_last100=mean(values[-100:]),
        loss_min=min((v for v in values if numeric(v)), default=None),
        epochs={key:dict(records=len(v), mean_loss=mean(v)) for key,v in epochs.items()}, fields=coverage)


def archive(root, device_id, device, job, detail):
    run, arm = safe(job['run']), safe(job['arm'])
    directory = root/REPORT/'runs'/safe(device_id)/run/arm
    files, origins = remote_snapshot(device, job)
    parameters = (detail.get('training_parameters') or {}).get('values', {})
    metric = files.pop('metrics.jsonl', b'')
    metric_origin = origins.pop('metrics.jsonl', None)
    stats = statistics(metric, parameters)
    if job.get('benchmark') == 'b1k2026':
        from benchmarks.b1k2026.training.archive import trainer_loss_summary
        detail = dict(detail, trainer_loss=trainer_loss_summary(files.get('recorded/loss.jsonl', b'')))
    payload = dict(job=job, detail=detail, statistics=stats)
    for name in ('curve', 'loss_series', 'metrics','diagnostic_series','analysis_report'):
        payload['detail'] = {k:v for k,v in payload['detail'].items() if k != name}
    identity = encoded(origins)
    if job.get('benchmark') == 'b1k2026':
        identity += encoded(payload)  # New derived fields create a new immutable native snapshot.
    event_id = fingerprint(job)+'-'+sha(identity)[:12]
    event = directory/'events'/event_id
    files['workbench.json'] = encoded(payload)
    origins['workbench.json'] = dict(path='workbench training/jobs and training/detail', selection='JSON snapshot')
    parts = []
    lines = metric.splitlines(keepends=True)
    for offset in range(0, len(lines), 1000):
        data = b''.join(lines[offset:offset+1000])
        name = 'raw_metrics/'+sha(data)+'.jsonl'
        write(directory/name, data)
        parts.append(dict(path=name, bytes=len(data), sha256=sha(data), first_line=offset+1,
                          lines=min(1000, len(lines)-offset)))
    existing = report_json(root, event/'MANIFEST.json', {})
    manifest = dict(schema=1, device=device_id, run=run, arm=arm, event=event_id,
        captured_at=existing.get('captured_at', datetime.now(timezone.utc).isoformat()), metrics=dict(origin=metric_origin,
        bytes=len(metric), sha256=sha(metric), parts=parts), files={})
    for name, data in sorted(files.items()):
        write_report_evidence(root, event/name, data)
        manifest['files'][name] = dict(origin=origins[name], bytes=len(data), sha256=sha(data))
    write_report_evidence(root, event/'MANIFEST.json', encoded(manifest))
    latest = dict(event=event_id, run=run, arm=arm, device=device_id, job=job,
        parameters=parameters, parameter_sources=(detail.get('training_parameters') or {}).get('sources', []),
        initial_weights=detail.get('initial_weights'), statistics=stats,
        metrics_recorded=metric_origin is not None, checkpoints=detail.get('checkpoints', []))
    write_report_evidence(root, directory/'latest.json', encoded(latest))


def evaluations(root, jobs=()):
    """Archive terminal evaluations independently of training archive coverage."""
    known = defaultdict(list)
    for path in report_entries(root, root/REPORT/'runs', '*/*/*/latest.json'):
        known[report_json(root, path)['run']].append(path.parent)
    for path in sorted((root/'evaluation').glob('V_*/**/results.json')):
        if '.runtime' in path.parts:
            continue
        result_data = path.read_bytes()
        value = json.loads(result_data)
        job = next((j for j in jobs if j.get('output') == str(path.parent)), {})
        # A resumed evaluation may still have its previous interrupted summary.
        # Defer a new snapshot when the live workbench says it is active.
        if job.get('state') and job['state'] not in EVALUATION_TERMINAL:
            continue
        if value.get('status') not in EVALUATION_TERMINAL and job.get('state') not in EVALUATION_TERMINAL:
            continue
        identity = value.get('policy_identity') or value.get('configuration', {}).get('policy_identity') or {}
        checkpoint = identity.get('checkpoint')
        key = sha(str(path.relative_to(root)).encode())[:16]
        episode = path.parent/'episodes.jsonl'
        episode_data = episode.read_bytes() if episode.is_file() else None
        origin = dict(path=str(path.relative_to(root)), checkpoint=checkpoint,
            training_id=identity.get('training_id'),
            workbench_state=job.get('state'), workbench_job_id=job.get('id'),
            results_sha256=sha(result_data), episodes_sha256=sha(episode_data) if episode_data is not None else None)
        # Keep existing per-run links, and always publish an independent entry.
        destinations = [root/REPORT/'evaluations'/key] + [
            directory/'evaluations'/key for directory in known.get(identity.get('training_id'), [])]
        for dest in destinations:
            write_report_evidence(root, dest/'results.json', result_data)
            if episode_data is not None:
                write_report_evidence(root, dest/'episodes.jsonl', episode_data)
            write_report_evidence(root, dest/'origin.json', encoded(origin))


def fmt(value):
    if value is None:
        return '未记录'
    if isinstance(value, float):
        return f'{value:.8g}'
    if isinstance(value, (list, dict)):
        value = json.dumps(value, ensure_ascii=False)
    return str(value).replace('|', '\\|').replace('\n', ' ')



def render_run_report(root, directory, record):
    """Self-contained deterministic report. Never infer missing metrics."""
    event = directory/'events'/record['event']
    manifest = report_json(root, event/'MANIFEST.json', {})
    payload = report_json(root, event/'workbench.json', {})
    detail = payload.get('detail', {})
    job, params, stats = record['job'], record['parameters'], record['statistics']
    rec = event/'recorded/run'
    from urllib.parse import quote
    from workbench.artifacts.training_history_payloads import HistoricalTrainingPayloads
    archived = None

    def report_archive():
        nonlocal archived
        if archived is None:
            archived = HistoricalTrainingPayloads(root)
        return archived

    def archived_bytes(path, expected=None):
        try:
            return report_bytes(root, path, expected)
        except FileNotFoundError:
            history = structured_history(root)
            if REPORT != Path('reports/training') or (history is not None and history.pinned_reference(root, path) is not None):
                raise
            return report_archive().read_missing(path, expected)

    def recorded_json(path):
        relative = path.relative_to(event).as_posix()
        expected = manifest.get('files', {}).get(relative, {}).get('sha256')
        try:
            return json.loads(archived_bytes(path, expected))
        except FileNotFoundError:
            if expected and REPORT == Path('reports/training'):
                archive = report_archive()
                path_key = path.relative_to(archive.root / REPORT).as_posix()
                if path_key in archive.paths:
                    raise
            return {}

    def archive_href(path, relative):
        structured_link = report_href(root, path, relative)
        if structured_link != relative or path.is_file() or REPORT != Path('reports/training'):
            return structured_link
        archive = report_archive()
        key = path.relative_to(archive.root / REPORT).as_posix()
        if key not in archive.paths:
            return relative
        pinned = quote((REPORT / key).as_posix(), safe='/')
        return f'https://github.com/goudan009/memory_vla/blob/{archive.commit}/{pinned}'

    runtime = recorded_json(rec/'native_runtime.json')
    prepared = recorded_json(rec/'prepared/PREPARED.json')
    contract = recorded_json(rec/'native_contract.json')
    raw = b''.join(archived_bytes(directory/p['path'], p.get('sha256'))
                   for p in manifest.get('metrics', {}).get('parts', []))
    rows = []
    for line in raw.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue  # collector already checks interior corruption
        if row.get('kind') in (None, 'train') and isinstance(row.get('step'), int):
            rows.append(row)
    def val(row):
        if numeric(row.get('loss')):
            return row['loss']
        if numeric((row.get('flow_loss') or {}).get('total')):
            return row['flow_loss']['total']
        if params.get('recipe') == 'native_random_v2':
            return row.get('fm')
        if numeric(row.get('fm')) and numeric(row.get('state')) and numeric(params.get('state_weight')):
            return row['fm'] + params['state_weight']*row['state']
        return None
    def avg(values):
        values = [v for v in values if numeric(v)]
        return sum(values)/len(values) if values else None
    lines = ['# 训练分析报告', '', '由工作台归档程序生成；不含 AI 推断。缺失字段为未记录，不以零替代。', '',
             '## 1. 实验身份与权重', '',
             '| 字段 | 值 |', '| --- | --- |']
    def item(k,v):
        lines.append(f'| {fmt(k)} | {fmt(v)} |')
    for k,v in [('run',record['run']),('device',record['device']),('arm',record['arm']),
                ('status',job.get('status')),('step',job.get('step')),('目标步数',job.get('max_steps')),
                ('归档事件',record['event']),('归档时间',manifest.get('captured_at')),
                ('训练备注',job.get('notes')),('源码摘要',job.get('source_digest')),
                ('初始权重/续训',record.get('initial_weights'))]:
        item(k,v)
    lines += ['', '## 2. 实际训练配置', '', '配置来源：'+fmt(record.get('parameter_sources')), '',
              '| 参数 | 值 |','| --- | --- |']
    for k,v in sorted(params.items()):
        if k not in {'argv','env','source_manifest'}:
            item(k,v)
    lines += ['', '## 3. 实际运行与数据', '', '| 字段 | 值 |','| --- | --- |']
    for k,v in sorted(runtime.items()): item(k,v)
    for k in ('mode','train_frames','val_frames','train_valid_anchors','accepted_cells','hashes'):
        item('prepared.'+k, prepared.get(k))
    item('split',contract.get('split'))
    item('初始权重分片 SHA-256',contract.get('base_weights'))
    item('统计量来源',contract.get('statistics'))
    lines += ['', '## 4. 训练指标', '',
              '训练 Loss 为记录点/日志区间值；验证 Loss 单独列出。不同动作归一化、mask、噪声采样及数据划分下的 Loss 不宜直接比较。',
              '首尾统计为最多100条日志记录；日志间隔可能大于1步，步号间隔不等于丢失训练更新。', '',
              '| 字段 | 值 |','| --- | --- |']
    for k in ('records','first_step','last_step','duplicate_steps','nonincreasing_transitions',
              'interior_missing_steps','incomplete_tail_records','finite_loss','loss_first100','loss_last100','loss_min'):
        item(k,stats.get(k))
    lines += ['', '### 每1000 optimizer steps 的训练记录均值', '',
              '| 步数范围 | 记录数 | Loss | LR首值 | LR末值 | 梯度范数 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    groups = defaultdict(list)
    for row in rows:
        groups[max(0,row['step']-1)//1000].append(row)
    for k,group in sorted(groups.items()):
        lr = [r.get('lr_used', r.get('lr',r.get('learning_rate'))) for r in group
              if numeric(r.get('lr_used', r.get('lr',r.get('learning_rate'))))]
        values = [f'{k*1000+1}–{(k+1)*1000}',len(group),avg(val(r) for r in group),
                  lr[0] if lr else None,lr[-1] if lr else None,
                  avg(r.get('grad_norm',r.get('gradient_norm',r.get('global_gradient_norm'))) for r in group)]
        for name in ('base','torso','left_arm','right_arm','left_gripper','right_gripper'):
            values.append(avg((r.get('part_loss') or r.get('body_flow_mse') or r.get('flow_loss') or {}).get(name) for r in group))
        lines.append('| '+' | '.join(fmt(v) for v in values)+' |')
    lines += ['', '### 按实际 epoch 字段汇总', '', '| epoch | 记录数 | Loss |','| --- | ---: | ---: |']
    for k,v in stats.get('epochs',{}).items():
        lines.append('| '+' | '.join(fmt(x) for x in (k,v.get('records'),v.get('mean_loss')))+' |')
    if job.get('benchmark') == 'b1k2026':
        lines += ['', '### 原生 Trainer 日志 Loss（历史训练可用；不与分组 MSE 混算）', '',
                  '来自原始 loss.jsonl 的日志区间均值；每1000步按记录汇总，末尾不足1000步单独标记。', '',
                  '| 步数范围 | 日志记录数 | 平均 Loss | 完整窗口 |', '| --- | ---: | ---: | --- |']
        for window in detail.get('trainer_loss', {}).get('windows', []):
            lines.append('| '+' | '.join(fmt(window[k]) for k in ('range','records','mean_loss','complete'))+' |')
    lines += ['', '### 验证指标（独立于训练记录）', '', '| step | FM Loss | 样本数 |','| ---: | ---: | ---: |']
    validation = {r.get('step'):r for r in (detail.get('validation') or []) if isinstance(r,dict)}
    validation_files = set(rec.glob('validation-*.json'))
    if REPORT == Path('reports/training'):
        validation_files.update(event/name for name in manifest.get('files', {})
                                if re.fullmatch(r'recorded/run/validation-[A-Za-z0-9_.-]+\.json', name))
    for p in sorted(validation_files):
        v = recorded_json(p)
        if v:
            validation[v.get('step')] = v
    for step,v in sorted(validation.items(),key=lambda kv:str(kv[0]).zfill(12)):
        lines.append('| '+' | '.join(fmt(x) for x in (step,v.get('fm',v.get('validation_loss')),v.get('samples')))+' |')
    if not validation: lines.append('| 未记录 | 未记录 | 未记录 |')
    lines += ['', '### 指标覆盖', '', '| 字段 | 有限记录 | 缺失/非有限 | 均值 | 最小 | 最大 |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for k,v in stats.get('fields',{}).items():
        lines.append('| '+' | '.join(fmt(x) for x in (k,v['finite'],v['missing_or_nonfinite'],v['mean'],v['minimum'],v['maximum']))+' |')
    lines += ['', '## 5. Checkpoint', '', '| step | 路径 |','| ---: | --- |']
    for c in record.get('checkpoints',[]):
        lines.append('| '+' | '.join(fmt(x) for x in (c.get('step'),c.get('path')))+' |')
    lines += ['', '## 6. 闭环评估（仅明确绑定本 run 的终态记录）', '']
    found = False
    for p in report_entries(root, directory/'evaluations', '*/results.json'):
        v = report_json(root, p, {}); identity = v.get('policy_identity') or v.get('configuration',{}).get('policy_identity') or {}
        if identity.get('training_id') != record['run'] or not identity.get('checkpoint'):
            continue
        found = True
        origin = report_json(root, p.parent/'origin.json', {})
        lines += ['### '+fmt(origin.get('path')), '', '| 字段 | 值 |','| --- | --- |']
        for k,x in [('checkpoint',identity['checkpoint']),('状态',v.get('status')),
                    ('完成/计划',[v.get('completed_episodes'),v.get('requested_episodes')]),
                    ('成功/有效',[v.get('successful_episodes'),v.get('official_episodes')]),
                    ('Q Score',v.get('mean_q_score')),('Task Progress',v.get('mean_task_progress')),
                    ('实际评估配置',v.get('configuration'))]: item(k,x)
        ep = p.parent/'episodes.jsonl'
        if ep.is_file() or origin.get('episodes_sha256'):
            lines += ['', '| 回合 | instance | seed | 成功 | Q Score | Task Progress | 终止 |',
                      '| --- | --- | --- | --- | --- | --- | --- |']
            for line in report_bytes(root, ep, origin.get('episodes_sha256')).decode().splitlines():
                try: r=json.loads(line)
                except ValueError: continue
                lines.append('| '+' | '.join(fmt(r.get(k)) for k in
                    ('episode_index','instance_id','seed','success','q_score','task_progress','native_termination'))+' |')
        lines += ['']
    if not found and job.get('benchmark') != 'b1k2026':
        lines.append('尚未归档匹配的终态评估。训练结束不等于评估完成。')
    if job.get('benchmark') == 'b1k2026':
        from benchmarks.b1k2026.training.archive import report_evaluations
        lines.extend(report_evaluations(directory, fmt, entries=lambda d, pat: report_entries(root, d, pat),
                                        read_json=lambda p: report_json(root, p)))
    manifest_href = archive_href(event/'MANIFEST.json', f"events/{record['event']}/MANIFEST.json")
    workbench_href = archive_href(event/'workbench.json', f"events/{record['event']}/workbench.json")
    lines += ['', '## 7. 证据与局限', '',
              f'- [归档清单]({manifest_href})',
              f'- [工作台原始快照]({workbench_href})',
              '- 原始指标按清单中的 SHA-256 分片保存；日志只保存已声明范围。未记录的指标不作推断。',
              '- 归一化审计、实际 processor 配置、源码、终态评估及逐回合数据以归档证据为准。']
    for name in sorted(manifest.get('files',{})):
        if any(x in name for x in ('normalization_audit','relative_stats','native_runtime','native_contract','validation-','logs/')):
            relative = (Path('events') / record['event'] / name).as_posix()
            lines.append(f'- [{name}]({archive_href(event / name, relative)})')
    content = ('\n'.join(lines)+'\n').encode()
    write(directory/'training_report.md',content)
    # Immutable report revisions are content-addressed; no clock-driven churn.
    write(directory/'report_revisions'/(sha(content)+'.md'),content)


def render(root):
    lines = ['# 训练与评估自动汇总', '',
        '由 `scripts/training_archive.py` 按固定规则生成，无 LLM 参与。原始数据及 SHA-256 清单见各事件链接。', '',
        '实时设备占用、训练步数与活动作业以本地工作台为准；此处只归档实验成果。旧设备快照仅作历史记录。', '',
        '首次安装只补录指定历史 run；随后自动记录工作台新训练及已有训练的完成、暂停、失败、取消事件。',
        '训练显示最近一次归档终态；训练恢复后，等下一个终态再更新。评估独立收录完成、中断、失败和取消的结果，不要求训练已归档。运行中的评估不计作终态。', '',
        'Loss 为训练记录中的 loss；V2.1 为 fm + 配方 state_weight × state；N1.7 分组 flow MSE 与 Trainer 日志区间 Loss 分列。首尾均值各取最多100条记录，'
        '保留重复 step 并报告数量；缺失/非有限值不当作零。epoch 均值不代表完整 epoch。', '',
        '| 设备 / run / arm | 归档状态 | optimizer step / 当前停止目标 | 首100 Loss | 末100 Loss | 原始记录数 |',
        '| --- | --- | --- | --- | --- | --- |']
    records = [(p,report_json(root, p)) for p in report_entries(root, root/REPORT/'runs', '*/*/*/latest.json')]
    for path, record in records:
        j,s = record['job'],record['statistics']
        render_run_report(root, path.parent, record)
        rel = path.parent.relative_to(root/REPORT).as_posix()
        lines.append(f"| [{fmt(record['device']+'/'+record['run']+'/'+record['arm'])}]({rel}/training_report.md) | {fmt(j.get('status'))} | {fmt(j.get('step'))} / {fmt(j.get('max_steps'))} | {fmt(s['loss_first100'])} | {fmt(s['loss_last100'])} | {s['records']} |")
    lines += ['', '## 闭环评估总表', '',
        '覆盖本机 `evaluation/V_*/` 下的终态结果，包括历史训练和身份未完整记录的评估。未记录字段保留为空缺，不推断归属。中断作业的已完成回合与计划回合分别列出。', '',
        '| 评估 / 原始数据 | 训练 run | checkpoint | 结果状态 / 工作台状态 | job ID | 完成 / 计划回合 | 成功 / 有效回合 | 平均任务进度（原值） |',
        '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for result in report_entries(root, root/REPORT/'evaluations', '*/results.json'):
        value = report_json(root, result)
        origin = report_json(root, result.parent/'origin.json', {})
        identity = value.get('policy_identity') or value.get('configuration', {}).get('policy_identity') or {}
        link = report_href(root, result, result.relative_to(root/REPORT).as_posix())
        lines.append(f"| [{fmt(origin.get('path'))}]({link}) | {fmt(identity.get('training_id'))} | {fmt(identity.get('checkpoint'))} | {fmt(value.get('status'))} / {fmt(origin.get('workbench_state'))} | {fmt(origin.get('workbench_job_id'))} | {fmt(value.get('completed_episodes'))} / {fmt(value.get('requested_episodes'))} | {fmt(value.get('successful_episodes'))} / {fmt(value.get('official_episodes'))} | {fmt(value.get('mean_task_progress'))} |")
    for path, record in records:
        j,s = record['job'],record['statistics']
        rel = path.parent.relative_to(root/REPORT).as_posix()
        event = rel+'/events/'+record['event']
        def index_href(relative):
            return report_href(root, root/REPORT/relative, relative)
        lines += ['', '## '+record['run']+' / '+record['arm']+' / '+record['device'], '',
            f"证据：[清单]({index_href(event+'/MANIFEST.json')})、[实际配方与统计]({index_href(event+'/workbench.json')})、[最近终态]({index_href(rel+'/latest.json')})。",
            '', f"原始输出：`{j.get('output')}`；源码：`{j.get('source')}`；源码 digest：`{j.get('source_digest')}`。", '',
            '身份字段（直接沿用工作台，不补猜历史编号）：'+fmt({k:j.get(k) for k in ('model_version','test_id','experiment_id','training_id','run')}), '',
            '初始权重 / 恢复：'+fmt(record['initial_weights']), '',
            f"原始指标：{'已归档' if record['metrics_recorded'] else '未找到'}；step 范围 {s['first_step']}–{s['last_step']}；重复 step {s['duplicate_steps']}；非递增转换 {s['nonincreasing_transitions']}；范围内缺步 {s['interior_missing_steps']}；不完整尾行 {s['incomplete_tail_records']}。", '',
            '预算记录：当前停止目标 '+fmt(j.get('max_steps'))+'；原始配置 steps '+fmt(record['parameters'].get('original_steps',record['parameters'].get('steps')))+'。终态 completed 只描述本次工作台目标。', '',
            '### 实际记录配方', '', '字段来源：'+fmt(record['parameter_sources']), '', '| 参数 | 值 |', '| --- | --- |']
        for key,value in sorted(record['parameters'].items()):
            if key not in {'source_manifest', 'argv', 'env'}:
                lines.append(f'| {fmt(key)} | {fmt(value)} |')
        lines += ['', '### 指标覆盖', '', '| 字段 | 有限记录 | 零值记录 | 缺失或非有限 | 均值 | 最小 / 最大 |', '| --- | --- | --- | --- | --- | --- |']
        for key,value in s['fields'].items():
            lines.append(f"| {fmt(key)} | {value['finite']} | {value['zero']} | {value['missing_or_nonfinite']} | {fmt(value['mean'])} | {fmt(value['minimum'])} / {fmt(value['maximum'])} |")
        lines += ['', '### 按原始 epoch 字段汇总', '', '| epoch 原值 | 记录数 | 有限 Loss 均值 |', '| --- | --- | --- |']
        for key,value in sorted(s['epochs'].items(), key=lambda item: (not item[0].isdigit(), int(item[0]) if item[0].isdigit() else item[0])):
            lines.append(f"| {fmt(key)} | {value['records']} | {fmt(value['mean_loss'])} |")
        lines += ['', '### 工作台列出的 checkpoint', '',
                  '仅列元数据；权重与 optimizer tensor 留在训练设备。完整性标记见事件清单中的原始文件。', '',
                  '| optimizer step | 原始路径 |', '| --- | --- |']
        for checkpoint in record['checkpoints']:
            lines.append(f"| {fmt(checkpoint.get('step'))} | {fmt(checkpoint.get('path'))} |")
        lines += ['', '### 闭环评估', '']
        evals = report_entries(root, path.parent/'evaluations', '*/results.json')
        if j.get('benchmark') == 'b1k2026':
            from benchmarks.b1k2026.training.archive import report_evaluations
            lines.extend(report_evaluations(path.parent, fmt, entries=lambda d, pat: report_entries(root, d, pat),
                                        read_json=lambda p: report_json(root, p)))
        elif not evals:
            lines += ['尚未归档已结束且明确绑定本 run / checkpoint 的评估。']
        for result in evals:
            value = report_json(root, result)
            origin = report_json(root, result.parent/'origin.json', {})
            link = report_href(root, result, result.relative_to(root/REPORT).as_posix())
            identity = value.get('policy_identity') or value.get('configuration', {}).get('policy_identity') or {}
            lines += [f"- [原始结果]({link})：结果文件状态 {fmt(value.get('status'))}，工作台状态 {fmt(origin.get('workbench_state'))}；完成 {fmt(value.get('completed_episodes'))}/{fmt(value.get('requested_episodes'))}；成功 {fmt(value.get('successful_episodes'))}/{fmt(value.get('official_episodes'))}（分母为原始 official_episodes 字段）；checkpoint `{identity.get('checkpoint')}`。"]
    write(root/REPORT/'README.md', ('\n'.join(lines)+'\n').encode())


def git(root, *args):
    try:
        return subprocess.check_output(['git', '-C', str(root), *args], stderr=subprocess.STDOUT, timeout=120).decode().strip()
    except subprocess.CalledProcessError as error:
        raise RuntimeError(error.output.decode(errors='replace').strip()) from error


def sync_remote_for_publish(root):
    """Merge committed remote work only when no local edits can be affected."""
    git(root, 'fetch', '--no-tags', 'origin')
    remote = git(root, 'for-each-ref', '--format=%(objectname)', 'refs/remotes/origin/main')
    if not remote:  # A new, empty publishing repository.
        return
    if git(root, 'rev-list', '--count', 'HEAD..' + remote) == '0':
        return
    from scripts.workbench_git_sync import merge_target
    merge_target(root, remote)


def publish_reports_without_checkout(root):
    """Publish a report-only merge without touching live source or local HEAD.

    Used when the shared sync policy defers a runtime update. The remote merge
    includes both histories and is pushed normally, never with force. A later
    idle sync fast-forwards the checkout. Conflicts are not silently resolved.
    """
    from scripts.workbench_git_sync import Deferred, merge_tree
    head = git(root, 'rev-parse', 'HEAD')
    remote = git(root, 'rev-parse', 'refs/remotes/origin/main')
    common = git(root, 'merge-base', head, remote)
    # Inspect every local-only commit, including files later reverted, so this
    # path cannot incidentally publish unreviewed development commits.
    for commit in git(root, 'rev-list', common+'..'+head).splitlines():
        parents = git(root, 'rev-list', '--parents', '-n', '1', commit).split()
        if len(parents) != 2:
            raise Deferred('local_history_requires_agent')
        paths = git(root, 'diff', '--name-only', '--no-renames', parents[1], commit).splitlines()
        if any(not path.startswith('reports/training/') for path in paths):
            raise Deferred('local_development_requires_agent')
    if head == common:
        return dict(status='deferred', reason='runtime_update_waiting_for_idle',
                    reports='already_on_remote')
    tree = merge_tree(root, remote, head)
    commit = git(root, 'commit-tree', tree, '-p', remote, '-p', head,
                 '-m', 'reports: publish evidence without applying runtime changes')
    if git(root, 'rev-parse', 'HEAD') != head:
        raise Deferred('head_changed')
    git(root, 'push', 'origin', commit+':main')
    return dict(status='published', checkout='deferred_runtime_update')


def publish(root):
    # Share the existing UI updater's lock, without changing its fast-forward policy.
    lock_path = Path(git(root, 'rev-parse', '--git-path', 'workbench-ui-autosync.lock'))
    if not lock_path.is_absolute():
        lock_path = root / lock_path
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(status='deferred', reason='another Git sync is active')
        return publish_locked(root)


def publish_locked(root):
    if git(root, 'branch', '--show-current') != 'main':
        raise ValueError('Automatic archive publishing requires main')
    for marker in ('MERGE_HEAD', 'rebase-merge', 'rebase-apply', 'CHERRY_PICK_HEAD', 'REVERT_HEAD'):
        path = Path(git(root, 'rev-parse', '--git-path', marker))
        if (path if path.is_absolute() else root / path).exists():
            raise RuntimeError('Finish the existing Git operation before publishing reports: ' + marker)
    # Do not insert report commits into an active development session. Keep the
    # generated files on disk and retry on the next scan, before touching index,
    # local history, or remote refs.
    if git(root, 'status', '--porcelain', '--untracked-files=normal', '--', '.',
           ':(top,exclude)reports/training'):
        return dict(status='deferred', reason='uncommitted development changes')
    # Do not fetch/push for a routine scan with no formal evidence change.
    changed = git(root, 'status', '--porcelain', '--untracked-files=normal', '--', *PUBLISH_PATHS)
    if changed:
        git(root, 'add', '--', *PUBLISH_PATHS)
        if git(root, 'diff', '--cached', '--name-only', '--', *PUBLISH_PATHS):
            git(root, 'commit', '--only', '-m', 'reports: automatically archive training evidence', '--', *PUBLISH_PATHS)
    else:
        remote = git(root, 'for-each-ref', '--format=%(objectname)', 'refs/remotes/origin/main')
        if remote and not git(root, 'log', '--format=%H', remote+'..HEAD', '--', *PUBLISH_PATHS):
            return dict(status='unchanged')
        if not remote and not git(root, 'log', '--format=%H', 'HEAD', '--', *PUBLISH_PATHS):
            return dict(status='unchanged')
    from scripts.workbench_git_sync import Deferred
    for attempt in range(2):
        try:
            sync_remote_for_publish(root)
        except Deferred as error:
            if str(error) == 'runtime_update_waiting_for_idle':
                try:
                    return publish_reports_without_checkout(root)
                except Deferred as blocked:
                    return dict(status='deferred', reason=str(blocked))
                except RuntimeError:
                    if attempt:
                        raise
                    continue  # Remote may have advanced; fetch and retry once.
            return dict(status='deferred', reason=str(error))
        try:
            git(root, 'push', 'origin', 'HEAD:main')  # Never force, reset, stash or rebase.
            return dict(status='published')
        except RuntimeError:
            if attempt:
                raise
            # A peer may have pushed between fetch and push. Re-fetch once;
            # the same clean-worktree and conflict checks still apply.


def verify(root):
    count = 0
    from workbench.artifacts.training_history_payloads import HistoricalTrainingPayloads
    source_archive = payloads = None

    def content(path, digest=None):
        nonlocal payloads
        if path.is_file() or REPORT != Path('reports/training'):
            return path.read_bytes()
        if payloads is None:
            payloads = HistoricalTrainingPayloads(root)
        return report_bytes(root, path, digest, payloads)
    for path in report_entries(root, root/REPORT, 'runs/*/*/*/events/*/MANIFEST.json'):
        value = report_json(root, path)
        verified_source_digests = {}
        for name, expected in value['files'].items():
            source = path.parent/name
            try:
                data = content(source, expected['sha256'])
            except FileNotFoundError:
                if REPORT != Path('reports/training') or not name.startswith('source/'):
                    raise
                from workbench.artifacts.training_source_archive import TrainingSourceArchive
                if source_archive is None:
                    source_archive = TrainingSourceArchive(root)
                data = source_archive.read_missing(source, expected['sha256'])
            if len(data) != expected['bytes'] or sha(data) != expected['sha256']:
                raise ValueError('Snapshot checksum mismatch: '+str(source))
            if name.startswith("source/"):
                verified_source_digests[name.removeprefix("source/")] = expected["sha256"]
            count += 1
        metric = b''
        for part in value['metrics']['parts']:
            data = content(path.parents[2]/part['path'], part['sha256'])
            if sha(data) != part['sha256'] or len(data) != part['bytes']:
                raise ValueError('Metric part checksum mismatch: '+part['path'])
            metric += data
        if sha(metric) != value['metrics']['sha256'] or len(metric) != value['metrics']['bytes']:
            raise ValueError('Original metric reconstruction mismatch: '+str(path))
        origin = value['metrics']['origin']
        if origin and sha(metric) != origin['sha256']:
            raise ValueError('Original remote metric checksum mismatch: '+str(path))
        source_manifest = report_json(root, path.parent/'source/web_source_manifest.json', {})
        for name, expected in source_manifest.get('files', {}).items():
            source = path.parent/'source'/name
            if name in verified_source_digests:
                actual = verified_source_digests[name]
            else:
                actual = sha(source.read_bytes()) if source.is_file() else expected
            if actual != expected:
                raise ValueError('Recorded source digest mismatch: '+str(source))
    eval_origins = report_entries(root, root/REPORT, 'runs/*/*/*/evaluations/*/origin.json')
    eval_origins += report_entries(root, root/REPORT/'evaluations', '*/origin.json')
    for path in eval_origins:
        expected = report_json(root, path)
        for name in ('results', 'episodes'):
            digest = expected.get(name+'_sha256')
            if digest and sha(content(path.parent/(name+('.json' if name == 'results' else '.jsonl')), digest)) != digest:
                raise ValueError('Evaluation checksum mismatch: '+str(path))
    native = report_entries(root, root/REPORT, 'runs/*/*/*/native_evaluations/*/MANIFEST.json')
    for path in native:
        for name, expected in report_json(root, path)['files'].items():
            data = content(path.parent/name, expected['sha256'])
            if len(data) != expected['bytes'] or sha(data) != expected['sha256']:
                raise ValueError('Native evaluation checksum mismatch: '+str(path.parent/name))
    print(json.dumps(dict(verified_payload_files=count, verified_evaluations=len(eval_origins))))



# A small, mutable device snapshot rides along with normal archive publication.
# The 5-minute training scan is not a 5-minute resource-status Git commit.
DEVICE_STATUS = REPORT / 'device_status.json'
DEVICE_STATUS_MD = REPORT / 'device_status.md'
SYNC_STATUS = REPORT / 'sync_status.json'
DEVICE_STATUS_INTERVAL = timedelta(hours=1)
DEVICE_NAMES = {'remote': ('a100', 'A100'), 'local': ('local', '4090'),
                'a6000': ('a6000', 'A6000 Ada')}
ACTIVE_RESOURCE_STATES = {'running', 'starting', 'ready', 'stopping', 'pausing',
                          'queued', 'waiting_for_gpus', 'pending', 'preparing', 'launching'}


def resource_gpu_indices(value):
    if isinstance(value, (list, tuple)):
        return sorted({i for item in value for i in resource_gpu_indices(item)})
    if type(value) is int and value >= 0:
        return [value]
    if isinstance(value, str) and re.fullmatch(r'\s*\d+(?:\s*,\s*\d+)*\s*', value):
        return sorted({int(part) for part in value.split(',')})
    return []


def resource_identifier(value):
    # Publish only restricted identifiers, not notes, commands, paths or hosts.
    if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,120}', value):
        return value
    return None


def resource_checkpoint(row):
    identity = row.get('policy_identity') or {}
    if not isinstance(identity, dict):
        identity = {}
    checkpoint = identity.get('checkpoint') or row.get('checkpoint')
    if isinstance(checkpoint, dict):
        checkpoint = checkpoint.get('path')
    for candidate in (row.get('checkpoint_id'), identity.get('checkpoint_id'),
                      checkpoint, row.get('output')):
        if isinstance(candidate, str):
            train = re.search(r'train(\d{3,})', candidate, re.I)
            step = re.search(r'step[-_]?(\d{3,})', candidate, re.I)
            if train and step:
                return 'Train'+train.group(1)+' / '+str(int(step.group(1)))+'步'
    return None


def resource_job(row, kind, device):
    if not isinstance(row, dict):
        return None
    status = row.get('state') or row.get('status')
    if status not in ACTIVE_RESOURCE_STATES and not row.get('worker_alive'):
        return None
    job_id = resource_identifier(row.get('run') or row.get('id') or row.get('job_id'))
    if kind == 'training':
        run = resource_identifier(row.get('training_run_id')) or job_id
        train = re.search(r'train(\d{3,})', run or row.get('output') or '', re.I)
        label = 'Train'+train.group(1) if train else (run or '未识别训练')
        # Retain a separate execution identifier even for the same Train.
    else:
        label = resource_checkpoint(row) or job_id or '未识别权重'
    gpu = resource_gpu_indices(row.get('gpus'))
    if not gpu:
        gpu = resource_gpu_indices(row.get('gpu_index', row.get('gpu')))
    result = dict(device=device, kind=kind, id=job_id, label=label,
                  state=status if status in ACTIVE_RESOURCE_STATES else 'worker_alive',
                  gpus=gpu)
    for key in ('step', 'max_steps', 'task_id', 'environment_count', 'pid'):
        value = row.get(key)
        if type(value) is int and value >= 0:
            result[key] = value
    if row.get('stage_protocol') == 'diagnostic-stage-v1':
        result['evaluation_mode'] = 'stage'
    elif kind == 'evaluation':
        result['evaluation_mode'] = 'full_or_other'
    return result


def resource_snapshot(base, training_rows, eval_jobs, eval_ok, now):
    errors = []
    try:
        services = api(base, 'services', _timeout=10)
    except Exception:
        services = {}
        errors.append('services')
    jobs = []
    def add(rows, kind, device):
        for row in rows:
            job = resource_job(row, kind, device)
            if job:
                jobs.append(job)
    for device, rows in training_rows.items():
        add(rows, 'training', device)
    for device in ('a100', 'a6000'):
        if device not in training_rows:
            errors.append(device+'_training_jobs')
    try:
        add(api(base, 'training/jobs', device='a100', benchmark='b1k2026',
                _timeout=15)['jobs'], 'training', 'a100')
    except Exception:
        errors.append('a100_native_training')
    if not eval_ok:
        errors.append('evaluation_jobs')
    for row in eval_jobs:
        device = row.get('device') or 'local'
        if device in ('local', 'a100', 'a6000'):
            add([row], 'evaluation', device)
    devices = []
    for key, (device, label) in DEVICE_NAMES.items():
        info = services.get(key, {})
        if not isinstance(info, dict):
            info = {}
        # Remote freshness comes from the local monitor's last_seen. Local
        # checked_at is a time-of-day on the same host as the archive timer.
        fresh = False
        try:
            clock = now.astimezone()
            if key == 'local':
                checked = datetime.strptime(info.get('checked_at', ''), '%H:%M:%S').time()
                age = (clock - clock.replace(hour=checked.hour, minute=checked.minute,
                                             second=checked.second, microsecond=0)).total_seconds() % 86400
            else:
                checked = datetime.strptime(info.get('last_seen', ''), '%Y-%m-%d %H:%M:%S')
                age = (clock.replace(tzinfo=None) - checked).total_seconds()
            fresh = 0 <= age <= 120
        except (TypeError, ValueError):
            pass
        online = info.get('ok') is True and fresh and isinstance(info.get('gpus'), list)
        gpus = []
        if online:
            for gpu in info['gpus']:
                if not isinstance(gpu, dict):
                    continue
                index, total, used = (gpu.get(k) for k in ('index', 'total_mb', 'used_mb'))
                if not all(type(v) is int for v in (index, total, used)) or not 0 <= used <= total or total <= 0:
                    continue
                gpus.append(dict(index=index, total_mib=total, used_mib=used,
                                 free_mib=total-used))
            # Use registered inference jobs where supported. Raw process rows
            # below cover legacy or manually launched services as a fallback.
            for benchmark in ({'local': ('b1k2026',), 'a100': ('b1k2026', 'b1k'),
                               'a6000': ('b1k',)}[device]):
                try:
                    add(api(base, 'inference/jobs', device=device, benchmark=benchmark,
                            _timeout=10)['jobs'], 'inference', device)
                except Exception:
                    errors.append(device+'_'+benchmark+'_inference')
            registered_pids = {j.get('pid') for j in jobs if j['device'] == device}
            for process in info.get('processes', []):
                if not isinstance(process, dict) or process.get('pid') in registered_pids:
                    continue
                kind = process.get('kind')
                if kind not in ('training', 'evaluation', 'inference'):
                    continue
                job = resource_job(dict(process, state='running',
                    checkpoint=process.get('model'), output=process.get('run_directory')),
                    kind, device)
                if job:
                    job['source'] = 'observed_process'
                    jobs.append(job)
        if not gpus:
            errors.append(device+'_gpu_status')
        devices.append(dict(device=device, name=label, status='observed' if gpus else 'unknown',
                            gpus=sorted(gpus, key=lambda g:g['index'])))
    # Do not attach unidentified processes to a guessed GPU. Distinguish
    # registered jobs from process observations; unknown memory is not free.
    unique = {}
    for j in jobs:
        key = (j['device'], j['kind'], j.get('id') or j.get('pid'), tuple(j['gpus']))
        unique[key] = j
    return dict(schema='workbench-device-status-v1', observed_at=now.isoformat(),
                source='workbench API; periodic snapshot, not a reservation',
                status='partial' if errors else 'ok', unavailable_sources=sorted(set(errors)),
                devices=devices, active_jobs=list(unique.values()))


def render_device_status(snapshot):
    lines = ['# 设备与运行任务快照', '',
             '采集时间（UTC）：'+snapshot['observed_at'],
             '正常归档提交前刷新；无其他归档变化时最多每小时独立更新一次。',
             '仅供安排任务参考，非实时状态；启动前必须重新检查 GPU、服务及作业互斥。',
             '', '| 设备 | GPU | 已用 / 总显存 (GiB) | 剩余 (GiB) | 已识别任务 |',
             '| --- | ---: | ---: | ---: | --- |']
    jobs = snapshot['active_jobs']
    kinds = {'training':'训练', 'evaluation':'评估', 'inference':'推理'}
    def description(j):
        value = kinds[j['kind']]+' '+j['label']+' ['+j['state']+']'
        if 'step' in j and 'max_steps' in j:
            value += ' '+str(j['step'])+'/'+str(j['max_steps'])
        if 'environment_count' in j:
            value += ' '+str(j['environment_count'])+'环境'
        if j.get('evaluation_mode') == 'stage':
            value += ' 阶段'
        if j.get('source') == 'observed_process':
            value += ' (进程观察)'
        return value
    for d in snapshot['devices']:
        if not d['gpus']:
            lines.append('| '+d['name']+' | — | 未核实 | — | 离线、过期或读取失败 |')
        for g in d['gpus']:
            active = [description(j) for j in jobs if j['device']==d['device'] and g['index'] in j['gpus']]
            used = f"{g['used_mib']/1024:.1f} / {g['total_mib']/1024:.1f}"
            free = f"{g['free_mib']/1024:.1f}"
            lines.append('| '+d['name']+' | '+str(g['index'])+' | '+used+' | '+free+
                         ' | '+('；'.join(active) if active else '无已识别任务（不等于空闲）')+' |')
    unbound = [j for j in jobs if not j['gpus']]
    if unbound:
        lines += ['', '未定位 GPU 的活动任务：'] + [
            '- '+j['device']+' · '+description(j) for j in unbound]
    if snapshot['unavailable_sources']:
        lines += ['', '部分来源未核实：'+ '、'.join(snapshot['unavailable_sources'])+'。']
    lines += ['', '机器可读记录：[device_status.json](device_status.json)。', '']
    return '\n'.join(lines).encode()


def refresh_device_status(root, base, training_rows, eval_jobs, eval_ok, now=None):
    now = now or datetime.now(timezone.utc)
    previous = load(root/DEVICE_STATUS, {})
    try:
        age = now - datetime.fromisoformat(previous['observed_at'])
        due = age >= DEVICE_STATUS_INTERVAL or age < timedelta(0)
    except (KeyError, ValueError, TypeError):
        due = True
    if not due:
        # Ignore status files themselves: their timestamps must not trigger
        # further status-only updates on the next five-minute scan.
        dirty = git(root, 'status', '--porcelain', '--untracked-files=normal', '--',
                    str(REPORT), ':(top,exclude)'+DEVICE_STATUS.as_posix(),
                    ':(top,exclude)'+DEVICE_STATUS_MD.as_posix(),
                    ':(top,exclude)'+SYNC_STATUS.as_posix())
        if not dirty:
            return False
    snapshot = resource_snapshot(base, training_rows, eval_jobs, eval_ok, now)
    write(root/DEVICE_STATUS, encoded(snapshot))
    write(root/DEVICE_STATUS_MD, render_device_status(snapshot))
    # Publish the already recorded local sync status at the same low cadence.
    # The synchronizer writes into .git, so frequent checks never dirty main.
    try:
        from scripts.workbench_git_sync import git_path
        local = load(git_path(root, 'workbench-sync-status.json'), {})
        if not isinstance(local, dict):
            local = {}
        allowed = ('schema', 'checked_at', 'status', 'reason', 'local_before',
                   'local_after', 'remote')
        view = {key:local[key] for key in allowed if key in local}
        if not view:
            view = dict(status='unknown')
    except (OSError, RuntimeError, ValueError):
        view = dict(status='unknown')
    write(root/SYNC_STATUS, encoded(view))
    return True


def scan(args):
    root = args.root.resolve()
    state_path = root/STATE
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with state_path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = load(state_path, dict(jobs={}, initialized=False))
        previous_cache = state.get('historical_source_cache')
        try:
            from workbench.artifacts.training_source_archive import INDEX, TrainingSourceArchive
            cache = TrainingSourceArchive(root).verify_release_cache(previous_cache) if (root/INDEX).is_file() else None
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
            cache = dict(status='blocked', reason=type(error).__name__)
        if cache is not None and cache != previous_cache:
            if cache.get('status') == 'verified':
                cache['verified_at'] = datetime.now(timezone.utc).isoformat()
            state['historical_source_cache'] = cache
            write(state_path, encoded(state))

        from workbench.artifacts.training_history_payloads import HistoricalTrainingPayloads
        previous_payloads = state.get('historical_payload_readiness')
        try:
            receipt = HistoricalTrainingPayloads(root).deployment_receipt(previous_payloads)
        except (OSError, ValueError, TypeError):
            receipt = dict(status='unavailable')
        if receipt is not None and receipt != previous_payloads:
            state['historical_payload_readiness'] = receipt
            write(state_path, encoded(state))

        devices = load(root/'configs/workbench_devices.json', {})
        errors, archived, scanned_devices = {}, [], []
        publication = dict(status='disabled' if not args.publish else 'pending')
        for device_id in args.devices:
            try:
                jobs = api(args.workbench, 'training/jobs', device=device_id)['jobs']
            except Exception as error:
                errors[device_id] = str(error)
                continue
            scanned_devices.append(device_id)
            for job in jobs:
                key = device_id+'/'+safe(job['run'])+'/'+safe(job['arm'])
                previous = state['jobs'].get(key)
                current = fingerprint(job)
                terminal = job.get('status') in TERMINAL
                # Only the installation scan baselines history. A device that
                # reconnects later must backfill, so jobs finished offline count.
                first_device_scan = not state['initialized']
                requested_backfill = job['run'] in args.backfill and not (root/REPORT/'runs'/device_id/job['run']/job['arm']/'latest.json').exists()
                requested_refresh = job['run'] in getattr(args,'refresh_run',[])
                if terminal and (previous != current or requested_backfill or requested_refresh) and (not first_device_scan or requested_backfill or requested_refresh):
                    try:
                        detail = api(args.workbench, 'training/detail', device=device_id, run=job['run'], arm=job['arm'])
                        archive(root, device_id, devices[device_id], job, detail)
                        archived.append(key)
                    except Exception as error:
                        errors[key] = repr(error)
                        continue  # retry; never acknowledge a failed export
                state['jobs'][key] = current
            if device_id == 'a100' and devices.get(device_id, {}).get('b1k2026'):
                from benchmarks.b1k2026.training.archive import scan_training
                scan_training(SimpleNamespace(**globals()), args, root, devices[device_id], state, archived, errors)
            state.setdefault('devices_initialized', [])
            if device_id not in state['devices_initialized']:
                state['devices_initialized'].append(device_id)
        try:
            eval_jobs = []
            eval_ok = False
            try:
                evaluation_snapshot = api(args.workbench, 'launch/jobs')
                eval_jobs = evaluation_snapshot['jobs']
                eval_ok = not evaluation_snapshot.get('device_errors')
            except Exception as error:
                errors['evaluation_jobs'] = repr(error)
            evaluations(root, eval_jobs)
            from benchmarks.b1k2026.training.archive import archive_evaluations
            archive_evaluations(SimpleNamespace(**globals()), root, eval_jobs)
            render(root)
            if args.publish:
                # Live resource status is read directly from the workbench.
                # Do not create recurring device/sync snapshot commits.
                publication = publish(root)
        except Exception as error:
            errors['report_or_publish'] = repr(error)
            if args.publish:
                publication = dict(status='failed', reason=str(error))
        now = datetime.now(timezone.utc)
        state.update(initialized=True, checked_at=now.isoformat(), errors=errors,
                     status='degraded' if errors else 'ok', scanned_devices=scanned_devices,
                     next_check_at=(now+timedelta(seconds=300)).isoformat(),
                     next_check_reason='systemd 300s: training terminal events, finished evaluations, Git publishing retry',
                     archived_last_scan=archived, publish_enabled=args.publish, publish=publication)
        write(state_path, encoded(state))
        print(json.dumps(dict(archived=archived, errors=errors, publish=publication), ensure_ascii=False))
        # An unavailable secondary device is recorded as degraded; it must not
        # mark a successful archive/push for the reachable device as failed.
        critical = any(key not in args.devices for key in errors)
        return 1 if critical or not scanned_devices else 0


def main():
    parser = argparse.ArgumentParser(__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--once', action='store_true')
    action.add_argument('--verify-only', action='store_true')
    action.add_argument('--prepare-source-cache', action='store_true', help='Seed the offline historical source cache from pinned local Git')
    action.add_argument('--verify-historical-payloads', action='store_true',
                        help='Check that registered historical blobs exist in local Git without downloading')
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--workbench', default='http://127.0.0.1:8765')
    parser.add_argument('--devices', nargs='+', default=['a100', 'a6000'])
    parser.add_argument('--backfill', action='append', default=[])
    parser.add_argument('--refresh-run', action='append', default=[], help='Recollect an explicitly selected terminal run with new evidence fields')
    parser.add_argument('--publish', action='store_true', help='Deprecated compatibility flag; scheduled evidence remains local. Review and commit formal summaries explicitly.')
    args = parser.parse_args()
    return run_local_cli(args)


def run_local_cli(args):
    """The timer is a local evidence collector, never a Git writer.

    Preserve historical committed archives and the existing scan state.
    New evidence is written under an ignored directory. Even the old installed
    service's --publish flag is harmless. Explicit legacy library functions
    remain available to verify/import already-reviewed historical evidence.
    """
    global REPORT
    previous = REPORT
    try:
        if getattr(args, "prepare_source_cache", False):
            from workbench.artifacts.training_source_archive import TrainingSourceArchive
            print(json.dumps(TrainingSourceArchive(args.root).prepare_cache()))
            return 0
        if getattr(args, "verify_historical_payloads", False):
            from workbench.artifacts.training_history_payloads import HistoricalTrainingPayloads
            count = HistoricalTrainingPayloads(args.root).verify_pin()
            print(json.dumps({"verified_local_historical_payloads": count}))
            return 0
        if args.verify_only:
            REPORT = Path('reports/training')
            verify(args.root.resolve())
            REPORT = LOCAL_REPORT
            verify(args.root.resolve())
            return 0
        if args.publish:
            print('Automatic Git publication retired; collecting local evidence only.', file=sys.stderr)
        args.publish = False
        REPORT = LOCAL_REPORT
        return scan(args)
    finally:
        REPORT = previous


if __name__ == '__main__':
    raise SystemExit(main())
