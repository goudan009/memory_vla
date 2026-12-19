"""Workbench training submissions recorded before dispatch; native jobs remain authoritative."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from workbench.experiments.research_graph import GraphConflict
from workbench.experiments.submissions import (SubmissionPending, SubmissionRejected, SubmissionRegister, submission_path)

_RUN = re.compile(r'[A-Za-z0-9_.-]{1,192}')
_CLIENT = re.compile(r'[A-Za-z0-9_.-]{1,128}')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _exact_run(value):
    return isinstance(value, str) and value not in ('.', '..') and _RUN.fullmatch(value)


def _native_run(value):
    row = value.get('job')
    row = row if isinstance(row, dict) else {}
    return (row.get('job_id') or row.get('run') or row.get('run_id') or row.get('id')
            or value.get('job_id') or value.get('run') or value.get('run_id'))


def _native_identity(value):
    run = _native_run(value)
    if not _exact_run(run):
        raise ValueError('训练回执缺少原生作业标识，请查看原生作业记录')
    return {'job_id': run, 'run_id': value.get('run_id') or run}


def _release_generation(root, run, scope):
    """An explicitly released B1K-2026 slot is a fresh logical submission."""
    if scope['benchmark'] != 'b1k2026' or scope['device'] != 'a100' or not _exact_run(run):
        return []
    folder = Path(root) / 'outputs/workbench_agent_bindings_archive'
    receipts = []
    for path in folder.glob(run + '-*/release_receipt.json'):
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            continue
        release = json.loads(path.read_text())
        token = release.get('expected_cleanup_digest')
        if (release.get('run') == run and release.get('state') == 'released'
                and isinstance(token, str) and re.fullmatch(r'[a-f0-9]{64}', token)
                and path.parent.name == run + '-' + token[:16]):
            receipts.append(token)
    return sorted(set(receipts))


def _pending_for(register, scope, run, generation):
    # Protect the exact native run when a transport failure obscures its
    # current state, even if its next request uses another operation/token.
    # HTTP serializes check + dispatch using RESOURCE_START_LOCK.
    for row in register.list_records():
        context = row['context']
        if (row['kind'] in ('training', 'training_resume')
                and row['state'] in ('dispatching', 'submission_unknown')
                and context.get('run_id') == run
                and context.get('device') == scope['device']
                and context.get('benchmark') == scope['benchmark']
                and context.get('generation', []) == generation):
            raise SubmissionPending(row['registration_id'])


def _scheme_target(graph, value, benchmark):
    if value is None:
        return None
    if (not isinstance(value, dict) or set(value) != {'id', 'scope'}
            or value.get('scope') != benchmark
            or not isinstance(value.get('id'), str)):
        raise ValueError('研究方案须属于本次训练的 Benchmark')
    if _scheme_parent(graph.read(), value) is None:
        raise ValueError('研究方案已变更，请刷新后再提交')
    return dict(value)


def _scheme_parent(graph, scheme):
    items = {item['id']: item for item in graph['items'] if item['scope'] == scheme['scope']}
    item = items.get(scheme['id'])
    if item is None or item['kind'] != 'scheme':
        return None
    topic = items.get(item['parent'])
    return json.loads(topic['parent']) if topic and topic['kind'] == 'topic' else None


def _matches_scheme_parent(parent, version, engineering, benchmark):
    if not isinstance(parent, list) or len(parent) != 2:
        return False
    if parent[0] == 'engineering':
        return engineering and parent[1] == benchmark
    if parent[0] != 'version' or engineering or not isinstance(version, str):
        return False
    def normalized_version(value):
        return re.sub(r'[._-]', '', value).lower() if isinstance(value, str) else None
    return normalized_version(parent[1]) == normalized_version(version)


def _link_scheme(graph, receipt, scheme, device, arm, version, engineering):
    """Write one exact native link, without replacing a later human change."""
    row = receipt.get('job')
    row = row if isinstance(row, dict) else {}
    record_values = ['train', device, _native_run(receipt), row.get('arm') or receipt.get('arm') or arm]
    key = json.dumps(record_values, ensure_ascii=False, separators=(',', ':'))
    for _ in range(3):
        value = graph.read()
        if not _matches_scheme_parent(_scheme_parent(value, scheme), version,
                                      engineering, scheme['scope']):
            return 'scheme_missing'
        for link in value['links']:
            if link['scope'] == scheme['scope'] and json.loads(link['record']) == record_values:
                return 'linked' if link['scheme'] == scheme['id'] else 'kept_existing'
        value['links'].append({'scope': scheme['scope'], 'record': key, 'scheme': scheme['id']})
        try:
            graph.save(value)
        except GraphConflict:
            continue
        return 'linked'
    return 'pending'


def start_registered_training(root, graph, manager, request, submitted, device, *,
                              before_launch=None, after_launch=None):
    """Pin a native plan and reserve its exact identity before launch or enqueue."""
    register = SubmissionRegister(submission_path(root))
    benchmark = request.get('benchmark') or 'b1k'
    scope = dict(benchmark=benchmark, device=device,
                 method_family=request.get('method_family') or ('ACT' if str(request.get('run_id')).startswith('b1k2026__act__') else 'native'))
    requested_run = request.get('run_id')
    if requested_run is not None and not _exact_run(requested_run):
        raise ValueError('训练作业标识不正确')
    generation = _release_generation(root, requested_run, scope)
    # Legacy ACT clients may omit run_id. Following an unknown response, the
    # same request must recover that run, not allocate the next ACT number.
    key = _digest([scope, requested_run, generation, None if requested_run else _digest(submitted)])
    receipt = register.replay('training', key, submitted)
    scheme = submitted.get('research_scheme')
    arm = request.get('arm') or 'baseline'
    if receipt is None:
        scheme = _scheme_target(graph, scheme, benchmark)
        plan = manager.prepare(request)
        if plan.get('ready') is False:
            raise ValueError('训练预检未通过，未提交作业')
        planned_run = _native_run(plan) or plan.get('run_name') or requested_run
        if not _exact_run(planned_run) or (requested_run is not None and requested_run != planned_run):
            raise ValueError('预检未给出精确且匹配的训练作业标识')
        arm = plan.get('arm') or arm
        _pending_for(register, scope, planned_run, generation)
        native_request = dict(request, run_id=planned_run) if requested_run is None else request
        context = {**scope, 'run_id': planned_run, 'arm': arm, 'operation': 'start',
                   'enqueue': request.get('enqueue') is True, 'generation': generation}
        config = plan.get('config')
        config = config if isinstance(config, dict) else {}
        version = plan.get('version') or config.get('version') or request.get('version')
        engineering = (scope['method_family'] == 'ACT' or request.get('engineering_only') is True
                       or plan.get('category') == 'act_engineering')
        if scheme and not _matches_scheme_parent(
                _scheme_parent(graph.read(), scheme), version, engineering, benchmark):
            raise ValueError('训练版本与研究方案所属版本不一致，未提交训练')
        if isinstance(version, str):
            context['version'] = version
        if scheme:
            context['research_scheme'] = scheme

        def launch():
            if before_launch is not None:
                try:
                    before_launch()
                except Exception as error:
                    # This callback only prepares binding metadata; the
                    # native mutating RPC has not been called yet.
                    raise SubmissionRejected(str(error)) from error
            result = manager.start(native_request)
            if not isinstance(result, dict) or _native_run(result) != planned_run:
                raise ValueError('原生训练回执身份不匹配，请核对实际作业')
            if after_launch is not None:
                after_launch(result)
            if scheme:
                try:
                    state = _link_scheme(graph, result, scheme, device, arm, version, engineering)
                except (OSError, ValueError, KeyError, TypeError):
                    state = 'pending'
                result = {**result, 'research_scheme_registration': {'state': state, **scheme}}
            return result

        receipt = register.submit('training', key, submitted, launch, context=context,
                                  native_identity=_native_identity)
    # The persisted receipt records the association outcome. Replay never
    # restores a graph link a human has since moved or intentionally removed.
    return receipt


def resume_registered_training(root, manager, request, submitted, device, benchmark):
    """Keep resume attempts auditable without creating a second training identity."""
    if request.get('preview') is True:
        return manager.resume(request)
    run = request.get('run') or request.get('run_id')
    if not _exact_run(run):
        raise ValueError('续训需要精确的原训练作业标识')
    register = SubmissionRegister(submission_path(root))
    scope = dict(device=device, benchmark=benchmark or 'b1k', run_id=run,
                 arm=request.get('arm') or 'baseline')
    client_key = submitted.get('submission_request_id')
    payload = {k: v for k, v in submitted.items() if k != 'submission_request_id'}
    if client_key is not None and (not isinstance(client_key, str) or not _CLIENT.fullmatch(client_key)):
        raise ValueError('续训请求标识无效')
    anchor = request.get('expected_checkpoint')
    generation = _release_generation(root, run, scope)
    key = _digest([scope, generation, client_key]) if client_key is not None else None
    if key is not None:
        receipt = register.replay('training_resume', key, payload)
        if receipt is not None:
            return receipt
    _pending_for(register, scope, run, generation)
    preview = manager.resume({**request, 'preview': True})
    configuration = preview.get('configuration') or {}
    phase = configuration.get('continuation') or {}
    checkpoint = preview.get('checkpoint') or phase.get('parent_checkpoint') or anchor
    step = preview.get('optimizer_step', preview.get('resume_step', phase.get('parent_step')))
    budget = configuration.get('optimizer_steps', preview.get('steps'))
    if key is None:
        # An exact native checkpoint may be resumed again after an intentional
        # second pause. Legacy callers can disambiguate via a fresh client key;
        # without one, identical same-anchor retries must never start twice.
        key = _digest([scope, generation, checkpoint, step, request.get('mode'), budget])
    context = {**scope, 'operation': 'resume', 'previous_checkpoint': checkpoint,
               'step': step, 'target_step': budget, 'enqueue': request.get('enqueue') is True,
               'generation': generation}
    return register.submit('training_resume', key, payload, lambda: manager.resume(request),
                           context=context, native_identity=_native_identity)
