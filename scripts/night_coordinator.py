"""Plan-driven night patrol. No direct training/inference/evaluation launcher.

The operator explicitly selects an approved plan and locally configures an
existing Agent CLI wrapper. The wrapper reads a UTF-8 prompt on stdin, exits
after one bounded patrol, and writes small per-node receipts. Workbench remains
the only execution interface. No command is taken from a GitHub plan.
"""
from datetime import datetime, timezone, timedelta
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlencode
from urllib.request import build_opener, ProxyHandler

if __package__:
    from . import night_blocker_recovery as blocker
else:
    import night_blocker_recovery as blocker

TERMINAL = {'complete', 'failed', 'blocked', 'expired', 'cancelled'}
STATES = TERMINAL | {'running', 'waiting', 'ready'}
ID = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}')


def utcnow():
    return datetime.now(timezone.utc)


def timestamp(value):
    result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if result.tzinfo is None:
        raise ValueError('timestamps must include timezone')
    return result


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)+'\n')
    temporary.replace(path)


def load_plan(path):
    raw = path.read_bytes()
    plan = json.loads(raw)
    if plan.get('mode') != 'night' or plan.get('approval', {}).get('status') != 'approved':
        raise ValueError('explicit approved night plan required')
    if not ID.fullmatch(plan.get('plan_id', '')) or not plan['approval'].get('scope'):
        raise ValueError('missing plan identity or approval scope')
    timestamp(plan['valid_until'])
    nodes = plan['nodes']
    ids = [n['id'] for n in nodes]
    if not ids or len(ids) != len(set(ids)) or not all(ID.fullmatch(i) for i in ids):
        raise ValueError('invalid or repeated node ID')
    by_id = {n['id']: n for n in nodes}
    for n in nodes:
        if not isinstance(n.get('after'), list) or not n.get('acceptance'):
            raise ValueError('node missing dependencies or acceptance')
        if any(d not in by_id for d in n['after']):
            raise ValueError('unknown dependency')
    visiting, done = set(), set()
    def visit(i):
        if i in visiting:
            raise ValueError('cyclic plan')
        if i not in done:
            visiting.add(i)
            for d in by_id[i]['after']:
                visit(d)
            visiting.remove(i)
            done.add(i)
    for i in ids:
        visit(i)
    return plan, hashlib.sha256(raw).hexdigest()


def receipt(directory, node, digest):
    path = directory/'receipts'/f"{node['id']}.json"
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    if (not isinstance(row, dict) or row.get('plan_sha256') != digest or row.get('node_id') != node['id']
            or row.get('state') not in STATES or not isinstance(row.get('summary'), str)):
        raise ValueError('invalid receipt: '+node['id'])
    job_ids = row.get('job_ids', [])
    if not isinstance(job_ids, list) or not all(isinstance(i, str) and i for i in job_ids):
        raise ValueError('invalid job identity list: '+node['id'])
    if row['state'] == 'complete' and not row.get('evidence'):
        raise ValueError('completion requires evidence: '+node['id'])
    if row['state'] == 'waiting':
        timestamp(row['retry_at'])
    return row


def view(plan, digest, directory, now):
    nodes = plan['nodes']
    rows = {}
    expired = now >= timestamp(plan['valid_until'])
    for n in nodes:
        try:
            row = receipt(directory, n, digest)
        except (ValueError, OSError, TypeError, KeyError) as error:
            row = dict(state='blocked', summary='receipt invalid: '+type(error).__name__,
                       evidence=[])
        rows[n['id']] = row
    result = []
    for n in nodes:
        ident = n['id']
        row = rows[ident] or {}
        state = row.get('state')
        dependencies = [d for d in n['after'] if (rows[d] or {}).get('state') != 'complete']
        if state in TERMINAL or state == 'running':
            effective = state
        elif expired:
            effective = 'expired'
        elif dependencies:
            effective = 'waiting_dependency'
        elif state == 'waiting' and timestamp(row['retry_at']) > now:
            effective = 'waiting'
        else:
            effective = 'ready'
        result.append(dict(id=ident, title=n['title'], priority=n.get('priority', 10),
                           state=effective, depends_on=dependencies,
                           summary=row.get('summary', ''), evidence=row.get('evidence', []),
                           job_ids=row.get('job_ids', []),
                           **{k: row[k] for k in ('retry_at', 'blocker_kind', 'repair_signal', 'repair_evidence', 'recovery_evidence') if k in row}))
    return sorted(result, key=lambda r:(r['priority'], r['id']))


def publish_summary(root, plan, digest, rows, now, local_status):
    # Git publication is handled by the existing archive timer, not this worker.
    # Only material changes or one hourly heartbeat rewrite the summary.
    path = root/'reports/training'/plan['plan_id']/'status.json'
    data = dict(schema=1, plan_id=plan['plan_id'], plan_sha256=digest,
                valid_until=plan['valid_until'], coordinator=local_status, nodes=rows)
    try:
        previous = json.loads(path.read_text())
        old_time = timestamp(previous.pop('observed_at'))
    except (OSError, ValueError, KeyError, TypeError):
        previous, old_time = {}, now-timedelta(hours=2)
    if previous == data and now-old_time < timedelta(hours=1):
        return
    data['observed_at'] = now.isoformat()
    atomic(path, data)


def prompt_for(plan_path, directory, plan, digest, rows, recovery=False, diagnoses=()):
    runnable = rows
    diagnostic_rows = list(diagnoses)
    return (
        '你是本地科研执行 Agent。读取 AGENTS.md、实验操作 Skill、'
        'docs/workbench/night-operations.md 及夜间计划。只执行该计划授权范围内的工作。'
        '\n计划路径：'+str(plan_path)+'\n计划SHA256：'+digest+
        '\n回执目录：'+str(directory/'receipts')+
        '\n截止时间：'+plan['valid_until']+
        '\n先查8765真实 jobs/services/checkpoint 及已有回执，不重复提交。'
        '以现有工作台 preview/start/恢复和已验收代码为唯一执行入口。'
        '本轮只处理列出的事件节点，正常运行节点由程序只读监测；'
        '执行优先：已正常运行的作业继续运行，不因日志、同步、界面、非关键测试或报告缺失暂停。'
        '普通资源等待写 waiting 和合理 retry_at，不写 blocked；先执行其他独立节点。'
        '只有实际无法启动/继续、身份或科学配置错误、NaN、真实安全风险、用户暂停才限制该节点；不得扩大为全局阻塞。'
        '训练和评估可在不同GPU并行；同GPU仅以实时资源和工作台门禁为准。'
        '不得全局等待、改科学参数、增加训练号、扩大预算、删除权重或绕开门禁。'
        '优先完成已授权可执行任务；工程故障仅允许一次明确且可在5分钟内完成的轻量处理，'
        '无直接解决办法则记录原因并跳过该节点，留到集中汇报；不反复试验、不新造脚本、不扩大修复范围。'
        '非关键问题只记备注，不新增前置条件，不重复已有验收。'
        '启动后核对真实 lr_used、PID、job ID；提交不明确时先对账，绝不盲重试。'
        '不要在本轮长时间等待GPU作业结束，启动/核对后退出，由后续巡检继续。'
        '\n每个已处理节点原子写入 <node_id>.json（本地回执目录），包含'
        'plan_sha256、node_id、state(ready/running/waiting/blocked/complete/failed/cancelled)、'
        'summary（一句中文）、evidence（真实路径或摘要列表）、job_ids（实际ID列表）；'
        'waiting 必须含带时区 retry_at；complete 必须有真实证据。'
        'diagnostic_only 节点只允许诊断、在已有授权内做针对性工程修复及CPU验证；'
        '不得为该节点提交GPU作业。只有实际修复通过、当前真实作业及依赖复核无冲突且门禁通过，'
        '才可写 ready 并附非空 repair_signal 与 repair_evidence；否则保持 blocked，说明 blocker_kind。'
        '人工暂停、身份、审批及安全阻塞不得自行解锁。下一轮才允许重新预检并派发；'
        '若暂时等待资源，保留修复信号及验收证据直至成功提交。'
        '如作业仍运行，写 running；不要把提交成功当完成。'
        '诊断解锁的 recovery_evidence 必须指向仓库内已存在的真实本地测试/部署证据文件；'
        '不要用测试源码路径、计划文本、时间戳或未落盘的摘要代替证据。'
        '仅在状态实质变化、修复或终态时更新 progress.md；不要逐轮新增巡检段落、对话或通知。遵守共用Git锁。'+
        ('\n恢复巡检：上轮Agent退出异常，先只读核对全部可能已提交的作业、回执和实际进度，'
         '对身份仍不明确的节点写blocked并说明，不允许本轮提交任何新GPU操作。'
         '已明确未提交的独立节点保持ready，下一轮正常推进。' if recovery else '')+
        ('\n诊断专用节点（只读对账/最小工程修复/CPU验收；本轮不得启动GPU、训练或评估，'
         '仅可在回执中写入 recovery_evidence 后置为 ready，下一轮才允许派发）：'
         +json.dumps(diagnostic_rows, ensure_ascii=False) if diagnostic_rows else '')+
        '\n本轮节点：'+json.dumps(runnable, ensure_ascii=False)
    )


# Local read-only monitor. Status is a wake-up hint, not a completion receipt.
ACTIVE = {'running', 'starting', 'ready', 'stopping', 'pausing', 'queued',
          'waiting_for_gpus', 'pending', 'preparing', 'launching'}
EVENT_COOLDOWN = timedelta(minutes=10)
STALL_AFTER = timedelta(minutes=30)
DEFAULT_AGENT_BUDGET = 5


def get_jobs(action, **query):
    url = 'http://127.0.0.1:8765/api/'+action
    if query:
        url += '?'+urlencode(query)
    with build_opener(ProxyHandler({})).open(url, timeout=5) as response:
        data = json.load(response)
    if (not isinstance(data, dict) or data.get('error') or data.get('device_errors')
            or not isinstance(data.get('jobs'), list)):
        raise ValueError('incomplete jobs response')
    return data['jobs']


def observe_running(rows):
    running = [r for r in rows if r['state'] == 'running']
    ids = {i for r in running for i in r['job_ids'] if isinstance(i, str)}
    found = {}
    def collect(action, **query):
        try:
            jobs = get_jobs(action, **query)
        except (OSError, ValueError, TypeError, RuntimeError):
            return
        for job in jobs:
            if not isinstance(job, dict):
                continue
            for ident in (job.get('run'), job.get('id'), job.get('job_id')):
                if isinstance(ident, str) and ident in ids:
                    # Ambiguous matches are not evidence of a healthy job.
                    if ident in found and found[ident] != job:
                        found[ident] = None
                    else:
                        found[ident] = job
    if any(i.startswith('b1k2026__') for i in ids):
        collect('training/jobs', device='a100', benchmark='b1k2026')
        if any(i.startswith('b1k2026__') and i not in found for i in ids):
            for device in ('a6000', 'local'):
                collect('training/jobs', device=device, benchmark='b1k2026')
    if ids - found.keys():
        collect('launch/jobs', benchmark='b1k2026')
    return found


def due_events(rows, observations, previous, now):
    """Ignore routine step increments; select only actionable state changes."""
    history = dict(previous.get('dispatch_history', {}))
    progress = dict(previous.get('job_progress', {}))
    due = []
    for row in rows:
        ident = row['id']
        state = row['state']
        if state == 'ready':
            signal = json.dumps(['ready', row.get('retry_at'), row.get('repair_signal'),
                                 row.get('job_ids')], sort_keys=True)
        elif state == 'running':
            statuses = []
            for job_id in row['job_ids']:
                job = observations.get(job_id)
                if not job:
                    statuses.append([job_id, 'unknown'])
                    continue
                status = job.get('state') or job.get('status')
                if status not in ACTIVE or (status == 'running' and job.get('worker_alive') is False):
                    statuses.append([job_id, str(status), job.get('worker_alive') is False])
                    continue
                step = job.get('step')
                key = ident+':'+job_id
                if status == 'running' and isinstance(step, int) and not isinstance(step, bool):
                    old = progress.get(key, {})
                    if old.get('step') != step:
                        progress[key] = dict(step=step, at=now.isoformat())
                    elif now-timestamp(old['at']) >= STALL_AFTER:
                        statuses.append([job_id, 'no_step_progress', step])
            if not row['job_ids']:
                statuses.append(['missing_job_identity'])
            if not statuses:
                history.pop(ident, None)
                continue
            signal = json.dumps(['running_event', statuses], sort_keys=True)
        else:
            history.pop(ident, None)
            continue
        old = history.get(ident, {})
        if old.get('signal') == signal:
            if old.get('attempts', 0) >= 2:
                continue
            if now-timestamp(old['at']) < EVENT_COOLDOWN:
                continue
        due.append(dict(row, wake_signal=signal))
    return due, history, progress


def claim_events(history, candidates, now):
    for row in candidates:
        ident, signal = row['id'], row['wake_signal']
        old = history.get(ident, {})
        history[ident] = dict(signal=signal, at=now.isoformat(),
                              attempts=(old.get('attempts', 0) if old.get('signal') == signal else 0)+1)
    return history


def _has_local_recovery_evidence(root, evidence):
    """Require evidence references to resolve to files inside the local checkout."""
    if not isinstance(evidence, list) or not evidence:
        return False
    checkout = root.resolve()
    for value in evidence:
        if not isinstance(value, str) or not value.strip():
            return False
        path = Path(value)
        if not path.is_absolute():
            path = checkout / path
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(checkout)
        except (OSError, RuntimeError, ValueError):
            return False
        if not resolved.is_file():
            return False
    return True


def _guard_blocked_promotions(root, directory, before, after, digest, diagnoses):
    """Only the selected blocker may return to ready after local evidence."""
    diagnostic_ids = {row['id'] for row in diagnoses}
    before_by_id = {row['id']: row for row in before}
    for row in after:
        old = before_by_id.get(row['id'])
        if not old or old['state'] != 'blocked' or row['state'] not in {'ready','running','complete'}:
            continue
        receipt_path = directory/'receipts'/f"{row['id']}.json"
        try:
            payload = json.loads(receipt_path.read_text())
        except (OSError, ValueError, TypeError):
            payload = {}
        evidence = payload.get('recovery_evidence')
        repair_signal, repair_evidence = payload.get('repair_signal'), payload.get('repair_evidence')
        valid = (row['id'] in diagnostic_ids and row['state'] == 'ready'
                 and payload.get('plan_sha256') == digest
                 and payload.get('node_id') == row['id']
                 and isinstance(repair_signal, str) and bool(repair_signal.strip())
                 and isinstance(repair_evidence, list) and bool(repair_evidence)
                 and all(isinstance(e, str) and e.strip() for e in repair_evidence)
                 and _has_local_recovery_evidence(root, evidence))
        if valid:
            continue
        atomic(receipt_path, dict(payload, plan_sha256=digest, node_id=row['id'],
                                  state='blocked',
                                  summary='blocked promotion rejected: recovery_evidence required'))
        row.update(state='blocked',
                   summary='blocked promotion rejected: recovery_evidence required')


def tick(root, plan_path, config_path, dry_run=False):
    plan, digest = load_plan(plan_path)
    directory = root/'outputs/shared/night-coordinator'/plan['plan_id']
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'patrol.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('SKIP: another patrol is running')
            return 0
        now = utcnow()
        rows = view(plan, digest, directory, now)
        if dry_run:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
            return 0
        if now >= timestamp(plan['valid_until']):
            publish_summary(root, plan, digest, rows, now, 'expired_no_new_dispatch')
            return 0
        journal = directory/'invocation.json'
        previous = json.loads(journal.read_text()) if journal.exists() else {}
        recovery = previous.get('state') in ('sending', 'failed')
        # Never assume an interrupted submission is safe, even if plan changes.
        history_source = previous if previous.get('plan_sha256') == digest else {}
        recovery_attempts = previous.get('recovery_attempts', 0) if recovery else 0
        calls = history_source.get('agent_calls', 0)
        diagnosed = history_source.get('blocker_diagnoses', {})
        # A previously diagnosed blocker can become ready only with explicit
        # repair evidence. Do not modify or overwrite the Agent's receipt.
        for row in rows:
            if row['state'] == 'ready' and row['id'] in diagnosed:
                signal, evidence = row.get('repair_signal'), row.get('repair_evidence')
                if (not isinstance(signal, str) or not signal.strip() or not isinstance(evidence, list)
                        or not evidence or not all(isinstance(e, str) and e.strip() for e in evidence)
                        or not _has_local_recovery_evidence(root, row.get('recovery_evidence'))):
                    row.update(state='blocked', summary='receipt invalid: missing verified repair evidence')
        observations = observe_running(rows) if not recovery else {}
        due, history, progress = due_events(rows, observations, history_source, now)
        diagnostics, hints = blocker.select(rows, history_source, digest, now)
        # Research execution always takes precedence over standalone repair.
        if recovery or due:
            diagnostics = []
        for row in rows:
            if row['id'] in hints:
                row['diagnosis_status'] = hints[row['id']]
        selected = [r for r in rows if r['state'] in ('ready', 'running')] if recovery else due+diagnostics
        state = dict(previous, plan_sha256=digest, agent_calls=calls,
                     dispatch_history=history, job_progress=progress,
                     blocker_diagnoses=diagnosed)
        if not selected and not recovery:
            if state != previous:
                atomic(journal, state)
            publish_summary(root, plan, digest, rows, now, 'monitoring_no_agent_needed')
            return 0
        if config_path is None or not config_path.is_file():
            publish_summary(root, plan, digest, rows, now, 'agent_command_not_configured')
            return 1
        config_path = config_path.resolve()
        # No remotely committed config can select an executable.
        if config_path.is_relative_to(root.resolve()) and not config_path.is_relative_to(
                (root/'outputs/shared/night-coordinator').resolve()):
            raise ValueError('agent config must be local, outside tracked source')
        config = json.loads(config_path.read_text())
        command = config.get('argv')
        if not isinstance(command, list) or not command or not all(
                isinstance(v, str) and v for v in command):
            raise ValueError('local config must contain an explicit Agent wrapper argv')
        timeout = config.get('timeout_seconds', 600)
        if type(timeout) is not int or not 30 <= timeout <= 900:
            raise ValueError('patrol timeout must be 30–900 seconds')
        budget = config.get('max_agent_calls', DEFAULT_AGENT_BUDGET)
        if type(budget) is not int or not 1 <= budget <= DEFAULT_AGENT_BUDGET:
            raise ValueError('max_agent_calls must be 1–5')
        # Do not spend the final invocation on optional standalone diagnosis.
        if diagnostics and not due and not recovery and calls >= budget-1:
            publish_summary(root, plan, digest, rows, now, 'diagnosis_deferred_execution_budget')
            return 0
        if calls >= budget:
            if state != previous:
                atomic(journal, state)
            publish_summary(root, plan, digest, rows, now, 'agent_budget_exhausted')
            return 0
        if diagnostics and not due and not recovery:
            timeout = min(timeout, 300)
        if (timestamp(plan['valid_until'])-now).total_seconds() < timeout:
            publish_summary(root, plan, digest, rows, now, 'deadline_near_no_new_dispatch')
            return 0
        if recovery and recovery_attempts >= 2:
            publish_summary(root, plan, digest, rows, now, 'agent_recovery_exhausted')
            return 1
        recovery_attempts += int(recovery)
        if not recovery:
            state['dispatch_history'] = claim_events(history, due, now)
            state['blocker_diagnoses'] = blocker.claim(history_source, digest, diagnostics, now)
        # Persist budget and event claims before invoking, including crashes.
        state.update(state='sending', at=now.isoformat(),
                     recovery_attempts=recovery_attempts, agent_calls=calls+1)
        atomic(journal, state)
        try:
            result = subprocess.run(command, input=prompt_for(plan_path, directory, plan, digest, selected, recovery, diagnostics),
                                    text=True, cwd=root, timeout=timeout)
            status = 'returned' if result.returncode == 0 else 'failed'
        except (OSError, subprocess.TimeoutExpired):
            status = 'failed'
        state.update(state=status, at=utcnow().isoformat(),
                     recovery_attempts=recovery_attempts if status == 'failed' else 0)
        if recovery and status == 'returned':
            # Read-only reconciliation has determined which nodes remain ready.
            state['dispatch_history'] = {}
        atomic(journal, state)
        before = rows
        rows = view(plan, digest, directory, utcnow())
        _guard_blocked_promotions(root, directory, before, rows, digest, diagnostics)
        publish_summary(root, plan, digest, rows, utcnow(), 'patrol_'+status)
        return 0 if status == 'returned' else 1


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--agent-config', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    return tick(args.root.resolve(), args.plan.resolve(), args.agent_config, args.dry_run)


if __name__ == '__main__':
    raise SystemExit(main())
