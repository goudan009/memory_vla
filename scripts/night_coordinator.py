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

try:
    from . import night_blocker_recovery as recovery
except ImportError:  # direct script execution
    import night_blocker_recovery as recovery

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
                           blocker_kind=row.get('blocker_kind'),
                           repair_signal=row.get('repair_signal'),
                           repair_evidence=row.get('repair_evidence'),
                           recovery_evidence=row.get('recovery_evidence')))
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
    runnable = [r for r in rows if r['state'] in ('ready', 'running')]
    diagnostic_rows = list(diagnoses)
    return (
        '你是本地科研执行 Agent。读取 AGENTS.md、实验操作 Skill、'
        'docs/workbench/night-operations.md 及夜间计划。只执行该计划授权范围内的工作。'
        '\n计划路径：'+str(plan_path)+'\n计划SHA256：'+digest+
        '\n回执目录：'+str(directory/'receipts')+
        '\n截止时间：'+plan['valid_until']+
        '\n先查8765真实 jobs/services/checkpoint 及已有回执，不重复提交。'
        '以现有工作台 preview/start/恢复和已验收代码为唯一执行入口。'
        '本轮巡检优先处理高优先级可执行节点，同时检查所有 running 节点；'
        '一个节点等待显存、磁盘、源码或验收时，明确记录并继续其他独立节点。'
        '训练和评估可在不同GPU并行；同GPU仅以实时资源和工作台门禁为准。'
        '不得全局等待、改科学参数、增加训练号、扩大预算、删除权重或绕开门禁。'
        '工程故障最多进行一次有证据的针对性修复尝试，之后标记 blocked，'
        '不要陷入重复测试或新造执行脚本。'
        '启动后核对真实 lr_used、PID、job ID；提交不明确时先对账，绝不盲重试。'
        '不要在本轮长时间等待GPU作业结束，启动/核对后退出，由后续巡检继续。'
        '\n每个已处理节点原子写入 <node_id>.json（本地回执目录），包含'
        'plan_sha256、node_id、state(ready/running/waiting/blocked/complete/failed/cancelled)、'
        'summary（一句中文）、evidence（真实路径或摘要列表）、job_ids（实际ID列表）；'
        'waiting 必须含带时区 retry_at；complete 必须有真实证据。'
        'blocked 是人工/云端诊断后才可解锁的状态，不要自行重复。'
        '如作业仍运行，写 running；不要把提交成功当完成。'
        '诊断解锁的 recovery_evidence 必须指向仓库内已存在的真实本地测试/部署证据文件；'
        '不要用测试源码路径、计划文本、时间戳或未落盘的摘要代替证据。'
        '更新实验 progress.md 的真实节点和作业归属；遵守共用Git锁。'+
        ('\n恢复巡检：上轮Agent退出异常，先只读核对全部可能已提交的作业、回执和实际进度，'
         '对身份仍不明确的节点写blocked并说明，不允许本轮提交任何新GPU操作。'
         '已明确未提交的独立节点保持ready，下一轮正常推进。' if recovery else '')+
        ('\n诊断专用节点（只读对账/最小工程修复/CPU验收；本轮不得启动GPU、训练或评估，'
         '仅可在回执中写入 recovery_evidence 后置为 ready，下一轮才允许派发）：'
         +json.dumps(diagnostic_rows, ensure_ascii=False) if diagnostic_rows else '')+
        '\n本轮节点：'+json.dumps(runnable, ensure_ascii=False)
    )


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
        valid = (row['id'] in diagnostic_ids and row['state'] == 'ready'
                 and payload.get('plan_sha256') == digest
                 and payload.get('node_id') == row['id']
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
        runnable = [r for r in rows if r['state'] in ('ready', 'running')]
        if now >= timestamp(plan['valid_until']):
            publish_summary(root, plan, digest, rows, now, 'expired_no_new_dispatch')
            return 0
        journal = directory/'invocation.json'
        previous = json.loads(journal.read_text()) if journal.exists() else {}
        patrol_recovery = previous.get('state') in ('sending', 'failed')
        diagnoses, hints = recovery.select(rows, previous, digest, now)
        if patrol_recovery:
            diagnoses = []
        for row in rows:
            if row['id'] in hints:
                row['diagnostic_hint'] = hints[row['id']]
        if not runnable and not diagnoses and not patrol_recovery:
            publish_summary(root, plan, digest, rows, now, 'waiting_or_terminal')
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
        if (timestamp(plan['valid_until'])-now).total_seconds() < timeout:
            publish_summary(root, plan, digest, rows, now, 'deadline_near_no_new_dispatch')
            return 0
        # Journal before invoking. Interrupted invocations get a bounded,
        # read-only reconciliation patrol before any normal dispatch.
        recovery_attempts = previous.get('recovery_attempts', 0) if patrol_recovery else 0
        if patrol_recovery and recovery_attempts >= 2:
            publish_summary(root, plan, digest, rows, now, 'agent_recovery_exhausted')
            return 1
        recovery_attempts += int(patrol_recovery)
        blocker_diagnoses = recovery.claim(previous, digest, diagnoses, now)
        atomic(journal, dict(state='sending', at=now.isoformat(), plan_sha256=digest,
                             recovery_attempts=recovery_attempts,
                             blocker_diagnoses=blocker_diagnoses))
        try:
            result = subprocess.run(command, input=prompt_for(plan_path, directory, plan, digest, rows,
                                                              patrol_recovery, diagnoses),
                                    text=True, cwd=root, timeout=timeout)
            status = 'returned' if result.returncode == 0 else 'failed'
        except (OSError, subprocess.TimeoutExpired):
            status = 'failed'
        atomic(journal, dict(state=status, at=utcnow().isoformat(), plan_sha256=digest,
                             recovery_attempts=recovery_attempts if status == 'failed' else 0,
                             blocker_diagnoses=blocker_diagnoses))
        before = rows
        rows = view(plan, digest, directory, utcnow())
        _guard_blocked_promotions(root, directory, before, rows, digest, diagnoses)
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
