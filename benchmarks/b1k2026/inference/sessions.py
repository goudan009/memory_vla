"""Capacity of observed native services, including legacy single-session jobs."""
from collections import Counter


def capacity(policy):
    spec = policy.get('serve_spec') or policy
    return 4 if spec.get('session_isolation') == 'connection-v1' else 1


def process_identity(policy):
    external = policy.get('external_process') or {}
    return tuple(policy.get(k, external.get(k)) for k in ('pid', 'start_ticks'))


def same_policy_process(left, right):
    if (left.get('host'), left.get('port')) != (right.get('host'), right.get('port')):
        return False
    a, b = process_identity(left), process_identity(right)
    return a == b if None not in a and None not in b else True


def check_capacity(selected, active):
    needed = Counter((p['host'], p['port']) for p in selected)
    # Paused/finished jobs have no live WebSocket consumers. A reused port
    # with a different verified process identity is also a different service.
    consumers = [p for job in active
        if job.get('state') not in ('paused', 'interrupted', 'complete', 'failed', 'cancelled', 'stopped', 'exited')
        for p in (job.get('policy_identities') or [job.get('policy_identity') or {}])]
    for policy in selected:
        key = (policy['host'], policy['port'])
        occupied = sum(same_policy_process(p, policy) for p in consumers)
        if needed[key] + occupied > capacity(policy):
            raise ValueError('推理服务会话容量不足；旧版仅支持单环境，请启动新版共享服务（最多 4 环境）')
