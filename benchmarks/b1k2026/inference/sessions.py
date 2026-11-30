"""Capacity of observed native services, including legacy single-session jobs."""
from collections import Counter


def capacity(policy):
    spec = policy.get('serve_spec') or policy
    return 4 if spec.get('session_isolation') == 'connection-v1' else 1


def check_capacity(selected, active):
    needed = Counter((p['host'], p['port']) for p in selected)
    occupied = Counter((p.get('host'), p.get('port')) for job in active
        for p in (job.get('policy_identities') or [job.get('policy_identity') or {}]))
    for policy in selected:
        key = (policy['host'], policy['port'])
        if needed[key] + occupied[key] > capacity(policy):
            raise ValueError('推理服务会话容量不足；旧版仅支持单环境，请启动新版共享服务（最多 4 环境）')
