"""Bounded diagnostic selection for the existing night coordinator.
No GPU calls, Git operations, job submissions, or receipt mutations here.
The coordinator persists the journal before dispatching a diagnostic patrol.
"""
from datetime import datetime, timedelta

COOLDOWN = timedelta(minutes=10)
ATTEMPTS = 2
MAX_PER_NODE = 4
MAX_PER_PLAN = 4


def select(rows, journal, digest, now):
    """Return one due diagnostic and display hints; never promote to ready."""
    history = journal.get('blocker_diagnoses', {}) if journal.get('plan_sha256') == digest else {}
    plan_total = sum(max(0, entry.get('total', 0)) for entry in history.values()
                     if isinstance(entry, dict) and type(entry.get('total', 0)) is int)
    candidates, hints = [], {}
    for row in sorted(rows, key=lambda r: (r.get('priority', 10), r['id'])):
        if row.get('state') != 'blocked':
            continue
        ident = row['id']
        kind = row.get('blocker_kind', 'unknown')
        if kind in {'approval', 'identity', 'safety', 'manual'} or row.get('summary', '').startswith('receipt invalid:'):
            hints[ident] = 'needs_decision'
            continue
        if row.get('depends_on'):
            hints[ident] = 'waiting_dependency'
            continue
        # Legacy blocked receipts receive a diagnostic, not execution permission.
        # Only an explicit, locally verified repair signal can reset the small
        # per-signal budget; routine Git/report updates must not be used here.
        signal = row.get('repair_signal') if row.get('repair_evidence') else None
        signal = signal if isinstance(signal, str) and signal else 'initial'
        old = history.get(ident, {})
        attempts = old.get('attempts', 0) if old.get('signal') == signal else 0
        total = old.get('total', 0)
        if attempts >= ATTEMPTS or total >= MAX_PER_NODE:
            hints[ident] = 'needs_repair_review'
            continue
        if plan_total >= MAX_PER_PLAN:
            hints[ident] = 'plan_diagnosis_budget_exhausted'
            continue
        if old.get('last_at') and now - datetime.fromisoformat(old['last_at']) < COOLDOWN:
            hints[ident] = 'diagnosis_cooldown'
            continue
        hints[ident] = 'diagnosis_due'
        candidates.append(dict(row, diagnostic_only=True, signal=signal))
    return candidates[:1], hints


def claim(journal, digest, candidates, now):
    """Charge the attempt before invoking the Agent, including crashes."""
    history = dict(journal.get('blocker_diagnoses', {})) if journal.get('plan_sha256') == digest else {}
    for row in candidates:
        ident, signal = row['id'], row['signal']
        old = history.get(ident, {})
        history[ident] = dict(signal=signal,
            attempts=(old.get('attempts', 0) if old.get('signal') == signal else 0)+1,
            total=old.get('total', 0)+1, last_at=now.isoformat())
    return history
