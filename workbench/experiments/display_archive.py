"""Manual native evaluation visibility. This overlay never owns a job or its results."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


ROUTE = '/api/workbench/evaluation-display-archive'
NATIVE = 'b1k2026_websocket'
JOB_ID = re.compile(r'[A-Za-z0-9_-]{1,128}')
TERMINAL = {'complete', 'completed', 'failed', 'paused', 'stopped', 'interrupted',
            'cancelled', 'canceled', 'exited'}
ACTIVE = {'running', 'starting', 'stopping', 'queued', 'loading', 'initializing',
          'submitted', 'resuming', 'waiting_for_gpus', 'syncing'}


def blocker(row):
    """A positive, unambiguous terminal status is required; recheck on every projection."""
    states = [row[key] for key in ('state', 'status', 'process_state') if row.get(key) is not None]
    if not all(isinstance(state, str) for state in states):
        return 'unverified'
    progress, queue = row.get('progress') or {}, row.get('queue') or {}
    if not isinstance(progress, dict) or not isinstance(queue, dict):
        return 'unverified'
    if (any(state in ACTIVE for state in states) or row.get('active') is True
            or row.get('worker_alive') is True or row.get('evaluation_category') == 'running'
            or progress.get('worker_alive') is True
            or queue.get('supervisor_alive') is True):
        return 'active'
    if row.get('identity_ambiguous'):
        return 'ambiguous'
    if (not states or not all(state in TERMINAL for state in states)
            or row.get('detail_error') or row.get('archive_state_conflict')):
        return 'unverified'
    return None


@contextmanager
def registered(local, remote, ids):
    """Hold registration locks through commit; no snapshots, reconciliation, or ledger writes."""
    if local is None:
        raise RuntimeError('评估登记服务不可用，未更改展示归档')
    matches = defaultdict(list)
    with ExitStack() as locks:
        locks.enter_context(local.lock)
        if remote is not None:
            locks.enter_context(remote.lock)
        for job in local.jobs:
            key = job.get('id')
            if key not in ids or (job.get('plan') or {}).get('kind') != NATIVE:
                continue
            # poll only: the live process wins over stale terminal metadata. Catalog
            # reads are intentionally avoided here (some managers persist a display ledger).
            proc = job.get('process')
            observed = 'unknown' if proc is None else ('running' if proc.poll() is None else 'complete')
            matches[key].append(blocker({**job, 'process_state': observed}))
        if remote is not None:
            for key in ids:
                record = remote.records.get(key)
                if record and (record.get('plan') or {}).get('kind') == NATIVE:
                    matches[key].append(blocker(record))
        yield {key: ('active' if 'active' in states else 'ambiguous' if len(states) != 1 else states[0])
               for key, states in matches.items()}


def parse(request):
    if not isinstance(request, dict) or request.keys() - {'operation', 'job_ids', 'reason'}:
        raise ValueError('无效的展示归档请求')
    op, ids, reason = (request.get(k) for k in ('operation', 'job_ids', 'reason'))
    if op not in ('archive', 'unarchive') or not isinstance(ids, list) or not 1 <= len(ids) <= 1000:
        raise ValueError('请指定操作与 1 至 1000 个明确的登记 ID')
    if not all(isinstance(key, str) and JOB_ID.fullmatch(key) for key in ids):
        raise ValueError('无效的评估作业 ID')
    if reason is None and op == 'unarchive':
        reason = ''
    if not isinstance(reason, str) or len(reason) > 512 or (op == 'archive' and not reason.strip()):
        raise ValueError('归档原因不能为空或多于 512 个字符')
    return op, list(dict.fromkeys(ids)), reason.strip()


class PreviewConflict(ValueError):
    """The requested mutation no longer matches the preview; nothing was written."""


class DisplayArchive:
    def __init__(self, root, *, path=None):
        self.path = Path(path or os.environ.get('WORKBENCH_EVALUATION_DISPLAY_ARCHIVE')
                         or Path(root) / 'outputs/evaluation_display_archive.json')

    def _read(self):
        try:
            stored = json.loads(self.path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return {}
        if not isinstance(stored, dict) or stored.get('version') != 1 or not isinstance(stored.get('entries'), dict):
            raise ValueError('无效的展示归档文件；保留原文件')
        entries = stored['entries']
        for key, entry in entries.items():
            if (not JOB_ID.fullmatch(key) or not isinstance(entry, dict) or entry.get('job_id') != key
                    or not all(isinstance(entry.get(k), str) and entry[k].strip()
                               for k in ('reason', 'archived_at', 'archived_by'))):
                raise ValueError('无效的展示归档记录；保留原文件')
        return entries

    def listing(self):
        entries = self._read()  # Readers see one complete revision via os.replace.
        return {'total': len(entries), 'entries': [entries[key] for key in sorted(entries)]}

    def project(self, rows):
        entries = self._read()
        result = []
        for row in rows:
            entry = entries.get(row.get('id'))
            archived = bool(entry and not blocker(row))
            result.append(dict(row, display_archived=archived,
                               display_archive_reason=entry['reason'] if archived else None))
        return result

    def _write(self, entries):
        with NamedTemporaryFile('w', encoding='utf-8', dir=self.path.parent, delete=False) as f:
            name = f.name
            try:
                json.dump({'version': 1, 'entries': entries}, f, ensure_ascii=False, sort_keys=True)
                f.write('\n')
                f.flush()
                os.fsync(f.fileno())
                os.replace(name, self.path)
            finally:
                Path(name).unlink(missing_ok=True)

    def apply(self, request, *, local=None, remote=None):
        if not isinstance(request, dict):
            raise ValueError('无效的展示归档请求')
        request = dict(request)
        preview = request.pop('preview', False)
        expected = request.pop('preview_sha256', None)
        if type(preview) is not bool or (expected is not None and (
                preview or not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected))):
            raise ValueError('无效的展示归档预览参数')
        op, ids, reason = parse(request)
        changed, unchanged, skipped = [], [], {}
        with ExitStack() as locks:
            eligibility = (locks.enter_context(registered(local, remote, set(ids)))
                           if op == 'archive' else {})
            # Preview only reads an atomic revision. No directory, lock file, or
            # ledger is created; submit rechecks the same plan under both locks.
            if not preview:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                lock = locks.enter_context(self.path.with_name(self.path.name + '.lock').open('a'))
                fcntl.flock(lock, fcntl.LOCK_EX)
            entries = self._read()
            before = {k: entries[k] for k in ids if k in entries}
            for key in ids:
                if op == 'archive' and eligibility.get(key, 'not_registered'):
                    skipped[key] = eligibility.get(key, 'not_registered')
                elif (op == 'archive') == (key in entries):
                    unchanged.append(key)
                else:
                    changed.append(key)
            plan = dict(operation=op, changed=changed, unchanged=unchanged, skipped=skipped)
            if preview or expected is not None:
                binding = dict(schema='evaluation-display-archive-v1', job_ids=ids, reason=reason,
                               before=before, **plan)
                digest = hashlib.sha256(json.dumps(binding, sort_keys=True, ensure_ascii=False,
                                                    separators=(',', ':')).encode()).hexdigest()
                if preview:
                    return dict(preview=True, preview_sha256=digest, current_total=len(entries),
                                projected_total=len(entries)+(1 if op == 'archive' else -1)*len(changed), **plan)
                if digest != expected:
                    raise PreviewConflict('展示归档预览已变化；请重新预览，未写入变更')
            if changed:
                now = datetime.now(timezone.utc).isoformat()
                for key in changed:
                    if op == 'archive':
                        entries[key] = dict(job_id=key, reason=reason, archived_at=now, archived_by='workbench')
                    else:
                        del entries[key]
                self._write(entries)
            return dict(total=len(entries), entries={k: entries[k] for k in ids if k in entries}, **plan)
