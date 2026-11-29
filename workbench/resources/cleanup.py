"""Audited, local-only retirement of historical experiment products.

This is deliberately a fixed recipe, not an arbitrary-path deletion API.
The CLI and HTTP handler call the same service, including live Workbench checks.
"""
from __future__ import annotations

import argparse
import ast
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import time
from urllib.request import urlopen
from urllib.error import HTTPError
import uuid

CONFIRM = 'DELETE LEGACY ARTIFACTS'
TERMINAL = {'stopped', 'failed', 'exited', 'complete', 'completed', 'cancelled',
            'paused', 'interrupted', 'deleted'}
OUTPUT_FOLDERS = (
    'overnight_memory_task40_20261114', 'benchmarks', 'task2_memory_training_20261113',
    'diagnostics', 'workbench-layout-check.SnNt7j', 'evaluation', 'v2_groot_memoryvla',
    'npm-cache', 'web-recommendation-check.aFbtDK', 'b1k_body_activity_0_34_40',
    'b1k2026_test_archive',
)
SOURCE_SUFFIXES = {'.py', '.sh', '.js', '.ts', '.tsx', '.jsx', '.html', '.css',
                   '.md', '.rst', '.toml', '.yaml', '.yml', '.ipynb', '.so', '.cu',
                   '.c', '.h', '.cpp', '.cfg', '.ini'}


def save(path, value):
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


class CleanupService:
    def __init__(self, project, url='http://127.0.0.1:8765'):
        self.project = Path(project).absolute()
        if self.project.resolve() != self.project:
            raise ValueError('仓库根目录不能经过软链接')
        self.records = self.project / 'reports/resource_cleanup'
        self.url = url.rstrip('/')

    def roots(self):
        roots = [self.project / 'outputs' / name for name in OUTPUT_FOLDERS]
        for name in ('test_01', 'test_02', 'test_04'):
            base = self.project / 'Output' / name
            if base.is_dir() and not base.is_symlink():
                roots.extend(p for p in sorted(base.iterdir())
                             if re.fullmatch(r'experiment_\d{2}', p.name))
        return roots

    def _json(self, route):
        with urlopen(self.url + route, timeout=30) as response:
            return json.load(response)

    def live_check(self):
        local = self._json('/api/services').get('local', {})
        if local.get('ok') is not True or not isinstance(local.get('processes'), list):
            raise ValueError('本机实时进程状态不可查；保留产物')
        if any(row.get('kind') in ('training', 'inference', 'evaluation')
               for row in local['processes']):
            raise ValueError('本机存在活动训练/推理/评估；保留产物')
        for route in ('/api/launch/jobs', '/api/benchmarks/jobs',
                      '/api/inference/jobs?benchmark=b1k2026&device=local'):
            rows = self._json(route).get('jobs')
            if not isinstance(rows, list) or any(
                    (row.get('state') or row.get('status')) not in TERMINAL for row in rows):
                raise ValueError('本机作业活动或状态未知：' + route)
        return {'local': local, 'checked_at': time.time()}

    def _tracked(self):
        result = subprocess.run(['git', '-C', str(self.project), 'ls-files', '-z'],
                                capture_output=True, check=True)
        return set(os.fsdecode(p) for p in result.stdout.split(b'\0') if p)

    def _keep(self, relative, tracked):
        path = Path(relative)
        return (relative in tracked or path.suffix.lower() in SOURCE_SUFFIXES
                or any(part in ('scripts', 'workflow') for part in path.parts)
                or relative.startswith('Output/test_01/experiment_01/checkpoints/'))

    def inventory(self):
        tracked = self._tracked()
        files, kept, errors, directories = [], [], [], []
        device = self.project.stat().st_dev
        def walk(path):
            relative = str(path.relative_to(self.project))
            try:
                info = path.lstat()
                if info.st_dev != device:
                    kept.append({'path': relative, 'reason': 'different-filesystem'})
                elif stat.S_ISLNK(info.st_mode):
                    kept.append({'path': relative, 'reason': 'symlink'})
                elif stat.S_ISDIR(info.st_mode):
                    # Never traverse a symlinked ancestor, including a swapped root.
                    if path.resolve() != path:
                        raise ValueError('软链接路径：' + relative)
                    directories.append(relative)
                    with os.scandir(path) as entries:
                        for entry in sorted(entries, key=lambda e: e.name):
                            walk(Path(entry.path))
                elif not stat.S_ISREG(info.st_mode) or self._keep(relative, tracked):
                    kept.append({'path': relative, 'reason': 'source/tracked/restore'})
                else:
                    files.append([relative, info.st_dev, info.st_ino, info.st_size,
                                  info.st_mtime_ns, info.st_blocks * 512])
            except (OSError, ValueError) as error:
                errors.append({'path': relative, 'error': str(error)})
        for root in self.roots():
            if os.path.lexists(root):
                if any(p.is_symlink() for p in (root, *root.parents)):
                    kept.append({'path': str(root.relative_to(self.project)), 'reason': 'symlink-root'})
                else:
                    walk(root)
        digest = hashlib.sha256(json.dumps(files, separators=(',', ':')).encode()).hexdigest()
        return dict(files=files, kept=kept, errors=errors, directories=directories,
                    digest=digest, file_count=len(files), bytes=sum(f[3] for f in files),
                    allocated_bytes=sum(f[5] for f in files))

    def process_check(self, inventory):
        targets = {str(self.project / row[0]) for row in inventory['files']}
        retire, blockers, unverified = [], [], []
        watcher = str(self.project / 'outputs/overnight_memory_task40_20261114/watch_and_sync.py')
        roots = [str(p) + '/' for p in self.roots()]
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit() or int(proc.name) == os.getpid():
                continue
            try:
                if proc.stat().st_uid != os.getuid():
                    continue
                argv = (proc / 'cmdline').read_bytes().split(b'\0')
                argv = [os.fsdecode(arg) for arg in argv if arg]
                if not argv:
                    continue
                start = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[19]
                identity = {'pid': int(proc.name), 'start': start, 'argv': argv}
                if len(argv) >= 2 and Path(argv[0]).name.startswith('python') and watcher in argv[1:3]:
                    retire.append(identity)
                    continue
                references = []
                try:
                    cwd_target = os.readlink(proc / 'cwd').removesuffix(' (deleted)')
                    if cwd_target in targets or any(cwd_target == root.rstrip('/') or cwd_target.startswith(root) for root in roots):
                        references.append(cwd_target)
                except OSError:
                    unverified.append({'pid': int(proc.name), 'reason': 'cwd-unreadable'})
                try:
                    descriptors = list((proc / 'fd').iterdir())
                except PermissionError:
                    descriptors = []
                    unverified.append({'pid': int(proc.name), 'reason': 'fds-unreadable'})
                    process_name = Path(argv[0]).name
                    if not (process_name == '(sd-pam)' or process_name.startswith('sshd:')
                            or process_name == 'sftp-server'):
                        blockers.append({**identity, 'error': 'fds-unreadable'})
                for ref in descriptors:
                    try:
                        target = os.readlink(ref).removesuffix(' (deleted)')
                        if target in targets or any(target.startswith(root) and Path(target).is_dir() for root in roots):
                            references.append(target)
                    except OSError:
                        pass
                for arg in argv[1:]:
                    if arg in targets or any(arg.startswith(root) for root in roots):
                        references.append(arg)
                if references:
                    blockers.append({**identity, 'references': sorted(set(references))[:20]})
            except (FileNotFoundError, ProcessLookupError):
                continue
            except PermissionError:
                unverified.append({'pid': int(proc.name), 'reason': 'process-unreadable'})
        return {'retire_processes': retire, 'blockers': blockers, 'unverified': unverified}

    def preview(self):
        observed = self.live_check()
        inventory = self.inventory()
        processes = self.process_check(inventory)
        job = uuid.uuid4().hex
        self.records.mkdir(parents=True, exist_ok=True)
        manifest = self.records / (job + '.manifest.json.gz')
        with gzip.open(manifest, 'wt', encoding='utf-8') as stream:
            json.dump(inventory, stream, ensure_ascii=False, separators=(',', ':'))
        record = dict(job_id=job, state='preview', created_at=time.time(), project=str(self.project),
                      url=self.url, observed=observed,
                      **{k: v for k, v in inventory.items() if k not in ('files', 'directories', 'kept')},
                      kept_count=len(inventory['kept']), manifest=str(manifest), **processes)
        save(self.records / (job + '.json'), record)
        return self.summary(record)

    @staticmethod
    def summary(record):
        summary = {k: v for k, v in record.items() if k not in ('files', 'directories', 'kept', 'observed', 'errors')}
        summary.update(errors_count=len(record.get('errors', [])), error_sample=record.get('errors', [])[:12],
                       kept_count=record.get('kept_count', len(record.get('kept', []))), confirm_text=CONFIRM,
                       receipt='reports/resource_cleanup/' + record['job_id'] + '.json')
        return summary

    def status(self, job):
        if not isinstance(job, str) or not re.fullmatch('[a-f0-9]{32}', job):
            raise ValueError('清理记录编号不正确')
        record = json.loads((self.records / (job + '.json')).read_text())
        if record['project'] != str(self.project):
            raise ValueError('清理记录不属于当前仓库')
        return record

    def start(self, job, digest, confirm):
        if confirm != CONFIRM:
            raise ValueError('需要明确确认永久删除：' + CONFIRM)
        record = self.status(job)
        if record['state'] != 'preview' or record['digest'] != digest:
            raise ValueError('预览已使用或摘要不匹配；请重新预览')
        if record['blockers']:
            raise ValueError('预览发现活动依赖，不能删除')
        self.live_check()
        # Worker atomically locks and revalidates before touching any product.
        log = self.records / (job + '.log')
        with log.open('ab') as stream:
            process = subprocess.Popen([sys.executable, '-m', 'workbench.resources.cleanup',
                                        '--repo', str(self.project), '--job', job, '--digest', digest],
                                       cwd=self.project, stdout=stream, stderr=stream,
                                       start_new_session=True)
        return {'job_id': job, 'state': 'submitted', 'pid': process.pid,
                'receipt': str(self.records / (job + '.json'))}

    def reconcile(self, job):
        """Keep an unrestarted legacy server's terminal job objects queryable.

        Only restore tiny tombstone logs whose exact files were already included
        in this completed cleanup manifest. No results or weights are restored.
        """
        record = self.status(job)
        if record['state'] not in ('complete', 'partial'):
            raise ValueError('仅可修复已完成清理的历史日志引用')
        with gzip.open(record['manifest'], 'rt', encoding='utf-8') as stream:
            inventory = json.load(stream)
        deleted = {row[0] for row in inventory['files']}
        repaired = record.setdefault('runtime_tombstones', [])
        for _ in range(1000):
            try:
                self._json('/api/launch/jobs')
                record['legacy_jobs_query_ok'] = True
                break
            except HTTPError as error:
                message = json.load(error).get('error', '')
                prefix = "[Errno 2] No such file or directory: "
                if not message.startswith(prefix):
                    raise ValueError('未识别的运行时查询错误：' + message)
                path = Path(ast.literal_eval(message[len(prefix):]))
                relative = str(path.relative_to(self.project))
                if (relative not in deleted or path.parent.name != 'logs'
                        or not re.fullmatch(r'[a-f0-9]{12}\.log', path.name)):
                    raise ValueError('缺失日志不属于已授权清理清单：' + str(path))
                if any(parent.is_symlink() for parent in path.parents):
                    raise ValueError('历史日志路径包含软链接')
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('x') as stream:
                    stream.write('Historical artifacts permanently deleted through Workbench cleanup ' + job + '.\n')
                repaired.append(relative)
                save(self.records / (job + '.json'), record)
        save(self.records / (job + '.json'), record)
        return {'job_id': job, 'legacy_jobs_query_ok': record.get('legacy_jobs_query_ok', False),
                'runtime_tombstones': repaired}

    def _parent_fd(self, relative):
        parts = Path(relative).parts
        if Path(relative).is_absolute() or '..' in parts:
            raise ValueError('清单路径无效')
        descriptor = os.open(self.project, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for part in parts[:-1]:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = child
            return descriptor, parts[-1]
        except BaseException:
            os.close(descriptor)
            raise

    def execute(self, job, digest):
        with (self.records / 'cleanup.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            record = self.status(job)
            if record['state'] != 'preview' or record['digest'] != digest:
                raise ValueError('清理记录已使用或摘要不匹配')
            try:
                self.live_check()
                with gzip.open(record['manifest'], 'rt', encoding='utf-8') as stream:
                    reviewed_inventory = json.load(stream)
                processes = self.process_check({'files': reviewed_inventory['files']})
                if processes['blockers'] or processes['retire_processes'] != record['retire_processes']:
                    raise ValueError('活动依赖发生变化；请重新预览')
                for proc in processes['retire_processes']:
                    # Revalidate PID identity immediately before SIGTERM.
                    current = Path('/proc') / str(proc['pid'])
                    if current.exists():
                        start = (current / 'stat').read_text().rsplit(')', 1)[1].split()[19]
                        if start != proc['start']:
                            raise ValueError('旧同步进程 PID 已复用')
                        os.kill(proc['pid'], signal.SIGTERM)
                deadline = time.monotonic() + 5
                while any((Path('/proc') / str(p['pid'])).exists() for p in processes['retire_processes']):
                    alive = False
                    for process in processes['retire_processes']:
                        proc = Path('/proc') / str(process['pid'])
                        try:
                            state = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
                            alive |= state != 'Z'
                        except FileNotFoundError:
                            continue
                    if not alive:
                        break
                    if time.monotonic() >= deadline:
                        raise ValueError('旧同步进程未退出；保留产物')
                    time.sleep(0.1)
                record['retired_processes'] = processes['retire_processes']
                # Snapshot only after a specifically previewed legacy writer has stopped.
                # If it changed products since preview, fail closed and require a fresh preview.
                inventory = self.inventory()
                if inventory['digest'] != digest:
                    raise ValueError('文件在预览后发生变化；旧同步进程已停止，请重新预览')
                current_processes = self.process_check(inventory)
                if current_processes['blockers'] or current_processes['retire_processes']:
                    raise ValueError('停止旧同步进程后仍检测到活动依赖；保留产物')
                record.update(state='running', started_at=time.time(), deleted_files=0,
                              deleted_bytes=0, deleted_allocated_bytes=0, failures=[])
                save(self.records / (job + '.json'), record)
                for index, row in enumerate(inventory['files']):
                    descriptor = None
                    try:
                        descriptor, name = self._parent_fd(row[0])
                        info = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                        if not stat.S_ISREG(info.st_mode) or [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns] != row[1:5]:
                            raise ValueError('文件身份变化；未删除')
                        os.unlink(name, dir_fd=descriptor)
                        record['deleted_files'] += 1
                        record['deleted_bytes'] += row[3]
                        record['deleted_allocated_bytes'] += row[5]
                    except (OSError, ValueError) as error:
                        record['failures'].append({'path': row[0], 'error': str(error)})
                    finally:
                        if descriptor is not None:
                            os.close(descriptor)
                    if index % 500 == 0:
                        save(self.records / (job + '.json'), record)
                for directory in reversed(inventory['directories']):
                    descriptor = None
                    try:
                        descriptor, name = self._parent_fd(directory)
                        os.rmdir(name, dir_fd=descriptor)
                    except OSError:
                        pass  # Sources, tracked documents and skipped files retain their parents.
                    finally:
                        if descriptor is not None:
                            os.close(descriptor)
                record.update(state='partial' if record['failures'] or record['errors'] else 'complete',
                              finished_at=time.time())
            except Exception as error:
                record.update(state='failed', error=str(error), finished_at=time.time())
            save(self.records / (job + '.json'), record)
        return self.summary(record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True)
    parser.add_argument('--job', required=True)
    parser.add_argument('--digest', required=True)
    args = parser.parse_args()
    service = CleanupService(args.repo)
    record = service.status(args.job)
    service.url = record['url']
    print(json.dumps(service.execute(args.job, args.digest), ensure_ascii=False))
