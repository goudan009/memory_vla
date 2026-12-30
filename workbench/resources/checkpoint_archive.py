"""Reversible, hash-verified cold storage for explicitly approved old checkpoints.

This bounded maintenance entry never moves evaluations or uses canonical-path
symlinks. Restore republishes at the original path before training/inference use.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

PROJECT = Path('/nvme3/projects/memory_vla')
DESTINATION = Path('/nvme2/memory_vla_checkpoint_archive')
APPROVED = tuple(f'Output/B1k2026/v0/v00/train{train:03d}/step{step:06d}/checkpoint'
                 for train in (4, 5) for step in (2000, 4000, 6000)) + (
    'Output/B1k2026/v0/v00/train001/step004000/checkpoint',
    # 2026-12-08: user-authorized cold-storage capacity recovery, verified inactive.
    'Output/B1k2026/v0/v00/train002/step004000/checkpoint',
    'Output/B1k2026/v0/v00/train007/step004000/checkpoint',
    'Output/B1k2026/v0/v00/train007/step009000/checkpoint',
    # 2026-12-13: V0-family evidence audit. Exact non-representative points only.
    'Output/B1k2026/v0/v01/train001/step004000/checkpoint',
    'Output/B1k2026/v0/v00/train010/step002000/checkpoint',
    'Output/B1k2026/v0/v00/train010/step004000/checkpoint',
    'Output/B1k2026/v0/v00/train010/step008000/checkpoint',
    'Output/B1k2026/v0/v00/train010/step010000/checkpoint',
    'Output/B1k2026/v0/v00/train010/step012000/checkpoint',
    'Output/B1k2026/v0/v00/train010/step014000/checkpoint',
    'Output/B1k2026/v0/v00/train010/step016000/checkpoint',
    'Output/B1k2026/v0/v00/train010/step018000/checkpoint',
    # 2026-12-13: user-authorized second V0 cleanup. These exact completed
    # checkpoints move to cold storage; sibling evaluations remain untouched.
    'Output/B1k2026/v0/v00/train001/step006000/checkpoint',
    'Output/B1k2026/v0/v00/train002/step006000/checkpoint',
    'Output/B1k2026/v0/v00/train007/step012000/checkpoint',
    # 2026-12-30: user-authorized historical intermediate checkpoint archiving.
    'Output/B1k2026/v0/v00/train010/step006000/checkpoint',
    'Output/B1k2026/v0/v01/train001/step006000/checkpoint',
    'Output/B1k2026/v0/v01/train001/step012000/checkpoint',
    'Output/B1k2026/v0/v03/train001/step002000/checkpoint',
    'Output/B1k2026/v0/v03/train001/step005000/checkpoint',
)

# A paused training can still be resumable. Preserve one exact full checkpoint
# off-disk without clearing or repointing the source.
PRESERVED_COPY = (
    'Output/B1k2026/v0/v00/train006/step012000/checkpoint',
)


def atomic(path, value):
    path = Path(path)
    pending = path.with_name(path.name + '.pending')
    with pending.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def inventory(root, *, hashes):
    if root.resolve() != root or not root.is_dir() or root.stat().st_uid != os.getuid():
        raise ValueError('checkpoint must be a real owned directory: ' + str(root))
    rows = []
    for item in sorted(root.rglob('*')):
        if item.is_symlink() or item.stat().st_uid != os.getuid():
            raise ValueError('symlink or foreign file: ' + str(item))
        if item.is_file():
            st = item.stat()
            row = dict(path=item.relative_to(root).as_posix(), bytes=st.st_size,
                       mtime_ns=st.st_mtime_ns)
            if hashes:
                row['sha256'] = sha(item)
                if item.stat().st_mtime_ns != st.st_mtime_ns:
                    raise ValueError('file changed while hashing: ' + str(item))
            rows.append(row)
    if not rows:
        raise ValueError('empty checkpoint')
    return rows


def verify(root, rows):
    actual = inventory(root, hashes=True)
    if [{k: r[k] for k in ('path', 'bytes', 'sha256')} for r in actual] != [
            {k: r[k] for k in ('path', 'bytes', 'sha256')} for r in rows]:
        raise ValueError('per-file size/SHA256 verification failed: ' + str(root))


def consumers(project, source):
    """Check all local process arguments and our readable fds/cwd/maps."""
    matches = []
    needle = str(source)
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            command = (proc/'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
            if needle in command:
                matches.append(dict(pid=int(proc.name), command=command))
            if proc.stat().st_uid != os.getuid():
                continue
            for link in [proc/'cwd', *(proc/'fd').iterdir()]:
                try:
                    target = os.readlink(link)
                    if target == needle or target.startswith(needle + '/'):
                        matches.append(dict(pid=int(proc.name), open_path=target))
                except FileNotFoundError:
                    pass
            if needle in (proc/'maps').read_text():
                matches.append(dict(pid=int(proc.name), mapped=True))
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            if proc.exists() and proc.stat().st_uid == os.getuid():
                # systemd's root-created PAM helper keeps root-owned /proc fds
                # after dropping uid. It runs no project code or model work.
                if ((proc/'comm').read_text().strip() in ('(sd-pam)', 'sshd')
                        and (proc/'fd').stat().st_uid == 0):
                    continue
                raise ValueError('cannot inspect own process: ' + proc.name)
    # A queued/paused dependent is also a consumer, even with no process.
    for marker in (project/'Output/B1k2026').rglob('job.json'):
        status = marker.parent/'status.json'
        record = json.loads(marker.read_text())
        state = json.loads(status.read_text()).get('state') if status.is_file() else 'unknown'
        if state not in ('complete', 'completed', 'failed', 'cancelled', 'canceled', 'deleted'):
            if needle in json.dumps(record):
                matches.append(dict(job=str(marker), state=state))
    if matches:
        raise ValueError('checkpoint has consumers: ' + json.dumps(matches))


class Archive:
    def __init__(self, project=PROJECT, destination=DESTINATION):
        self.project, self.destination = Path(project), Path(destination)

    def marker(self, relative):
        if relative not in APPROVED and relative not in PRESERVED_COPY:
            raise ValueError('not in explicitly approved old checkpoint inventory')
        return self.project/relative, (self.project/relative).parent/'checkpoint_archive.json'

    def preview(self, relative):
        source, marker = self.marker(relative)
        train = source.parent.parent
        status = json.loads((train/'status.json').read_text())
        preserve = relative in PRESERVED_COPY
        allowed = ('complete', 'paused') if preserve else ('complete',)
        if status.get('state') not in allowed:
            raise ValueError('only completed old training may be archived')
        if preserve:
            checkpoint = json.loads((source/'b1k2026_training.json').read_text())
            if checkpoint.get('complete') is not True:
                raise ValueError('only a complete checkpoint may be preserved')
        consumers(self.project, source)
        files = inventory(source, hashes=False)
        return dict(source=str(source), destination=str(self.destination/relative),
                    files=files, bytes=sum(row['bytes'] for row in files),
                    status=status, consumers=[], mode='preserved_copy' if preserve else 'archive')

    def publish(self, relative, expected, *, preserve=False):
        before = self.preview(relative)
        if before != expected:
            raise ValueError('preview inventory changed')
        source, marker = self.marker(relative)
        if preserve != (relative in PRESERVED_COPY):
            raise ValueError('preserved-copy mode does not match the fixed inventory')
        target = self.destination/relative
        if marker.exists() or target.exists():
            raise ValueError('archive already exists; inspect receipt instead of overwriting')
        files = inventory(source, hashes=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.parent.resolve() != target.parent or target.parent.stat().st_uid != os.getuid():
            raise ValueError('archive parent is not an owned real path')
        if shutil.disk_usage(target.parent).free < before['bytes'] * 2 + 1024**3:
            raise ValueError('archive and complete recovery probe need more disk space')
        stage = Path(tempfile.mkdtemp(prefix='.incoming-', dir=target.parent))
        subprocess.run(['rsync', '-a', '--', str(source)+'/', str(stage)+'/'], check=True)
        verify(stage, files)
        # Verify full restore, including every optimizer/RNG/model byte, before
        # deleting any source. The probe lives on the cold disk, not the full disk.
        recovery = Path(tempfile.mkdtemp(prefix='.restore-probe-', dir=target.parent))
        subprocess.run(['rsync', '-a', '--', str(stage)+'/', str(recovery)+'/'], check=True)
        verify(recovery, files)
        shutil.rmtree(recovery)
        os.rename(stage, target)
        # Published archive is readable/listable through the receipt before clear.
        record = dict(schema='b1k2026-checkpoint-cold-archive-v1', state='verified_copy',
                      source=str(source), archive=str(target), files=files,
                      bytes=before['bytes'], created_at=time.time(),
                      mode=before['mode'], source_retained=preserve,
                      restore_probe='complete_copy_all_files_size_sha256_verified',
                      training_identity=json.loads((source/'b1k2026_training.json').read_text()))
        atomic(marker, record)
        listed = self.list(relative)
        self.read(relative, 'b1k2026_training.json')
        if listed['bytes'] != before['bytes']:
            raise ValueError('archive listing failed')
        if preserve:
            verify(source, files)
            record.update(state='preserved_copy', source_verified_at=time.time())
            atomic(marker, record)
            return record
        consumers(self.project, source)
        if inventory(source, hashes=False) != before['files']:
            raise ValueError('source changed before verified-copy cleanup')
        # Exact fixed checkpoint directory only; videos/evaluations are siblings.
        shutil.rmtree(source)
        record.update(state='archived', source_cleared_at=time.time())
        atomic(marker, record)
        return record

    def list(self, relative):
        source, marker = self.marker(relative)
        record = json.loads(marker.read_text())
        target = self.destination/relative
        if (marker.is_symlink() or record['source'] != str(source)
                or record['archive'] != str(target) or target.resolve() != target):
            raise ValueError('invalid controlled archive index')
        return record

    def finish(self, relative):
        """Resume only a published copy whose source cleanup was interrupted."""
        source, marker = self.marker(relative)
        record = self.list(relative)
        if record['state'] != 'verified_copy' or not source.is_dir():
            raise ValueError('only a published verified copy with retained source can finish')
        consumers(self.project, source)
        verify(source, record['files'])
        verify(Path(record['archive']), record['files'])
        self.read(relative, 'b1k2026_training.json')
        consumers(self.project, source)
        expected = [{k: row[k] for k in ('path', 'bytes', 'mtime_ns')} for row in record['files']]
        if inventory(source, hashes=False) != expected:
            raise ValueError('source changed before verified-copy cleanup')
        shutil.rmtree(source)
        record.update(state='archived', source_cleared_at=time.time())
        atomic(marker, record)
        return record

    def read(self, relative, name):
        record = self.list(relative)
        row = next((r for r in record['files'] if r['path'] == name), None)
        if row is None or Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('file is not in immutable archive inventory')
        path = Path(record['archive'])/name
        if path.resolve() != path or path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            raise ValueError('archived file failed verification')
        return path

    def restore(self, relative, *, preview=True):
        source, marker = self.marker(relative)
        record = self.list(relative)
        if source.exists() or source.is_symlink():
            raise ValueError('original checkpoint exists; do not overwrite')
        if shutil.disk_usage(source.parent).free < record['bytes'] + 1024**3:
            raise ValueError('insufficient free space for verified restoration')
        if preview:
            return dict(source=record['archive'], destination=str(source), bytes=record['bytes'])
        stage = Path(tempfile.mkdtemp(prefix='.restore-', dir=source.parent))
        subprocess.run(['rsync', '-a', '--', record['archive']+'/', str(stage)+'/'], check=True)
        verify(stage, record['files'])
        os.rename(stage, source)
        record.update(state='restored', restored_at=time.time())
        atomic(marker, record)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=[
        'preview', 'start', 'preserve', 'finish', 'list', 'read',
        'restore-preview', 'restore'])
    parser.add_argument('--checkpoint', choices=APPROVED + PRESERVED_COPY, required=True)
    parser.add_argument('--file')
    parser.add_argument('--expected-preview')
    args = parser.parse_args()
    # Only the real separate second disk; never substitute /home or root.
    mount = json.loads(subprocess.check_output(['findmnt', '-J', '/nvme2']))['filesystems'][0]
    if mount['target'] != '/nvme2' or mount['source'] != '/dev/nvme2n1p1':
        raise ValueError('the explicitly verified second disk is not mounted')
    DESTINATION.mkdir(exist_ok=True)
    if DESTINATION.resolve() != DESTINATION or DESTINATION.stat().st_uid != os.getuid():
        raise ValueError('archive directory is not owned by this account')
    with (DESTINATION/'.archive.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        archive = Archive()
        if args.action == 'preview':
            result = archive.preview(args.checkpoint)
        elif args.action == 'start':
            if not args.expected_preview:
                raise ValueError('exact preview file required')
            result = archive.publish(args.checkpoint, json.loads(Path(args.expected_preview).read_text()))
        elif args.action == 'preserve':
            if not args.expected_preview:
                raise ValueError('exact preview file required')
            result = archive.publish(
                args.checkpoint, json.loads(Path(args.expected_preview).read_text()),
                preserve=True)
        elif args.action == 'list':
            result = archive.list(args.checkpoint)
        elif args.action == 'finish':
            result = archive.finish(args.checkpoint)
        elif args.action == 'read':
            result = dict(path=str(archive.read(args.checkpoint, args.file)))
        else:
            result = archive.restore(args.checkpoint, preview=args.action == 'restore-preview')
        print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
