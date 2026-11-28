"""Build explicit transfer manifests from existing N1.7 resources; no downloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def inventory(root, excludes=(), preserve_symlinks=False):
    root = Path(root).resolve(strict=True)
    files = []
    for current, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in excludes and not (Path(current)/d).is_symlink())
        for name in sorted(names):
            p = Path(current) / name
            if preserve_symlinks and p.parent == root/'.git' and name in ('index','index.lock'):
                continue  # Git's machine-local stat cache is rebuilt at target.
            if name.endswith(('.pyc', '.pyo')) or not p.is_file():
                continue
            value = hashlib.sha256()
            with p.open('rb') as stream:
                for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
                    value.update(chunk)
            row = dict(path=p.relative_to(root).as_posix(), bytes=p.stat().st_size,
                       sha256=value.hexdigest(), mode=p.stat().st_mode & 0o777)
            if p.is_symlink():
                row['resolved_source'] = str(p.resolve(strict=True))
                if preserve_symlinks:
                    row['symlink_target'] = os.readlink(p)
            files.append(row)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--exclude', action='append', default=['__pycache__', '.cache'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--git-layout', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('preserve an existing inventory')
    files = inventory(args.root, args.exclude, preserve_symlinks=args.git_layout)
    directories=[]
    if args.git_layout:
        entries=subprocess.check_output(['git','-C',str(args.root),'ls-files','--stage','-z']).decode().split('\0')
        directories=[entry.split('\t',1)[1] for entry in entries if entry.startswith('160000 ')]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(resources=[dict(name=args.name, revision=args.revision,
        source=str(args.root.resolve()), directories=directories,
        total_bytes=sum(r['bytes'] for r in files), files=files)]), indent=2))
    print(json.dumps(dict(manifest=str(args.output), files=len(files), bytes=sum(r['bytes'] for r in files))))


if __name__ == '__main__':
    main()
