"""Manifest-verified resource reuse over configured Workbench SSH channels.

The controller owns the persistent receipt and lock. Only administrator recipes
are accepted; neither the browser nor the CLI supplies paths or shell commands.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

# RPC verification embeds resource_downloads; workers resolve the local package.
if 'resource_downloads' in sys.modules:
    from resource_downloads import atomic, verify
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from workbench.resources.downloads import atomic, verify


def cache_alias(recipe):
    """Register an exact verified model in HF cache without duplicating bytes."""
    if not recipe.get('hub_cache'):
        return
    base = Path(recipe['hub_cache'])
    if base != base.resolve() or not base.is_absolute():
        raise ValueError('HF cache root must be an absolute real path')
    repo = base / ('models--' + recipe['repo_id'].replace('/', '--'))
    snapshot = repo / 'snapshots' / recipe['revision']
    ref = repo / 'refs/main'
    if snapshot.is_symlink():
        if snapshot.resolve() != Path(recipe['target']):
            raise ValueError('HF snapshot belongs to another resource')
    elif snapshot.exists():
        raise ValueError('HF snapshot exists; preserve it')
    if ref.exists() and ref.read_text().strip() != recipe['revision']:
        raise ValueError('HF cache revision conflict')
    snapshot.parent.mkdir(parents=True,exist_ok=True)
    ref.parent.mkdir(parents=True,exist_ok=True)
    if not snapshot.is_symlink():
        snapshot.symlink_to(recipe['target'],target_is_directory=True)
    if not ref.exists():
        ref.write_text(recipe['revision'])


def source_layout(recipe):
    if recipe['kind'] != 'source':
        return
    root=Path(recipe['target'])
    for directory in recipe.get('directories',[]):
        p=root/directory
        if not p.resolve().is_relative_to(root) or p.is_symlink():
            raise ValueError('unsafe source gitlink directory')
        p.mkdir(parents=True,exist_ok=True)
    for row in recipe['files']:
        if 'symlink_target' not in row:
            continue
        p=root/row['path']
        target=Path(row['symlink_target'])
        if target.is_absolute() or not (p.parent/target).resolve().is_relative_to(root):
            raise ValueError('source symlink must remain inside resource')
        if p.is_symlink():
            if os.readlink(p) != str(target):
                raise ValueError('source symlink conflict')
        else:
            verify(p,row)
            p.unlink()
            p.symlink_to(target)
    if (root/'.git').is_dir() and not (root/'.git/index').exists():
        subprocess.run(['git','-C',str(root),'read-tree','HEAD'],check=True,timeout=30)


def check_tree(path, files, source=False):
    root = Path(path)
    if root.resolve() != root or not root.is_dir():
        raise ValueError('resource root must be a real existing directory')
    for row in files:
        candidate = root / row['path']
        internal = (row.get('symlink_target') and candidate.is_symlink() and
                    os.readlink(candidate) == row['symlink_target'] and candidate.resolve().is_relative_to(root))
        if candidate.resolve() != candidate and not (internal or source and row.get('resolved_source') == str(candidate.resolve())):
            raise ValueError('manifest file traverses a symbolic link: ' + row['path'])
        verify(candidate.resolve() if source or internal else candidate, row)
    return dict(verified_files=len(files), verified_bytes=sum(r['bytes'] for r in files))


def target_operation(recipe, action):
    target = Path(recipe['target'])
    work = target.parent / '.workbench-transfers' / recipe['job_id']
    if target.parent.resolve() != target.parent or not target.parent.is_dir() or work.resolve() != work:
        raise ValueError('target parent must be a real existing directory')
    if action == 'existing' and not target.exists() and not target.is_symlink():
        return dict(status='absent')
    if target.exists() or target.is_symlink():
        if action in ('existing','cache'):
            result = check_tree(str(target), recipe['files'])
            if action == 'cache':
                source_layout(recipe)
                cache_alias(recipe)
            return dict(status='existing', **result)
        raise ValueError('target exists; verify/register it instead of overwriting')
    stage = work / 'staging'
    if stage.resolve() != stage:
        raise ValueError('invalid transfer staging path')
    if action == 'preview':
        import shutil
        free = shutil.disk_usage(target.parent).free
        staged = sum(r['bytes'] for r in recipe['files'] if (stage / r['path']).is_file()
                     and (stage / r['path']).stat().st_size == r['bytes'])
        remaining = sum(r['bytes'] for r in recipe['files']) - staged
        if free < remaining + 1024**3:
            raise ValueError('insufficient destination disk space')
        return dict(free_bytes=free, remaining_estimate_bytes=remaining, staging=str(stage))
    if action == 'allocate':
        stage.mkdir(parents=True, exist_ok=True)
        return dict(staging=str(stage))
    if action == 'publish':
        result = check_tree(str(stage), recipe['files'])
        for row in recipe['files']:
            if 'mode' in row:
                (stage / row['path']).chmod(row['mode'] & 0o777)
        stage.rename(target)
        source_layout(recipe)
        cache_alias(recipe)
        return dict(status='complete', target=str(target), **result)
    raise ValueError('unknown target operation')


class TransferService:
    def __init__(self, project, devices):
        self.project = Path(project).resolve()
        self.devices = devices
        self.records = self.project / 'outputs/resource_transfers'

    def host(self, value):
        if value == '4090':
            return None
        device = self.devices.get({'A100': 'a100', 'A6000': 'a6000'}.get(value, value))
        if not device or not device.get('host'):
            raise ValueError('resource device is not configured: ' + value)
        return device['host']

    def recipes(self):
        path = self.project / 'configs/workbench_transfers.json'
        items = json.loads(path.read_text()).get('recipes', []) if path.is_file() else []
        # Locally registered experiment artifacts use the same transfer backend.
        # This directory is not a browser-supplied path or arbitrary SSH route.
        registrations = self.project / 'outputs/resource_transfer_recipes'
        if registrations.is_dir():
            for registration in sorted(registrations.glob('artifact-*.recipe.json')):
                if registration.is_symlink():
                    raise ValueError('artifact registration must be a real file')
                items.extend(json.loads(registration.read_text()).get('recipes', []))
        result, targets = {}, set()
        for item in items:
            key = item['id']
            if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', key) or key in result:
                raise ValueError('invalid or duplicate transfer recipe')
            manifest = (self.project / item['manifest']).resolve()
            if not manifest.is_relative_to(self.project) or not manifest.is_file():
                raise ValueError('manifest must be a repository file')
            resource = next(r for r in json.loads(manifest.read_text())['resources'] if r['name'] == item['resource'])
            recipe = {k: item[k] for k in ('id', 'source_host', 'source', 'target_host', 'target')}
            recipe.update(files=resource['files'], revision=resource.get('revision'), kind=item['kind'])
            if resource.get('directories'):
                recipe['directories']=resource['directories']
            if any(Path(n).is_absolute() or '..' in Path(n).parts for n in recipe.get('directories',[])):
                raise ValueError('invalid source directory layout')
            if item.get('hub_cache'):
                if not re.fullmatch(r'[\w.-]+/[\w.-]+', item.get('repo_id','')) or not re.fullmatch(r'[a-f0-9]{40}', resource['revision']):
                    raise ValueError('HF cache requires an explicit repository and commit')
                recipe.update(hub_cache=item['hub_cache'],repo_id=item['repo_id'])
            if recipe['kind'] not in ('weights', 'dataset', 'source', 'environment', 'artifact'):
                raise ValueError('invalid resource kind')
            for keypath in ('source', 'target'):
                p = Path(recipe[keypath])
                if (not p.is_absolute() or '..' in p.parts or len(p.parts) < 4 or
                        (p.name.startswith('.') and not (recipe['kind'] == 'environment' and p.name == '.venv'))):
                    raise ValueError('explicit dedicated absolute resource paths required')
            self.host(recipe['source_host']); self.host(recipe['target_host'])
            if recipe['source_host'] != '4090' and recipe['target_host'] != '4090':
                raise ValueError('one endpoint must be the Workbench controller; remote relay not configured')
            names = set()
            for row in recipe['files']:
                name = Path(row['path'])
                if name.is_absolute() or '..' in name.parts or not name.parts or name in names:
                    raise ValueError('invalid or duplicate manifest file')
                names.add(name)
                if type(row['bytes']) is not int or row['bytes'] < 0 or not (
                        re.fullmatch('[a-f0-9]{64}', row.get('sha256') or '') or
                        re.fullmatch('[a-f0-9]{40}', row.get('git_blob_sha1') or '')):
                    raise ValueError('file size and digest required')
            if not names or any(p in names for n in names for p in n.parents):
                raise ValueError('empty or conflicting manifest')
            target = (recipe['target_host'], recipe['target'])
            if target in targets:
                raise ValueError('duplicate transfer destination')
            targets.add(target)
            recipe['job_id'] = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:20]
            result[item['id']] = recipe
        return result

    def register_artifact(self, source, files, target_host='a100'):
        """Local administrator registration of an explicit immutable file set.

        No arbitrary remote destination or shell command. Only local experiment
        outputs can be registered; the destination is derived from configured
        B1K2026 project and the actual manifest identity. Existing preview,
        SHA256 verification, worker, locks, staging, and publication are reused.
        """
        source=Path(source)
        if not source.is_absolute():
            source=self.project/source
        if source.resolve()!=source or not source.is_dir() or source.is_symlink():
            raise ValueError('artifact source must be an existing real directory')
        allowed=[self.project/'outputs',self.project/'Output/B1k2026']
        if not any(source.is_relative_to(root) for root in allowed):
            raise ValueError('artifact source must belong to existing experiment outputs')
        if target_host not in ('a100','a6000'):
            raise ValueError('select a configured target device')
        self.host(target_host)
        device=self.devices[target_host]
        project=Path(device.get('b1k2026',{}).get('project',''))
        if not project.is_absolute() or '..' in project.parts:
            raise ValueError('target B1K2026 project not configured')
        if not isinstance(files,list) or not files or len(files)>128:
            raise ValueError('explicit file list required (1–128 experiment artifacts)')
        rows=[]
        seen=set()
        for name in sorted(files):
            rel=Path(name)
            if (rel.is_absolute() or '..' in rel.parts or not rel.parts or
                    any(x.startswith('.') for x in rel.parts) or rel in seen):
                raise ValueError('invalid or duplicate artifact filename')
            seen.add(rel)
            p=source/rel
            if p.resolve()!=p or not p.is_file() or p.is_symlink():
                raise ValueError('missing or linked artifact: '+str(p))
            before=p.stat()
            h=hashlib.sha256()
            with p.open('rb') as stream:
                for block in iter(lambda:stream.read(1024**2),b''):
                    h.update(block)
            after=p.stat()
            if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):
                raise ValueError('artifact changed while registering: '+str(p))
            rows.append(dict(path=rel.as_posix(),bytes=after.st_size,sha256=h.hexdigest()))
        manifest=dict(resources=[dict(name='artifact',files=rows)])
        identity=hashlib.sha256(json.dumps(dict(source=str(source),target_host=target_host,
                                                files=rows),sort_keys=True).encode()).hexdigest()
        key='artifact-'+identity[:24]
        root=self.project/'outputs/resource_transfer_recipes'
        root.mkdir(parents=True,exist_ok=True)
        manifest_path=root/(key+'.manifest.json')
        recipe_path=root/(key+'.recipe.json')
        target=project/'outputs'/key
        recipe=dict(recipes=[dict(id=key,source_host='4090',source=str(source),
            target_host=target_host,target=str(target),kind='artifact',
            manifest=manifest_path.relative_to(self.project).as_posix(),resource='artifact')])
        # Serialize registration with other registrations. Never rewrite a
        # registered file set; changed bytes naturally produce another ID.
        with (root/'.registration.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            for p,value in ((manifest_path,manifest),(recipe_path,recipe)):
                if p.exists():
                    if p.is_symlink() or json.loads(p.read_text())!=value:
                        raise ValueError('immutable artifact registration conflict')
                else:
                    atomic(p,value)
        return dict(recipe_id=key,source=str(source),target=str(target),
                    target_host=target_host,file_count=len(rows),total_bytes=sum(r['bytes'] for r in rows))

    def rpc(self, host, recipe, action):
        if host == '4090':
            return check_tree(recipe['source'], recipe['files'], source=True) if action == 'source' else target_operation(recipe, action)
        # Lightweight stdlib-only verification sent through the existing channel.
        downloads = Path(__file__).with_name('downloads.py').read_text()
        module = Path(__file__).read_text().split('class TransferService:')[0]
        code = ('import types,sys,json\nm=types.ModuleType("resource_downloads")\n'
                'sys.modules["resource_downloads"]=m\nexec(' + repr(downloads.split("if __name__=='__main__':")[0]) + ',m.__dict__)\n' + module +
                '\nr=json.load(sys.stdin)\nprint(json.dumps(check_tree(r["source"],r["files"],source=True) if r["action"]=="source" else target_operation(r,r["action"])))')
        reply = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', self.host(host),
                                'python3 -c ' + shlex.quote(code)], input=json.dumps(dict(recipe, action=action)),
                               capture_output=True, text=True, timeout=600)
        if reply.returncode:
            raise ValueError('resource verification failed: ' + (reply.stderr or reply.stdout)[-2000:])
        return json.loads(reply.stdout)

    def request(self, action, recipe_id=None, expected_job_id=None):
        recipes = self.recipes()
        if action == 'options':
            return dict(recipes=[{k: v for k, v in r.items() if k != 'files'} for r in recipes.values()])
        if action not in ('status', 'preview', 'start') or recipe_id not in recipes:
            raise ValueError('select a registered transfer recipe')
        recipe = recipes[recipe_id]
        record = self.records / recipe['job_id']
        statefile = record / 'state.json'
        state = json.loads(statefile.read_text()) if statefile.is_file() else dict(status='not_started')
        summary = {k: v for k, v in recipe.items() if k != 'files'}
        summary.update(file_count=len(recipe['files']), total_bytes=sum(r['bytes'] for r in recipe['files']))
        if action == 'status':
            if state.get('status') in ('starting', 'running'):
                try:
                    os.kill(state['pid'], 0)
                except (ProcessLookupError, KeyError):
                    state = dict(state, status='interrupted')
            return dict(summary, **state)
        if state.get('status') in ('starting', 'running') and self.request('status', recipe_id)['status'] != 'interrupted':
            raise ValueError('transfer already active; query status')
        if state.get('status') == 'complete':
            return dict(summary, **self.rpc(recipe['target_host'], recipe, 'existing'))
        source = self.rpc(recipe['source_host'], recipe, 'source')
        target = self.rpc(recipe['target_host'], recipe, 'existing')
        if target.get('status') == 'absent':
            target = self.rpc(recipe['target_host'], recipe, 'preview')
        preview = dict(summary, source_verification=source, **target)
        if action == 'preview':
            return preview
        if expected_job_id != recipe['job_id']:
            raise ValueError('transfer recipe changed; preview again')
        if target.get('status') == 'existing':
            return dict(summary, **self.rpc(recipe['target_host'],recipe,'cache'))
        record.mkdir(parents=True, exist_ok=True)
        with (record / 'lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            atomic(record / 'recipe.json', recipe)
            atomic(statefile, dict(status='starting', verified_bytes=0, updated_at=time.time()))
            with (record / 'worker.log').open('a') as log:
                child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker', str(self.project),
                                          recipe_id, str(lock.fileno())], stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=log, start_new_session=True, pass_fds=(lock.fileno(),))
        return dict(preview, status='starting', pid=child.pid)

    def worker(self, recipe_id, lock_fd):
        recipe = self.recipes()[recipe_id]
        record = self.records / recipe['job_id']
        state = dict(status='running', pid=os.getpid(), verified_bytes=0)
        def save(**values):
            state.update(values, updated_at=time.time())
            atomic(record / 'state.json', state)
        try:
            save()
            self.rpc(recipe['source_host'], recipe, 'source')
            stage = self.rpc(recipe['target_host'], recipe, 'allocate')['staging']
            source = recipe['source'] + '/'
            destination = stage + '/'
            if recipe['source_host'] != '4090':
                source = self.host(recipe['source_host']) + ':' + source
            if recipe['target_host'] != '4090':
                destination = self.host(recipe['target_host']) + ':' + destination
            groups, group, group_bytes = [], [], 0
            for row in recipe['files']:
                group.append(row); group_bytes += row['bytes']
                if len(group) >= 512 or group_bytes >= 256 * 1024**2:
                    groups.append(group); group, group_bytes = [], 0
            if group:
                groups.append(group)
            for group in groups:
                save(current_file=group[0]['path'], batch_files=len(group))
                subprocess.run(['rsync', '-rltL', '--checksum', '--partial', '--timeout=60', '--from0', '--files-from=-',
                                '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=5', '--', source, destination],
                               input=('\0'.join(r['path'] for r in group) + '\0').encode(), check=True, timeout=3600)
                # Progress is transferred bytes; verified bytes only after the final hash pass.
                state['transferred_bytes'] = state.get('transferred_bytes', 0) + sum(r['bytes'] for r in group)
                save()
            result = self.rpc(recipe['target_host'], recipe, 'publish')
            save(**result, current_file=None)
        except Exception as error:
            save(status='failed', error=type(error).__name__ + ': ' + str(error)[-2000:])
            raise
        finally:
            os.close(lock_fd)


if __name__ == '__main__':
    if len(sys.argv) == 5 and sys.argv[1] == '--worker':
        root = Path(sys.argv[2])
        devices = json.loads((root / 'configs/workbench_devices.json').read_text())
        TransferService(root, devices).worker(sys.argv[3], int(sys.argv[4]))
    elif len(sys.argv)>1 and sys.argv[1]=='--register-artifact':
        import argparse
        parser=argparse.ArgumentParser(description='Register local experiment artifact files for verified transfer')
        parser.add_argument('--register-artifact',action='store_true')
        parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[2])
        parser.add_argument('--source',required=True)
        parser.add_argument('--file',action='append',required=True,dest='files')
        parser.add_argument('--target-host',choices=['a100','a6000'],default='a100')
        args=parser.parse_args()
        devices=json.loads((args.project/'configs/workbench_devices.json').read_text())
        print(json.dumps(TransferService(args.project,devices).register_artifact(
            args.source,args.files,args.target_host),ensure_ascii=False,indent=2))
    else:
        raise SystemExit('use --register-artifact or existing Workbench transfer API')
