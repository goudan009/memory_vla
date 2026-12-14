"""Manifest-verified resource reuse over configured Workbench SSH channels.

The controller owns the persistent receipt and lock. Only administrator recipes
are accepted; neither the browser nor the CLI supplies paths or shell commands.
"""
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import stat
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


def workspace_manifest(path, roots):
    root=Path(path)
    if not root.is_absolute() or root.resolve()!=root or not root.is_dir() or not any(
            root!=Path(r) and root.is_relative_to(Path(r)) for r in roots):
        raise ValueError('select a real directory within the managed file workspace')
    allowed=next(Path(r) for r in roots if root!=Path(r) and root.is_relative_to(Path(r)))
    if any(n.startswith(('.mcp-','.workbench-')) for n in root.relative_to(allowed).parts):
        raise ValueError('internal workspace entries cannot be transferred')
    rows=[];directories=[];seen=0
    owner=os.getuid()
    device=root.stat().st_dev
    def visit(p):
        nonlocal seen
        seen+=1
        if seen>20000:
            raise ValueError('workspace manifest exceeds entry limit')
        info=p.lstat()
        if info.st_uid!=owner or info.st_dev!=device or p.resolve()!=p:
            raise ValueError('unowned, linked or mounted resource')
        rel=p.relative_to(root).as_posix()
        if stat.S_ISDIR(info.st_mode):
            if p!=root: directories.append(rel)
            for child in sorted(p.iterdir()):
                if child.name.startswith('.mcp-') or child.name.startswith('.workbench-'):
                    raise ValueError('internal workspace entries cannot be transferred')
                visit(child)
        elif stat.S_ISREG(info.st_mode) and info.st_nlink==1:
            h=hashlib.sha256()
            with p.open('rb') as stream:
                for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
            rows.append(dict(path=rel,bytes=info.st_size,sha256=h.hexdigest(),mode=stat.S_IMODE(info.st_mode)&0o777))
        else:
            raise ValueError('unsupported workspace file type')
        end=p.lstat()
        if (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)!=(end.st_dev,end.st_ino,end.st_size,end.st_mtime_ns,end.st_ctime_ns):
            raise ValueError('workspace changed while manifest was built')
    visit(root)
    if not rows:
        raise ValueError('workspace transfer requires at least one regular file')
    return dict(files=rows,directories=directories)

def verify_workspace(recipe,path):
    observed=workspace_manifest(path,[str(Path(path).parent)])
    expected=[{k:r[k] for k in ('path','bytes','sha256')} for r in recipe['files']]
    actual=[{k:r[k] for k in ('path','bytes','sha256')} for r in observed['files']]
    if actual!=expected or observed['directories']!=recipe.get('directories',[]):
        raise ValueError('workspace tree differs from immutable manifest')
    return dict(verified_files=len(expected),verified_bytes=sum(r['bytes'] for r in expected))

def publish_no_replace(source,target):
    libc=ctypes.CDLL(None,use_errno=True)
    fn=libc.renameat2
    fn.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
    if fn(-100,os.fsencode(source),-100,os.fsencode(target),1):
        err=ctypes.get_errno()
        raise OSError(err,os.strerror(err))

def check_tree(path, files, source=False):
    root = Path(path)
    if root.resolve() != root or not root.is_dir():
        raise ValueError('resource root must be a real existing directory')
    for row in files:
        candidate = root / row['path']
        internal = (row.get('symlink_target') and candidate.is_symlink() and
                    os.readlink(candidate) == row['symlink_target'] and candidate.resolve().is_relative_to(root))
        resolved_source = row.get('resolved_source')
        if candidate.resolve() != candidate and not (
                internal or source and resolved_source == str(candidate.resolve())):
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
            result = verify_workspace(recipe,str(target)) if recipe.get('workspace_copy') else check_tree(str(target), recipe['files'])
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
        if recipe.get('workspace_copy'):
            for name in recipe.get('directories',[]):
                p=stage/name
                if p.resolve()!=p:
                    raise ValueError('unsafe staged directory')
                p.mkdir(parents=True,exist_ok=True)
        return dict(staging=str(stage))
    if action == 'publish':
        result = verify_workspace(recipe,str(stage)) if recipe.get('workspace_copy') else check_tree(str(stage), recipe['files'])
        for row in recipe['files']:
            if 'mode' in row:
                (stage / row['path']).chmod(row['mode'] & 0o777)
        if recipe.get('workspace_copy'):
            publish_no_replace(stage,target)
        else:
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
            if item.get('workspace_copy') is True:
                recipe['workspace_copy']=True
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
                pinned_environment_source = (
                    keypath == 'source'
                    and recipe['kind'] == 'environment'
                    and len(p.parts) == 3
                )
                if (not p.is_absolute() or '..' in p.parts
                        or (len(p.parts) < 4 and not pinned_environment_source) or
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

    def workspace_roots(self,host):
        self.host(host)
        if host=='4090':
            project=self.project
        else:
            device=self.devices[{'A100':'a100','A6000':'a6000'}[host]]
            # Match StorageService's existing configured/default workspace.
            project=Path(device.get('paths',{}).get('project','/nvme3/projects/memory_vla'))
        if not project.is_absolute() or '..' in project.parts:
            raise ValueError('configured project root unavailable')
        roots=[str(project/'outputs/mcp_files')]
        if host=='A100':
            roots.append('/nvme2/memory_vla_archive_20261209/mcp_files')
        return roots

    def workspace_preview(self,source_host,source,target_host):
        if not isinstance(source,str) or len(source)>1024 or not source.startswith('/') or '\x00' in source or '..' in Path(source).parts:
            raise ValueError('exact managed workspace source required')
        if source_host not in ('4090','A100','A6000') or target_host not in ('4090','A100','A6000') or source_host==target_host or '4090' not in (source_host,target_host):
            raise ValueError('select distinct configured hosts, one must be 4090')
        roots=self.workspace_roots(source_host)
        target_root=self.workspace_roots(target_host)[0]
        manifest=self.rpc(source_host,{'source':source,'roots':roots},'workspace_manifest')
        identity=hashlib.sha256(json.dumps(dict(source_host=source_host,source=source,target_host=target_host,manifest=manifest),sort_keys=True).encode()).hexdigest()
        key='artifact-workspace-'+identity[:24]
        target=str(Path(target_root)/key)
        return dict(id=key,source_host=source_host,source=source,target_host=target_host,target=target,
                    manifest=manifest,identity=identity)

    def register_workspace(self,source_host,source,target_host,expected_identity=None):
        plan=self.workspace_preview(source_host,source,target_host)
        key=plan['id']
        files=plan['manifest']['files']
        result={k:v for k,v in plan.items() if k!='manifest'}
        result.update(file_count=len(files),total_bytes=sum(r['bytes'] for r in files),source_retained=True)
        if expected_identity is None:
            return dict(result,state='preview')
        if expected_identity!=plan['identity']:
            raise ValueError('workspace manifest changed; preview again')
        root=self.project/'outputs/resource_transfer_recipes'
        root.mkdir(parents=True,exist_ok=True)
        manifest_path=root/(key+'.manifest.json')
        recipe_path=root/(key+'.recipe.json')
        manifest=dict(resources=[dict(name='artifact',**plan['manifest'])])
        recipe=dict(recipes=[dict(id=key,source_host=source_host,source=source,target_host=target_host,
            target=plan['target'],kind='artifact',workspace_copy=True,
            manifest=manifest_path.relative_to(self.project).as_posix(),resource='artifact')])
        with (root/'.registration.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            for p,value in ((manifest_path,manifest),(recipe_path,recipe)):
                if p.exists():
                    if p.is_symlink() or json.loads(p.read_text())!=value:
                        raise ValueError('immutable workspace registration conflict')
                else:
                    atomic(p,value)
        return dict(result,state='complete',recipe_id=key)

    def register_remote_evaluation(self, source_host, source, target, expected_identity=None):
        """Register one completed remote evaluation for verified return.

        This is intentionally narrower than a general remote path transfer:
        the source must be under the configured A6000 evaluation staging root,
        and the destination must be a new canonical B1K2026 output directory.
        """
        if source_host not in ('a100', 'a6000'):
            raise ValueError('evaluation source must be a configured remote device')
        device = self.devices.get(source_host)
        settings = (device or {}).get('b1k2026') or {}
        staging = Path(settings.get('staging', ''))
        if (not staging.is_absolute() or '..' in staging.parts
                or not settings.get('project')):
            raise ValueError('remote evaluation staging is not configured')
        source_path = Path(source)
        if (not source_path.is_absolute() or '..' in source_path.parts
                or not source_path.is_relative_to(staging)):
            raise ValueError('remote evaluation source is outside configured staging')
        target_path = Path(target)
        canonical_root = self.project / 'Output/B1k2026'
        if (not target_path.is_absolute() or '..' in target_path.parts
                or not target_path.is_relative_to(canonical_root)):
            raise ValueError('evaluation target must be a canonical B1K2026 output')
        if target_path.exists() or target_path.is_symlink():
            raise ValueError('evaluation target already exists; verify instead of replacing')
        manifest = self.rpc(source_host, {
            'source': str(source_path),
            'roots': [str(staging)],
        }, 'workspace_manifest')
        identity = hashlib.sha256(json.dumps(dict(
            source_host=source_host,
            source=str(source_path),
            target=str(target_path),
            manifest=manifest,
        ), sort_keys=True).encode()).hexdigest()
        key = 'artifact-a6000-eval-' + identity[:24]
        files = manifest['files']
        result = dict(
            id=key,
            source_host=source_host,
            source=str(source_path),
            target_host='4090',
            target=str(target_path),
            manifest=manifest,
            identity=identity,
            file_count=len(files),
            total_bytes=sum(row['bytes'] for row in files),
        )
        if expected_identity is None:
            return dict({k: v for k, v in result.items() if k != 'manifest'}, state='preview')
        if expected_identity != identity:
            raise ValueError('remote evaluation manifest changed; preview again')
        root = self.project / 'outputs/resource_transfer_recipes'
        root.mkdir(parents=True, exist_ok=True)
        manifest_path = root / (key + '.manifest.json')
        recipe_path = root / (key + '.recipe.json')
        manifest_value = dict(resources=[dict(name='artifact', **manifest)])
        recipe = dict(recipes=[dict(
            id=key,
            source_host=source_host,
            source=str(source_path),
            target_host='4090',
            target=str(target_path),
            kind='artifact',
            workspace_copy=True,
            manifest=manifest_path.relative_to(self.project).as_posix(),
            resource='artifact',
        )])
        with (root / '.registration.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for path, value in ((manifest_path, manifest_value), (recipe_path, recipe)):
                if path.exists():
                    if path.is_symlink() or json.loads(path.read_text()) != value:
                        raise ValueError('immutable remote evaluation registration conflict')
                else:
                    atomic(path, value)
        return dict({k: v for k, v in result.items() if k != 'manifest'},
                    state='complete', recipe_id=key)

    def rpc(self, host, recipe, action):
        if host == '4090':
            if action=='workspace_manifest':
                return workspace_manifest(recipe['source'],recipe['roots'])
            if action=='source':
                return verify_workspace(recipe,recipe['source']) if recipe.get('workspace_copy') else check_tree(recipe['source'],recipe['files'],source=True)
            return target_operation(recipe,action)
        # Lightweight stdlib-only verification sent through the existing channel.
        downloads = Path(__file__).with_name('downloads.py').read_text()
        module = Path(__file__).read_text().split('class TransferService:')[0]
        code = ('import types,sys,json\nm=types.ModuleType("resource_downloads")\n'
                'sys.modules["resource_downloads"]=m\nexec(' + repr(downloads.split("if __name__=='__main__':")[0]) + ',m.__dict__)\n' + module +
                '\nr=json.load(sys.stdin)\nprint(json.dumps(workspace_manifest(r["source"],r["roots"]) if r["action"]=="workspace_manifest" else (verify_workspace(r,r["source"]) if r.get("workspace_copy") else check_tree(r["source"],r["files"],source=True)) if r["action"]=="source" else target_operation(r,r["action"])))')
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
                lock_path=record/'lock'
                if not lock_path.is_file() or lock_path.is_symlink():
                    state=dict(state,status='interrupted')
                else:
                    with lock_path.open('r') as lock:
                        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError: pass
                        else: state=dict(state,status='interrupted')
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
                # Large archives can legitimately take hours; rsync's own
                # timeout still aborts stalled network I/O.
                transfer_timeout = max(
                    3600,
                    sum(row['bytes'] for row in group) // (1024 * 1024),
                )
                subprocess.run(['rsync', '-rlt' if recipe.get('workspace_copy') else '-rltL', '--checksum', '--partial', '--timeout=60', '--from0', '--files-from=-',
                                '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=5', '--', source, destination],
                               input=('\0'.join(r['path'] for r in group) + '\0').encode(), check=True,
                               timeout=transfer_timeout)
                # Progress is transferred bytes; verified bytes only after the final hash pass.
                state['transferred_bytes'] = state.get('transferred_bytes', 0) + sum(r['bytes'] for r in group)
                save()
            if recipe.get('workspace_copy'):
                self.rpc(recipe['source_host'],recipe,'source')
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
