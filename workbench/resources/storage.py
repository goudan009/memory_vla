"""On-demand local/SSH resource browsing; no recursive scan during navigation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import stat
import sys
import threading
import time
import uuid

from workbench.resources.storage_alerts import classify_disk_level, summarize_storage_alerts


def clean_path(value):
    value = str(value or '')
    if ':/' in value:
        value = '/' + value.split(':/', 1)[1]
    return value


def checked_path(value, roots):
    path = Path(clean_path(value))
    if '..' in path.parts:
        raise ValueError('路径超出资源范围')
    if not path.is_absolute() or any(part in ('.workbench-trash','.workbench-downloads') for part in path.parts):
        raise ValueError('请选择资源范围内的绝对路径')
    resolved = path.resolve()
    if any(part in ('.workbench-trash','.workbench-downloads') for part in resolved.parts):
        raise ValueError('路径超出资源范围')
    if not any(resolved.is_relative_to(root.resolve()) for root in roots):
        raise ValueError('路径超出资源范围')
    return path


def disk_info(path):
    mount = path.resolve()
    if not mount.is_dir():
        mount = mount.parent
    while not os.path.ismount(mount) and mount != mount.parent:
        mount = mount.parent
    usage = shutil.disk_usage(path)
    try:
        fs = os.statvfs(path)
        inode_total = fs.f_files or None
        inode_free = fs.f_favail if inode_total is not None else None
    except OSError:
        inode_total = inode_free = None
    return dict(mount=str(mount), total=usage.total, used=usage.used, free=usage.free,
                inode_total=inode_total, inode_free=inode_free,
                percent=round(usage.used/usage.total*100, 1), checked_at=time.time())


def entry(path):
    stat = path.lstat()
    directory = path.is_dir()
    return dict(name=path.name, path=str(path), type='directory' if directory else 'file',
                size=None if directory else stat.st_size, modified=stat.st_mtime,
                is_symlink=path.is_symlink(), link_target=str(path.resolve()) if path.is_symlink() else None)


def deletion_allowed(path, request):
    resolved=path.resolve()
    protected=[Path(p).resolve() for p in request.get('protected',[])]
    if resolved!=path or len(resolved.parts)<=3 or any(root.is_relative_to(resolved) for root in protected):
        return False
    if any(part.startswith(('checkpoint-','step-')) or part=='training' for part in resolved.parts):
        return False
    # New task-aware training runs also contain manifests and resume state;
    # the run and all its children use the protected training/evaluation APIs.
    if re.search(r'/Output/B1k2026/v\d+/v\d+/train\d{3,}(?:/|$)', resolved.as_posix()):
        return False
    if any(resolved.is_relative_to(Path(root).resolve()) or Path(root).resolve().is_relative_to(resolved)
           for root in request.get('training_roots',[])):
        return False
    if path.is_dir() and (path/'.workbench-downloads').exists():
        return False
    return True


def operate(request):
    roots = [Path(value) for value in request['roots']]
    action = request.get('action', 'browse')
    if action == 'disks':
        disks = {}
        for root in roots:
            if root.exists():
                info = disk_info(root)
                disks[info['mount']] = info
        return dict(disks=list(disks.values()), roots=[str(p) for p in roots if p.is_dir()])
    path = checked_path(request.get('path'), roots)
    if action == 'restore':
        token = request.get('token', '')
        if not re.fullmatch(r'[a-f0-9]{32}', token):
            raise ValueError('回收记录不正确')
        trash = path.parent/'.workbench-trash'
        if trash.is_symlink():
            raise ValueError('回收目录不能是软链接')
        metadata = trash/(token+'.json')
        record = json.loads(metadata.read_text())
        if record['path'] != str(path):
            raise ValueError('回收记录与路径不匹配')
        if os.path.lexists(path):
            raise ValueError('原路径已存在，不能覆盖新数据')
        (trash/token).rename(path)
        metadata.unlink()
        return dict(restored=str(path))
    if not path.exists():
        raise ValueError('路径不存在或设备尚未挂载')
    if action == 'mkdir':
        name = request.get('name', '')
        if not isinstance(name, str) or name in ('', '.', '..', '.workbench-trash', '.workbench-downloads') or '/' in name or '\x00' in name or len(name)>200:
            raise ValueError('请输入有效的文件夹名称，不含路径分隔符')
        target = checked_path(str(path/name), roots)
        target.mkdir()
        return entry(target)
    if action == 'trash':
        if path.is_symlink():
            raise ValueError('软链接请由管理员核对后处理')
        # Managed training weights must pass the existing dependency checks.
        if any(part.startswith(('checkpoint-', 'step-')) or part=='training' for part in path.parts):
            raise ValueError('训练权重请通过训练详情的受保护 checkpoint 删除入口')
        protected = [Path(p).resolve() for p in request.get('protected', [])]
        if not deletion_allowed(path,request):
            raise ValueError('不能删除存储根目录、受保护训练路径或下载目录，请选择其中可回收的资源')
        trash = path.parent/'.workbench-trash'
        if trash.is_symlink():
            raise ValueError('回收目录不能是软链接')
        trash.mkdir(exist_ok=True)
        token = uuid.uuid4().hex
        metadata = trash/(token+'.json')
        metadata.write_text(json.dumps(dict(path=str(path), deleted_at=time.time()), ensure_ascii=False))
        try:
            path.rename(trash/token)
        except OSError:
            metadata.unlink()
            raise
        return dict(path=str(path), trash_path=str(trash/token), token=token)
    if action == 'size':
        result = subprocess.run(['du', '-sb', '--', str(path)], capture_output=True, text=True, timeout=20, check=True)
        return dict(size=int(result.stdout.split()[0]))
    if action not in ('browse', 'stat'):
        raise ValueError('未知的资源操作')
    result = entry(path)
    result['disk'] = disk_info(path)
    result['can_delete'] = deletion_allowed(path,request)
    if action == 'stat':
        return result
    parent = path.parent
    result['parent'] = str(parent) if any(parent.resolve().is_relative_to(root.resolve()) for root in roots) else None
    if path.is_dir():
        query = str(request.get('query', '')).casefold()
        children = [child for child in path.iterdir() if child.name not in ('.workbench-trash','.workbench-downloads') and query in child.name.casefold()]
        children.sort(key=lambda child: (not child.is_dir(), child.name.casefold()))
        offset, limit = max(0, int(request.get('offset', 0))), min(200, max(1, int(request.get('limit', 100))))
        rows = []
        for child in children[offset:offset+limit]:
            try:
                row=entry(child)
                row['can_delete']=deletion_allowed(child,request)
                rows.append(row)
            except OSError:
                rows.append(dict(name=child.name, path=str(child), type='unavailable', size=None))
        result.update(entries=rows, total=len(children), offset=offset, has_more=offset+limit<len(children))
    else:
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError('仅支持普通文件预览')
        with path.open('rb') as stream:
            content = stream.read(65_537)
        try:
            preview = content[:65_536].decode('utf-8') if b'\x00' not in content else None
        except UnicodeDecodeError:
            preview = None
        result.update(preview=preview, truncated=len(content)>65_536)
    return result


class StorageService:
    def __init__(self, project, devices, catalog):
        self.project = Path(project)
        self.devices = devices
        self.catalog = catalog
        self.record = self.project/'outputs/registry_resources.json'
        self.lock = threading.Lock()

    def registered(self):
        try:
            return json.loads(self.record.read_text())
        except FileNotFoundError:
            return []

    def hosts(self):
        return [{'host':'4090','label':'4090 · 本机'}] + [
            dict(host='A100' if key=='a100' else 'A6000' if key=='a6000' else key,
                 label=device.get('label',key)) for key,device in self.devices.items()]

    def request(self, host, payload):
        device = next((value for key,value in self.devices.items() if host == {'a100':'A100','a6000':'A6000'}.get(key,key)), None)
        if host != '4090' and device is None:
            raise ValueError('未知存放设备')
        project = str(self.project) if host=='4090' else device.get('paths',{}).get('project', '/nvme3/projects/memory_vla')
        paths = (device or {}).get('paths',{})
        if payload.get('action') == 'file_manage':
            # Explicit owned workspaces, not arbitrary registered paths (some
            # registered paths belong to other users). The archive parent is
            # the existing MemoryVLA A100 archive, never the whole mount.
            roots=[project+'/outputs/mcp_files']
            if host=='A100':
                roots.append('/nvme2/memory_vla_archive_20261209/mcp_files')
            request={'workspace_roots':roots,'file_request':payload.get('file_request')}
            req=request['file_request']
            if isinstance(req,dict) and req.get('op')=='cross_register':
                if set(req)-{'op','path','target_host','preview','token'} or type(req.get('preview',True)) is not bool:
                    raise ValueError('invalid cross-host registration')
                from workbench.resources.transfers import TransferService
                expected=None if req.get('preview',True) else req.get('token')
                if not req.get('preview',True) and not re.fullmatch(r'[a-f0-9]{64}',str(expected)):
                    raise ValueError('exact cross-host registration preview required')
                result=TransferService(self.project,self.devices).register_workspace(host,req.get('path'),req.get('target_host'),expected)
                return {**result,'token':result['identity'],'host':host}
            if isinstance(req,dict) and req.get('op')=='source_options':
                # Only explicit registrations, not the full discovered catalog.
                return {'state':'ok','host':host,'sources':[{'id':r['id'],'path':clean_path(r['path']),'kind':r['kind'],'name':r.get('name')}
                    for r in self.registered() if r.get('host')==host and r.get('kind') in ('dataset','weights') and r.get('registered') is True]}
            if isinstance(req,dict) and req.get('op')=='resource_dependencies':
                if set(req)-{'op','path','source_id'}:
                    raise ValueError('exact registered resource required')
                matches=[r for r in self.registered() if r.get('host')==host and r.get('id')==req.get('source_id')
                    and r.get('registered') is True and r.get('kind') in ('dataset','weights')]
                if len(matches)!=1 or req.get('path') not in (clean_path(matches[0]['path']), (matches[0].get('relocation') or {}).get('previous_path')):
                    raise ValueError('exact registered resource or previous relocation path required')
                audit_request={'path':req['path'],'project':project,'training':paths.get('training',project+'/training')}
                if host=='4090':
                    from workbench.resources.resource_dependencies import audit
                    result=audit(audit_request)
                else:
                    source=Path(__file__).with_name('resource_dependencies.py').read_text()
                    completed=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5',device['host'],
                        'python3 -c '+shlex.quote(source)],input=json.dumps(audit_request),text=True,capture_output=True,timeout=60)
                    if completed.returncode:
                        raise ValueError('resource dependency host unavailable')
                    result=json.loads(completed.stdout)
                    if result.get('error'):
                        raise ValueError(result['error'])
                return {**result,'host':host,'source_id':req['source_id']}
            if isinstance(req,dict) and req.get('op') in ('resource_adopt','resource_adopt_status'):
                from workbench.resources.resource_adoption import adopt
                return {**adopt(self,host,req),'host':host}
            tree=isinstance(req,dict) and req.get('op') in ('tree_copy','tree_continue','tree_status','tree_run','tree_attest','tree_pause','tree_cancel','tree_resume','tree_residue')
            if tree and req.get('source_id'):
                matches=[r for r in self.registered() if r.get('host')==host and r.get('id')==req['source_id']
                    and r.get('kind') in ('dataset','weights') and r.get('registered') is True]
                if len(matches)!=1 or clean_path(matches[0]['path'])!=req.get('path'):
                    raise ValueError('select an exact explicitly registered dataset or weight resource')
                request['registered_source']={'id':matches[0]['id'],'path':clean_path(matches[0]['path'])}
            if tree and request['file_request'].get('op') in ('tree_run','tree_resume'):
                request['worker_source']=Path(__file__).with_name('tree_transfer.py').read_text()
            if host=='4090':
                if tree:
                    from workbench.resources.tree_transfer import operate as manage
                else:
                    from workbench.resources.file_management import operate as manage
                result=manage(request)
            else:
                source=Path(__file__).with_name('tree_transfer.py' if tree else 'file_management.py').read_text()
                completed=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5',device['host'],
                    'python3 -c '+shlex.quote(source)],input=json.dumps(request),text=True,
                    capture_output=True,timeout=90)
                if completed.returncode:
                    raise ValueError((completed.stderr or 'file host unavailable').strip()[-1000:])
                result=json.loads(completed.stdout)
                if result.get('error') and not result.get('state'):
                    raise ValueError(result['error'])
            return {**result,'host':host}
        # Keep experiment artifacts visible to the shared resource browser.  The
        # roots themselves remain protected; only their child resources may be
        # recovered after dependency checks.
        defaults = [project+'/assets/datasets',project+'/checkpoints', project+'/runtime',
                    project+'/outputs', project+'/Output',
                    project+'/Output/B1k2026/v0/v00',
                    paths.get('training',project+'/training'),
                    paths.get('datasets','/data/datasets'), '/data/models','/nvme3/datasets','/nvme3/models',
                    '/nvme3/huggingface',str(Path(project).parent.parent/'datasets'),str(Path(project).parent.parent/'models')]
        items = self.catalog().get('items', []) + self.registered()
        roots = list(dict.fromkeys(defaults + [clean_path(item['path']) for item in items
                    if item.get('host')==host and item.get('path') and item.get('kind') in ('dataset','weights')]))
        request = {**payload, 'roots':roots, 'protected':defaults,
                   'training_roots':[paths.get('training',project+'/training')]}
        action = payload.get('action','browse')
        if (action == 'mkdir'
                and clean_path(payload.get('path')) == project
                and payload.get('name') == 'runtime'):
            # Bootstrap the protected runtime root through the same storage
            # boundary without exposing the project root for general browsing.
            request['roots'].append(project)
        if action == 'register':
            # Validate an existing folder on the selected device before saving its index entry.
            raw = Path(clean_path(payload.get('path')))
            if not raw.is_absolute() or len(raw.parts)<4 or '..' in raw.parts:
                raise ValueError('请填写数据或权重目录的完整路径')
            if not any(raw.is_relative_to(Path(base)) for base in [project,'/data','/nvme1','/nvme2','/nvme3','/mnt/data', '/home']):
                raise ValueError('目录必须位于数据存储范围')
            request.update(action='stat', roots=roots+[str(raw)])
        if host == '4090':
            result = operate(request)
        else:
            source = Path(__file__).read_text()
            completed = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5', device['host'],
                                        'python3 -c '+shlex.quote(source)], input=json.dumps(request), text=True,
                                       capture_output=True, timeout=30)
            if completed.returncode:
                raise ValueError((completed.stderr or '设备离线或暂时不可达').strip()[-1000:])
            result = json.loads(completed.stdout)
            if result.get('error'):
                raise ValueError(result['error'])
        if action == 'disks':
            alert_summary = summarize_storage_alerts([{'host': host, 'disks': result.get('disks', [])}])
            for disk in result.get('disks', []):
                if isinstance(disk, dict):
                    disk['usage_level'] = classify_disk_level(disk.get('percent'))
            result.update(alerts=alert_summary['alerts'],
                          usage_level=alert_summary['highest_level'],
                          alert_count=alert_summary['alert_count'])
        if action == 'register':
            if result['type'] != 'directory' or payload.get('kind') not in ('dataset','weights'):
                raise ValueError('请选择数据集或模型权重文件夹')
            item = dict(id='resource:'+hashlib.sha256((host+str(raw)).encode()).hexdigest()[:20],
                        host=host, path=str(raw), kind=payload['kind'], name=str(payload.get('name') or raw.name)[:200],
                        registered=True, updated=time.strftime('%Y-%m-%d %H:%M:%S'))
            with self.lock:
                saved = [row for row in self.registered() if (row['host'],clean_path(row['path'])) != (host,str(raw))]
                self.record.parent.mkdir(parents=True,exist_ok=True)
                temp=self.record.with_suffix('.pending')
                temp.write_text(json.dumps(saved+[item],ensure_ascii=False,indent=2))
                temp.replace(self.record)
            result={'item':item}
        return {**result,'host':host}


if __name__ == '__main__':
    try:
        print(json.dumps(operate(json.load(sys.stdin)),ensure_ascii=False))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(json.dumps({'error':str(error)},ensure_ascii=False))
