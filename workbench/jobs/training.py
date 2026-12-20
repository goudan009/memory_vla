"""Web training control and one-way development sync; no model imports."""

import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / 'train'))
from run_identity import identity_bundle

PROJECT = '/nvme3/projects/memory_vla'
LIVE = PROJECT + '/deployments/web_live'
SKIP = {'.venv', '__pycache__', '.pytest_cache', '.git', '.ruff_cache'}
SYNC_TREES = ['src/v1_groot_memoryvla', 'src/v2_groot_memoryvla', 'src/v2_1_groot_memoryvla', 'src/v1_2_groot_baseline', 'src/v3_bodymemory',
              'baselines/groot_n1d6', 'train', 'scripts', 'configs', 'evaluation/scripts', 'evaluation/sim', 'evaluation/configs',
              'benchmarks', 'workbench']


def _archived_training_directory(project, device, run, arm):
    identity = (run, arm, device)
    if not all(isinstance(x, str) and re.fullmatch(r'[A-Za-z0-9_.-]+', x)
               and x not in ('.', '..') for x in identity):
        raise ValueError('无效报告身份')
    root = (project / 'reports/training/runs').resolve()
    directory = root / device / run / arm
    if not directory.resolve().is_relative_to(root):
        raise ValueError('无效归档路径')
    return directory


def _archived_training_record(data, device, run, arm):
    record = json.loads(data)
    if not isinstance(record, dict) or (record.get('run'), record.get('arm'), record.get('device')) != (run, arm, device):
        raise ValueError('归档身份不匹配')
    return record


def _archived_training_member(directory, relative):
    member = directory / relative
    if not member.resolve().is_relative_to(directory.resolve()) or member.is_symlink():
        raise ValueError('归档文件缺失或路径无效: '+str(relative))
    return member


class TrainingManager:
    def __init__(self, root, host='172.28.62.17', device_id='a100', device=None):
        self.root = Path(root).resolve()
        self.host = host
        self.device_id = device_id
        self.device = device or {}
        self.label = self.device.get('label', 'A100')
        self.live = self.device.get('paths', {}).get('project', PROJECT) + '/deployments/web_live'
        self.record = self.root/'outputs/shared/training_dashboard/sync_state.json'
        if device_id != 'a100':
            self.record = self.record.parent/device_id/'sync_state.json'
        self.lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.closed = threading.Event()
        self.state = dict(enabled=False, state='idle', host=host, live_source=self.live,
                          last_synced=None, digest=None, error=None)
        if self.record.exists():
            saved = json.loads(self.record.read_text())
            if saved.get('host') == host:
                self.state.update(saved)
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    def _save(self, **changes):
        with self.state_lock:
            self.state.update(changes)
            self.record.parent.mkdir(parents=True, exist_ok=True)
            temp = self.record.with_suffix('.pending')
            temp.write_text(json.dumps(self.state, indent=2))
            temp.replace(self.record)

    def sync_state(self):
        with self.state_lock:
            return dict(self.state)

    def _ssh(self, command, code=None, timeout=30):
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
            self.host, command], input=code, capture_output=True, text=True, timeout=timeout)
        if result.returncode:
            try:
                error = json.loads(result.stdout)['error']
            except (ValueError, KeyError):
                error = (result.stderr or result.stdout or self.label+' SSH失败（设备可能离线）').strip()[-2000:]
            raise ValueError(error)
        return result.stdout

    def _remote(self, action, payload=None, source_digest=None, resume_controller=None):
        request = dict(action=action, payload=payload or {}, source_digest=source_digest,
                       paths=self.device.get('paths', {}), device_id=self.device_id,
                       device_label=self.label, single_gpu=self.device.get('single_gpu', False))
        if resume_controller is not None:
            request['resume_controller']=resume_controller
        # Ship the lightweight V2_1 backend with this RPC, including the first
        # preview before the new source tree has been synchronized remotely.
        backend_path = self.root/'train/v21_workbench.py'
        if not backend_path.is_file():
            backend_path = REPOSITORY / 'train/v21_workbench.py'
        backend = backend_path.read_text()
        bundle = ('import sys, types\n_v21_module = types.ModuleType("v21_workbench")\n'
                  'sys.modules["v21_workbench"] = _v21_module\n'
                  'exec('+repr(backend)+', _v21_module.__dict__)\n')
        code = identity_bundle() + bundle + 'REQUEST = ' + repr(request) + chr(10) + (self.root/'train/dashboard_remote.py').read_text()
        return json.loads(self._ssh('python3 -', code, timeout=60))

    def manifest(self):
        files = []
        for relative in SYNC_TREES:
            directory = self.root/relative
            for current, directories, names in os.walk(directory):
                directories[:] = sorted(d for d in directories if d not in SKIP)
                for name in sorted(names):
                    path = Path(current)/name
                    if path.suffix in ['.pyc', '.pyo']:
                        continue
                    if path.is_symlink() and not path.resolve().is_relative_to(self.root):
                        raise ValueError('同步范围包含项目外软链接：'+str(path))
                    files.append(path)
        files.extend(self.root/name for name in ['pyproject.toml', 'uv.lock', 'evaluation/evaluation.md',
                     'evaluation/rollout_policy.py'] if (self.root/name).is_file())
        hashes = {str(p.relative_to(self.root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
        for target, source in self.external_sources().items():
            if Path(source).is_file():
                hashes[target]=hashlib.sha256(Path(source).read_bytes()).hexdigest()
                continue
            for current, directories, names in os.walk(source, followlinks=True):
                directories[:] = sorted(d for d in directories if d not in SKIP and d!='appdata')
                for name in sorted(names):
                    if Path(name).suffix in ('.pyc','.pyo'): continue
                    path=Path(current)/name
                    hashes[(Path(target)/path.relative_to(source)).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
        digest = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
        return dict(digest=digest, files=hashes, local_source=str(self.root),
                    created_at=datetime.datetime.now().isoformat())

    def external_sources(self):
        config=self.root/'configs/workbench_sources.json'
        return json.loads(config.read_text()) if config.exists() else {}

    def _sync(self, force=False):
        manifest = self.manifest()
        previous = self.sync_state()
        if not force and previous.get('digest') == manifest['digest'] and previous.get('state')=='synced':
            return previous
        self._save(state='syncing', error=None)
        try:
            self._ssh(shlex.join(['mkdir','-p',self.live]))
            # Preserve project compatibility links so realpath-based launchers
            # keep their canonical directory. External vendor trees are materialized.
            external=self.external_sources()
            groups=[('',str(self.root),[name for name in manifest['files'] if not any(name==prefix or name.startswith(prefix+'/') for prefix in external)])]
            groups.extend((prefix,source,[name[len(prefix)+1:] for name in manifest['files'] if name.startswith(prefix+'/')]) for prefix,source in external.items() if not Path(source).is_file())
            for target,source in external.items():
                if not Path(source).is_file():continue
                self._ssh(shlex.join(['mkdir','-p',str(Path(self.live)/Path(target).parent)]))
                result=subprocess.run(['rsync','-aL','--timeout=30','-e','ssh -o BatchMode=yes -o ConnectTimeout=5',
                    source,self.host+':'+self.live+'/'+target],capture_output=True,text=True,timeout=120)
                if result.returncode:raise ValueError(result.stderr.strip()[-2000:])
            for prefix,source,names in groups:
                destination=self.live+'/'+prefix
                self._ssh(shlex.join(['mkdir','-p',destination]))
                result = subprocess.run(['rsync','-aL' if prefix else '-a','--timeout=30','--from0','--files-from=-',
                    '-e','ssh -o BatchMode=yes -o ConnectTimeout=5',source+'/',self.host+':'+destination+'/'],
                    input='\0'.join(names)+'\0',capture_output=True,text=True,timeout=120)
                if result.returncode:
                    raise ValueError(result.stderr.strip()[-2000:])
            if self.manifest()['digest'] != manifest['digest']:
                raise ValueError('同步期间源码有改动，将在下一次同步更新；稍后再启动训练')
            code=chr(10).join(['from pathlib import Path','import hashlib,json',
                'root=Path('+repr(self.live)+')','manifest='+repr(manifest),
                'assert all(hashlib.sha256((root/name).read_bytes()).hexdigest()==sha for name,sha in manifest["files"].items()), "Remote source checksum mismatch"',
                'p=root/"web_source_manifest.json"',
                'previous=json.loads(p.read_text()).get("files",{}) if p.exists() else {}',
                'for name in set(previous)-set(manifest["files"]):',
                '    stale=root/name',
                '    if stale.resolve().is_relative_to(root) and stale.is_file(): stale.unlink()',
                'pending=p.with_suffix(".pending")',
                'pending.write_text(json.dumps(manifest))','pending.replace(p)'])
            self._ssh('python3 -', code)
            self._save(state='synced', digest=manifest['digest'], last_synced=datetime.datetime.now().isoformat(),
                       file_count=len(manifest['files']), error=None)
            return self.sync_state()
        except Exception as error:
            self._save(state='error',error=str(error))
            raise

    def _watch(self):
        while not self.closed.wait(4):
            if self.sync_state()['enabled'] and self.lock.acquire(blocking=False):
                try:
                    self._sync()
                except Exception:
                    pass  # The sync error is visible and the next poll retries.
                finally:
                    self.lock.release()

    def sync(self, request):
        if not isinstance(request,dict) or set(request)-{'enabled','once','if_changed'}:
            raise ValueError('同步参数不正确')
        for key in request:
            if type(request[key]) is not bool:
                raise ValueError('同步开关必须为布尔值')
        with self.lock:
            if 'enabled' in request:
                self._save(enabled=request['enabled'])
            if request.get('once') or request.get('enabled'):
                return self._sync(force=not request.get('if_changed', False))
            return self.sync_state()

    def options(self):
        result=self._remote('catalog')
        import sys
        sys.path.insert(0,str(self.root/'evaluation/scripts'))
        from groot_tasks import TASK_NAMES
        registered={item['task']:item for item in result['datasets']}
        tasks=[]
        for task,name in TASK_NAMES.items():
            item=dict(registered.get(task,dict(task=task,dataset=None,split=None)),task_name=name,ready=task in registered)
            raw=self.root/f'assets/datasets/b1k2025/data/task-{task:04d}'
            episodes=len(list(raw.glob('*.parquet')))
            cameras={camera:len(list((self.root/f'assets/datasets/b1k2025/videos/task-{task:04d}/observation.images.rgb.{camera}').glob('*.mp4')))
                for camera in ['head','left_wrist','right_wrist']}
            preparation=self.dataset_status(task)
            if item['ready']:
                preparation=dict(preparation,status='completed',dataset=item['dataset'],split=item['split'],
                                 verified_on=self.label)
            item.update(raw_episodes=episodes,raw_cameras=cameras,can_prepare=episodes==200 and all(n==200 for n in cameras.values()),
                preparation=preparation)
            if self.device_id != 'a100':
                item['can_prepare']=(self.root/f'assets/datasets/b1k2025_groot_task{task}_v1_200/meta/info.json').is_file()
            tasks.append(item)
        result['datasets']=tasks
        batch_path=self.root/'outputs/shared/training_dashboard/datasets/all_tasks/status.json'
        if self.device_id != 'a100':
            batch_path=self.record.parent/'datasets/all_tasks/status.json'
        return dict(result, host=self.host, device_id=self.device_id, device_label=self.label,
                    single_gpu=self.device.get('single_gpu', False), sync=self.sync_state(),
                    dataset_queue=json.loads(batch_path.read_text()) if batch_path.exists() else None)

    def dataset_status(self, task):
        path=self.root/f'outputs/shared/training_dashboard/datasets/task{task}/status.json'
        if self.device_id != 'a100':
            path=self.record.parent/f'datasets/task{task}/status.json'
        return json.loads(path.read_text()) if path.exists() else dict(status='not_prepared')

    def prepare_dataset(self, request):
        if not isinstance(request,dict) or set(request)!={'task'} or type(request['task']) is not int or not 0<=request['task']<50:
            raise ValueError('请选择0–49的任务')
        task=request['task']
        if self.device_id != 'a100':
            return self._prepare_device_dataset(task)
        with self.lock:
            state=self.dataset_status(task)
            if state['status'] in ['queued','starting','converting','syncing','completed']:
                return state
            work=self.root/f'outputs/shared/training_dashboard/datasets/task{task}'
            work.mkdir(parents=True,exist_ok=True)
            python=self.root/'src/v1_groot_memoryvla/.venv/bin/python'
            if not python.is_file():
                raise ValueError('本机B1K数据转换环境不存在')
            raw=self.root/'assets/datasets/b1k2025'
            if len(list((raw/f'data/task-{task:04d}').glob('*.parquet')))!=200 or any(
                len(list((raw/f'videos/task-{task:04d}/observation.images.rgb.{camera}').glob('*.mp4')))!=200
                for camera in ['head','left_wrist','right_wrist']):
                raise ValueError('本机缺少所选任务的200条示教或三路相机视频，请先下载原始数据')
            state=dict(status='starting',task=task,log=str(work/'prepare.log'))
            (work/'status.json').write_text(json.dumps(state))
            with (work/'prepare.log').open('ab') as log:
                proc=subprocess.Popen([str(python),'-u',str(self.root/'train/prepare_web_dataset.py'),
                    '--root',str(self.root),'--host',self.host,'--task',str(task)],stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            return dict(state,pid=proc.pid)

    def _prepare_device_dataset(self, task):
        """Transfer the existing registered task; retain the original split."""
        with self.lock:
            state=self.dataset_status(task)
            if state['status'] in ['starting','syncing','completed']:
                return state
            work=self.record.parent/f'datasets/task{task}'
            work.mkdir(parents=True,exist_ok=True)
            state=dict(status='starting',task=task,log=str(work/'prepare.log'))
            (work/'status.json').write_text(json.dumps(state))
            with (work/'prepare.log').open('ab') as log:
                proc=subprocess.Popen([sys.executable,'-u',str(self.root/'train/prepare_device.py'),
                    '--root',str(self.root),'--device',self.device_id,'--task',str(task),
                    '--dataset-only'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                    start_new_session=True)
            return dict(state,pid=proc.pid)

    def prepare(self, request):
        return dict(self._remote('preview',request),sync=self.sync_state())

    def start(self, request):
        with self.lock:
            self._remote('preview',request)
            state=self._sync(force=True)
            return self._remote('start',request,source_digest=state['digest'])

    def snapshot(self):
        return dict(self._remote('jobs'),sync=self.sync_state())

    def detail(self, request):
        result=self._remote('detail',request)
        # Only a remotely verified identity may locate the archived report.
        from workbench.artifacts.historical_evidence_index import read_registered_history
        run, arm, device = result.get('run'), result.get('arm'), self.device_id
        try:
            directory = _archived_training_directory(self.root, device, run, arm)
            latest = read_registered_history(self.root, _archived_training_member(directory, 'latest.json'))
            record = _archived_training_record(latest, device, run, arm)
            report = read_registered_history(self.root, _archived_training_member(directory, 'training_report.md'))
            job = record.get('job') or {}
            result['analysis_report'] = dict(text=report.decode('utf-8'), event=record.get('event'),
                                             step=job.get('step'), status=job.get('status'))
        except FileNotFoundError:
            pass  # No historical report has been registered for this exact training.
        except (OSError, ValueError):
            result['analysis_report_error'] = '历史训练报告不可核验'
        return result


    def evidence(self, request):
        """Export a verified archive, not the live training directory."""
        result=self._remote('detail',request)
        return self.archive_evidence(self.root, self.device_id, result.get('run'), result.get('arm'))

    @staticmethod
    def archive_evidence(project, device, run, arm, *, prefer_source_cache=None, expected_event=None):
        """Package only local managed history; the public path still resolves the run first."""
        import io
        import zipfile
        from workbench.artifacts.training_source_archive import SOURCE_METADATA, TrainingSourceArchive
        from workbench.artifacts.training_history_payloads import HistoricalTrainingPayloads
        from workbench.artifacts.historical_evidence_index import list_entries, read_registered_history
        directory = _archived_training_directory(project, device, run, arm)
        sources = prefer_source_cache
        history = None
        def content(relative,expected=None):
            nonlocal sources, history
            p = _archived_training_member(directory, relative)
            parts=Path(relative).parts
            is_source = len(parts)>=4 and parts[0]=='events' and parts[2]=='source'
            from_cache = prefer_source_cache is not None and is_source and '/'.join(parts[2:])!=SOURCE_METADATA
            try:
                if from_cache:
                    data = sources.read_missing(p, expected)
                else:
                    try:
                        data = read_registered_history(project, p, expected)
                    except FileNotFoundError:
                        if history is None:
                            history = HistoricalTrainingPayloads(project)
                        data = history.read_missing(p, expected)
            except FileNotFoundError as missing:
                if from_cache:
                    raise ValueError('归档源码缓存未准备或来源未登记: '+str(relative)) from missing
                if not is_source:
                    raise ValueError('归档文件缺失或路径无效: '+str(relative)) from missing
                try:
                    if sources is None:
                        sources = TrainingSourceArchive(project)
                    data = sources.read_missing(p, expected)
                except FileNotFoundError as error:
                    raise ValueError('归档源码缓存未准备或来源未登记: '+str(relative)) from error
            if expected and hashlib.sha256(data).hexdigest()!=expected:
                raise ValueError('证据校验失败: '+str(relative))
            return data
        latest_data = content('latest.json')
        record = _archived_training_record(latest_data, device, run, arm)
        event=record.get('event')
        if not isinstance(event,str) or not re.fullmatch(r'[0-9a-f]+-[0-9a-f]+',event):
            raise ValueError('归档事件无效')
        if expected_event is not None and event != expected_event:
            raise ValueError('历史验收样本发生变化')
        prefix=Path('events')/event
        manifest_data = content(prefix/'MANIFEST.json')
        manifest = json.loads(manifest_data)
        if (manifest.get('run'),manifest.get('arm'),manifest.get('device'))!=(run,arm,device):
            raise ValueError('清单身份不匹配')
        output=io.BytesIO();size=0
        with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as z:
            def add(relative,digest=None,*,data=None):
                nonlocal size
                relative=Path(relative)
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('归档相对路径无效')
                data = content(relative,digest) if data is None else data
                size += len(data)
                if size>128*1024*1024:raise ValueError('证据包超过128MiB，请使用本地归档目录')
                z.writestr(str(relative),data)
            add('latest.json',data=latest_data)
            add('training_report.md')
            add(prefix/'MANIFEST.json',data=manifest_data)
            for name,meta in sorted(manifest.get('files',{}).items()):add(prefix/name,meta['sha256'])
            for part in manifest.get('metrics',{}).get('parts',[]):add(part['path'],part['sha256'])
            for p in sorted(list_entries(project, directory/'evaluations', '*/origin.json')):
                rel = p.relative_to(directory)
                origin_data = content(rel)
                origin = json.loads(origin_data)
                add(rel,data=origin_data)
                add(rel.parent/'results.json',origin.get('results_sha256'))
                if origin.get('episodes_sha256'):add(rel.parent/'episodes.jsonl',origin['episodes_sha256'])
        return run+'__training_evidence.zip',output.getvalue()

    def stop(self, request):
        return self._remote('stop',request)

    def delete(self, request):
        with self.lock:
            return self._remote('delete',request)

    def delete_checkpoint(self, request):
        with self.lock:
            return self._remote('checkpoint-delete', request)

    def resume(self, request):
        with self.lock:
            return self._remote('resume',request,
                resume_controller=(self.root/'train/web_training_resume.py').read_text())

    def cancel(self, request):
        return self._remote('cancel',request)

    def close(self):
        self.closed.set()
