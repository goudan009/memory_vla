"""B1K-2026 adapter on the existing Workbench SSH/code-sync transport."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import threading

from dashboard import TrainingManager, SKIP

REMOTE_MANAGER_IMPORT = """
try:
    from benchmarks.b1k2026.training.workbench import V12TrainingManager
except ModuleNotFoundError as error:
    # A run may point at an immutable pre-migration source snapshot. Such a
    # snapshot has the old train/v12_workbench.py entry but not this package.
    if not (error.name == 'benchmarks' or error.name.startswith('benchmarks.')):
        raise
    from v12_workbench import V12TrainingManager
"""


class V12RemoteTrainingManager(TrainingManager):
    def __init__(self, root, device):
        # Keep this code deployment separate from the legacy live tree; it is
        # still the same Workbench API, transport and device configuration.
        self.root = Path(root).resolve()
        self.device = device
        self.host = device['host']
        self.device_id, self.label = 'a100', device.get('label','A100')+' · B1K-2026'
        self.live = device['b1k2026']['project']+'/deployments/b1k2026_live'
        self.record = self.root/'outputs/shared/training_dashboard/b1k2026/sync_state.json'
        self.lock, self.state_lock = threading.Lock(), threading.Lock()
        self.closed = threading.Event()
        self.state = dict(enabled=False, state='idle', host=self.host, live_source=self.live,
                          digest=None, error=None)
        if self.record.is_file():
            self.state.update(json.loads(self.record.read_text()))
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    def external_sources(self):
        return {}

    def manifest(self):
        paths = list((self.root/'src/v1_2_groot_baseline').rglob('*.py'))
        paths += list((self.root/'benchmarks/b1k2026').rglob('*.py'))
        paths += [self.root/p for p in ['benchmarks/__init__.py','workbench/__init__.py',
            'workbench/jobs/__init__.py','train/run_identity.py','workbench/jobs/training_queue.py',
            'workbench/jobs/benchmarks.py','workbench/jobs/benchmark_worker.py']]
        for task in (self.root/'Output').glob('test_*/experiment_*/task.md'):
            paths.append(task)
            paths.extend((task.parent/'workflow').glob('plan-v*.json'))
        benchmark_task = self.root/'Output/B1k2026/v0/v00/task.md'
        if benchmark_task.is_file():
            paths.append(benchmark_task)
            paths.extend((benchmark_task.parent/'workflow').glob('plan-v*.json'))
        hashes = {str(p.relative_to(self.root)):hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted(paths) if not any(part in SKIP for part in p.parts)}
        return dict(digest=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
                    files=hashes, local_source=str(self.root))

    def _remote(self, action, payload=None, **ignored):
        settings = dict(self.device['b1k2026'], device_id='a100', label=self.label)
        settings['experiment_root'] = settings['project']
        settings['identity_root'] = self.live
        settings['control_root'] = self.live
        settings['queue_root'] = self.device.get('paths',{}).get('training',
            '/nvme3/data_wyh/outputs/memory_vla/v1_groot_memoryvla/training')
        code = r"""
import json,sys,shutil,hashlib
from pathlib import Path
live=Path(LIVE)
root=live
if ACTION in ('resume','stop','cancel','pause','detail','evidence','delete','delete_checkpoint','validation_stop'):
    run=PAYLOAD.get('run',PAYLOAD.get('run_id',''))
    if '/' in run or '..' in run: raise ValueError('invalid run')
    import re
    append_match=re.fullmatch(r'(b1k2026__v0__v00__train\d{3,})__(append|correction)(\d{3})',run)
    base_run=append_match[1] if append_match else run
    marker=Path(SETTINGS['training'])/run/'job.json'
    if not marker.is_file():
        artifact_root=Path(SETTINGS['experiment_root'])/'Output/B1k2026/v0/v00'
        candidates=list(artifact_root.glob('train*/job.json'))+list(artifact_root.glob('train*/preflight*/job.json'))
        candidates=[p for p in candidates if json.loads(p.read_text()).get('run_id')==base_run]
        if len(candidates)>1: raise ValueError('duplicate run identity in B1K-2026 artifact paths')
        if candidates: marker=candidates[0]
    if append_match: marker=marker.parent/'continuations'/(append_match[2]+append_match[3])/'job.json'
    if marker.is_file():root=Path(json.loads(marker.read_text()).get('adapter_root',str(live)))
if (ACTION=='resume' and PAYLOAD.get('expected_adapter_source_sha256') is not None
        and (not marker.is_file() or PAYLOAD['expected_adapter_source_sha256'] !=
             json.loads(marker.read_text()).get('adapter_source_sha256'))):
    manifest=json.loads((live/'web_source_manifest.json').read_text())
    candidate=live.parent/'b1k2026_snapshots'/manifest['digest']
    if not candidate.exists():
        candidate.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(live,candidate)
    for name,sha in manifest['files'].items():
        if hashlib.sha256((candidate/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('resume source snapshot mismatch')
    root=candidate
if ACTION in ('start','validation_start') or (ACTION=='resume' and PAYLOAD.get('mode')=='additional'):
    manifest=json.loads((live/'web_source_manifest.json').read_text())
    root=live.parent/'b1k2026_snapshots'/manifest['digest']
    if not root.exists():
        root.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(live,root)
    for name,sha in manifest['files'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('training source snapshot mismatch')
sys.path[:0]=[str(live),str(live/'train'),str(live/'src')]
exec(REMOTE_MANAGER_IMPORT)
manager=V12TrainingManager(root,SETTINGS)
try:
    value=getattr(manager,ACTION)(PAYLOAD) if ACTION not in ('options','snapshot') else getattr(manager,ACTION)()
    if ACTION=='evidence':
        import base64
        value={'name':value[0],'base64':base64.b64encode(value[1]).decode()}
    print(json.dumps(value))
except Exception as error:
    print(json.dumps({'error':str(error)}));sys.exit(1)
"""
        prefix = '\n'.join(k+'='+repr(v) for k,v in
                           dict(LIVE=self.live,ACTION=action,PAYLOAD=payload or {},SETTINGS=settings,
                                REMOTE_MANAGER_IMPORT=REMOTE_MANAGER_IMPORT).items())+'\n'
        return json.loads(self._ssh('python3 -',prefix+code,timeout=900 if action in ('prepare','start','resume') else 180))

    def options(self):
        value = dict(self._remote('options'),sync=self.sync_state())
        path = self.root/'configs/b1k2026_task40_two_gpu.example.json'
        if path.is_file():
            template=json.loads(path.read_text())
            template.pop('device',None)
            template.pop('agent_plan',None)
            template['initiator']='user'
            # Existing acceptance belongs to its exact recipe and parent run;
            # it must not silently turn a fresh request into another train001.
            template['run_id'] = value['next_training_identity']['preflight_run_id']
            # The UI must explicitly bind the preflight; a new run always uses
            # the fresh recipe, never an arbitrary first reservation.
            value['request_template']=template
        return value

    def snapshot(self):
        return self._remote('snapshot')

    def prepare(self, request): return self._remote('prepare',request)
    def start(self, request):
        with self.lock:
            if self.manifest()['digest'] != self.sync_state().get('digest'):
                raise ValueError('B1K-2026 code changed; synchronize and preview again')
            return self._remote('start',request)
    def resume(self, request): return self._remote('resume',request)
    def detail(self, request): return self._remote('detail',request)
    def migration_preview(self, request): return self._remote('migration_preview',request)
    def migrate_continuation(self, request):
        with self.lock:
            return self._remote('migrate_continuation',request)
    def validation_preview(self, request): return self._remote('validation_preview',request)
    def validation_start(self, request): return self._remote('validation_start',request)
    def validation_stop(self, request): return self._remote('validation_stop',request)
    def stop(self, request): return self._remote('stop',request)
    pause = stop
    def cancel(self, request): return self._remote('cancel',request)
    def prepare_dataset(self, request): return self._remote('prepare_dataset',request)
    def delete(self, request): return self._remote('delete',request)
    def delete_checkpoint(self, request): return self._remote('delete_checkpoint',request)
    def evidence(self, request):
        import base64
        value=self._remote('evidence',request)
        return value['name'],base64.b64decode(value['base64'])
