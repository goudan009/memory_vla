"""B1K-2026 adapter on the existing Workbench SSH/code-sync transport."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import threading

from dashboard import TrainingManager, SKIP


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

    def external_sources(self):
        return {}

    def manifest(self):
        paths = list((self.root/'src/v1_2_groot_baseline').rglob('*.py'))
        paths += list((self.root/'benchmarks/b1k2026').glob('*.py'))
        paths += [self.root/p for p in ['train/v12_workbench.py','train/v12_training_config.py','train/v12_acceptance.py',
                  'train/run_identity.py','scripts/train_v12_b1k2026.py','scripts/prepare_v12_b1k2026.py']]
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
        code = """
import json,sys,shutil,hashlib
from pathlib import Path
live=Path(LIVE)
root=live
if ACTION in ('resume','stop','cancel','pause','detail','evidence'):
    run=PAYLOAD.get('run',PAYLOAD.get('run_id',''))
    if '/' in run or '..' in run: raise ValueError('invalid run')
    marker=Path(SETTINGS['training'])/run/'job.json'
    if not marker.is_file():
        artifact_root=Path(SETTINGS['experiment_root'])/'Output/B1k2026/v0/v00'
        candidates=list(artifact_root.glob('train*/job.json'))+list(artifact_root.glob('train*/preflight*/job.json'))
        candidates=[p for p in candidates if json.loads(p.read_text()).get('run_id')==run]
        if len(candidates)>1: raise ValueError('duplicate run identity in B1K-2026 artifact paths')
        if candidates: marker=candidates[0]
    if marker.is_file():root=Path(json.loads(marker.read_text()).get('adapter_root',str(live)))
if ACTION=='start':
    manifest=json.loads((live/'web_source_manifest.json').read_text())
    root=live.parent/'b1k2026_snapshots'/manifest['digest']
    if not root.exists():
        root.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(live,root)
    for name,sha in manifest['files'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('training source snapshot mismatch')
sys.path[:0]=[str(root/'train'),str(root/'src')]
from v12_workbench import V12TrainingManager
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
                           dict(LIVE=self.live,ACTION=action,PAYLOAD=payload or {},SETTINGS=settings).items())+'\n'
        return json.loads(self._ssh('python3 -',prefix+code,timeout=900 if action in ('prepare','start','resume') else 180))

    def options(self):
        value = dict(self._remote('options'),sync=self.sync_state())
        path = self.root/'configs/b1k2026_task40_four_gpu.example.json'
        if path.is_file():
            template=json.loads(path.read_text())
            template.pop('device',None)
            template.pop('agent_plan',None)
            template['initiator']='user'
            if value.get('accepted_preflight'):
                template.update(engineering_only=False,preflight_only=False,formal_training_number=1,
                                accept_preflight=value['accepted_preflight']['run_id'],
                                run_id='v0_0__test04__exp01__run002',
                                notes='V0_0 / N1.7：Task40首个正式基线，四A100 Batch128，6000步')
                template.pop('pause_after_steps',None);template.pop('stop_after_steps',None)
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
    def stop(self, request): return self._remote('stop',request)
    pause = stop
    cancel = stop
    def prepare_dataset(self, request): return self._remote('prepare_dataset',request)
    def delete(self, request): return self._remote('delete',request)
    def delete_checkpoint(self, request): return self._remote('delete_checkpoint',request)
    def evidence(self, request):
        import base64
        value=self._remote('evidence',request)
        return value['name'],base64.b64decode(value['base64'])
