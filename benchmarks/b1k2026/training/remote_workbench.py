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
        from .source_sync import file_manifest
        paths = list((self.root/'src/v1_2_groot_baseline').rglob('*.py'))
        paths += list((self.root/'benchmarks/b1k2026').rglob('*.py'))
        paths += [self.root/p for p in ['benchmarks/__init__.py','workbench/__init__.py',
            'workbench/jobs/__init__.py','train/run_identity.py','workbench/jobs/training_queue.py',
            'workbench/jobs/benchmarks.py','workbench/jobs/benchmark_worker.py']]
        return file_manifest(self.root,[p for p in paths if not any(part in SKIP for part in p.parts)])

    def metadata_manifest(self):
        from .source_sync import file_manifest
        paths=[]
        from benchmarks.b1k2026.version_registry import version_roots
        for task in [*(self.root/'Output').glob('test_*/experiment_*/task.md'),
                     *(root/'task.md' for root in version_roots(self.root))]:
            if task.is_file():
                paths.append(task)
                paths.extend((task.parent/'workflow').glob('plan-v*.json'))
        paths.extend((self.root/'outputs/workbench_agent_bindings').glob('b1k2026__*.json'))
        return file_manifest(self.root,paths) if paths else None

    def current_source(self):
        state=self.sync_state()
        digest=state.get('digest')
        expected=str(Path(self.live).parent/'b1k2026_snapshots'/str(digest))
        if state.get('source_snapshot')==expected and digest and len(digest)==64:
            return expected
        # Existing services and strict old resumes retain the old live source
        # until the first successful publication. It is never overwritten.
        return self.live

    def current_metadata(self):
        state=self.sync_state()
        digest=state.get('metadata_digest')
        expected=str(Path(self.live).parent/'b1k2026_metadata'/str(digest))
        if state.get('metadata_snapshot')==expected and digest and len(digest)==64:
            return expected
        return self.live

    def _sync(self, force=False, *, metadata=True, verify=False, expected_commit=None):
        from .source_sync import committed_source
        with committed_source(self.root, expected_commit) as manifest:
            return self._sync_manifest(manifest, force=force, metadata=metadata, verify=verify)

    def _sync_manifest(self, manifest, *, force=False, metadata=True, verify=False):
        from .source_sync import publish
        previous=self.sync_state()
        root=Path(self.live).parent
        need_source=(force or verify or previous.get('digest')!=manifest['digest']
                     or previous.get('state')!='synced' or self.current_source()==self.live
                     or previous.get('source_commit')!=manifest['source_commit'])
        meta=self.metadata_manifest() if metadata else None
        need_meta=meta is not None and (force or verify or
            previous.get('metadata_digest')!=meta['digest'] or self.current_metadata()==self.live)
        if not (need_source or need_meta):
            return previous
        self._save(state='syncing',error=None)
        try:
            changes={}
            if need_source:
                source=publish(self,manifest,root/'b1k2026_snapshots')
                changes.update(digest=manifest['digest'],source_snapshot=source,
                               live_source=source,file_count=len(manifest['files']),
                               source_commit=manifest['source_commit'],source_policy='git-commit-v1')
            if need_meta:
                source=publish(self,meta,root/'b1k2026_metadata')
                changes.update(metadata_digest=meta['digest'],metadata_snapshot=source)
            import datetime
            self._save(**changes,state='synced',error=None,last_synced=datetime.datetime.now().isoformat())
            return self.sync_state()
        except Exception as error:
            self._save(state='error',error=str(error))
            raise

    def sync(self, request):
        # Existing UI and automatic callers use current HEAD; MCP can bind
        # a full explicit commit. A dirty checkout is never deployed.
        if not isinstance(request, dict) or set(request)-{"enabled","once","if_changed","expected_commit"}:
            raise ValueError("invalid B1K2026 sync request")
        if any(type(request[k]) is not bool for k in request if k!="expected_commit"):
            raise ValueError("sync switches must be bool")
        expected = request.get("expected_commit")
        if "expected_commit" in request and (not isinstance(expected,str) or not request.get("once")):
            raise ValueError("explicit commit requires one-shot sync")
        with self.lock:
            if "enabled" in request:
                self._save(enabled=request["enabled"])
            if request.get("once") or request.get("enabled"):
                return self._sync(force=not request.get("if_changed",False), expected_commit=expected)
            return self.sync_state()

    def ensure_source(self, *, metadata=False):
        # Caller holds the existing sync/start lock.
        return self._sync(metadata=metadata,verify=True)

    def _remote(self, action, payload=None, **ignored):
        settings = dict(self.device['b1k2026'], device_id='a100', label=self.label)
        settings['experiment_root'] = settings['project']
        settings['identity_root'] = self.current_metadata()
        settings['control_root'] = self.current_source()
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
        artifact_root=Path(SETTINGS['experiment_root'])/'Output/B1k2026/v0'/('v04' if '__v04__' in base_run else 'v03' if '__v03__' in base_run else 'v02' if '__v02__' in base_run else 'v01' if '__v01__' in base_run else 'v00')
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
    candidate=Path(SNAPSHOT_ROOT)/manifest['digest']
    if not candidate.exists():
        candidate.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(live,candidate)
    for name,sha in manifest['files'].items():
        if hashlib.sha256((candidate/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('resume source snapshot mismatch')
    root=candidate
if ACTION in ('start','validation_start') or (ACTION=='resume' and (PAYLOAD.get('mode')=='additional' or PAYLOAD.get('hardware_resume') is not None)):
    manifest=json.loads((live/'web_source_manifest.json').read_text())
    root=Path(SNAPSHOT_ROOT)/manifest['digest']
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
    if ACTION=='release_slot':
        from benchmarks.b1k2026.training.slot_release import release
        value=release(manager,PAYLOAD)
    elif ACTION=='cleanup_recovery_status':
        from benchmarks.b1k2026.training.cleanup_recovery import status
        value=status(manager,PAYLOAD)
    elif ACTION=='detail':
        value=manager.detail(PAYLOAD)
        from benchmarks.b1k2026.training.publication_recovery import augment_detail
        value=augment_detail(manager,PAYLOAD,value)
    elif ACTION=='resume':
        from benchmarks.b1k2026.training.publication_recovery import resume_if_eligible
        value=resume_if_eligible(manager,PAYLOAD)
        if value is None:
            value=manager.resume(PAYLOAD)
    else:
        value=getattr(manager,ACTION)(PAYLOAD) if ACTION not in ('options','snapshot') else getattr(manager,ACTION)()
    if ACTION=='evidence':
        import base64
        value={'name':value[0],'base64':base64.b64encode(value[1]).decode()}
    print(json.dumps(value))
except Exception as error:
    print(json.dumps({'error':str(error)}));sys.exit(1)
"""
        prefix = '\n'.join(k+'='+repr(v) for k,v in
                           dict(LIVE=self.current_source(),SNAPSHOT_ROOT=str(Path(self.live).parent/'b1k2026_snapshots'),
                                ACTION=action,PAYLOAD=payload or {},SETTINGS=settings,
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

    def prepare(self, request):
        with self.lock:
            self.ensure_source(metadata=True)
            return self._remote('prepare',request)
    def start(self, request):
        with self.lock:
            self.ensure_source(metadata=True)
            return self._remote('start',request)
    def resume(self, request):
        with self.lock:
            if request.get('mode')=='additional' or request.get('expected_adapter_source_sha256') is not None or request.get('hardware_resume') is not None:
                self.ensure_source(metadata=True)
            return self._remote('resume',request)
    def detail(self, request): return self._remote('detail',request)
    def migration_preview(self, request): return self._remote('migration_preview',request)
    def migrate_continuation(self, request):
        with self.lock:
            self.ensure_source(metadata=True)
            return self._remote('migrate_continuation',request)
    def validation_preview(self, request):
        with self.lock:
            self.ensure_source(metadata=True)
            if request.get('mode') == 'grouped_failure_anchor':
                from benchmarks.b1k2026.grouped_offline_remote import publish_inputs
                request = dict(request, benchmark='b1k2026', device='a100')
                request = publish_inputs(self, request)
            return self._remote('validation_preview',request)
    def validation_start(self, request):
        with self.lock:
            self.ensure_source(metadata=True)
            if request.get('mode') == 'grouped_failure_anchor':
                from benchmarks.b1k2026.grouped_offline_remote import publish_inputs
                request = dict(request, benchmark='b1k2026', device='a100')
                request = publish_inputs(self, request)
            return self._remote('validation_start',request)
    def validation_stop(self, request): return self._remote('validation_stop',request)
    def stop(self, request): return self._remote('stop',request)
    pause = stop
    def cancel(self, request): return self._remote('cancel',request)
    def prepare_dataset(self, request): return self._remote('prepare_dataset',request)
    def cleanup_recovery_status(self, request):
        return self._remote('cleanup_recovery_status',request)

    def release_slot(self, request):
        with self.lock:
            self.ensure_source(metadata=True)
            return self._remote('release_slot',request)
    def delete(self, request):
        if request.get('delete_files') is True:
            with self.lock:
                self.ensure_source(metadata=True)
                return self._remote('delete',request)
        return self._remote('delete',request)
    def delete_checkpoint(self, request): return self._remote('delete_checkpoint',request)
    def evidence(self, request):
        import base64
        value=self._remote('evidence',request)
        return value['name'],base64.b64decode(value['base64'])
