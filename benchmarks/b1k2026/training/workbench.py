"""B1K-2026 training adapter for the shared /api/training routes.

Engineering and formal submissions use explicit identities and recipe fields;
formal launch is gated on a matching accepted two-rank preflight. No recipe is
borrowed from the historical B1K-2025 path.
"""
import datetime
import fcntl
from contextlib import contextmanager
import hashlib
import io
import json
import os
import re
import shutil
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
sys.path.insert(0, str(PROJECT_ROOT / 'train'))
from run_identity import validate_run_identity, MODEL_VERSIONS
from benchmarks.b1k2026.contracts import (inspect_upstream, inspect_checkpoint, checkpoint_digest,
                                         inspect_training_checkpoint, B1K2026_VERSION,
                                         B1K2026_DISPLAY_VERSION, B1K2026_FAMILY)
from benchmarks.b1k2026.data.manifest import digest
from benchmarks.b1k2026.capabilities import verified_engineering_run
from benchmarks.b1k2026.artifact_paths import run_directory, find_run_directory, version_artifact_root
from benchmarks.b1k2026.identity import allocate_train_number, run_id, preflight_id, validate_training_slot, parse_run_id
from benchmarks.b1k2026.train_numbering import project_run_identity
from benchmarks.b1k2026.training.continuation import job_id, split_job_id, in_place, checkpoint_recipe
from benchmarks.b1k2026.training.budget import execution_budget

FINETUNE_REQUIRED = {'tune_llm', 'tune_visual', 'tune_projector', 'tune_diffusion_model',
    'state_dropout_prob', 'global_batch_size', 'gradient_accumulation_steps', 'dataloader_num_workers',
    'learning_rate', 'weight_decay', 'warmup_ratio', 'max_steps', 'save_steps',
    'shard_size', 'episode_sampling_rate', 'num_shards_per_epoch'}
NATIVE_TRAINING_FIELDS = {'optim','lr_scheduler_type','max_grad_norm','bf16','tf32','fp16','use_ddp',
                        'logging_steps','save_total_limit','save_only_model','eval_strategy'}
ADAPTER_FILES = ('benchmarks/b1k2026/training/worker.py',
    'benchmarks/b1k2026/training/performance.py',
    'benchmarks/b1k2026/training/sampling.py',
    'benchmarks/b1k2026/training/global_sampling.py',
    'benchmarks/b1k2026/training/video.py',
    'benchmarks/b1k2026/training/continuation.py',
    'benchmarks/b1k2026/training/resume.py',
    'benchmarks/b1k2026/data/manifest.py',
    'benchmarks/b1k2026/data/audit.py', 'benchmarks/b1k2026/data/prepare.py',
    'benchmarks/b1k2026/capabilities.py', 'benchmarks/b1k2026/contracts.py',
    'benchmarks/b1k2026/training/config.py', 'benchmarks/b1k2026/training/workbench.py',
    'benchmarks/b1k2026/training/remote_workbench.py', 'train/run_identity.py',
    'benchmarks/b1k2026/identity.py', 'benchmarks/b1k2026/artifact_paths.py',
    'benchmarks/b1k2026/version_registry.py',
    'workbench/jobs/training_queue.py')
PREFLIGHT_EXECUTION_FILES = ('benchmarks/b1k2026/training/worker.py',
    'benchmarks/b1k2026/training/performance.py',
    'benchmarks/b1k2026/training/sampling.py',
    'benchmarks/b1k2026/training/global_sampling.py',
    'benchmarks/b1k2026/training/video.py',
    'benchmarks/b1k2026/training/continuation.py',
    'benchmarks/b1k2026/training/resume.py',
    'benchmarks/b1k2026/data/manifest.py',
    'benchmarks/b1k2026/data/audit.py',
    'benchmarks/b1k2026/contracts.py')
LEGACY_SOURCE_PATHS = {
    'benchmarks/b1k2026/training/worker.py': 'scripts/train_v12_b1k2026.py',
    'benchmarks/b1k2026/training/resume.py': 'src/v1_2_groot_baseline/b1k2026_resume.py',
    'benchmarks/b1k2026/data/manifest.py': 'src/v1_2_groot_baseline/b1k2026_training_data.py',
}


def preflight_execution_sources_match(recorded, root):
    if not isinstance(recorded, dict):
        return False
    for name in PREFLIGHT_EXECUTION_FILES:
        expected = digest(Path(root) / name)
        recorded_hash = recorded.get(name, recorded.get(LEGACY_SOURCE_PATHS.get(name, '')))
        if recorded_hash != expected:
            return False
    return True


def atomic(path, value):
    temp = path.with_suffix('.pending')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def gpu_info():
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.total,memory.used',
                                     '--format=csv,noheader,nounits'], text=True, timeout=10)
    return [dict(index=int(fields[0]), uuid=fields[1].strip(), total_mb=int(fields[2]), used_mb=int(fields[3]))
            for fields in (line.split(',') for line in output.strip().splitlines())]


def process_token(pid):
    try:
        # comm may contain whitespace or parentheses; fields after ')' are stable.
        fields = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
        return fields[19] if fields[0] != 'Z' else None
    except (OSError, IndexError):
        return None


class V12TrainingManager:
    def __init__(self, root, device=None):
        self.root = Path(root).resolve()
        self.device_id, self.host, self.label = 'local', '127.0.0.1', '4090 · B1K-2026'
        self.training = self.root / 'training/b1k2026'
        self.experiment_root = self.root
        self.python = Path(os.environ.get('V12_GROOT_PYTHON', '/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/.venv/bin/python'))
        self.upstream = Path(os.environ.get('V12_GROOT_ROOT', '/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9'))
        self.lock = threading.RLock()
        self.processes = {}
        self.device = device or {}
        if device:
            self.device_id, self.label = device['device_id'], device['label']
            self.training = Path(device['training'])
            self.experiment_root = Path(device.get('experiment_root', self.root)).resolve()
            self.python, self.upstream = Path(device['python']), Path(device['upstream'])
        self.queue_root = Path(self.device.get('queue_root', self.training))
        self.queue_dispatching = False

    @contextmanager
    def _dispatch_lock(self):
        if self.queue_dispatching:
            yield
            return
        self.queue_root.mkdir(parents=True, exist_ok=True)
        with (self.queue_root / '.gpu_queue.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _gpus(self, request):
        return request.get('gpus', [request.get('gpu_index')])

    def _validate_gpu_sharing(self, request):
        if 'gpu_sharing_group' not in request:
            return
        group = request['gpu_sharing_group']
        if (not isinstance(group, str) or re.fullmatch(r'[A-Za-z0-9_-]{1,64}', group) is None
                or self.device_id != 'a100' or len(self._gpus(request)) != 1
                or request.get('engineering_only') is not True
                or request.get('preflight_only') is not True
                or request.get('enqueue') or request.get('auto_resume_preflight')):
            raise ValueError('gpu_sharing_group requires an explicit single-A100 direct engineering preflight')

    def _check_gpu_reservations(self, request):
        """Only two explicitly paired engineering workers may share a GPU.

        The ordinary launch remains exclusive. Matching groups are opt-in on
        both jobs; this never grants access to a formal or unpaired worker.
        Free-memory admission remains a separate mandatory check.
        """
        self._validate_gpu_sharing(request)
        selected = set(self._gpus(request))
        peers = [row for row in self.snapshot()['jobs']
                 if row['run'] != request.get('run_id')
                 and selected.intersection(row.get('gpus', [row.get('gpu_index')]))
                 and (row.get('worker_alive') or row['state'] in
                      ('running', 'starting', 'queued', 'waiting_for_gpus'))]
        if not peers:
            return
        group = request.get('gpu_sharing_group')
        if group is not None and len(peers) == 1:
            _, peer = self._job({'run': peers[0]['run']})
            other = peer['request']
            self._validate_gpu_sharing(other)
            if (not peer.get('formal_training') and not peer.get('continuation')
                    and other.get('gpu_sharing_group') == group):
                return
        raise ValueError('selected GPU already has a live B1K-2026 training job; '
                         'only two matching opt-in engineering preflights may share it')

    def _capacity(self, request):
        gpus = self._gpus(request)
        rows = [g for g in gpu_info() if g['index'] in gpus]
        if len(rows) != len(gpus) or any(g['total_mb'] - g['used_mb'] < request['minimum_free_mib'] for g in rows):
            raise ValueError('selected GPU capacity unavailable; existing jobs retained')
        return rows

    def options(self):
        verified = verified_engineering_run(self.root, self.upstream, self.python)
        preflight = self.accepted_preflight() if self.device else None
        from benchmarks.b1k2026.version_registry import VERSION_SPECS
        versions={}
        allocations={}
        for version,spec in VERSION_SPECS.items():
            folder=spec["folder"]
            ordinal=allocate_train_number(self.experiment_root / 'Output/B1k2026/v0' / folder,
                         identity_root=self.device.get('identity_root', self.experiment_root))
            allocation = dict(run_id=run_id(ordinal,folder),
                preflight_run_id=preflight_id(ordinal,1,folder),formal_training_number=ordinal)
            allocations[version]={**allocation, **project_run_identity(parse_run_id(allocation['run_id']))}
            versions[version]=dict(MODEL_VERSIONS[version],
                launch_ready=bool(preflight) if version==B1K2026_VERSION else False,
                preview_ready=True,runtime_profile=spec["runtime"],
                reason="显式配方逐请求预检；历史通用验收字段不代表该配方无法提交")
        datasets = [dict(path='/nvme3/datasets/b1k2026-task0-task40',tasks=[0,40],ready=False,
                         reason='需显式 split、语言选择和独立 train-only statistics')]
        manifest = Path(self.device.get('dataset_manifest','/nonexistent'))
        if manifest.is_file():
            data=json.loads(manifest.read_text())
            datasets=[dict(path=data['views']['train']['path'],data_manifest=str(manifest),
                           tasks=data['views']['train']['tasks'],ready=True,
                           train_episodes=len(data['views']['train']['episodes']),
                           validation_episodes=len(data['views']['validation']['episodes']))]
        reservations = []
        for row in self.snapshot()['jobs']:
            if row.get('category') != 'engineering_test' or '__preflight' not in row['run']:
                continue
            path, saved = self._job({'run':row['run']})
            if not (path.parent / 'job.json').is_file():
                reservations.append(dict(run_id=row['run'].split('__preflight')[0],
                    preflight_run_id=row['run'],state=row['state'],request=saved['request'],
                    **project_run_identity(parse_run_id(row['run']))))
        return dict(device_id=self.device_id, device_label=self.label, benchmark='b1k2026',
            next_training_identity=allocations[B1K2026_VERSION],
            method_training_identities={version:row for version,row in allocations.items() if version!=B1K2026_VERSION},
            training_reservations=sorted(reservations,key=lambda r:r['preflight_run_id'],reverse=True),
            model_versions=versions, registered_model_versions=versions,
            preview_is_authoritative=True,
            version=B1K2026_VERSION, display_version=B1K2026_DISPLAY_VERSION, method_family=B1K2026_FAMILY,
            formal_training_available=bool(preflight), engineering_training_verified=bool(verified),
            accepted_preflight=preflight,
            queue_capabilities=dict(enqueue=True, resume=True, cancel=True,
                auto_resume_preflight=True, cleanup_preflight=True, strict_budget=True),
            pending_preflights=[dict(run_id=j['run'],state=j['state']) for j in self.snapshot()['jobs']
                if j.get('category') == 'engineering_test' and j['state'] in
                ('queued','waiting_for_gpus','running','starting','paused','complete')],
            verified_engineering_run=verified['run_id'] if verified else None,
            reason=('两A100严格恢复已验收；仅开放匹配配方的Task40正式训练' if preflight else
                    'Task40 四步工程训练、严格恢复及自训练闭环已验收；四卡正式训练待验收' if verified else
                    '工程训练、保存重载、严格恢复及自训练闭环尚待真实验收；仅接受显式 engineering 请求'),
            python_path=str(self.python), upstream=str(self.upstream), gpus=gpu_info(),
            datasets=datasets,
            four_gpu_implementation=bool(self.device), formal_training_count=sum(
                1 for j in self.snapshot()['jobs'] if j.get('category') == 'formal_training' and j['state'] == 'complete'),
            preferred_training_world_size=1,
            native_parameter_contract=dict(finetune=sorted(FINETUNE_REQUIRED), training=sorted(NATIVE_TRAINING_FIELDS),
                sampling=dict(observation_stride=[1,2,4,8],default=1,sampling_phase=0,training_only=True),
                additional_training=dict(mode='additional',schedulers=['constant','constant_with_warmup','cosine'],
                    explicit_learning_rate=True,strict_budget=False,enqueue=False,
                    gpu_selection='phase-topology',world_sizes=[1,2,4],batch_editable=True,
                    checkpoint_policies=['interval','steps'],stage_training=True),
                hardware=['gpus','microbatch','effective_batch','video_backend','decode_only_used_frames',
                          'gradient_checkpointing','minimum_free_mib','seed',
                          'data_preparation_workers','data_prefetch_shards','video_decode_threads',
                          'gpu_sharing_group','performance_only']))

    def accepted_preflight(self):
        from benchmarks.b1k2026.training.acceptance import accepted_preflight, validate_receipt
        artifact_root = self.experiment_root / 'Output/B1k2026/v0/v00'
        markers = list(artifact_root.glob('train*/preflight*/job.json')) if artifact_root.is_dir() else []
        markers += list(self.training.glob('*__preflight*/job.json'))
        for marker in sorted(markers, reverse=True):
            try:
                plan = json.loads(marker.read_text())
                if plan.get('stage_binding') is not None:
                    continue  # Stage engineering is never a full-task receipt.
                if not preflight_execution_sources_match(plan.get('adapter_source_sha256'), self.root):
                    continue
                plan['request']['accept_preflight'] = plan['run_id']
                return accepted_preflight(plan,self.training,verify_weights=False)
            except (ValueError, OSError, KeyError, TypeError):
                continue
        for marker in sorted((self.training / 'preflight_evidence').glob('*.json'), reverse=True):
            try:
                evidence = json.loads(marker.read_text())
                if evidence.get('identity', {}).get('training_protocol'):
                    continue
                if not preflight_execution_sources_match(evidence.get('source_sha256'), self.root):
                    continue
                return validate_receipt(evidence)
            except (ValueError, OSError, KeyError, TypeError):
                continue
        # Permanent cleanup stores accepted receipts alongside the canonical
        # B1K-2026 artifact tree, not under the deployment's training cache.
        archived = artifact_root / 'preflight_evidence'
        for marker in sorted(archived.glob('*.json'), reverse=True):
            try:
                evidence = json.loads(marker.read_text())
                if evidence.get('identity', {}).get('training_protocol'):
                    continue
                if not preflight_execution_sources_match(evidence.get('source_sha256'), self.root):
                    continue
                return validate_receipt(evidence)
            except (ValueError, OSError, KeyError, TypeError):
                continue
        return None

    def sync_state(self):
        return dict(state='local', enabled=False, host=self.host, live_source=str(self.root))

    def prepare(self, request):
        allowed = {'version','run_id','initiator','notes','engineering_only','base_checkpoint','base_sha256',
                   'data_manifest','finetune','gpu_index','seed','gradient_checkpointing','minimum_free_mib',
                   'pause_after_steps','benchmark','gpus','microbatch','effective_batch','video_backend',
                   'decode_only_used_frames','training','preflight_only','accept_preflight','formal_training_number',
                   'stop_after_steps','supersedes_run','enqueue','depends_on',
                   'auto_resume_preflight','cleanup_preflight','observation_stride','sampling_phase',
                   'data_preparation_workers','data_prefetch_shards','video_decode_threads','stage_selection',
                   'gpu_sharing_group','performance_only','sampling_mode'}
        allowed |= {'kinematic_geometry','geometry_acceptance','checkpoint_steps','calibration_decision','paired_baseline','whole_body_fk','action_representation','kinematic_visual','action_normalization','velocity_lookahead','symmetric_zero_quantile','flow_time_schedule'}
        if not isinstance(request, dict) or set(request) - allowed:
            raise ValueError('unsupported B1K-2026 training fields')
        from benchmarks.b1k2026.training.resume import preparation_options
        preparation_options(request)
        from benchmarks.b1k2026.training.video import decode_threads
        decode_threads(request)
        from benchmarks.b1k2026.training.performance import validate_performance
        performance = validate_performance(request)
        required = {'version','run_id','initiator','notes','engineering_only','base_checkpoint','base_sha256',
                    'data_manifest','finetune','seed','gradient_checkpointing','minimum_free_mib'}
        if not request.get('gpus'):
            required.add('gpu_index')
        if required - request.keys():
            raise ValueError('explicit B1K-2026 training fields required: ' +
                             ','.join(sorted(required - request.keys())))
        preflight = request.get('preflight_only', False)
        for name in ('enqueue','auto_resume_preflight','cleanup_preflight'):
            if name in request and type(request[name]) is not bool:
                raise ValueError(name + ' must be boolean')
        enqueue = request.get('enqueue', False)
        if 'depends_on' in request and (not isinstance(request['depends_on'], list)
                or not enqueue or not all(isinstance(r,str) for r in request['depends_on'])):
            raise ValueError('depends_on requires an explicit enqueue and run ID list')
        for dependency in request.get('depends_on', []):
            # Dependencies may belong to another registered B1K2026 method.
            dependency_identity = parse_run_id(dependency)
            validate_run_identity(dependency, dependency_identity['model_version_id'],
                                  preflight=bool(dependency_identity['preflight_id']))
            if dependency == request.get('run_id'):
                raise ValueError('a training cannot depend on itself')
            self._job({'run':dependency})
        if request.get('auto_resume_preflight') and (not enqueue or not preflight):
            raise ValueError('automatic strict recovery is restricted to queued engineering preflights')
        identity = validate_run_identity(request.get('run_id'), request.get('version'), preflight=preflight)
        visual_candidate = identity['model_version'] == 'V_0_3'
        from .default_off_baselines import (
            validate_flow_time_version, validate_symmetric_request)
        symmetric_enabled = (validate_symmetric_request(request['symmetric_zero_quantile'])
                             if 'symmetric_zero_quantile' in request else False)
        flow_schedule = validate_flow_time_version(
            identity['model_version'], request.get('flow_time_schedule'))
        if symmetric_enabled and identity['model_version'] != 'V_0_0':
            raise ValueError('symmetric_zero_quantile requires an independent V0.0 identity')
        from .paired_baseline import selected as paired_selected
        paired = paired_selected(request)
        from .quantile_baseline import selected as quantile_selected
        quantile_baseline = quantile_selected(request)
        from .quantile_baseline import QNEXT_RECIPE
        if symmetric_enabled and (paired or visual_candidate or not quantile_baseline
                or request.get('paired_baseline') != QNEXT_RECIPE):
            raise ValueError('symmetric_zero_quantile requires the independent qnext normalization baseline')
        if not visual_candidate and any(k in request for k in ('kinematic_visual','action_normalization')):
            raise ValueError('visual geometry recipe fields require V0.3')
        candidate = identity['model_version']=='V_0_1'
        lookahead_candidate = identity['model_version']=='V_0_4'
        fk_candidate = identity['model_version'] in ('V_0_2','V_0_4')
        if not lookahead_candidate and 'velocity_lookahead' in request:
            raise ValueError('velocity lookahead requires independent V0.4 identity')
        from benchmarks.b1k2026.version_registry import VERSION_SPECS
        if identity['model_version'] not in VERSION_SPECS or type(request.get('engineering_only')) is not bool:
            raise ValueError('explicit registered B1K-2026 training category required')
        if 'paired_baseline' in request and not (paired or quantile_baseline):
            raise ValueError('unknown explicitly approved paired baseline recipe')
        if candidate and 'paired_baseline' in request:
            raise ValueError('paired baseline marker belongs only to V0.0')
        if not fk_candidate and 'whole_body_fk' in request:
            raise ValueError('FK loss requires independent V0.2 identity')
        if not candidate and (any(k in request for k in ('kinematic_geometry','geometry_acceptance','calibration_decision'))
                              or ('checkpoint_steps' in request and not paired and not fk_candidate and not quantile_baseline and not visual_candidate)):
            raise ValueError('geometry/save policy is restricted to distinct V0.1 identity')
        formal = request['engineering_only'] is False
        absolute_joint = 'action_representation' in request
        if absolute_joint:
            from .absolute_joint import validate_recipe
            if self.device_id != 'a100':
                raise ValueError('absolute joint screening requires A100')
            validate_recipe(dict(request,version=identity['model_version']), len(self._gpus(request)))
        self._validate_gpu_sharing(request)
        gpus = self._gpus(request)
        distributed = len(gpus) > 1
        stage_preflight_requested = (isinstance(request.get('stage_selection'), dict)
                                    and request['engineering_only'] is True and preflight is True)
        from benchmarks.b1k2026.version_registry import validate_registered_training
        specialized=validate_registered_training(identity['model_version'],request,self.device_id)
        if specialized:
            if candidate and (not self.device or self.device_id!='a100'):
                raise ValueError('V0.1 requires authorized A100 device')
            if not (candidate or fk_candidate or visual_candidate):
                raise ValueError('registered method requires explicit worker and publication support')
        elif quantile_baseline:
            from .quantile_baseline import validate_recipe
            validate_recipe(dict(request,version=identity['model_version']), device=self.device_id)
        elif distributed or formal or stage_preflight_requested:
            if (not self.device or self.device_id != 'a100' or len(gpus) not in (1,2,4) or len(set(gpus)) != len(gpus)
                    or any(type(g) is not int or g < 0 for g in gpus)):
                raise ValueError('N1.7 training requires one, two or four distinct configured A100 GPUs')
            if len(gpus) == 1:
                from benchmarks.b1k2026.training.config import validate_single_gpu
                validate_single_gpu(request, stage_preflight=stage_preflight_requested)
            elif len(gpus) == 2:
                from benchmarks.b1k2026.training.config import validate_two_gpu
                validate_two_gpu(request, stage_preflight=stage_preflight_requested)
            else:
                from benchmarks.b1k2026.training.config import validate_four_gpu
                validate_four_gpu(request, stage_preflight=stage_preflight_requested)
        if preflight and (formal or not request['run_id'].endswith(tuple(f'__preflight{i:03d}' for i in range(1,1000)))):
            raise ValueError('engineering preflight requires an explicit preflight identity')
        if request.get('benchmark', 'b1k2026') != 'b1k2026':
            raise ValueError('V0_0 belongs exclusively to benchmark b1k2026')
        request = dict(request, version=identity['model_version'], benchmark='b1k2026')
        if request.get('initiator') not in ('agent', 'user') or not isinstance(request.get('notes'), str) or not request['notes'].strip():
            raise ValueError('explicit initiator and concise version notes required')
        if not 1 <= len(request['notes']) <= 200:
            raise ValueError('notes length must be 1–200')
        experiment = version_artifact_root(self.device.get('identity_root', self.root),request['run_id'])
        if not experiment.is_dir() or not (experiment / 'task.md').is_file():
            raise ValueError('B1K-2026 benchmark task/plan must exist before training')
        artifact_number = (identity['train_number'] if identity.get('benchmark') == 'b1k2026'
                           else request.get('formal_training_number') if formal else None)
        if identity.get('benchmark') == 'b1k2026':
            if candidate or fk_candidate or quantile_baseline or visual_candidate:
                parent=run_directory(self.experiment_root,request['run_id'])
                reserved=parent if not identity.get('preflight_id') else parent.parent
                attached_performance = (performance and quantile_baseline and identity.get('preflight_id')
                    and (reserved/'job.json').is_file() and json.loads((reserved/'job.json').read_text()).get('run_id') == 'b1k2026__v0__v00__train011')
                if (parent/'job.json').exists() or (((reserved/'job.json').exists() and not attached_performance)
                        or (not reserved.exists() and identity['train_number']!=allocate_train_number(
                        version_artifact_root(self.experiment_root,request['run_id']),
                        identity_root=self.device.get('identity_root', self.experiment_root),
                        pending_request=request, device=self.device_id))):
                    raise ValueError('use next unique Workbench V0.1 training identity')
            else:
                validate_training_slot(self.experiment_root / 'Output/B1k2026/v0/v00', request['run_id'],
                                       engineering=not formal, accept_preflight=request.get('accept_preflight'),
                                       identity_root=self.device.get('identity_root', self.experiment_root))
        job = run_directory(self.experiment_root, request['run_id'], training_number=artifact_number)
        try:
            find_run_directory(self.experiment_root, self.training, request['run_id'])
        except FileNotFoundError:
            pass
        else:
            raise ValueError('run identity already exists in a legacy or benchmark artifact path')
        if (job / 'job.json').exists():
            raise ValueError('run already exists; resume the original job')
        ft = request.get('finetune')
        if not isinstance(ft, dict) or set(ft) != FINETUNE_REQUIRED:
            raise ValueError('all native finetune fields must be explicit: ' + ','.join(sorted(FINETUNE_REQUIRED)))
        for key in ('tune_llm','tune_visual','tune_projector','tune_diffusion_model'):
            if type(ft[key]) is not bool:
                raise ValueError('explicit boolean required: ' + key)
        for key in ('global_batch_size','gradient_accumulation_steps','max_steps','save_steps','shard_size','num_shards_per_epoch'):
            if type(ft[key]) is not int or ft[key] < 1:
                raise ValueError('positive integer required: ' + key)
        budget = request.get('stop_after_steps', ft['max_steps'])
        if (type(budget) is not int or not 0 < budget <= ft['max_steps'] or
                (not formal and budget > (120 if performance else 100)) or ft['save_steps'] > ft['max_steps']):
            raise ValueError('engineering budget is at most 100 optimizer steps; save within budget')
        if ft['dataloader_num_workers'] != 0:
            raise ValueError('strict cursor currently requires dataloader_num_workers=0')
        import math
        for key in ('learning_rate','weight_decay','warmup_ratio','state_dropout_prob','episode_sampling_rate'):
            if type(ft[key]) not in (int,float) or not math.isfinite(ft[key]):
                raise ValueError('finite numeric value required: ' + key)
        if not (ft['learning_rate'] > 0 and ft['weight_decay'] >= 0 and 0 <= ft['warmup_ratio'] < 1
                and 0 <= ft['state_dropout_prob'] <= 1 and 0 < ft['episode_sampling_rate'] <= 1):
            raise ValueError('native optimizer/data sampling values out of range')
        for key in ('seed','minimum_free_mib'):
            if type(request.get(key)) is not int or request[key] < 0:
                raise ValueError('explicit nonnegative integer required: ' + key)
        if type(request.get('gradient_checkpointing')) is not bool:
            raise ValueError('explicit gradient_checkpointing required')
        if request.get('pause_after_steps') is not None and (type(request['pause_after_steps']) is not int
                or not 0 < request['pause_after_steps'] < budget):
            raise ValueError('pause_after_steps must be inside the engineering budget')
        if not enqueue:
            self._check_gpu_reservations(request)
        selected = ([g for g in gpu_info() if g['index'] in gpus] if enqueue else self._capacity(request))
        if len(selected) != len(gpus) or any(g['total_mb'] < request['minimum_free_mib'] for g in selected):
            raise ValueError('selected GPU inventory cannot satisfy the queued training')
        gpu = selected[0]
        source = inspect_upstream(self.upstream)
        base = Path(request['base_checkpoint']).resolve(strict=True)
        if fk_candidate:
            from .v02_fk_submission import verify_parent
            verify_parent(request, verify_weights=True)
        else:
            if base != Path(self.device.get('base_checkpoint','/nvme3/models/GR00T-N1.7-3B')).resolve():
                raise ValueError('V1.2 engineering training must start from the verified generic N1.7-3B')
            inspect_checkpoint(base, role='generic')
            if checkpoint_digest(base) != request['base_sha256']:
                raise ValueError('generic base checkpoint hash mismatch')
        manifest_path = Path(request['data_manifest']).resolve(strict=True)
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('benchmark') != 'b1k2026' or manifest.get('schema') != 'native-v3-split-v1':
            raise ValueError('native v3 training split manifest required')
        if manifest['upstream_revision'] != source['revision']:
            raise ValueError('data preparation source revision mismatch')
        if not manifest['views']['train']['tasks'] or not set(manifest['views']['train']['tasks']) <= {0,40}:
            raise ValueError('only scoped Task0/40 engineering data supported')
        if (distributed or formal or visual_candidate) and (manifest['views']['train']['tasks'] != [40] or
                len(manifest['views']['train']['episodes']) != 180 or len(manifest['views']['validation']['episodes']) != 20):
            raise ValueError('distributed recipe is restricted to Task40 180/20')
        subprocess.check_call([str(self.python), '-c',
            'import sys;from benchmarks.b1k2026.data.manifest import verify_manifest;verify_manifest(sys.argv[1])',
            str(manifest_path)], env={**os.environ,'PYTHONPATH':os.pathsep.join(
                (str(self.root), str(self.root / 'src')))}, timeout=120)
        if absolute_joint:
            from .absolute_joint import DATA_SHA
            if digest(manifest_path) != DATA_SHA:
                raise ValueError('absolute-joint screen must retain original Train009 manifest')
        stage_binding = None
        if candidate:
            from .geometry_submission import read_verified
            original=read_verified(request['geometry_acceptance']['train_job'])
            stage_binding=original['stage_binding']
        elif 'stage_selection' in request:
            from benchmarks.b1k2026.training.stage_submission import normalize_training_stage_request
            try:
                request = normalize_training_stage_request(self.experiment_root, request, manifest, device=self.device_id)
            except ValueError:
                # This separate engineering route cannot consume an old full
                # task acceptance. It requires a target-device data receipt,
                # explicit bounded pause/resume, and its own frozen source map.
                from benchmarks.b1k2026.training.stage_submission import prepare_stage_preflight
                stage_binding = prepare_stage_preflight(self.experiment_root, request, manifest,
                    digest(manifest_path), device=self.device_id, formal=formal)
        if stage_preflight_requested and stage_binding is None and distributed:
            # Explicit all-stages normalizes to the old native request, whose
            # existing 50-step-pause preflight contract must remain unchanged.
            if len(gpus) == 2:
                validate_two_gpu(request)
            else:
                validate_four_gpu(request)
        recipe_hash = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        plan = dict(version=identity['model_version'], display_version=('V0_4' if lookahead_candidate else 'V0_3' if visual_candidate else 'V0_2' if fk_candidate else 'V0_1' if candidate else B1K2026_DISPLAY_VERSION),
            method_family=B1K2026_FAMILY, benchmark='b1k2026', run_id=request['run_id'],
            test_id=identity.get('test_id'), experiment_id=identity.get('experiment_id'),
            artifact_path=job.relative_to(self.experiment_root).as_posix(), request=request,
            output=str(job), adapter_root=str(self.root), python=str(self.python), upstream=str(self.upstream), source_revision=source['revision'],
            gpu=gpu, gpus=selected, data_manifest_sha256=digest(manifest_path), recipe_sha256=recipe_hash,
            tasks=manifest['views']['train']['tasks'], optimizer_steps=ft['max_steps'],
            adapter_source_sha256={name:digest(self.root / name) for name in ADAPTER_FILES},
            batch=dict(world_size=len(gpus), microbatch=ft['global_batch_size']//len(gpus), accumulation=ft['gradient_accumulation_steps'],
                       effective=ft['global_batch_size'] * ft['gradient_accumulation_steps']),
            training_verified=False, formal_training=formal, stop_control='optimizer-step-v1',
            formal_training_number=request.get('formal_training_number') if formal else None)
        if absolute_joint:
            from .absolute_joint import SOURCE, MODE
            plan['adapter_source_sha256'][SOURCE] = digest(self.root/SOURCE)
            plan['action_representation'] = MODE
        if stage_binding is not None:
            from benchmarks.b1k2026.training.stage_submission import STAGE_SOURCE_FILES, STAGE_TRAINING_PROTOCOL
            plan.update(training_protocol=STAGE_TRAINING_PROTOCOL, stage_binding=stage_binding)
            plan['adapter_source_sha256'].update({name:digest(self.root / name) for name in STAGE_SOURCE_FILES})
        if visual_candidate:
            from .v03_visual_submission import SOURCE_FILES, verify_plan
            plan['adapter_source_sha256'].update({name:digest(self.root/name) for name in SOURCE_FILES})
            plan['kinematic_visual'] = verify_plan(plan)
        if candidate:
            from .geometry_submission import SOURCE_FILES,bind_geometry
            plan['adapter_source_sha256'].update({name:digest(self.root/name) for name in SOURCE_FILES})
            bind_geometry(plan)
        if fk_candidate:
            from .v02_fk_submission import SOURCE_FILES, verify_data, initialization
            verify_data(plan)
            plan['adapter_source_sha256'].update({name:digest(self.root/name) for name in SOURCE_FILES})
            plan['weight_initialization'] = initialization(request)
        if lookahead_candidate:
            from .v04_lookahead_submission import SOURCE_FILES, verify_plan
            plan['adapter_source_sha256'].update({name:digest(self.root/name) for name in SOURCE_FILES})
            plan['velocity_lookahead'] = verify_plan(plan)
        if paired:
            from .paired_baseline import SOURCE, verify_reference
            plan['adapter_source_sha256'][SOURCE] = digest(self.root/SOURCE)
            plan['paired_baseline'] = verify_reference(plan)
        if quantile_baseline:
            from .quantile_baseline import SOURCE, ADAPTER, verify_plan
            plan['adapter_source_sha256'].update({name:digest(self.root/name) for name in (SOURCE,ADAPTER)})
            if not symmetric_enabled:
                plan['action_normalization'] = verify_plan(plan, self.device_id)
            else:
                verify_plan(plan, self.device_id)
            from .quantile_baseline import QNEXT_RECIPE
            if request.get('paired_baseline') == QNEXT_RECIPE:
                name='benchmarks/b1k2026/data/realized_a100.py'
                plan['adapter_source_sha256'][name]=digest(self.root/name)
        if symmetric_enabled or flow_schedule is not None:
            from .default_off_baselines import symmetric_receipt
            name='benchmarks/b1k2026/training/default_off_baselines.py'
            plan['adapter_source_sha256'][name]=digest(self.root/name)
            if symmetric_enabled:
                from .quantile_baseline import reference_statistics
                reference_path=Path(request['data_manifest']).resolve().parent/'train/meta/relative_stats.json'
                plan['symmetric_zero_quantile']=symmetric_receipt(
                    reference_path,reference_statistics(request))
            if flow_schedule is not None:
                plan['flow_time_schedule']=flow_schedule
        if formal and not candidate and not fk_candidate and not quantile_baseline and not visual_candidate:
            if stage_binding is not None:
                from benchmarks.b1k2026.training.stage_acceptance import collect_stage_acceptance
                prior, _ = self._job({'run':request.get('accept_preflight')})
                plan['stage_acceptance'] = collect_stage_acceptance(plan, prior)
            from benchmarks.b1k2026.training.acceptance import accepted_preflight
            try:
                accepted_preflight(plan, self.training)
            except (ValueError, FileNotFoundError):
                # Only a submitted, exact matching preflight may defer acceptance.
                # Activation still performs the complete checkpoint/resume gate.
                if not enqueue:
                    raise
                _, pending = self._job({'run':request.get('accept_preflight')})
                from benchmarks.b1k2026.training.config import fingerprint
                pending_state = next(r for r in self.snapshot()['jobs'] if r['run'] == pending['run_id'])
                if (pending.get('formal_training') or fingerprint(pending) != fingerprint(plan)
                        or pending_state['state'] not in ('queued','waiting_for_gpus','starting','running','paused')
                        or not pending['request'].get('auto_resume_preflight')):
                    raise ValueError('queued formal training requires a matching submitted automatic preflight')
                plan['preflight_pending'] = True
            supersedes = request.get('supersedes_run')
            prior_formal = [r for r in self.snapshot()['jobs'] if r.get('category') == 'formal_training']
            if artifact_number == 1:
                if supersedes != 'v0_0__test04__exp01__run002':
                    raise ValueError('new first formal run must explicitly acknowledge the discarded pre-reset run002 identity')
                for old in prior_formal:
                    if (old['run'] != supersedes or old['state'] != 'paused' or old.get('worker_alive')):
                        raise ValueError('only the explicitly superseded, exited paused run002 may remain as a formal attempt')
            else:
                # An independent control may explicitly reference a completed
                # baseline; ordinal numbering is not a scientific dependency.
                references = request.get('depends_on') or [run_id(artifact_number - 1)]
                if not any(old['run'] in references and
                           ((old['state'] == 'complete' and not old.get('worker_alive')) or
                            (enqueue and old['state'] in ('queued','waiting_for_gpus','starting','running')))
                           for old in prior_formal):
                    raise ValueError('independent control requires an explicit formal baseline or preceding formal baseline to be complete')
        return plan

    def _spawn(self, job, plan, resume_checkpoint=None):
        if plan.get('version')=='V_0_1':
            from .geometry_submission import verify_geometry
            verify_geometry(plan,starting=True)
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=','.join(map(str,self._gpus(plan['request']))), PYTHONPATH=str(self.root / 'src') + os.pathsep + str(self.upstream),
                   PYTHONNOUSERSITE='1', HF_HUB_CACHE='/nvme3/models/.hf-cache/hub',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', GROOT_HF_LOCAL_FIRST='1',
                   GROOT_PATCH_MISTRAL='1', WANDB_MODE='disabled')
        if self.device:
            env.update(self.device.get('environment', {}))
        worker_path = 'benchmarks/b1k2026/training/worker.py'
        if plan.get('stage_binding') is not None or 'stage_selection' in plan['request']:
            from benchmarks.b1k2026.training.stage_submission import validate_stage_training_plan
            validate_stage_training_plan(plan, json.loads(Path(plan['request']['data_manifest']).read_text()))
            worker_path = 'benchmarks/b1k2026/training/stage_worker.py'
        argv = [str(self.python), '-u', str(self.root / worker_path), '--job', str(job)]
        if len(self._gpus(plan['request'])) > 1:
            argv = [str(self.python), '-m', 'torch.distributed.run', '--standalone', f"--nproc_per_node={len(self._gpus(plan['request']))}",
                    *argv[2:]]
        if resume_checkpoint:
            argv += ['--resume-checkpoint', str(resume_checkpoint)]
        atomic(job / 'status.json', dict(state='starting', step=0 if not resume_checkpoint else
            json.loads((resume_checkpoint / 'trainer_state.json').read_text())['global_step']))
        with (job / 'train.log').open('ab') as log:
            process = subprocess.Popen(argv, cwd=self.root, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.processes[job_id(plan)] = process
        atomic(job / 'worker.json', dict(pid=process.pid, process_start=process_token(process.pid)))
        return dict(job_id=job_id(plan), run_id=plan['run_id'], pid=process.pid, state='starting', output=str(job), notes=plan['request']['notes'])

    def start(self, request):
        with self.lock, self._dispatch_lock():
            plan = self.prepare(request)
            if plan['version']=='V_0_1':
                from .geometry_submission import verify_geometry
                verify_geometry(plan,starting=True)
            job = Path(plan['output'])
            job.mkdir(parents=True, exist_ok=True)
            manifest_path = Path(request['data_manifest']).resolve(strict=True)
            manifest = json.loads(manifest_path.read_text())
            data_manifest = job / 'data_manifest.json'
            if data_manifest.exists() or (job / 'run.json').exists():
                raise ValueError('canonical run metadata already exists; refusing to overwrite it')
            atomic(job / 'job.json', plan)
            atomic(data_manifest, manifest)
            atomic(job / 'run.json', dict(
                schema='b1k2026-run-v1', benchmark='b1k2026',
                run_id=plan['run_id'], version=plan['version'],
                method_family=plan['method_family'], tasks=plan['tasks'],
                workbench_job_id=plan['run_id'], output=str(job),
                source_revision=plan['source_revision'],
                config_sha256=plan['recipe_sha256'],
                data_manifest='data_manifest.json',
                data_manifest_sha256=plan['data_manifest_sha256'],
                data_manifest_source=str(manifest_path),
                formal_training=plan['formal_training'],
                formal_training_number=plan.get('formal_training_number'),
                notes=request['notes']))
            if request.get('enqueue'):
                return self._launch_queue(job, plan, action='start')
            result = self._spawn(job, plan)
            if plan.get('formal_training'):
                self._launch_queue(job, plan, action='watch')
            return result

    def snapshot(self, *, include_hidden=False):
        from benchmarks.b1k2026.training.experiment_lineage import recorded_lineage
        from benchmarks.b1k2026.training_scope import plan_scope
        jobs = []
        markers = list(self.training.glob('*/job.json'))
        for version in ('v00','v01','v02','v03','v04'):
            new_root = self.experiment_root / 'Output/B1k2026/v0' / version
            if new_root.is_dir():
                markers.extend(new_root.glob('train*/job.json'))
                markers.extend(new_root.glob('train*/preflight*/job.json'))
                markers.extend(new_root.glob('train*/continuations/append*/job.json'))
                markers.extend(new_root.glob('train*/continuations/correction*/job.json'))
        for marker in sorted(set(markers)):
            if not include_hidden and (marker.parent / '.workbench-hidden.json').is_file():
                continue
            plan = json.loads(marker.read_text())
            state = json.loads((marker.parent / 'status.json').read_text()) if (marker.parent / 'status.json').exists() else dict(state='failed', error='missing worker state')
            process = self.processes.get(job_id(plan))
            worker = json.loads((marker.parent / 'worker.json').read_text()) if (marker.parent / 'worker.json').exists() else state
            checkpoint_index = json.loads((marker.parent / 'checkpoint_index.json').read_text()) if (marker.parent / 'checkpoint_index.json').is_file() else {}
            published_checkpoint = checkpoint_index.get('checkpoint')
            live = (process.poll() is None if process is not None else
                    bool(worker.get('process_start')) and process_token(worker.get('pid')) == worker['process_start'])
            if not live and state['state'] in ('starting','running'):
                state = dict(state, state='failed', error='worker exited before final state')
            state_for_row = dict(state)
            state_for_row.pop('checkpoint', None)
            pause_target = (json.loads((marker.parent/'pause.request').read_text()).get('stop_after_step')
                            if (marker.parent/'pause.request').is_file() else None)
            budget = execution_budget(plan, pause_target)
            projection = project_run_identity(parse_run_id(plan['run_id']))
            jobs.append(dict(id=job_id(plan), run=job_id(plan), training_run_id=plan['run_id'], benchmark='b1k2026',
                **projection,
                version=plan.get('version'), display_version=plan.get('display_version'),
                method_family=plan.get('method_family'), arm='baseline',
                tasks=plan.get('tasks'),**budget,training_scope=plan_scope(plan),
                initiator=plan['request'].get('initiator'),
                parameter_summary=dict(learning_rate=(plan['request'].get('finetune') or {}).get('learning_rate'),
                    global_decisions=plan.get('batch',{}).get('effective'),
                    checkpoint=plan['request'].get('base_checkpoint')),
                output=str(marker.parent), gpu_index=plan['request'].get('gpu_index'), gpus=self._gpus(plan['request']), notes=plan['request']['notes'],
                validation_revision=hashlib.sha256(json.dumps(sorted((p.name,p.stat().st_mtime_ns)
                    for p in (marker.parent/'validation').glob('*.json'))).encode()).hexdigest(),
                worker_alive=live, category=('additive_training' if plan.get('continuation') and not in_place(plan) else
                    'formal_training' if plan.get('formal_training') else 'engineering_test'),
                formal_training_number=plan.get('formal_training_number') if plan.get('formal_training') else None,
                experiment_continuation=None if in_place(plan) else recorded_lineage(plan, marker.parent),
                additional_training_step=plan.get('continuation', {}).get('parent_step') if in_place(plan) else None,
                can_stop=live and state['state'] in ('running','starting'),
                can_cancel=state['state'] in ('queued','waiting_for_gpus'),
                queue=None if plan.get('continuation') else self._queue_state(plan['run_id']),
                stop_step_editable=plan.get('stop_control')=='optimizer-step-v1',
                stop_boundary='checkpoint' if plan.get('stop_control')=='optimizer-step-v1' else 'optimizer',
                stop_after_step=pause_target,
                can_delete_files=True, can_delete_checkpoint=True,delete_requires_preview=True,
                checkpoint_interval=plan['request'].get('finetune',{}).get('save_steps'),
                checkpoint_steps=plan['request'].get('checkpoint_steps'),
                can_delete=not live and state['state'] in ('complete','failed','paused','cancelled'), **state_for_row,
                checkpoint=published_checkpoint or state.get('checkpoint')))
        return dict(jobs=jobs)

    def _job(self, request):
        run = request.get('run', request.get('run_id'))
        base_run, phase = split_job_id(run)
        version=parse_run_id(base_run)['model_version_id'] if str(base_run).startswith('b1k2026__') else B1K2026_VERSION
        validate_run_identity(base_run, version, preflight='__preflight' in str(base_run))
        root = find_run_directory(self.experiment_root, self.training, base_run)
        if phase:
            root = root/'continuations'/phase
        plan = json.loads((root / 'job.json').read_text())
        if job_id(plan) != run:
            raise ValueError('training identity mismatch')
        return root, plan

    def _queue_state(self, run):
        path = self.queue_root / 'queues' / run / 'status.json'
        if not path.is_file():
            return None
        state = json.loads(path.read_text())
        process = path.parent / 'process.json'
        record = json.loads(process.read_text()) if process.is_file() else {}
        alive = bool(record.get('process_start')) and process_token(record.get('pid')) == record['process_start']
        return dict(state, affected_runs=[run], supervisor_alive=alive)

    def _launch_queue(self, job, plan, *, action, resume_request=None):
        directory = self.queue_root / 'queues' / plan['run_id']
        directory.mkdir(parents=True, exist_ok=True)
        old = self._queue_state(plan['run_id']) or {}
        process_file = directory / 'process.json'
        if process_file.is_file():
            process = json.loads(process_file.read_text())
            if process.get('process_start') and process_token(process.get('pid')) == process['process_start']:
                raise ValueError('queue supervisor already active; query the existing job')
        config = dict(backend='b1k2026', source=str(self.root), device=self.device,
            run=plan['run_id'], action=action, resume_request=resume_request or {},
            gpus=self._gpus(plan['request']), output=str(job), arm='baseline')
        atomic(directory / 'config.json', config)
        atomic(directory / 'status.json', dict(status='training' if action == 'watch' else 'queued', created_at=datetime.datetime.now().isoformat(),
            previous_state=old, jobs=[dict(run=plan['run_id'],arm='baseline')]))
        state_path = job / 'status.json'
        previous = json.loads(state_path.read_text()) if state_path.exists() else dict(step=0)
        if action != 'watch':
            atomic(state_path, dict(previous, state='queued'))
        return self._spawn_queue_supervisor(directory, config, plan)

    def _spawn_queue_supervisor(self, directory, config, plan):
        # New control-plane code can manage an old frozen worker without
        # changing its adapter_root or checkpoint scientific fingerprint.
        control_root = Path(self.device.get('control_root', self.root))
        argv = [sys.executable, '-u', str(control_root / 'workbench/jobs/training_queue.py'),
                '--config', str(directory / 'config.json')]
        with (directory / 'supervisor.log').open('ab') as log:
            process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                cwd=control_root, start_new_session=True)
        atomic(directory / 'process.json', dict(pid=process.pid, process_start=process_token(process.pid), argv=argv))
        return dict(job_id=plan['run_id'], run_id=plan['run_id'], state='queued',
                    pid=process.pid, output=plan['output'], notes=plan['request']['notes'])

    def queue_tick(self, config):
        """One native lifecycle tick under the shared device queue lock."""
        job, plan = self._job({'run':config['run']})
        directory = self.queue_root / 'queues' / plan['run_id']
        queue = json.loads((directory / 'status.json').read_text())
        if queue['status'] == 'cancelled':
            return True
        rows = self.snapshot()['jobs']
        state = next(r for r in rows if r['run'] == plan['run_id'])
        if state['worker_alive']:
            atomic(directory / 'status.json', dict(queue, status='training', checked_at=time.time()))
            self._cleanup_accepted_preflight(job, plan, state)
            return False
        if state['state'] == 'paused' and queue.get('status') == 'training':
            if (plan['request'].get('auto_resume_preflight') is True
                    and state['step'] == plan['request'].get('pause_after_steps')
                    and not (job / 'pause.request').exists()):
                # Calls the same strict optimizer/scheduler/RNG/cursor checks.
                request = dict(run=plan['run_id'])
                self.resume(dict(request, preview=True))
                self.resume(request)
                return False
            atomic(directory / 'status.json', dict(queue, status='paused', checked_at=time.time()))
            return True
        if state['state'] in ('complete','failed','cancelled'):
            if state['state'] == 'complete':
                self._cleanup_accepted_preflight(job, plan, state)
            atomic(directory / 'status.json', dict(queue,
                status='completed' if state['state'] == 'complete' else state['state'], checked_at=time.time()))
            return True
        if state['state'] not in ('queued','waiting_for_gpus'):
            raise ValueError('queue lost its worker; inspect the persisted job before recovery')
        by_run = {r['run']:r for r in rows}
        dependencies = list(plan['request'].get('depends_on', []))
        if plan.get('formal_training'):
            from benchmarks.b1k2026.identity import parse_run_id
            number = parse_run_id(plan['run_id'])['train_number']
            # V0.4 verifies its exact FK reference via verify_plan below.
            # Its independent run ordinal is not a V0.0 baseline dependency.
            if number > 1 and not dependencies and plan.get('version') != 'V_0_4':
                dependencies.append(run_id(number - 1))
            if plan.get('preflight_pending'):
                preflight = plan['request']['accept_preflight']
                if preflight not in by_run:
                    # Protected cleanup keeps a full acceptance receipt. A
                    # missing temporary row alone must never bypass the gate.
                    from benchmarks.b1k2026.training.acceptance import accepted_preflight
                    accepted_preflight(plan, self.training)
                else:
                    dependencies.append(preflight)
        waiting = []
        for run in dict.fromkeys(dependencies):
            row = by_run.get(run)
            if row is None:
                raise ValueError('queued dependency missing: ' + run)
            if row['state'] in ('failed','cancelled'):
                raise ValueError('queued dependency failed/cancelled: ' + run)
            if row['state'] != 'complete' or row.get('worker_alive'):
                waiting.append(run)
        selected = set(self._gpus(plan['request']))
        waiting += [r['run'] for r in rows if r['run'] != plan['run_id'] and
            selected.intersection(r.get('gpus', [])) and r.get('worker_alive')]
        # The same FIFO records/lock are shared with the historical queue.
        for marker in (self.queue_root / 'queues').glob('*/status.json'):
            if marker.parent == directory:
                continue
            other = json.loads(marker.read_text())
            if other.get('status') not in ('training','submitted','queued','waiting_for_gpus','waiting_for_four_runs'):
                continue
            settings = json.loads((marker.parent / 'config.json').read_text())
            if not selected.intersection(settings.get('gpus', [])):
                continue
            earlier = (other.get('created_at',''),marker.parent.name) < (queue['created_at'],directory.name)
            if other.get('status') in ('training','submitted') or (
                    earlier and other.get('status') in ('queued','waiting_for_gpus','waiting_for_four_runs')):
                waiting.append(marker.parent.name)
        # Legacy direct launches also reserve their selected GPUs. Unknown
        # processes are never killed; free-memory checks cover coexistence.
        for marker in self.queue_root.glob('*/config/web_launch.json'):
            legacy = json.loads(marker.read_text())
            worker_path = marker.parent / 'web_process.json'
            if not worker_path.is_file():
                continue
            worker = json.loads(worker_path.read_text())
            status_path = marker.parents[1] / 'status.json'
            legacy_state = json.loads(status_path.read_text()) if status_path.is_file() else {}
            if (selected.intersection(legacy.get('gpus', [])) and worker.get('pid')
                    and legacy_state.get('status') not in ('completed','failed','cancelled')
                    and process_token(worker['pid']) is not None):
                waiting.append(marker.parents[1].name)
        try:
            self._capacity(plan['request'])
            capacity = True
        except ValueError:
            capacity = False
        if waiting or not capacity:
            name = 'queued' if waiting else 'waiting_for_gpus'
            atomic(directory / 'status.json', dict(queue, status=name,
                waiting_for_runs=sorted(set(waiting)), capacity_available=capacity, checked_at=time.time()))
            atomic(job / 'status.json', dict(state=name, step=state.get('step',0)))
            return False
        if config['action'] == 'resume':
            # Restore its terminal state only inside the locked dispatch, then
            # revalidate the exact checkpoint before spawning the frozen worker.
            attempts = (job / 'resume_attempts.jsonl').read_text().splitlines()
            previous = json.loads(attempts[-1])['previous_state']
            atomic(job / 'status.json', {k:v for k,v in previous.items() if k not in ('queue','resume')})
            self.resume(dict(config['resume_request'], enqueue=False))
        else:
            if plan.get('formal_training'):
                from benchmarks.b1k2026.training.v02_fk_submission import fresh_recipe, validate_recipe, verify_data, verify_parent
                if plan.get('version') == 'V_0_2' and fresh_recipe(plan['request']):
                    validate_recipe(plan['request'], device=self.device_id)
                    verify_data(plan)
                    verify_parent(plan['request'], verify_weights=True)
                elif plan.get('version') == 'V_0_4':
                    from .v04_lookahead_submission import verify_plan
                    if verify_plan(plan) != plan['velocity_lookahead']:
                        raise ValueError('V0.4 matched baseline/data binding changed')
                elif plan.get('version') == 'V_0_3':
                    from .v03_visual_submission import verify_plan
                    if verify_plan(plan) != plan['kinematic_visual']:
                        raise ValueError('V0.3 formal preflight binding changed')
                elif plan.get('action_normalization', {}).get('mode') == 'relative_quantile_v1':
                    from .quantile_baseline import verify_plan
                    if verify_plan(plan, self.device_id) != plan['action_normalization']:
                        raise ValueError('relative quantile recipe changed')
                else:
                    from benchmarks.b1k2026.training.acceptance import accepted_preflight
                    accepted_preflight(plan, self.training)
            # Validate frozen source and data immediately before actual launch.
            if any(not (self.root / name).is_file() or digest(self.root / name) != sha
                   for name,sha in plan['adapter_source_sha256'].items()):
                raise ValueError('queued frozen source changed')
            if digest(Path(plan['request']['data_manifest'])) != plan['data_manifest_sha256']:
                raise ValueError('queued data manifest changed')
            self._spawn(job, plan)
        atomic(directory / 'status.json', dict(queue, status='training', checked_at=time.time()))
        return False

    def _cleanup_accepted_preflight(self, job, plan, state):
        if plan.get('version') == 'V_0_3':
            return  # Keep real recovery evidence for formal V0.3 checks and inference acceptance.
        if (not plan.get('formal_training') or state.get('step',0) < 1
                or not plan['request'].get('cleanup_preflight', True)):
            return
        # Stage formal execution is bound to retained actual validation evidence.
        if plan.get('stage_binding') is not None:
            return
        marker = job / 'preflight_cleanup.json'
        if marker.is_file() and json.loads(marker.read_text()).get('state') == 'deleted':
            return
        run = plan['request'].get('accept_preflight')
        if not run:
            return
        try:
            self._job({'run':run})
        except FileNotFoundError:
            return  # Already archived/cleaned; never broaden the target.
        try:
            preflight = next(r for r in self.snapshot()['jobs'] if r['run'] == run)
            if preflight['state'] != 'complete' or preflight['worker_alive']:
                raise ValueError('preflight is still active or resumable; retained')
            request = dict(run=run, permanent=True)
            preview = self.delete(dict(request, preview=True))
            receipt = self.delete(dict(request, preview=False, confirm=True,
                expected_output=preview['expected_output'],expected_cleanup_digest=preview['expected_cleanup_digest']))
            atomic(marker, receipt)
        except (ValueError,OSError) as error:
            atomic(marker, dict(state='cleanup_pending',run=run,error=str(error),checked_at=time.time()))

    def cancel(self, request):
        with self.lock:
            job, plan = self._job(request)
            self.queue_root.mkdir(parents=True, exist_ok=True)
            with (self.queue_root / '.gpu_queue.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                state = next(r for r in self.snapshot()['jobs'] if r['run'] == plan['run_id'])
                if state['worker_alive'] or state['state'] not in ('queued','waiting_for_gpus'):
                    raise ValueError('only a waiting queue item can be cancelled; live workers must pause')
                directory = self.queue_root / 'queues' / plan['run_id']
                queue = json.loads((directory / 'status.json').read_text())
                atomic(directory / 'status.json', dict(queue, status='cancelled'))
                atomic(job / 'status.json', dict(state='cancelled',step=state.get('step',0)))
                return dict(run=plan['run_id'],state='cancelled',affected_runs=[plan['run_id']])

    def _absolute_phase_recovery_sources(self, plan, latest, steps, state):
        """Offer a published repair only before the failed phase made updates.
        Normal pauses and other training methods retain their pinned source.
        """
        from benchmarks.b1k2026.training.absolute_joint import selected, SOURCE
        phase = plan.get('continuation') or {}
        if (state.get('state') != 'failed' or state.get('worker_alive')
                or not selected(plan['request']) or not phase or not latest or not steps
                or latest['step'] != phase.get('parent_step') or max(steps) != latest['step']
                or latest['path'] != phase.get('parent_checkpoint')):
            return None
        control = Path(self.device.get('control_root', self.root)).resolve()
        try:
            manifest = json.loads((control / 'web_source_manifest.json').read_text())
            if control.name != manifest['digest'] or control.parent.name != 'b1k2026_snapshots':
                return None
            names = tuple(dict.fromkeys((*plan['adapter_source_sha256'], SOURCE)))
            current = {name: digest(control / name) for name in names}
            if any(manifest['files'].get(name) != sha for name, sha in current.items()):
                return None
            # The known continuation validator must actually be present in the
            # published snapshot. Never edit or unlock the previous snapshot.
            if ('def validate_continuation(' not in (control / SOURCE).read_text()
                    or 'validate_continuation(plan,' not in
                    (control / 'benchmarks/b1k2026/training/worker.py').read_text()):
                return None
            return current
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def detail(self, request):
        job, plan = self._job(request)
        state = next(row for row in self.snapshot()['jobs'] if row['run'] == job_id(plan))
        losses = {row['step']:row for row in map(json.loads, (job / 'loss.jsonl').read_text().splitlines())} if (job / 'loss.jsonl').is_file() else {}
        metrics = [dict(row, loss=losses.get(row['step'],{}).get('loss')) for row in
                   map(json.loads,(job / 'metrics.jsonl').read_text().splitlines())] if (job / 'metrics.jsonl').is_file() else []
        index = json.loads((job / 'checkpoint_index.json').read_text()) if (job / 'checkpoint_index.json').is_file() else None
        checkpoints = self._checkpoints(job, plan)
        latest = next((p for p in checkpoints if index and p['path'] == index.get('checkpoint')), None)
        resume = dict(available=False, reason='只从已退出的暂停作业及其最新完整断点严格恢复')
        if state['state'] in ('paused','failed','cancelled') and not state['worker_alive'] and latest:
            unchanged = all((self.root / name).is_file() and digest(self.root / name) == sha
                            for name, sha in plan.get('adapter_source_sha256', {}).items())
            steps = [r['step'] for r in metrics]
            recoverable_tail = state['state'] == 'failed' and steps and max(steps) > latest['step']
            repaired_sources = self._absolute_phase_recovery_sources(plan, latest, steps, state)
            if (unchanged or repaired_sources) and steps and (max(steps) == latest['step'] or recoverable_tail) and latest['step'] < plan['optimizer_steps']:
                resume = dict(available=True,step=latest['step'],checkpoint=latest['path'],
                    gpus=self._gpus(plan['request']),seed=plan['request'].get('seed'),
                    default_steps=plan['optimizer_steps'],min_steps=plan['optimizer_steps'],step_interval=1,
                    budget_editable=False,share_editable=False,validation_enabled=False,
                    enqueue_editable=not bool(plan.get('continuation')),default_enqueue=not bool(plan.get('continuation')),
                    unsaved_steps=max(steps)-latest['step'],
                    recovery_confirmation=(dict(expected_checkpoint=latest['path'],
                        expected_adapter_source_sha256=repaired_sources or plan.get('adapter_source_sha256', {}),
                        **({'discard_unsaved_steps':True} if recoverable_tail else {}),
                        reason='Recover failed run from its last complete optimizer-boundary checkpoint')
                        if state['state'] == 'failed' else {}))
                if repaired_sources and repaired_sources != plan.get('adapter_source_sha256'):
                    resume['source_revision_changed'] = True
                    resume['reason'] = '已发布修复版代码；保留原权重、优化器及采样状态恢复失败的追加阶段'
        from benchmarks.b1k2026.training.resume import schedule_end_resume_available
        if latest and metrics and schedule_end_resume_available(plan, state, latest['step'], metrics[-1]['step']):
            # Detail may be read from a frozen job snapshot. Advertise the
            # currently deployed, manifest-verified repair, never mutate it.
            control = Path(self.device.get('control_root', self.root)).resolve()
            try:
                current = {name:digest(control/name) for name in plan['adapter_source_sha256']}
                if control != self.root:
                    manifest = json.loads((control/'web_source_manifest.json').read_text())
                    if any(manifest['files'].get(name) != sha for name, sha in current.items()):
                        raise ValueError('current source manifest mismatch')
                resume = dict(available=True,step=latest['step'],checkpoint=latest['path'],
                    gpus=self._gpus(plan['request']),seed=plan['request'].get('seed'),
                    default_steps=plan['optimizer_steps'],min_steps=plan['optimizer_steps'],step_interval=1,
                    budget_editable=False,share_editable=False,validation_enabled=False,
                    enqueue_editable=False,default_enqueue=False,unsaved_steps=0,
                    continue_to_schedule_end=True,
                    reason='阶段训练已结束；保留原学习率周期、优化器和采样游标，续跑到原定总步数',
                    recovery_confirmation=dict(expected_checkpoint=latest['path'],
                        expected_adapter_source_sha256=current,
                        reason='Continue the original optimizer schedule after its planned early stop'))
            except (OSError,ValueError,KeyError,TypeError):
                resume = dict(available=False,reason='当前部署源码未能通过续训来源校验')
        state['resume'] = resume
        stage = plan.get('stage_binding') is not None or 'stage_selection' in plan['request']
        stage_accepted = not stage or bool(plan.get('stage_acceptance'))
        state['additional_training'] = dict(available=(stage_accepted and state['state']=='complete' and not state.get('worker_alive',False)
            and bool(plan.get('formal_training')) and latest is not None and latest['step']==plan['optimizer_steps']
            and not any((job/'continuations').glob('append*/job.json'))
            and not any((job/'continuations').glob('correction*/job.json'))),
            checkpoint=(latest or {}).get('path'), parent_step=(latest or {}).get('step'),
            default_additional_steps=9000 if plan['run_id'].endswith('train001') else None,
            learning_rate=None, scheduler=None,
            gpus=self._gpus(plan['request']),gpu_selection='phase-topology',world_sizes=[1,2,4],
            batch_editable=True,batch=plan.get('batch'),
            checkpoint_interval=plan['request'].get('finetune',{}).get('save_steps'),checkpoint_policies=['interval','steps'],
            reason=('追加阶段保留模型、Optimizer、RNG及采样游标；必须显式选择新阶段学习率与调度器'
                    if stage_accepted else '阶段训练缺少已通过的父训练验收凭证，不能追加'))
        queue = state.get('queue')
        if (queue and not queue['supervisor_alive'] and not state['worker_alive']
                and state['state'] in ('queued','waiting_for_gpus','cancelled')):
            state['resume'] = dict(available=True,queue_restart=True,step=state.get('step',0),
                checkpoint=(latest or {}).get('path','尚未开始 · 保留原初始化'),
                gpus=self._gpus(plan['request']),seed=plan['request'].get('seed'),
                default_steps=plan['optimizer_steps'],min_steps=plan['optimizer_steps'],step_interval=1,
                budget_editable=False,share_editable=False,validation_enabled=False,
                enqueue_editable=True,default_enqueue=True)
        # Mirror the existing predispatch-only resume path. A worker that
        # produced any training state still requires normal checkpoint recovery.
        if (plan.get('version') == 'V_0_4' and queue and queue.get('status') == 'failed'
                and state['state'] == 'failed' and not queue['supervisor_alive']
                and not state['worker_alive'] and not state.get('step', 0)
                and str(queue.get('error', '')).startswith("ValueError('queued dependency missing: b1k2026__v0__v00__")
                and not plan['request'].get('depends_on')
                and not any((job / f).exists() for f in
                            ('worker.json','metrics.jsonl','loss.jsonl','checkpoint_index.json'))
                and not any(job.glob('step*/checkpoint'))):
            current = {name: digest(self.root / name) for name in plan['adapter_source_sha256']}
            changed = {k for k in current if current[k] != plan['adapter_source_sha256'][k]}
            if changed <= {'benchmarks/b1k2026/training/workbench.py'}:
                state['resume'] = dict(available=True, queue_restart=True, step=0,
                    default_enqueue=True, unsaved_steps=0, default_steps=plan['optimizer_steps'],
                    recovery_confirmation=dict(expected_adapter_source_sha256=current))
        report = job / 'training_report.md'
        report_data = None
        if report.is_file():
            text = report.read_text()
            lines = dict(line.split(': ',1) for line in text.splitlines() if ': ' in line)
            report_data = dict(text=text,step=int(lines['Optimizer steps']) if lines.get('Optimizer steps','').isdigit() else None,
                               status=lines.get('State','unrecorded'))
        from benchmarks.b1k2026.training.metrics import traversal_epochs, sampling_progress
        from benchmarks.b1k2026.training.validation_workbench import records
        train_log = (job / 'train.log').read_text(errors='replace') if (job / 'train.log').is_file() else ''
        epoch_progress = traversal_epochs(metrics,train_log,len(self._gpus(plan['request'])),
            plan['request'].get('finetune',{}).get('num_shards_per_epoch'))
        validation = records(self,job_id(plan))
        sampling = (json.loads((job/'sampling_summary.json').read_text())
                    if (job/'sampling_summary.json').is_file() else None)
        # Curves need scalar measurements and compact group losses, not the
        # repeated parameter names/per-rank debugging evidence (~88 MB/6000
        # steps). Compute Epoch above from full cursors; keep the raw JSONL
        # unchanged and available through the existing evidence download.
        display_metrics = [{k:v for k,v in row.items()
                            if not isinstance(v,(dict,list)) or k in ('flow_loss','dataset_cursor')}
                           for row in metrics]
        return dict(job=state, configuration=plan, metrics=display_metrics, checkpoints=checkpoints,
            epoch_progress=epoch_progress,epochs=epoch_progress['epochs'],validation=validation['results'],
            validation_jobs=validation['jobs'],validation_log_tail=validation['log_tail'],
            grouped_offline_jobs=validation['grouped_jobs'],
            grouped_offline_results=validation['grouped_results'],
            validation_capabilities=dict(available=True,protocol=(
                'n17-stage-heldout-five-anchors-v1' if plan.get('stage_binding') is not None
                else 'n17-heldout-five-anchors-v1'),
                seed=42,episodes=20,anchors_per_episode=5,minimum_free_mib=20000),
            analysis_report=report_data,
            sampling=sampling_progress(metrics, sampling),
            log_tail=train_log[-16000:],
            checkpoint_index=index)

    def migration_preview(self, request):
        """Read-only inventory for a legacy continuation migration."""
        from benchmarks.b1k2026.training.migration import manager_preview
        return manager_preview(self, request)

    def migrate_continuation(self, request):
        """Move one completed legacy append tree into its parent Train."""
        from benchmarks.b1k2026.training.migration import manager_migrate
        with self.lock:
            return manager_migrate(self, request)

    def validation_preview(self, request):
        if request.get('mode') == 'grouped_failure_anchor':
            from benchmarks.b1k2026.grouped_offline_remote import prepare_a100
            return prepare_a100(self, dict(request, kind='n17_validation', benchmark='b1k2026', device='a100'))
        from benchmarks.b1k2026.training.validation_workbench import shared_manager
        return shared_manager(self).prepare(dict(request,kind='n17_validation'))

    def validation_start(self, request):
        if request.get('mode') == 'grouped_failure_anchor':
            from benchmarks.b1k2026.grouped_offline_remote import start_a100
            return start_a100(self, dict(request, kind='n17_validation', benchmark='b1k2026', device='a100'))
        from benchmarks.b1k2026.training.validation_workbench import shared_manager
        with self.lock, self._dispatch_lock():
            manager=shared_manager(self)
            plan=manager.prepare(dict(request,kind='n17_validation'))
            for row in manager.snapshot()['jobs']:
                if (row['kind']=='n17_validation' and row['config']['checkpoint']==plan['config']['checkpoint']
                        and row['status'] in ('starting','running','stopping')):
                    raise ValueError('该checkpoint已有固定验证作业，请查看现有进度')
            return manager.start(dict(request,kind='n17_validation'))

    def validation_stop(self, request):
        if request.get('mode') == 'grouped_failure_anchor':
            from benchmarks.b1k2026.grouped_offline_remote import stop_a100
            return stop_a100(self, request)
        from benchmarks.b1k2026.training.validation_workbench import shared_manager, records
        job,plan=self._job(request)
        manager=shared_manager(self)
        if request.get('job_id') not in {r['id'] for r in records(self,job_id(plan))['jobs']}:
            raise ValueError('验证作业不属于当前训练')
        return manager.stop({'run':request['job_id']})

    def _checkpoints(self, job, plan):
        """Enumerate published full saves, not incomplete Trainer output or aliases."""
        from benchmarks.b1k2026.training_scope import checkpoint_scope
        rows = []
        for marker in job.glob('step*/checkpoint/b1k2026_training.json'):
            path = marker.parent
            identity = json.loads(marker.read_text())
            if (path.is_symlink() or path.parent.is_symlink() or identity.get('complete') is not True
                    or identity.get('run_id') != plan['run_id']):
                continue
            if plan.get('stage_binding') is not None and (
                    identity.get('training_protocol') != plan.get('training_protocol')
                    or identity.get('stage_binding_sha256') != plan['stage_binding']['binding_sha256']):
                continue
            rows.append(dict(path=str(path),step=identity['optimizer_step'],sha=identity.get('checkpoint_sha256'),
                             tasks=identity.get('tasks'),language_mode=identity.get('language_mode'),
                             training_scope=checkpoint_scope(path, identity)))
        return sorted(rows,key=lambda row:row['step'],reverse=True)

    def evidence(self, request):
        job, plan = self._job(request)
        stream = io.BytesIO()
        with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
            for name in ('job.json','run.json','data_manifest.json','status.json','effective_config.yaml','trainable_parameters.json',
                         'metrics.jsonl','loss.jsonl','checkpoint_index.json','training_report.md','resume_events.jsonl',
                         'runtime_environment.json','retry_events.jsonl','resume_attempts.jsonl','train.log',
                         'sampling_summary.json','continuation.json','additional_events.jsonl',
                         'parameter_modules.json','loss_windows_1000.json','training_curves.csv','flow_loss_curves.svg'):
                if (job / name).is_file():
                    archive.write(job / name,name)
            from benchmarks.b1k2026.training.validation_workbench import records
            archive.writestr('validation.json',json.dumps(records(self,job_id(plan)),ensure_ascii=False))
            for checkpoint in self._checkpoints(job,plan):
                for name in ('checkpoint_manifest.json','b1k2026_training.json'):
                    path=Path(checkpoint['path'])/name
                    if path.is_file():archive.write(path,path.relative_to(job))
            for path in (job/'validation').glob('*.json'):
                archive.write(path,path.relative_to(job))
            for path in sorted(job.glob('job-before-step*.json')):
                if path.is_file() and not path.is_symlink():
                    archive.write(path,path.name)
        return job_id(plan)+'-evidence.zip', stream.getvalue()

    def stop(self, request):
        with self.lock:
            job, plan = self._job(request)
            status=next(row for row in self.snapshot()['jobs'] if row['run'] == job_id(plan))
            if not status['worker_alive'] or status['state'] not in ('running','starting'):
                raise ValueError('only a live job can pause')
            step=status.get('step',0)
            scheduled=plan.get('stop_control')=='optimizer-step-v1'
            if not scheduled and request.get('step') is not None:
                raise ValueError('此历史冻结 worker 只支持下一优化步保存暂停')
            target=request.get('step')
            planned=execution_budget(plan)['planned_stop_steps']
            if scheduled and (request.get('next_checkpoint') is True or target is None):
                interval=plan['request']['finetune']['save_steps']
                target=min((step//interval+1)*interval,planned)
            if not scheduled:
                target=step+1
            if type(target) is not int or not step<target<=planned:
                raise ValueError('停止步数须为未来整数步且不超过原训练预算')
            atomic(job / 'pause.request', dict(requested_at=datetime.datetime.now().isoformat(),stop_after_step=target))
            return dict(run=job_id(plan), state='pause_requested',stop_after_step=target, notes=plan['request']['notes'])

    def resume(self, request):
        with self.lock, self._dispatch_lock():
            if request.get('mode') == 'additional':
                from benchmarks.b1k2026.training.continuation import prepare, start
                if request.get('preview') is True:
                    return dict(state='preview', configuration=prepare(self, request))
                return start(self, request)
            job, plan = self._job(request)
            if plan.get('stage_binding') is not None or 'stage_selection' in plan['request']:
                from benchmarks.b1k2026.training.stage_submission import validate_stage_training_plan
                validate_stage_training_plan(plan,
                    json.loads(Path(plan['request']['data_manifest']).read_text()))
            if plan.get('continuation') and request.get('enqueue'):
                raise ValueError('additive phase strict resume requires immediately available GPUs')
            status = next(row for row in self.snapshot()['jobs'] if row['run'] == job_id(plan))
            queue = status.get('queue')
            predispatch_failed = (status['state'] == 'failed' and queue
                and queue.get('status') == 'failed' and not status.get('step',0)
                and not any((job / name).exists() for name in
                            ('worker.json','metrics.jsonl','loss.jsonl','checkpoint_index.json'))
                and not any(job.glob('step*/checkpoint')))
            if predispatch_failed:
                if queue['supervisor_alive'] or status['worker_alive']:
                    raise ValueError('queue/worker already active; do not submit twice')
                if 'steps' in request and request['steps'] != plan['optimizer_steps']:
                    raise ValueError('queue recovery retains the approved total step budget')
                current = {name:digest(self.root / name) for name in plan['adapter_source_sha256']}
                if (request.get('expected_adapter_source_sha256') != current
                        or not isinstance(request.get('reason'),str) or not request['reason'].strip()):
                    raise ValueError('failed predispatch recovery requires explicit source hashes and reason')
                directory = self.queue_root / 'queues' / plan['run_id']
                config = json.loads((directory / 'config.json').read_text())
                if config['action'] != 'start':
                    raise ValueError('failed strict resume must retain its complete checkpoint')
                result = dict(state='preview',run=plan['run_id'],resume_step=0,
                    steps=plan['optimizer_steps'],enqueue=True,queue_recovery=True,
                    adapter_source_sha256=current,previous_error=status.get('error'))
                if request.get('preview') is True:
                    return result
                with (job / 'queue_recovery_events.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(previous_state=status,reason=request['reason'],
                        previous_adapter_source_sha256=plan['adapter_source_sha256'],
                        adapter_source_sha256=current,recorded_at=time.time()))+'\n')
                plan = dict(plan,adapter_root=str(self.root),adapter_source_sha256=current)
                atomic(job / 'job.json',plan)
                return dict(self._launch_queue(job,plan,action='start'),resume_step=0,steps=plan['optimizer_steps'])
            if status['state'] in ('queued','waiting_for_gpus','cancelled') and queue:
                if queue['supervisor_alive'] or status['worker_alive']:
                    raise ValueError('queue/worker already active; do not submit twice')
                if 'steps' in request and request['steps'] != plan['optimizer_steps']:
                    raise ValueError('queue recovery retains the approved total step budget')
                directory = self.queue_root / 'queues' / plan['run_id']
                config = json.loads((directory / 'config.json').read_text())
                result = dict(state='preview',run=plan['run_id'],resume_step=status.get('step',0),
                    steps=plan['optimizer_steps'],enqueue=True,queue_recovery=True)
                if request.get('preview') is True:
                    return result
                if status['state'] == 'cancelled':
                    atomic(directory/'status.json',dict(queue,status='queued',created_at=datetime.datetime.now().isoformat()))
                    atomic(job/'status.json',dict(state='queued',step=status.get('step',0)))
                return dict(self._spawn_queue_supervisor(directory,config,plan),
                    resume_step=status.get('step',0),steps=plan['optimizer_steps'])
            if request.get('retry_failed') is True:
                return self._retry_failed(job, plan, status, request)
            early_complete = status['state'] == 'complete' and not status['worker_alive']
            if (status['state'] not in ('paused','failed','cancelled') and not early_complete) or status['worker_alive']:
                raise ValueError('resume requires an exited worker and complete optimizer-boundary checkpoint')
            if 'steps' in request and request['steps'] != plan.get('optimizer_steps'):
                raise ValueError('strict resume retains the approved total step budget')
            checkpoint = Path(json.loads((job / 'checkpoint_index.json').read_text())['checkpoint']).resolve(strict=True)
            identity = inspect_training_checkpoint(checkpoint)
            if plan.get('stage_binding') is not None and (
                    identity.get('training_protocol') != plan['training_protocol']
                    or identity.get('stage_binding_sha256') != plan['stage_binding']['binding_sha256']):
                raise ValueError('resume checkpoint stage binding changed')
            steps = [json.loads(line)['step'] for line in (job / 'metrics.jsonl').read_text().splitlines()]
            from benchmarks.b1k2026.training.resume import schedule_end_resume_available, schedule_resume_record
            extend_schedule = early_complete and schedule_end_resume_available(
                plan, status, identity['optimizer_step'], max(steps) if steps else None)
            if early_complete and (not extend_schedule or request.get('enqueue')):
                raise ValueError('completed run has no remaining original schedule, or immediate resume is unavailable')
            if extend_schedule and request.get('expected_checkpoint') != str(checkpoint):
                raise ValueError('original-schedule continuation requires the exact completed checkpoint')
            unsaved = bool(steps and max(steps) > identity['optimizer_step'])
            discard = (status['state'] == 'failed' and request.get('discard_unsaved_steps') is True
                       and request.get('expected_checkpoint') == str(checkpoint))
            if not steps or max(steps) < identity['optimizer_step'] or (unsaved and not discard):
                raise ValueError('training updates beyond published checkpoint; retain failed job for review')
            if (identity['recipe_sha256'] != checkpoint_recipe(plan, checkpoint) or identity['run_id'] != plan['run_id']
                    or identity['data_manifest_sha256'] != plan['data_manifest_sha256']):
                raise ValueError('resume configuration changed')
            phase = plan.get('continuation') or {}
            if phase and str(checkpoint) == phase['parent_checkpoint'] and (
                    identity['optimizer_step'] != phase['parent_step'] or
                    identity['checkpoint_sha256'] != phase['parent_checkpoint_sha256'] or
                    identity['training_state_sha256'] != phase['training_state_sha256']):
                raise ValueError('additive parent checkpoint identity changed')
            hardware = request.get('hardware_resume')
            if hardware is not None:
                from benchmarks.b1k2026.training.resume import hardware_resume_options, apply_hardware_resume
                hardware = hardware_resume_options(plan, hardware)
                if (status['state'] != 'paused' and not extend_schedule) or unsaved or request.get('enqueue'):
                    raise ValueError('hardware resume requires an exact paused checkpoint and immediate GPU availability')
            source_names = (tuple(plan['adapter_source_sha256']) if hardware is not None or plan.get('stage_binding') is not None or
                            request.get('expected_adapter_source_sha256',plan['adapter_source_sha256']) ==
                            plan['adapter_source_sha256'] else ADAPTER_FILES)
            from benchmarks.b1k2026.training.absolute_joint import selected, SOURCE
            if selected(plan['request']):
                source_names = tuple(dict.fromkeys((*plan['adapter_source_sha256'], SOURCE)))
            current = {name:digest(self.root / name) if (self.root / name).is_file() else None
                       for name in source_names}
            changed = current != plan['adapter_source_sha256']
            if (changed or status['state'] == 'failed' or hardware is not None or extend_schedule) and not (hardware is not None and request.get('preview') is True):
                if (request.get('expected_adapter_source_sha256') != current
                        or request.get('expected_checkpoint') != str(checkpoint)
                        or not isinstance(request.get('reason'),str) or not request['reason'].strip()):
                    raise ValueError('engineering recovery requires explicit checkpoint, source hashes and reason')
            if 'enqueue' in request and type(request['enqueue']) is not bool:
                raise ValueError('enqueue must be boolean')
            if not request.get('enqueue'):
                self._capacity(plan['request'])
            if request.get('preview') is True:
                return dict(state='preview',run=job_id(plan),checkpoint=str(checkpoint),
                            optimizer_step=identity['optimizer_step'],notes=plan['request']['notes'],
                            adapter_source_sha256=current,engineering_revision=changed,
                            discarded_unsaved_steps=max(steps)-identity['optimizer_step'],
                            enqueue=bool(request.get('enqueue')),
                            **({'schedule_resume':schedule_resume_record(plan, identity['optimizer_step'])} if extend_schedule else {}),
                            **({'hardware_resume':hardware, 'batch':apply_hardware_resume(plan, hardware)['batch']} if hardware is not None else {}))
            if request.get('preview', False) is not False:
                raise ValueError('preview must be boolean')
            if unsaved:
                archive = job / ('unsaved-recovery-' + datetime.datetime.now().strftime('%Y%m%d%H%M%S%f'))
                archive.mkdir()
                for name in ('metrics.jsonl','loss.jsonl'):
                    path = job / name
                    if not path.is_file():
                        continue
                    lines = path.read_text().splitlines()
                    shutil.copy2(path, archive / name)
                    retained = [line for line in lines if json.loads(line).get('step',0) <= identity['optimizer_step']]
                    temporary = path.with_suffix('.pending')
                    temporary.write_text('\n'.join(retained)+'\n')
                    temporary.replace(path)
                atomic(archive / 'recovery.json',dict(previous_state=status,checkpoint=str(checkpoint),
                    discarded_unsaved_steps=max(steps)-identity['optimizer_step'],reason=request.get('reason')))
            with (job / 'resume_attempts.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(recorded_at=datetime.datetime.now().isoformat(),
                    previous_state=json.loads((job / 'status.json').read_text()),
                    checkpoint=str(checkpoint),optimizer_step=identity['optimizer_step'],
                    training_state_sha256=identity['training_state_sha256'],
                    reason=request.get('reason','strict checkpoint resume'),
                    previous_adapter_source_sha256=plan['adapter_source_sha256'],adapter_source_sha256=current))+'\n')
            if changed or hardware is not None or extend_schedule:
                if extend_schedule:
                    record = schedule_resume_record(plan, identity['optimizer_step'])
                    with (job/'schedule_resume_events.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(record, checkpoint=str(checkpoint),
                            checkpoint_sha256=identity['checkpoint_sha256'],
                            recipe_sha256=plan['recipe_sha256'], recorded_at=time.time()))+'\n')
                    plan = dict(plan, schedule_resume=record)
                if hardware is not None:
                    with (job / 'hardware_resume_events.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(step=identity['optimizer_step'], checkpoint=str(checkpoint),
                            before=plan.get('hardware_resume', plan['batch']), after=hardware,
                            recipe_sha256=plan['recipe_sha256'], recorded_at=time.time()))+'\n')
                    plan = apply_hardware_resume(plan, hardware)
                plan = dict(plan,adapter_root=str(self.root),adapter_source_sha256=current)
                atomic(job / 'job.json',plan)
            if (job / 'pause.request').exists():
                (job / 'pause.request').rename(job / f'pause-event-{datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")}.json')
            result = (self._launch_queue(job, plan, action='resume', resume_request={
                k:v for k,v in request.items() if k not in ('preview','enqueue')}) if request.get('enqueue')
                else self._spawn(job, plan, checkpoint))
            return dict(result,resume_step=identity['optimizer_step'],steps=plan.get('optimizer_steps'))

    def _retry_failed(self, job, plan, status, request):
        """Retry a failed initialization, preserving its run and original error.

        A run with any training evidence must use its full checkpoint instead.
        Engineering source changes are pinned in the preview and archived.
        """
        if status['state'] != 'failed' or status['worker_alive']:
            raise ValueError('initialization retry requires a failed, exited worker')
        phase = plan.get('continuation')
        initial_step = phase['parent_step'] if phase else 0
        # The worker's exception handler writes step=0 before its first callback,
        # even when Trainer has loaded an inherited phase checkpoint.
        if (status.get('step', 0) not in (0, initial_step) or any((job / name).exists() for name in
                ('metrics.jsonl', 'loss.jsonl', 'checkpoint_index.json'))
                or any((job / 'native').glob('checkpoint-*'))):
            raise ValueError('run has training state; use its complete checkpoint, not initialization retry')
        if phase:
            if request.get('expected_checkpoint') != phase['parent_checkpoint']:
                raise ValueError('phase initialization retry requires its exact original parent checkpoint')
            identity = inspect_training_checkpoint(Path(phase['parent_checkpoint']))
            if (identity['checkpoint_sha256'] != phase['parent_checkpoint_sha256']
                    or identity['optimizer_step'] != initial_step):
                raise ValueError('phase initialization parent checkpoint changed')
        if not isinstance(request.get('reason'), str) or not request['reason'].strip():
            raise ValueError('initialization retry requires an engineering reason')
        source_names = tuple(plan['adapter_source_sha256']) if plan.get('stage_binding') is not None else ADAPTER_FILES
        current = {name:digest(self.root / name) for name in source_names}
        if request.get('expected_adapter_source_sha256') != current:
            raise ValueError('retry adapter source differs from the previewed engineering revision')
        gpu = self._capacity(plan['request'])
        if request.get('preview') is True:
            return dict(state='preview', action='retry_failed', run=plan['run_id'],
                optimizer_step=initial_step, previous_error=status.get('error'), gpu=gpu,
                adapter_source_sha256=current, notes=plan['request']['notes'])
        if request.get('preview') is not False:
            raise ValueError('retry requires explicit boolean preview')
        record = job / 'retry_events.jsonl'
        attempt = len(record.read_text().splitlines()) + 2 if record.exists() else 2
        with record.open('a') as stream:
            stream.write(json.dumps(dict(attempt=attempt, reason=request['reason'],
                previous_state=status, previous_adapter_source_sha256=plan['adapter_source_sha256'],
                adapter_source_sha256=current, run_id=plan['run_id'],
                recipe_sha256=plan['recipe_sha256'], recorded_at=datetime.datetime.now().isoformat())) + '\n')
        plan = dict(plan, adapter_root=str(self.root), adapter_source_sha256=current)
        atomic(job / 'job.json', plan)
        parent = Path(plan['continuation']['parent_checkpoint']) if plan.get('continuation') else None
        return dict(self._spawn(job, plan, parent), attempt=attempt)

    def prepare_dataset(self, request):
        with self.lock:
            return self._prepare_dataset(request)

    def _prepare_dataset(self, request):
        allowed = {'source','destination','split','language_mode','preview'}
        if set(request) - allowed or not allowed <= request.keys():
            raise ValueError('explicit source/destination/split/language_mode/preview required')
        if request['language_mode'] not in ('native_tasks','task_description'):
            raise ValueError('explicit native_tasks or task_description language_mode required')
        destination = Path(request['destination']).resolve(strict=True)
        if not destination.is_relative_to(Path('/nvme3/datasets')) or any(destination.iterdir()):
            raise ValueError('allocate an empty /nvme3/datasets resource using the storage API')
        # Parse the physical metadata in the installed N1.7 Python, not the web interpreter.
        code = ('import json,sys;from benchmarks.b1k2026.data.manifest import validate_split;'
                'r=json.loads(sys.argv[1]);s=validate_split(r["source"],r["split"]);'
                'print(json.dumps({k:len(v) for k,v in s.items()}))')
        preview = subprocess.check_output([str(self.python), '-c', code, json.dumps(request)], text=True,
            env={**os.environ, 'PYTHONPATH': str(self.root / 'src')}, timeout=30)
        if request['preview'] is True:
            return dict(state='preview', episodes=json.loads(preview), destination=str(destination), language_mode=request['language_mode'])
        if request['preview'] is not False:
            raise ValueError('preview must be a boolean')
        work = self.root / 'outputs/shared/training_dashboard/b1k2026_datasets'
        work.mkdir(parents=True, exist_ok=True)
        name = hashlib.sha256(str(destination).encode()).hexdigest()[:20]
        status = work / (name + '.json')
        if status.exists() and json.loads(status.read_text())['state'] != 'failed':
            raise ValueError('dataset preparation already exists; query its status file')
        payload = dict(request, upstream=str(self.upstream))
        atomic(status, dict(state='starting', destination=str(destination)))
        with (work / (name + '.log')).open('ab') as log:
            process = subprocess.Popen([str(self.python), '-u', str(self.root / 'benchmarks/b1k2026/data/prepare.py'),
                '--request', json.dumps(payload), '--status', str(status)], stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        atomic(work / (name + '.worker.json'), dict(pid=process.pid, process_start=process_token(process.pid)))
        return dict(state='starting', pid=process.pid, status=str(status), log=str(work / (name + '.log')))

    def delete(self, request):
        """Archive evidence, then dispose only of an exact terminal B1K-2026 tree.

        Ordinary cleanup remains engineering-test-only. A user-authorized full
        B1K-2026 reset may additionally remove a terminal formal run, but only
        via permanent preview/confirm with an exact digest and audit receipt.
        """
        if request.get('delete_files') is True and 'permanent' not in request:
            # The shared confirmation explicitly authorizes this exact run's
            # output. Reuse the audited disposal path, not a second deleter.
            request=dict(request,permanent=True,reset_scope='b1k2026_training_output',user_authorized=True)
        with self.lock, self._dispatch_lock():
            job, plan = self._job(request)
            from benchmarks.b1k2026.training.validation_workbench import records
            if any(r['status'] in ('starting','running','stopping') for r in records(self,job_id(plan))['jobs']):
                raise ValueError('固定验证仍在使用该训练记录和权重，请先等待或停止验证')
            # Hidden history is still a physical run. Only explicit permanent
            # disposal may inspect and remove it; normal listings stay hidden.
            historical = request.get('permanent') is True and request.get('user_authorized') is True
            status = next(r for r in self.snapshot(include_hidden=historical)['jobs'] if r['run'] == job_id(plan))
            if (status.get('queue') or {}).get('supervisor_alive'):
                raise ValueError('queue supervisor remains active')
            if 'permanent' not in request and 'reset_scope' not in request:
                if status['worker_alive'] or status['state'] not in ('complete','failed','paused'):
                    raise ValueError('wait for the training worker to exit')
                if request.get('delete_files'):
                    raise ValueError('正式训练及其嵌套评估保留；请使用单个 checkpoint 的受保护回收入口')
                token = digest(job / 'job.json')
                preview = dict(state='preview',run=job_id(plan),expected_output=str(job),expected_cleanup_digest=token)
                if request.get('preview') is True:
                    return preview
                if request.get('confirm') is not True or request.get('expected_cleanup_digest') != token:
                    raise ValueError('请先预览并确认删除训练记录')
                atomic(job / '.workbench-hidden.json',dict(run=plan['run_id'],files_preserved=True,
                    recorded_at=datetime.datetime.now().isoformat()))
                return dict(state='deleted',run=job_id(plan),files_preserved=True)
            if any((job/'continuations').glob('append*/job.json')) or any((job/'continuations').glob('correction*/job.json')):
                raise ValueError('parent output is retained by an additive training phase')
            reset_scope = request.get('reset_scope') in ('b1k2026_all_outputs','b1k2026_training_output')
            authorized_reset = reset_scope and request.get('user_authorized') is True
            formal = bool(plan.get('formal_training') or plan.get('continuation'))
            if authorized_reset and plan.get('benchmark') != 'b1k2026':
                raise ValueError('authorized output reset is restricted to B1K-2026 jobs')
            if formal and (not authorized_reset or request.get('permanent') is not True):
                raise ValueError('formal B1K-2026 output reset requires explicit user authorization and permanent preview')
            if not formal and plan['request'].get('engineering_only') is not True:
                raise ValueError('this cleanup is restricted to explicit engineering tests')
            if status['worker_alive'] or status['state'] not in ('complete', 'failed', 'paused'):
                raise ValueError('wait for the engineering worker to exit')
            new_root = version_artifact_root(self.experiment_root,plan['run_id'])
            resolved_job = job.resolve()
            if job.is_symlink() or not (resolved_job.parent == self.training.resolve()
                    or resolved_job.is_relative_to(new_root)):
                raise ValueError('invalid dedicated test output')
            # Native linked evaluation records are included only by exact
            # training identity, never by a broad test/version folder glob.
            linked = []
            linked_markers = list((self.root / 'evaluation/b1k2026/V_0_0/self_trained').glob('*/job.json'))
            if new_root.is_dir():
                linked_markers.extend(new_root.glob('train*/step*/eval*/job.json'))
                linked_markers.extend(new_root.glob('train*/step*/eval/task*/eval*/job.json'))
                linked_markers.extend(new_root.glob('train*/preflight*/step*/eval*/job.json'))
                linked_markers.extend(new_root.glob('train*/preflight*/step*/eval/task*/eval*/job.json'))
                linked_markers.extend(new_root.glob('train*/continuations/append*/step*/eval/task*/eval*/job.json'))
                linked_markers.extend(new_root.glob('train*/continuations/correction*/step*/eval/task*/eval*/job.json'))
            for marker in linked_markers:
                evaluation = json.loads(marker.read_text())
                training = (evaluation.get('policy_identity') or {}).get('training_identity') or {}
                if training.get('run_id') != plan['run_id']:
                    continue
                if plan.get('continuation') and not in_place(plan) and not marker.resolve().is_relative_to(job.resolve()):
                    continue
                runner = json.loads((marker.parent / 'runner.json').read_text())
                if runner.get('state') not in ('complete','failed','stopped'):
                    raise ValueError('linked engineering evaluation is not terminal')
                linked.append(marker.parent)
            targets = [job, *(p for p in linked if not p.resolve().is_relative_to(job.resolve()))]
            for proc in Path('/proc').iterdir():
                if not proc.name.isdigit() or int(proc.name) == os.getpid():
                    continue
                try:
                    command = (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
                    if any(str(p) in command for p in targets):
                        raise ValueError('test output still referenced by active process ' + proc.name)
                    # A reader such as `git add training/` uses relative argv;
                    # its open file still identifies the exact protected tree.
                    for descriptor in (proc / 'fd').iterdir():
                        try:
                            opened = descriptor.resolve(strict=True)
                        except (FileNotFoundError, PermissionError, ProcessLookupError):
                            continue
                        if any(opened == p or p in opened.parents for p in targets):
                            raise ValueError('test output still open in active process ' + proc.name)
                except (FileNotFoundError, PermissionError, ProcessLookupError):
                    pass
            files = {}
            for p in targets:
                files[str(p)] = {f.name: digest(f) for f in p.iterdir()
                                if f.is_file() and not f.is_symlink() and f.suffix in ('.json','.jsonl','.md')}
            token = hashlib.sha256(json.dumps(dict(files=files, permanent=request.get('permanent') is True),sort_keys=True).encode()).hexdigest()
            preview = dict(state='preview', run=job_id(plan), engineering_only=not formal,
                           targets=[str(p) for p in targets], expected_output=str(job),
                           expected_cleanup_digest=token, recoverable=request.get('permanent') is not True,
                           formal_training= formal, benchmark='b1k2026',
                           reset_scope=request.get('reset_scope') if authorized_reset else None,
                           formal_training_count=0 if not formal else plan.get('formal_training_number', 1))
            if request.get('preview') is True:
                return preview
            if (request.get('confirm') is not True or request.get('expected_output') != str(job)
                    or request.get('expected_cleanup_digest') != token):
                raise ValueError('cleanup requires matching preview and confirmation')
            if formal and (not authorized_reset or request.get('permanent') is not True):
                raise ValueError('formal B1K-2026 output reset requires the same authorized permanent preview')
            archive_root = 'b1k2026_output_archive' if authorized_reset else 'b1k2026_test_archive'
            archive = self.experiment_root / 'outputs' / archive_root / (plan['run_id'] + '-' + token[:12])
            archive.mkdir(parents=True, exist_ok=True)
            name, evidence = self.evidence(dict(run=job_id(plan)))
            evidence_path = archive / name
            evidence_tmp = archive / (name+'.pending')
            with evidence_tmp.open('wb') as stream:
                stream.write(evidence)
                stream.flush()
                os.fsync(stream.fileno())
            evidence_tmp.replace(evidence_path)
            # Durable authorization and verified evidence precede deletion.
            # Status can distinguish deleted-but-no-receipt from partial deletion.
            evidence_sha256=hashlib.sha256(evidence).hexdigest()
            if request.get('permanent') is True and authorized_reset:
                from benchmarks.b1k2026.training.cleanup_recovery import atomic_json
                atomic_json(archive/'cleanup_intent.json',dict(preview,state='deleting',
                    evidence_archive=str(evidence_path),evidence_sha256=evidence_sha256,files_sha256=files))
            acceptance = None
            if (request.get('permanent') is True and '__preflight' in plan['run_id']
                    and status['state'] == 'complete' and not plan['request'].get('performance_only')):
                from benchmarks.b1k2026.training.acceptance import archive_preflight
                acceptance = archive_preflight(plan, self.training)
            moves = []
            for p in targets:
                if request.get('permanent') is True:
                    shutil.rmtree(p)
                    moves.append(dict(original=str(p), permanent=True))
                    continue
                trash = p.parent / '.workbench-trash'
                if trash.is_symlink():
                    raise ValueError('unsafe recycle directory')
                trash.mkdir(exist_ok=True)
                destination = trash / (p.name + '-' + uuid.uuid4().hex)
                p.rename(destination)
                moves.append(dict(original=str(p), recycled=str(destination)))
            receipt = dict(preview, state='deleted', moves=moves, evidence_archive=str(archive / name),
                           legacy_identity=dict(run_id=plan['run_id'], test_id=plan.get('test_id'),
                               experiment_id=plan.get('experiment_id'), version=plan.get('version')),
                           identity_status='discarded_by_user_authorized_b1k2026_reset' if authorized_reset else None,
                           acceptance=acceptance, recorded_at=datetime.datetime.now().isoformat(), files_sha256=files,
                           evidence_sha256=evidence_sha256)
            from benchmarks.b1k2026.training.cleanup_recovery import atomic_json
            atomic_json(archive / 'cleanup_receipt.json', receipt)
            return receipt

    def delete_checkpoint(self, request):
        with self.lock:
            job, plan = self._job(request)
            raw = request.get('checkpoint')
            selected = next((row for row in self._checkpoints(job,plan) if row['path'] == raw),None)
            if selected is None:
                raise ValueError('请选择当前训练已完整保存的 checkpoint')
            if in_place(plan) and plan['continuation']['parent_checkpoint'] == raw:
                raise ValueError('checkpoint is retained by the current additive training phase')
            for marker in (job/'continuations').glob('append*/job.json'):
                child = json.loads(marker.read_text())
                if child.get('continuation',{}).get('parent_checkpoint') == raw:
                    raise ValueError('checkpoint is retained by an additive training phase')
            for marker in (job/'continuations').glob('correction*/job.json'):
                child = json.loads(marker.read_text())
                if child.get('continuation',{}).get('parent_checkpoint') == raw:
                    raise ValueError('checkpoint is retained by an additive training phase')
            from benchmarks.b1k2026.training.validation_workbench import records
            if any(r['config']['checkpoint']==raw and r['status'] in ('starting','running','stopping')
                   for r in records(self,job_id(plan))['jobs']):
                raise ValueError('checkpoint仍被固定验证作业使用')
            path = Path(raw)
            if any(p.is_symlink() for p in (path,*path.parents)) or path.resolve().parent.parent != job.resolve():
                raise ValueError('只能回收本训练的单个实体 checkpoint')
            state = next(r for r in self.snapshot()['jobs'] if r['run'] == job_id(plan))
            index = json.loads((job/'checkpoint_index.json').read_text())
            is_latest = raw == index.get('checkpoint')
            if is_latest and (state['worker_alive'] or state['state'] not in ('complete','failed','paused')):
                raise ValueError('当前训练的最新恢复断点不能删除')
            for cmdline in Path('/proc').glob('[0-9]*/cmdline'):
                try:
                    args = cmdline.read_bytes().decode().split('\0')
                except (OSError,UnicodeError):
                    continue
                if any(arg == raw or arg.startswith(raw+'/') for arg in args):
                    raise ValueError('checkpoint 仍被活跃进程引用')
            permanent = request.get('permanent',False)
            if type(permanent) is not bool or type(request.get('preview',False)) is not bool:
                raise ValueError('删除选项必须为布尔值')
            stat = path.stat()
            token = f'{stat.st_dev}:{stat.st_ino}:{stat.st_ctime_ns}'
            result = dict(run=job_id(plan),arm='baseline',checkpoint=raw,step=selected['step'],
                permanent=permanent,expected_checkpoint=token,
                warning='删除最新断点后不能从该步续训。评估目录与其他权重保留。' if is_latest else '')
            if request.get('preview') is True:
                return dict(result,status='preview')
            if request.get('confirm') is not True or request.get('expected_checkpoint') != token:
                raise ValueError('请重新预览并确认 checkpoint')
            if permanent:
                shutil.rmtree(path)
                return dict(result,status='deleted')
            trash = path.parent / '.workbench-trash'
            if trash.is_symlink():
                raise ValueError('回收目录不能为软链接')
            trash.mkdir(exist_ok=True)
            recycle_token = uuid.uuid4().hex
            destination = trash / recycle_token
            atomic(trash/(recycle_token+'.json'),dict(path=raw,deleted_at=time.time()))
            path.rename(destination)
            return dict(result,status='trashed',token=recycle_token,trash_path=str(destination))
    pause = stop

    def sync(self, request):
        raise ValueError('local B1K-2026 uses the pinned installed environment; remote sync is unsupported')

    def close(self):
        # Workbench reload must leave detached training workers running.
        pass
