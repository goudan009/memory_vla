"""N1.7 adapter for the shared workbench inference lifecycle."""
import errno
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import threading
import time
from urllib.request import urlopen

from benchmarks.b1k2026.evaluation.runner import policy_command, policy_environment


def normalize_action_mux_config(value):
    """Return the canonical opt-in Action Mux settings, or None when disabled.

    The inference server owns the threshold schema and defaults. Keeping this
    helper lazy preserves the legacy import and launch path when the feature is
    absent or disabled.
    """
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - {'enabled', 'mode', 'thresholds'}:
        raise ValueError('action_mux must contain only enabled, mode and thresholds')
    enabled = value.get('enabled', False)
    if type(enabled) is not bool:
        raise ValueError('action_mux.enabled must be an explicit boolean')
    if not enabled:
        if set(value) != {'enabled'}:
            raise ValueError('disabled action_mux cannot include a mode or thresholds')
        return None
    mode = value.get('mode')
    if not isinstance(mode, str):
        raise ValueError('enabled action_mux requires an explicit mode')
    thresholds = value.get('thresholds')
    if thresholds is not None and not isinstance(thresholds, dict):
        raise ValueError('action_mux.thresholds must be an object')
    from benchmarks.b1k2026.inference.server import validate_action_mux_settings
    settings = validate_action_mux_settings(mode, thresholds)
    return dict(enabled=True, mode=settings['mode'], thresholds=settings['thresholds'])


def action_mux_settings_from_service(spec):
    """Extract only the immutable mode/threshold identity from a serve spec."""
    if not isinstance(spec, dict):
        raise ValueError('推理服务 Action Mux 身份无效')
    value = spec.get('action_mux')
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError('推理服务 Action Mux 身份无效')
    settings = normalize_action_mux_config(dict(enabled=True, mode=value.get('mode'),
                                                thresholds=value.get('thresholds')))
    if (settings['mode'] == 'rate_limited_unload'
            and value.get('thresholds') != settings['thresholds']):
        raise ValueError('Action Mux unload service is missing its frozen arm settings')
    return settings


def action_mux_service_spec(spec, settings, root):
    """Bind the same stable evidence identity for standalone and eval services."""
    import hashlib
    identity = json.dumps(dict(checkpoint=spec['checkpoint_sha256'],
        port=spec['port'], settings=settings), sort_keys=True).encode()
    output = (Path(root).resolve() / 'outputs/shared/web_launch/action_mux'
              / f"policy-{spec['port']}-{hashlib.sha256(identity).hexdigest()[:20]}")
    return dict(spec, action_mux=dict(mode=settings['mode'],
                                      thresholds=settings['thresholds'], output=str(output)))


GRIPPER_TE_CHECKPOINT = '7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6'


def validate_gripper_te_eval_request(request, selection):
    """Both comparison arms are explicit, engineering-only and stage-local."""
    from .action_chunk import gripper_te_identity
    mode = gripper_te_identity(request)
    if mode is None:
        return None
    if (request.get('task') != 'make_microwave_popcorn'
            or request.get('version') != 'V_0_2'
            or request.get('model_role') != 'self_trained'
            or request.get('checkpoint_sha256') != GRIPPER_TE_CHECKPOINT
            or request.get('use_existing_policy') is not True
            or request.get('engineering_only') is not True
            or request.get('native_diagnostics') is not False
            or request.get('device', 'local') != 'local'
            or request.get('capture_job_id') != '20261201-001920-c8eb0e81'
            or request.get('stage_budget_steps') != 858
            or not isinstance(selection, dict)
            or selection.get('execution') != 'independent'
            or selection.get('language') != 'task'
            or selection.get('stage_ids') != ['task040_8f4e844fcf43']
            or request.get('diagnostic_capture', False) is not False
            or request.get('engineering_smoke', False) is not False
            or set(request) & {'action_mux', 'execution_steps', 'stage_gripper_intervention',
                               'navigation_observation_mode', 'stage_base_pose', 'door_condition', 'recovery_mode',
                               'benchmark_branch', 'benchmark_commit', 'policy_endpoints',
                               'instances', 'environment_gpus', 'environment_rollouts',
                               'paired_instance_seeds', 'local_full_three', 'resume_from'}):
        raise ValueError('gripper TE requires exact captured Task40 independent open-door engineering comparison')
    return mode


def process_ticks(pid):
    try:
        text = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return int(text[19]) if text[0] != 'Z' else None
    except (OSError, ValueError, IndexError):
        return None


class NativeInferenceManager:
    def __init__(self, launch, bind_host='127.0.0.1'):
        self.launch = launch
        self.root = launch.root
        self.bind_host = self.host = bind_host
        self.lock = threading.RLock()
        self.record = self.root / 'outputs/shared/web_launch/native_inference_jobs.json'
        self.jobs = json.loads(self.record.read_text()) if self.record.is_file() else []
        self.processes = {}

    def _save(self):
        self.record.parent.mkdir(parents=True, exist_ok=True)
        pending = self.record.with_suffix('.pending')
        pending.write_text(json.dumps(self.jobs, ensure_ascii=False))
        pending.replace(self.record)

    def options(self):
        config = self.launch._v12_config()
        entries = []
        if config['checkpoint'].is_dir():
            entries.append(dict(path=str(config['checkpoint']), label='官方 Radio 权重',
                        model_role='official', tasks=[0], checkpoint_sha256=config['checkpoint_sha256']))
        from benchmarks.b1k2026.version_registry import version_roots,catalog_status
        from benchmarks.b1k2026.research_inventory import checkpoint_purpose
        checkpoint_indexes = list((self.root / 'training/b1k2026').glob('*/checkpoint_index.json'))
        for artifact_root in version_roots(self.root):
            if not artifact_root.is_dir() or artifact_root.is_symlink():
                continue
            checkpoint_indexes.extend(artifact_root.glob('train*/checkpoint_index.json'))
            checkpoint_indexes.extend(artifact_root.glob('train*/step*/checkpoint/b1k2026_training.json'))
            for phase in ('append*','correction*'):
                checkpoint_indexes.extend(artifact_root.glob(f'train*/continuations/{phase}/step*/checkpoint/b1k2026_training.json'))
        issues=[]
        for path in sorted(set(checkpoint_indexes)):
            try:
                item=json.loads(path.read_text())
                if path.name=='b1k2026_training.json':
                    plan=json.loads((path.parents[2]/'job.json').read_text())
                    if path.parent.is_symlink() or path.parent.parent.is_symlink() or item.get('run_id')!=plan.get('run_id'):
                        raise ValueError('checkpoint/plan identity mismatch')
                    item=dict(item,checkpoint=str(path.parent))
                checkpoint=Path(item.get('checkpoint',''))
                if item.get('complete') is not True or not checkpoint.is_dir():
                    continue
                if not checkpoint.is_absolute() or checkpoint.is_symlink():
                    raise ValueError('invalid checkpoint path')
                status=catalog_status(item.get('version','V_0_0'))
                purpose=checkpoint_purpose(item.get('run_id'),str(checkpoint),item.get('optimizer_step'))
                phase=checkpoint.parent.parent.name if 'continuations' in checkpoint.parts else None
                label=f"{status['version']} / {item.get('run_id','训练权重').split('__')[-1]} / Step {item['optimizer_step']}"
                if phase:
                    label+=f" / {phase}"
                if purpose.get('purpose'):
                    label+=' · '+purpose['purpose']
                entries.append(dict(path=str(checkpoint),model_role='self_trained',
                    checkpoint_sha256=item['checkpoint_sha256'],tasks=item['tasks'],
                    language_mode=item['language_mode'],run_id=item.get('run_id'),
                    optimizer_step=item['optimizer_step'],label=label,**status,**purpose))
            except (OSError,ValueError,TypeError,KeyError) as exc:
                if len(issues)<50:
                    issues.append({"path":str(path),"error":str(exc)[:300]})
        return dict(benchmark='b1k2026', host=self.bind_host, gpus=self._gpus(),
            source_dir=str(config['upstream']), python_path=str(config['python']), sources=[str(config['upstream'])],
            session_isolation='connection-v1', max_envs_per_service=4,
            action_execution=dict(default='temporal_ensemble', modes=['temporal_ensemble','receeding_horizon'],
                                  execution_steps=dict(min=1,max=16,default=None),engineering_only=True,
                                  gripper_te_modes=['latest-v1','aligned-v1']),
            checkpoint_catalog_issues=issues,
            checkpoints=[dict(c, version=c.get('version','V_0_0'), method=c['model_role']) for c in {e['path']:e for e in entries}.values()])

    @staticmethod
    def _gpus():
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used',
                                          '--format=csv,noheader,nounits'], text=True, timeout=10)
        gpus = []
        for line in output.strip().splitlines():
            index, name, total, used = (s.strip() for s in line.split(','))
            gpus.append(dict(index=int(index), name=name, total_mb=float(total), used_mb=float(used)))
        return gpus

    def prepare(self, request, *, check_port=True):
        allowed = {'checkpoint', 'gpu_index', 'port', 'source_dir', 'python_path', 'task', 'language_mode', 'spatial_diagnostics', 'residual_diagnostic', 'behavior_seed', 'visual_grounding', 'lifecycle', 'execution_steps', 'action_mux', 'gripper_te_mode', 'stage_chunk_ack', 'task40_gripper_open_confirm_ticks', 'task40_k16_ack'}
        if not isinstance(request, dict) or set(request) - allowed:
            raise ValueError('不支持的 N1.7 推理参数')
        from benchmarks.b1k2026.task40_controls import validate_request, verify_service, K16
        selected = validate_request('inference', request)
        diagnostic_mode = any(request.get(k) is not None and request.get(k) is not False
                              for k in ("spatial_diagnostics", "residual_diagnostic", "behavior_seed", "visual_grounding"))
        lifecycle = request.get("lifecycle", "temporary")
        if lifecycle not in ("temporary", "persistent"):
            raise ValueError("推理生命周期须为 temporary 或 persistent")
        config = self.launch._v12_config()
        for field, key in [('source_dir', 'upstream'), ('python_path', 'python')]:
            if Path(request.get(field, '')).resolve() != config[key].resolve():
                raise ValueError('N1.7 推理须使用已验证的独立源码和环境')
        checkpoint = Path(request.get('checkpoint', '')).resolve(strict=True)
        official = checkpoint == config['checkpoint'].resolve()
        payload = dict(version='V_0_0', benchmark='b1k2026', protocol='b1k2026_websocket',
            model_role='official' if official else 'self_trained',
            task=request.get('task', 'turning_on_radio'), language_mode=request.get('language_mode', 'task_description'),
            gpu_index=request.get('gpu_index'), policy_host=self.bind_host, policy_port=request.get('port'))
        if not official:
            from benchmarks.b1k2026.contracts import inspect_inference_checkpoint
            identity = inspect_inference_checkpoint(checkpoint)
            payload.update(checkpoint=str(checkpoint), checkpoint_sha256=identity['checkpoint_sha256'], engineering_only=True)
            payload['language_mode'] = identity['language_mode']
            payload['version'] = identity['version']
        spec = self.launch._v12_prepare(payload, policy_only=True)
        from .action_chunk import gripper_te_identity
        gripper_mode = gripper_te_identity(request)
        if gripper_mode is not None:
            if (official or diagnostic_mode or lifecycle != 'temporary'
                    or spec.get('version') != 'V_0_2'
                    or spec.get('checkpoint_sha256') != GRIPPER_TE_CHECKPOINT
                    or spec.get('task_name') != 'make_microwave_popcorn'
                    or spec.get('control_mode') != 'temporal_ensemble'
                    or spec.get('rtc') is not False
                    or spec.get('session_isolation') != 'connection-v1'
                    or (spec.get('language') or {}).get('mode') != 'task_description'
                    or set(request) & {'action_mux', 'execution_steps'}):
                raise ValueError('gripper TE requires isolated temporary original Task40 V0.2 TE service')
            spec['gripper_te_mode'] = gripper_mode
            spec['gripper_te_output'] = str(Path(self.root).resolve() / 'outputs/shared/gripper_te'
                    / gripper_mode / (str(spec['port']) + '-' + spec['checkpoint_sha256']))
        action_mux = normalize_action_mux_config(request.get('action_mux'))
        if action_mux is not None:
            if 'execution_steps' in request or spec.get('execution_steps') is not None:
                raise ValueError('Action Mux cannot be combined with cached action-chunk execution')
            spec = action_mux_service_spec(spec, action_mux, self.root)
        if selected:
            if official:
                raise ValueError('full Task40 controls require a self-trained policy')
            spec.update(selected)
        if 'execution_steps' in request or (selected and selected[K16]):
            from .action_chunk import validate_execution_steps
            if official or diagnostic_mode:
                raise ValueError('action chunk is an explicit self-trained engineering comparison only')
            steps = validate_execution_steps(16 if selected else request['execution_steps'], spec['checkpoint']['valid_action_steps'])
            spec['execution_steps'] = steps
            spec['control_mode'] = 'receeding_horizon'
            argv = list(spec['argv'])
            argv[argv.index('--control-mode') + 1] = spec['control_mode']
            spec['argv'] = argv
        if 'stage_chunk_ack' in request:
            from ..evaluation.stage_runner import validate_stage_chunk_service
            if request['stage_chunk_ack'] is not True or official or diagnostic_mode or lifecycle != 'temporary':
                raise ValueError('stage chunk requires a temporary isolated self-trained policy')
            spec['stage_chunk_ack'] = True
            validate_stage_chunk_service(spec)
        gpus = self._gpus()
        if not any(g['index'] == spec['gpu_index'] for g in gpus):
            raise ValueError('所选推理 GPU 不存在')
        if check_port:
            self._check_port(spec['port'])
        diagnostic = request.get('spatial_diagnostics', False)
        if type(diagnostic) is not bool:
            raise ValueError('spatial_diagnostics must be an explicit boolean')
        if diagnostic:
            if spec.get('version') != 'V_0_1':
                raise ValueError('spatial diagnostic requires trained V0.1 runtime')
            spec['spatial_diagnostics'] = str(self.launch.root / 'outputs' / ('spatial-diagnostics-port'+str(spec['port'])))
        residual = request.get('residual_diagnostic')
        if residual is not None:
            from benchmarks.b1k2026.evaluation.spatial_ablation import MODES
            if residual not in (*MODES, 'bound') or spec.get('version') != 'V_0_1' or diagnostic:
                raise ValueError('explicit isolated V0.1 residual diagnostic mode required; do not combine observers')
            if residual == 'bound' and (spec.get('control_mode') != 'temporal_ensemble' or spec.get('rtc') is not False):
                raise ValueError('bound capture requires the original TE/RTC-off policy')
            spec['residual_diagnostic'] = residual
            prefix = 'spatial-bound-port' if residual == 'bound' else 'spatial-lambda-port'
            spec['residual_diagnostic_output'] = str(self.launch.root / 'outputs' / (prefix+str(spec['port'])))
        if 'behavior_seed' in request:
            from .server import validate_behavior_seed_spec, BEHAVIOR_SEED_SCHEDULE
            from .behavior_seed import AA_CHECKPOINT
            if spec.get('checkpoint_sha256') == AA_CHECKPOINT and lifecycle != 'temporary':
                raise ValueError('A/A requires a temporary inference service')
            spec['behavior_seed'] = request['behavior_seed']
            validate_behavior_seed_spec(spec)
            spec['behavior_seed_schedule'] = BEHAVIOR_SEED_SCHEDULE
            spec['behavior_seed_output'] = str(self.root / 'Output/B1k2026/engineering/behavior-diagnostics'
                                               / 'inference-noise' / spec['checkpoint_sha256'])
        if 'visual_grounding' in request:
            from benchmarks.b1k2026.diagnostics.visual_grounding_service import validate_spec, STATE_DRIFT_MODE, TARGET_SHIFT_MODE, PATHWAY_MODE
            spec['visual_grounding'] = request['visual_grounding']
            validate_spec(spec)
            import uuid
            folder = ('state-drift-diagnostic' if spec['visual_grounding']==STATE_DRIFT_MODE else 'visual-grounding-diagnostic')
            spec['visual_grounding_output'] = str(self.root / 'Output/B1k2026/v0/v00' / folder / ('visual-pathway-v005' if spec['visual_grounding']==PATHWAY_MODE else 'target-shift-pairs' if spec['visual_grounding']==TARGET_SHIFT_MODE else 'native-pairs') / uuid.uuid4().hex)
        if not selected and not spec.get('stage_chunk_ack') and not any((diagnostic, residual is not None, 'behavior_seed' in request, 'visual_grounding' in request)):
            from benchmarks.b1k2026.evaluation.native_diagnostics import CAPABILITY
            spec['native_diagnostics_capability'] = CAPABILITY
            spec['native_diagnostic_output'] = str(self.root / 'outputs/shared/native_diagnostics' / (str(spec['port'])+'-'+spec['checkpoint_sha256']))
        verify_service(spec, selected)
        argv = policy_command(spec)
        adapter_source = str(Path(__file__).resolve().parents[3])
        # Bind the execution source in the service identity. The checkpoint
        # and upstream source/environment fields remain unchanged.
        spec['adapter_source'] = adapter_source
        return dict(command=shlex.join(argv), argv=argv, serve_spec=spec, host=self.bind_host,
                    lifecycle=lifecycle,
                    adapter_source=adapter_source,
                    port=spec['port'], checkpoint=str(checkpoint), gpu_index=spec['gpu_index'],
                    log=str(self.record.parent / f"native-policy-{spec['port']}.log"))

    def _check_port(self, port):
        try:
            with socket.socket() as probe:
                probe.bind((self.bind_host, port))
        except OSError as error:
            if error.errno == errno.EADDRINUSE:
                raise ValueError(f'推理端口 {self.bind_host}:{port} 已占用；请选择匹配的现有服务或其他端口') from error
            raise

    def _reusable_service(self, prepared):
        spec = prepared['serve_spec']
        active = [job for job in self.snapshot()['jobs']
                  if job.get('port') == spec['port']
                  and job.get('state') in ('ready', 'loading', 'stopping')]
        if not active:
            return None
        if len(active) != 1:
            raise ValueError(f"端口 {spec['port']} 存在多个活动推理记录，无法确认身份")
        job = active[0]
        # Compare the entire immutable launch specification, including weights,
        # task, language, environment and GPU; never reuse a different policy.
        if (job.get('state') not in ('ready', 'loading')
                or not job.get('start_ticks')
                or process_ticks(job['pid']) != job['start_ticks']
                or job.get('serve_spec') != spec):
            raise ValueError(f"端口 {spec['port']} 已有不匹配或正在停止的推理服务，请选择其他端口")
        return dict(job, reused=True)

    def start_for_evaluation(self, payload):
        if not isinstance(payload, dict) or not isinstance(payload.get('request'), dict) or not isinstance(payload.get('evaluation'), dict):
            raise ValueError('N1.7 统一评估启动参数不正确')
        request = dict(payload['request'])
        evaluation = payload['evaluation']
        from benchmarks.b1k2026.task40_controls import controls
        if controls(request) or controls(evaluation):
            raise ValueError('full Task40 controls require a separately registered ready service')
        from .action_chunk import gripper_te_identity
        if gripper_te_identity(request) is not None or gripper_te_identity(evaluation) is not None:
            raise ValueError('gripper TE requires a separately started existing service')
        if 'stage_chunk_ack' in request or 'stage_chunk_ack' in evaluation:
            raise ValueError('stage chunk requires a separately registered existing policy')
        evaluation_mux = normalize_action_mux_config(evaluation.get('action_mux'))
        request_mux = normalize_action_mux_config(request.get('action_mux'))
        if request_mux is not None and request_mux != evaluation_mux:
            raise ValueError('推理与评估 Action Mux 配置不一致')
        if evaluation_mux is None:
            request.pop('action_mux', None)
        else:
            request['action_mux'] = evaluation_mux
        return self.start(request, evaluation=evaluation)

    def start(self, request, *, evaluation=None):
        with self.lock:
            prepared = self.prepare(request, check_port=False) if evaluation is not None else self.prepare(request)
            if evaluation is not None:
                spec = prepared['serve_spec']
                if spec['task_name'] != evaluation['task'] or spec['method'] != evaluation.get('model_role'):
                    raise ValueError('推理与评估任务或模型身份不匹配')
                if spec.get('language', {}).get('mode') != evaluation.get('language_mode'):
                    raise ValueError('推理与评估指令模式不匹配')
                if evaluation.get('checkpoint_sha256') and spec['checkpoint_sha256'] != evaluation['checkpoint_sha256']:
                    raise ValueError('权重身份已变化')
                expected_mux = normalize_action_mux_config(evaluation.get('action_mux'))
                if action_mux_settings_from_service(spec) != expected_mux:
                    raise ValueError('推理服务与评估 Action Mux 模式或阈值不一致')
                existing = self._reusable_service(prepared)
                if existing is not None:
                    return existing
                self._check_port(spec['port'])
            self.record.parent.mkdir(parents=True, exist_ok=True)
            with Path(prepared['log']).open('ab') as log:
                proc = subprocess.Popen(prepared['argv'], cwd=prepared['serve_spec']['cwd'],
                    env=policy_environment(prepared['serve_spec']), stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            spec = prepared['serve_spec']
            job = dict(prepared, pid=proc.pid, start_ticks=process_ticks(proc.pid), state='loading',
                       evaluation_owned=evaluation is not None and prepared.get('lifecycle', 'temporary') == 'temporary',
                       created_epoch=time.time(),
                       version=spec['version'], benchmark='b1k2026', method=spec['method'],
                       task_name=spec['task_name'], language=spec['language'],
                       checkpoint_sha256=spec['checkpoint_sha256'],
                       label='官方 Radio 权重' if spec['method'] == 'official' else
                             f"{spec['training_identity']['run_id']} · Step {spec['training_identity']['optimizer_step']}",
                       started_at=time.strftime('%Y-%m-%d %H:%M:%S'))
            self.processes[proc.pid] = proc
            self.jobs.append(job)
            self._save()
            return job

    def snapshot(self):
        with self.lock:
            for job in self.jobs:
                process = self.processes.get(job['pid'])
                if process is not None:
                    process.poll()
                if job['state'] in ('failed', 'stopped'):
                    continue
                ticks = process_ticks(job['pid'])
                if ticks is None or ticks != job['start_ticks']:
                    job['state'] = 'stopped' if job['state'] == 'stopping' else 'failed'
                elif job['state'] != 'stopping':
                    try:
                        with urlopen(f"http://{self.bind_host}:{job['port']}/healthz", timeout=.5) as response:
                            job['state'] = 'ready' if response.status == 200 else 'loading'
                    except OSError:
                        job['state'] = 'loading'
                if Path(job['log']).is_file():
                    with Path(job['log']).open('rb') as stream:
                        stream.seek(max(0, stream.seek(0, 2) - 12000))
                        job['log_tail'] = stream.read().decode(errors='replace')
            self._save()
            return {'jobs': list(reversed(self.jobs))}

    def resolve(self, host, port):
        if host != self.bind_host:
            return None
        matches = [j for j in self.snapshot()['jobs'] if j['port'] == port and j['state'] == 'ready']
        if len(matches) != 1:
            raise ValueError('请选择已就绪的 N1.7 推理服务')
        job = matches[0]
        spec = dict(job['serve_spec'])
        if spec.get('method') == 'self_trained':
            from benchmarks.b1k2026.training_scope import checkpoint_scope
            checkpoint = job.get('checkpoint')
            checkpoint = checkpoint.get('path') if isinstance(checkpoint, dict) else checkpoint
            spec['training_scope'] = checkpoint_scope(
                checkpoint, spec.get('training_identity') or {})
        return dict(spec, serve_spec=spec, state='ready',
                    pid=job['pid'], start_ticks=job['start_ticks'], binding='observed_process',
                    adapter_source=job.get('adapter_source'))

    def stop(self, request):
        if set(request) != {'pid', 'start_ticks', 'port', 'checkpoint'}:
            raise ValueError('请从服务列表选择要关闭的推理进程')
        with self.lock:
            matches = [j for j in self.jobs if all(j.get(k) == v for k, v in request.items())]
            ticks = process_ticks(request['pid'])
            if len(matches) != 1 or ticks is None or ticks != request['start_ticks']:
                raise ValueError('推理进程身份已变化，请刷新列表')
            for job in self.launch.snapshot():
                policies = job.get('policy_identities') or [job.get('policy_identity') or {}]
                if (job['state'] in ('running', 'starting', 'stopping', 'queued') and
                        any(policy.get('host') == self.bind_host and policy.get('port') == request['port']
                            for policy in policies)):
                    raise ValueError('该推理服务仍被评估使用，请先停止对应评估')
            os.killpg(request['pid'], signal.SIGTERM)
            matches[0]['state'] = 'stopping'
            self._save()
            return matches[0]
