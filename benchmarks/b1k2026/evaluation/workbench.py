"""B1K-2026 evaluation preparation and artifact contract for the shared Workbench."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import shlex
import subprocess
import time
from urllib.parse import urlencode

from benchmarks.b1k2026 import contracts as v12_contracts
from benchmarks.b1k2026.version_registry import version_roots, version_folder, FOLDER_VERSIONS
from benchmarks.b1k2026.artifact_paths import is_evaluation_directory
from train.run_identity import canonical_version

B1K2026_TASK_IDS = {'turning_on_radio': 0, 'make_microwave_popcorn': 40}
B1K2026_EVAL_SEED = 0
B1K2026_BEHAVIOR_REVISION = 'a8247a8cc1633fe1ca0cc66aa07243d46c64f155'


def stage_research_denominator_eligible(*, engineering_smoke, navigation_window, diagnostic):
    """Preserve a stage protocol's research exclusion at the outer plan layer."""
    return (not engineering_smoke and navigation_window is None
            and diagnostic.get('research_denominator_eligible') is not False
            and diagnostic.get('continuous_boundary_protocol') is None)


def paired_terminal_records(output, mapping, *, environment_count=None):
    """Read published Task40 terminals bound to a frozen per-instance seed map."""
    output = Path(output)
    from .full_scene_protocol import validate_paired_instance_seeds
    frozen = validate_paired_instance_seeds(tuple(range(301, 311)), mapping)
    if environment_count is not None and (type(environment_count) is not int or environment_count < 1):
        raise ValueError('paired environment count must be a positive integer')
    paths = sorted({*output.glob('json/*.json'), *output.glob('env*/json/*.json')})
    records = []
    for path in paths:
        if (not path.is_file() or path.is_symlink() or path.name.startswith('.')
                or path.name.endswith(('.tmp.json', '.partial.json'))):
            continue
        try:
            row = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(row, dict):
            continue
        if type(row.get('success')) is not bool:
            continue
        match = re.fullmatch(r'(?:make_microwave_popcorn|task)_(\d+)(?:_(\d+))?\.json', path.name)
        if match is None:
            continue
        instance = row.get('instance_id')
        rollout = row.get('rollout_id')
        if (type(instance) is not int or str(instance) not in frozen):
            continue
        if int(match.group(1)) != instance:
            raise ValueError('paired terminal filename and native scene identity differ')
        env_match = re.fullmatch(r'env([0-9]+)', path.parent.parent.name)
        if environment_count is not None and env_match is not None:
            env_slot = (int(env_match.group(1)) - 1) % environment_count
            scene_slot = (instance - 301) % environment_count
            if env_slot != scene_slot:
                raise ValueError('paired terminal scene is in a different frozen environment slot')
        if rollout is not None and (type(rollout) is not int or rollout < 0):
            continue
        filename_rollout = int(match.group(2)) if match.group(2) is not None else None
        if rollout is not None and filename_rollout is not None and filename_rollout != rollout:
            raise ValueError('paired terminal filename and native rollout identity differ')
        if rollout is None:
            rollout = filename_rollout
        steps = row.get('steps')
        if steps is not None and (type(steps) is not int or steps < 1):
            continue
        episode_root = path.parent.parent
        receipt_path = episode_root / 'initial-scene-checks.jsonl'
        receipts = []
        try:
            lines = receipt_path.read_text(encoding='utf-8').splitlines()
        except OSError:
            lines = []
        for line in lines:
            if not line.strip():
                continue
            try:
                receipt = json.loads(line)
            except ValueError:
                continue
            if (isinstance(receipt, dict) and receipt.get('event') == 'rollout'
                    and isinstance(receipt.get('instance_ids'), list)
                    and instance in receipt['instance_ids']
                    and (rollout is None or receipt.get('rollout_id') == rollout)):
                receipts.append(receipt)
        expected_seed = frozen[str(instance)]
        if any('seed' in receipt and receipt['seed'] != expected_seed for receipt in receipts):
            raise ValueError('paired terminal rollout receipt differs from frozen instance seed')
        if 'seed' in row and row['seed'] != expected_seed:
            raise ValueError('paired terminal seed differs from the frozen instance mapping')
        terminal = dict(row, seed=expected_seed)
        if type(terminal.get('valid')) is not bool:
            workbench = row.get('workbench')
            if isinstance(workbench, dict) and type(workbench.get('valid')) is bool:
                terminal['valid'] = workbench['valid']
        if rollout is not None:
            terminal['rollout_id'] = rollout
        records.append(terminal)
    return records


def native_terminal_records(output):
    """Return stable native result files with an explicit terminal outcome."""
    output = Path(output)
    paths = sorted({*output.glob('json/*.json'), *output.glob('env*/json/*.json')})
    records = []
    for path in paths:
        if (not path.is_file() or path.is_symlink() or path.name.startswith('.')
                or path.name.endswith(('.tmp.json', '.partial.json'))):
            continue
        try:
            row = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(row, dict) and type(row.get('success')) is bool:
            records.append((path, row))
    return records


def b1k2026_evaluation_data_identity(config, task, task_id, instance):
    """Describe the pinned simulator data and exact public-test instance."""
    behavior_root = Path(config['behavior_root'])
    try:
        revision = subprocess.check_output(
            ['git', '-C', str(behavior_root), 'rev-parse', 'HEAD'],
            text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        revision = config.get('behavior_revision', B1K2026_BEHAVIOR_REVISION)
    assets_root = Path(config.get('assets_root', '/nvme3/datasets/b1k2026-assets/data'))
    versions = {}
    for name, fallback in (('behavior-1k-assets', '3.9.0'), ('omnigibson-robot-assets', '3.8.2')):
        version_file = assets_root / name / 'VERSION'
        versions[name] = version_file.read_text().strip() if version_file.is_file() else fallback
    manifest = dict(benchmark='b1k2026', protocol='public_test',
                    assets_root=str(assets_root.resolve()), task_id=task_id,
                    task=task, instance_index=instance,
                    behavior_source_revision=revision, asset_versions=versions)
    manifest['sha256'] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return manifest

def native_video_path(output, relative):
    """Direct lookup of a published native MP4; no glob or sidecar parsing."""
    if not isinstance(relative, str):
        return None
    parts = relative.split('/')
    if not all(part and part not in ('.', '..') for part in parts):
        return None
    if not ((len(parts) == 2 and parts[0] == 'videos')
            or (len(parts) == 3 and parts[0].startswith('env') and parts[1] == 'videos')):
        return None
    if not parts[-1].endswith('.mp4'):
        return None
    output = Path(output).resolve()
    candidate = (output / relative).resolve()
    return candidate if candidate.is_relative_to(output) and candidate.is_file() else None


def v12_artifacts(output, *, artifact_reference=None):
    """Expose native BEHAVIOR-1K JSON/video files without rewriting them."""
    output = Path(output).resolve()
    files = {}
    for path in sorted(output.glob("json/*.json")):
        files[path.relative_to(output).as_posix()] = "native rollout JSON"
    for path in sorted(output.glob('env*/json/*.json')):
        files[path.relative_to(output).as_posix()] = 'native rollout JSON'
    for pattern in ('progress/*.jsonl', 'env*/progress/*.jsonl'):
        for path in sorted(output.glob(pattern)):
            files[path.relative_to(output).as_posix()] = '任务条件变化时间线'
    for path in sorted(output.glob("videos/*")):
        if path.is_file():
            files[path.relative_to(output).as_posix()] = "native rollout video"
    for path in sorted(output.glob('env*/videos/*')):
        if path.is_file():
            files[path.relative_to(output).as_posix()] = 'native rollout video'
    for path in sorted(output.glob('env*/*.log')):
        files[path.relative_to(output).as_posix()] = 'B1K-2026 process log'
    for name in ("job.json", "runner.json", "import_boundary.json", "server.log", "evaluator.log"):
        if (output / name).is_file():
            files[name] = "B1K-2026 run metadata" if name in ("job.json", "runner.json") else "B1K-2026 process log"
    # A diagnostic sidecar is authorized only by its owning frozen job plan.
    # It never enters the official json/*.json result discovery.
    marker = output / 'job.json'
    if marker.is_file():
        try:
            plan = json.loads(marker.read_text())
        except (ValueError, OSError):
            plan = {}
        if plan.get('stage_protocol') == 'diagnostic-stage-v1':
            from .stage_artifacts import read_stage_artifact
            if read_stage_artifact(output, plan['stage_plan']) is not None:
                if (output/'stage_diagnostics.json').is_file():
                    files['stage_diagnostics.json'] = 'Stage diagnostics (not official Q)'
                for child in plan['stage_plan'].get('environments', []):
                    relative = child['output']+'/stage_diagnostics.json'
                    if (output/relative).is_file():
                        files[relative] = 'Environment stage diagnostics (not official Q)'
    return [{'path': relative, 'label': label,
             'url': '/api/launch/artifact?' + urlencode({'run': artifact_reference or output.name, 'path': relative})}
            for relative, label in files.items()]


def stage_job_summary(output, plan, *, include_records=False):
    """Read only an explicitly bound diagnostic job's terminal sidecar."""
    if plan.get('stage_protocol') != 'diagnostic-stage-v1':
        return None
    from .stage_artifacts import read_stage_artifact
    return read_stage_artifact(output, plan['stage_plan'], include_records=include_records)


class B1K2026EvaluationMixin:
    def checkpoint_evaluations(self, checkpoint, host, run):
        """Find canonical descendants, including completed outputs after a reload."""
        result = []
        roots = version_roots(self.root)
        markers = []
        for root in roots:
            markers.extend(root.glob('train*/step*/eval/task*/eval*/job.json'))
            markers.extend(root.glob('train*/continuations/append*/step*/eval/task*/eval*/job.json'))
            markers.extend(root.glob('train*/continuations/correction*/step*/eval/task*/eval*/job.json'))
            markers.extend(root.glob('official/step*/eval/task*/eval*/job.json'))
        for marker in sorted(markers):
            folder = marker.parent.relative_to(self.root).as_posix()
            output, plan = self.native_run(folder)
            identity = plan.get('policy_identity') or {}
            path = identity.get('checkpoint')
            path = path.get('path') if isinstance(path, dict) else path
            training = identity.get('training_identity') or {}
            if path != checkpoint or identity.get('host') != host:
                continue
            if training.get('run_id') != run:
                raise ValueError('下级评估的训练身份冲突，请先核对记录')
            if output.parent.parent.parent.name != Path(checkpoint).parent.name:
                raise ValueError('下级评估的权重步数与目录冲突')
            result.append(dict(folder=folder,id=plan.get('job_id'),task_id=plan.get('task_id') or plan.get('task')))
        return result

    def native_run(self, reference):
        """Resolve only a recorded, canonical, task-scoped native evaluation."""
        if not isinstance(reference, str):
            raise ValueError('请选择原生评估记录')
        if reference.startswith('b1k2026/'):
            job = next((j for j in self.jobs if 'b1k2026/' + j['id'] == reference), None)
            reference = job['plan']['output'] if job else ''
        path = self.root / reference
        root = next((v for v in version_roots(self.root) if path.is_relative_to(v)), None)
        act = False
        if root is None:
            try:
                from benchmarks.b1k2026.act.workbench import is_act_evaluation_directory
            except ModuleNotFoundError as error:
                if error.name != 'benchmarks.b1k2026.act':
                    raise
            else:
                act = is_act_evaluation_directory(self.root, path)
        if root is None and not act:
            raise ValueError('只能操作 B1K-2026 的单次评估目录')
        if act:
            relative = path.relative_to(self.root).as_posix()
        else:
            try:
                relative = path.relative_to(root).as_posix()
            except ValueError:
                raise ValueError('只能操作 B1K-2026 的单次评估目录') from None
            if not is_evaluation_directory(relative):
                raise ValueError('只能操作 B1K-2026 的单次评估目录')
        if any(p.is_symlink() for p in (path, *path.parents)) or not path.is_dir():
            raise ValueError('评估目录不存在或含有软链接')
        plan = json.loads((path / 'job.json').read_text())
        expected_version = 'ACT' if act else FOLDER_VERSIONS[root.name]
        if (plan.get('kind') != 'b1k2026_websocket' or Path(plan.get('output', '')).resolve() != path
                or plan.get('version') != expected_version
                or (act and plan.get('method_family') != 'ACT')):
            raise ValueError('原生评估身份不匹配')
        return path, plan

    def _native_active(self, output):
        if any(Path(j['plan']['output']) == output and j['process'].poll() is None for j in self.jobs):
            return True
        # A detached simulator/encoder may outlive its controller. Check readers too.
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit() or int(proc.name) == os.getpid():
                continue
            try:
                if str(output).encode() in (proc / 'cmdline').read_bytes():
                    return True
                for fd in (proc / 'fd').iterdir():
                    try:
                        if fd.resolve(strict=True).is_relative_to(output):
                            return True
                    except (OSError, RuntimeError):
                        continue
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue
        return False

    def _native_delete(self, request):
        output, plan = self.native_run(request.get('run'))
        if self._native_active(output):
            raise ValueError('评估仍在运行或清理，请先暂停并等待结束')
        entries = []
        for p in sorted(output.rglob('*')):
            if p.is_symlink() or p.stat().st_dev != output.stat().st_dev:
                raise ValueError('评估内含软链接或跨磁盘目录，拒绝删除')
            s = p.stat()
            entries.append((str(p.relative_to(output)), s.st_ino, s.st_size, s.st_mtime_ns))
        digest = hashlib.sha256(json.dumps(entries).encode()).hexdigest()
        preview = dict(state='preview', run=request['run'], expected_output=str(output),
                       expected_cleanup_digest=digest, recoverable=False)
        if request.get('preview') is True:
            return preview
        if (request.get('confirm') is not True or request.get('expected_output') != str(output)
                or request.get('expected_cleanup_digest') != digest):
            raise ValueError('删除须使用匹配的预览与确认；目录变化后请重新预览')
        receipts = self.root / 'outputs/b1k2026_evaluation_deletions'
        receipts.mkdir(parents=True, exist_ok=True)
        receipt = receipts / f"{plan['job_id']}-{time.time_ns()}.json"
        receipt.write_text(json.dumps(dict(preview, job_id=plan['job_id'], state='deleting')))
        shutil.rmtree(output)
        self.jobs = [j for j in self.jobs if Path(j['plan']['output']) != output]
        receipt.write_text(json.dumps(dict(preview, job_id=plan['job_id'], state='deleted')))
        return dict(state='deleted', run=request['run'], message='已永久删除此评估的结果、录像和备注；训练权重保留')

    def _native_pause(self, request):
        output, _ = self.native_run(request.get('run'))
        job = next((j for j in self.jobs if Path(j['plan']['output']) == output), None)
        if job is None or job['process'].poll() is not None:
            if self._native_active(output):
                raise ValueError('评估仍有清理进程，请等待结束')
            return dict(state='paused', message='评估已停止，可选择继续或追加回合')
        pid = job['process'].pid
        descriptor = os.pidfd_open(pid)
        try:
            if self._process_start(pid) != job.get('process_start') or not job.get('process_start'):
                raise ValueError('评估进程身份变化，请刷新')
            signal.pidfd_send_signal(descriptor, signal.SIGINT)
        finally:
            os.close(descriptor)
        return dict(state='stopping', message='正在暂停原生评估，等待仿真和录像清理；已完成回合保留')

    def _native_resume(self, request):
        allowed = {'benchmark', 'resume_from', 'additional_episodes', 'policy_host', 'policy_port', 'policy_endpoints'}
        if set(request) - allowed:
            raise ValueError('追加回合只允许修改本次预算与同权重推理服务')
        output, old = self.native_run(request['resume_from'])
        from benchmarks.b1k2026.task40_controls import controls
        if old.get('task40_controls') or controls(old.get('policy_identity') or {}):
            raise ValueError('full Task40 control jobs are one-shot; no resume or append')
        from .full_scene_protocol import is_aa_policy
        if (old.get('aa_service_sha256') or is_aa_policy(old.get('policy_identity'))
                or any(map(is_aa_policy, old.get('policy_identities') or []))
                or any(is_aa_policy(child.get('serve_spec')) for child in old.get('parallel_environments') or [])):
            raise ValueError('A/A requires a new ten-scene evaluation, no resume or append')
        from .stage_runner import is_stage_chunk_trial
        if is_stage_chunk_trial(old):
            raise ValueError('K16 is one-shot; no resume, append, or automatic replay')
        from benchmarks.b1k2026.inference.action_chunk import gripper_te_identity
        if gripper_te_identity(old.get('policy_identity') or {}) is not None:
            raise ValueError('gripper TE comparison must use a new frozen evaluation, not resume or append')
        if old.get('stage_protocol') == 'diagnostic-stage-v1':
            return self._resume_stage_diagnostic(request,output,old)
        if self._native_active(output):
            raise ValueError('评估仍在运行或清理，不能追加')
        frozen_evaluator = old.get('evaluator') or {}
        paired_mapping = frozen_evaluator.get('paired_instance_seeds')
        frozen_request = old.get('request') or {}
        if frozen_request.get('paired_instance_seeds') is not None and paired_mapping is None:
            raise ValueError('paired seed map is missing from the frozen evaluator specification')
        paired_progress = None
        if paired_mapping is not None:
            if old.get('task_id') != 'make_microwave_popcorn':
                raise ValueError('paired seed map is bound to a non-Task40 evaluation')
            from .full_scene_protocol import paired_terminal_progress
            from .full_scene_protocol import validate_paired_instance_seeds
            paired_mapping = validate_paired_instance_seeds(tuple(range(301, 311)), paired_mapping)
            saved_mapping = frozen_request.get('paired_instance_seeds')
            if saved_mapping is not None and validate_paired_instance_seeds(
                    tuple(range(301, 311)), saved_mapping) != paired_mapping:
                raise ValueError('paired seed map differs between frozen evaluator and request')
            if 'additional_episodes' in request:
                raise ValueError('paired Task40 resume derives its budget from missing frozen scenes; additional_episodes is forbidden')
            environment_count = len(frozen_request.get('policy_endpoints') or [])
            if not environment_count:
                strides = {child.get('eval_spec', {}).get('seed_stride')
                           for child in old.get('parallel_environments') or []
                           if type(child.get('eval_spec', {}).get('seed_stride')) is int}
                if len(strides) > 1:
                    raise ValueError('paired environment strides differ in the frozen evaluation')
                environment_count = next(iter(strides), 0)
            paired_progress = paired_terminal_progress(
                paired_terminal_records(output, paired_mapping,
                                        environment_count=environment_count or None), paired_mapping)
            completed = paired_progress['completed_episodes']
            missing_instances = paired_progress['missing_instances']
            if not missing_instances:
                raise ValueError('配对 Task40 评估已全部完成，没有剩余公开场景')
            count = len(missing_instances)
        else:
            completed = len(native_terminal_records(output))
            count = request.get('additional_episodes', max(0, old.get('rollouts', 1) - completed))
        if type(count) is not int or count < 1:
            raise ValueError('本次回合数须为正整数；原计划已完成时请填写追加数量')
        saved = old.get('request')
        if not saved:
            identity = old['policy_identity']
            saved = dict(version=old['version'], benchmark='b1k2026', protocol='b1k2026_websocket',
                method_family=old.get('method_family'),
                task=old['task_id'], instance=old.get('instance', 0), seed=old.get('seed', 0),
                gpu_index=old.get('gpu_index', int(old.get('gpus', [0])[0])), notes=old['notes'],
                model_role=old.get('model_role', 'official' if old.get('official') else 'self_trained'),
                policy_host=identity['host'], policy_port=identity['port'],
                use_existing_policy=bool(identity.get('external_process')), language_mode=old['language']['mode'])
            if saved['model_role'] == 'self_trained':
                saved.update(checkpoint=identity['checkpoint']['path'], checkpoint_sha256=old['checkpoint_sha256'], engineering_only=True)
            elif saved['model_role'] == 'act':
                saved.update(
                    method_family='ACT',
                    version='ACT',
                    task='make_microwave_popcorn',
                    language_mode='none',
                    checkpoint=identity['checkpoint']['path'],
                    checkpoint_sha256=old['checkpoint_sha256'],
                    engineering_only=True,
                )
            elif saved.get('method_family') != 'ACT':
                saved.pop('method_family', None)
            if old.get('parallel_environments'):
                saved.update(instances=[e['instance'] for e in old['parallel_environments']],
                    policy_endpoints=[{k: e['serve_spec'][k] for k in ('host', 'port')} for e in old['parallel_environments']])
        saved = dict(saved)
        if paired_mapping is not None:
            saved['paired_instance_seeds'] = paired_mapping
        for key in ('policy_host', 'policy_port', 'policy_endpoints'):
            if key in request:
                saved[key] = request[key]
        continuation = dict(old=old, output=output, completed=completed, count=count,
                            expected_digest=hashlib.sha256((output / 'job.json').read_bytes()).hexdigest())
        if paired_progress is not None:
            continuation.update(paired_progress=paired_progress,
                                paired_resume_instances=list(paired_progress['missing_instances']))
        # The first interrupted attempt has consumed no valid seed allocation.
        # Completing its original budget must retry the same paired seeds;
        # explicit additions keep the existing advancing-cursor behavior.
        if (paired_progress is None and completed == 0 and not old.get('resume_history')
                and 'additional_episodes' not in request):
            continuation['seed_cursor'] = 0
        prepared = (
            self._act_prepare(saved, continuation=continuation)
            if old.get('method_family') == 'ACT' or saved.get('method_family') == 'ACT'
            else self._v12_prepare(saved, continuation=continuation)
        )
        plan = prepared['plan']
        if any(plan.get(k) != old.get(k) for k in ('checkpoint_sha256', 'protocol', 'task_id', 'language', 'source_revision')):
            raise ValueError('继续评估必须保留原 checkpoint、任务、指令和源码版本')
        from benchmarks.b1k2026.inference.action_chunk import execution_identity
        if (execution_identity(plan['policy_identity']) != execution_identity(old['policy_identity'])
                or gripper_te_identity(plan['policy_identity']) != gripper_te_identity(old['policy_identity'])):
            raise ValueError('不能将不同动作执行模式续跑到同一评估')
        if old.get('evaluation_data') and plan['evaluation_data'] != old['evaluation_data']:
            raise ValueError('原生仿真资产或任务实例身份已变化，不能追加到原评估')
        return prepared

    def _resume_stage_diagnostic(self,request,output,old):
        from .stage_runner import is_stage_chunk_trial
        if is_stage_chunk_trial(old):
            raise ValueError('K16 is one-shot; no resume, append, or automatic replay')
        from .stage_bundle import catalog_root,load_plan_source
        from .stage_artifacts import read_stage_artifact
        from benchmarks.b1k2026.stages.registry import StageRegistry
        from benchmarks.b1k2026.data.manifest import digest
        if not isinstance(old.get('stage_plan'),dict) or old['stage_plan'].get('protocol')!='diagnostic-stage-v1':
            raise ValueError('missing frozen stage plan; refusing full-task fallback')
        if self._native_active(output) or 'additional_episodes' in request or ('policy_endpoints' in request and not old.get('parallel_environments')):
            raise ValueError('stage-specific continuation only resumes remaining frozen units after the job stops')
        plan=old['stage_plan']
        if plan.get("navigation_observation_mode") is not None or "navigation_observation_mode" in request:
            raise ValueError("navigation observation cannot resume or append; create a new frozen unit")
        summary=read_stage_artifact(output,plan)
        remaining=summary['remaining_units'] if summary is not None else len(plan['units'])
        if remaining<1:
            raise ValueError('diagnostic plan complete; create a new evaluation for additional units')
        registry=StageRegistry.load(catalog_root(self.root)/'task040.json')
        if registry.sha256!=plan['registry_sha256']:
            raise ValueError('diagnostic registry changed')
        for child in plan.get('environments') or [dict(plan=plan)]:
            proof=child['plan']
            for part in proof.get('source_parts') or [dict(plan=proof)]:
                load_plan_source(self.root,registry,part['plan'])
        if any(digest(self.root/name)!=sha for name,sha in plan['source_sha256'].items()):
            raise ValueError('diagnostic execution source changed')
        serve=old['policy_identity']
        host=request.get('policy_host',serve['host'])
        port=request.get('policy_port',serve['port'])
        if old.get('use_existing_policy'):
            observed=self.policy_resolver(host,port) if self.policy_resolver else None
            if not observed or observed.get('state')!='ready' or any(
                    observed.get(k)!=serve.get(k) for k in ('protocol','benchmark','version','method','task_name','checkpoint_sha256','language')):
                raise ValueError('select a ready service with identical checkpoint/task/prompt')
            fresh=dict(observed['serve_spec'],external_process={k:observed[k] for k in ('pid','start_ticks','host','port')})
            from benchmarks.b1k2026.inference.action_chunk import execution_identity, gripper_te_identity
            if (execution_identity(fresh) != execution_identity(serve)
                    or gripper_te_identity(fresh) != gripper_te_identity(serve)):
                raise ValueError('diagnostic action execution identity changed')
            if fresh.get('source')!=serve.get('source'):
                raise ValueError('diagnostic policy source changed')
            if observed.get('external_verifier'):
                fresh['external_verifier']=observed['external_verifier']
            serve=fresh
        elif (host,port)!=(serve['host'],serve['port']):
            raise ValueError('standalone diagnostic policy endpoint cannot change on resume')
        if old.get('native_diagnostics') and serve.get('native_diagnostics_capability') != 'native-inference-diagnostics-v1':
            raise ValueError('续跑需要支持原通用诊断配置的推理服务')
        evaluate=dict(old['evaluator'],output=str(output),stage_plan=plan)
        config=self._v12_config()
        from benchmarks.b1k2026.evaluation.parallel_specs import native_runner_path
        runner=native_runner_path(self.root)
        argv=[str(config['behavior_python']),'-u',str(runner),'--serve-spec',json.dumps(serve,ensure_ascii=False),
              '--eval-spec',json.dumps(evaluate,ensure_ascii=False),'--output',str(output)]
        parallel = None
        if old.get('parallel_environments'):
            from benchmarks.b1k2026.inference.sessions import check_capacity
            endpoints = request.get('policy_endpoints', [{'host':host,'port':port}]*len(old['parallel_environments']))
            if endpoints != [{'host':host,'port':port}]*len(old['parallel_environments']):
                raise ValueError('stage dual environments require the same shared model service')
            parallel = [dict(c,serve_spec=serve) for c in old['parallel_environments']]
            check_capacity([serve]*len(parallel), [j for j in self.snapshot() if j.get('state') in ('running','starting','queued','stopping')])
            self._stage_layout_preflight([
                int(child['eval_spec'].get('env', {}).get('CUDA_VISIBLE_DEVICES', old['gpus'][0]))
                for child in parallel])
            argv=[str(config['behavior_python']),'-u',str(runner),'--parallel-specs',json.dumps(parallel,ensure_ascii=False),'--output',str(output)]
        resumed=dict(old,policy_identity=serve,evaluator=evaluate,
            resume_from=output.relative_to(self.root).as_posix(),resume_job_id=old['job_id'],
            resume_expected_digest=digest(output/'job.json'),recorded_episodes=len(plan['units'])-remaining,
            additional_episodes=remaining,resume_history=old.get('resume_history',[])+[
                dict(at=time.strftime('%Y-%m-%d %H:%M:%S'),remaining_units=remaining)])
        if parallel:
            resumed.update(parallel_environments=parallel,policy_identities=[serve]*len(parallel))
        return dict(argv=argv,command=shlex.join(argv),plan=resumed)

    def _stage_layout_preflight(self, environment_gpus):
        """Check each physical card for its own worker count, including resume."""
        from collections import Counter
        counts = Counter(environment_gpus)
        checks = [self._stage_gpu_preflight(gpu, count) for gpu, count in sorted(counts.items())]
        if len(checks) == 1:
            return checks[0]
        return dict(environments=len(environment_gpus), devices=checks)

    @staticmethod
    def _stage_gpu_preflight(gpu, environments):
        # Same measured free-memory floor as the existing single2 UI/native
        # admission: two real simulator workers must fit on this exact GPU.
        from workbench.jobs.benchmarks import local_gpus
        devices = local_gpus()
        device = next((g for g in devices if g['index'] == gpu), None)
        if environments not in (1, 2, 3):
            raise ValueError('unsupported stage environment count')
        minimum = {1: 10, 2: 24, 3: 45}[environments] * 1024
        if not device or device['free_mb'] < minimum:
            raise ValueError(f'stage GPU capacity unavailable: need {minimum} MiB free on GPU {gpu}')
        return dict(device, environments=environments, minimum_free_mb=minimum,
                    checked_at=time.strftime('%Y-%m-%d %H:%M:%S'))

    @staticmethod
    def _v12_config():
        """Resolve only explicit V1.2 paths; never reuse the 2025 runtime."""
        return {
            'python': Path(os.environ.get('V12_GROOT_PYTHON',
                '/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/.venv/bin/python')),
            'upstream': Path(os.environ.get('V12_GROOT_ROOT',
                '/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9')),
            'behavior_python': Path(os.environ.get('V12_BEHAVIOR_PYTHON',
                '/nvme3/envs/b1k2026-sim/bin/python')),
            'behavior_root': Path(os.environ.get('V12_BEHAVIOR_ROOT',
                '/nvme3/projects/GR00T/BEHAVIOR-1K-2026-a8247a8')),
            'checkpoint': Path(os.environ.get('V12_CHECKPOINT',
                '/nvme3/checkpoints/memory_vla/official-n17-radio/turning_on_radio_GR00T-checkpoint-150000')),
            'checkpoint_sha256': os.environ.get('V12_CHECKPOINT_SHA256',
                'cd97a22ff74bd91838350e18fe94b48e1902d407f1256f5d48eb20befe277dc3'),
            'task_metadata': Path(os.environ.get('V12_TASK_METADATA',
                '/nvme3/datasets/b1k2026-task0-task40/meta/tasks.jsonl')),
        }

    def _v12_paths_ready(self):
        config = self._v12_config()
        return all(path.is_file() if key.endswith('python') else path.is_dir()
                   for key, path in config.items()
                   if key in ('python', 'upstream', 'behavior_python', 'behavior_root', 'checkpoint'))

    def _act_prepare(self, request, *, continuation=None):
        """Prepare one evaluation against a ready, pinned official-ACT service."""
        from benchmarks.b1k2026.act import LEROBOT_REVISION, METHOD_FAMILY
        from benchmarks.b1k2026.act.workbench import (
            checkpoint_identity,
            next_act_evaluation_directory,
        )

        allowed = {
            'method_family', 'version', 'benchmark', 'protocol', 'task', 'instance',
            'rollouts', 'seed', 'gpu_index', 'policy_host', 'policy_port', 'run_tag',
            'notes', 'record_video', 'wait_for_gpu', 'attempt', 'language_mode',
            'model_role', 'checkpoint', 'checkpoint_sha256', 'engineering_only',
            'use_existing_policy', 'video_steps_per_render', 'native_diagnostics',
            'paired_instance_seeds',
        }
        unknown = set(request) - allowed
        if unknown:
            raise ValueError('ACT 不支持的评估参数：' + ', '.join(sorted(unknown)))
        if request.get('method_family') != METHOD_FAMILY:
            raise ValueError('ACT 评估必须显式指定 method_family=ACT')
        if request.get('benchmark') != 'b1k2026' or request.get('version') != METHOD_FAMILY:
            raise ValueError('ACT 评估只能使用独立 ACT family')
        if request.get('protocol') != v12_contracts.B1K2026:
            raise ValueError('ACT 必须使用现有 B1K-2026 WebSocket 评估协议')
        if request.get('task') != 'make_microwave_popcorn':
            raise ValueError('ACT 当前只接入 Task40')
        if request.get('model_role') not in (None, 'act'):
            raise ValueError('ACT 不能伪装成 GR00T official/self_trained 角色')
        if request.get('language_mode') not in (None, 'none'):
            raise ValueError('ACT 单任务基线不接收语言输入')
        if request.get('engineering_only') is not True:
            raise ValueError('ACT 当前仅用于工程闭环验收')
        if request.get('use_existing_policy') is not True:
            raise ValueError('ACT 评估必须选择已就绪的 ACT 推理服务')
        if request.get('native_diagnostics') not in (None, False):
            raise ValueError('ACT 首版不支持 GR00T L2/L3 原生诊断采样')
        if request.get('policy_endpoints') or request.get('instances') or request.get('environment_gpus'):
            raise ValueError('ACT 首版评估先使用一个共享服务和一个仿真环境')
        if request.get('wait_for_gpu') not in (None, False):
            raise ValueError('ACT 首版评估暂不支持排队等待 GPU')
        port = request.get('policy_port')
        host = request.get('policy_host')
        if (
            not isinstance(host, str)
            or not host.strip()
            or type(port) is not int
            or not 1024 <= port <= 65535
        ):
            raise ValueError('请选择已就绪的 ACT 推理服务地址和端口')
        observed = self.policy_resolver(host, port) if self.policy_resolver else None
        if not observed or observed.get('state') != 'ready':
            raise ValueError('所选 ACT 推理服务尚未就绪')
        if (
            observed.get('method_family') != METHOD_FAMILY
            or observed.get('method') != 'act'
            or observed.get('version') != METHOD_FAMILY
            or observed.get('task_name') != 'make_microwave_popcorn'
            or observed.get('protocol') != v12_contracts.B1K2026
        ):
            raise ValueError('所选服务不是可用于 Task40 的官方 ACT 服务')
        checkpoint_value = request.get('checkpoint')
        if not isinstance(checkpoint_value, str) or not checkpoint_value:
            raise ValueError('ACT 评估必须绑定确切 checkpoint')
        observed_path = (observed.get('checkpoint') or {}).get('path')
        remote_act = (observed.get('external_verifier') or {}).get('kind') == 'act'
        checkpoint = (
            dict(observed.get('training_identity') or {})
            if remote_act
            else checkpoint_identity(checkpoint_value)
        )
        if (
            observed_path != checkpoint['checkpoint']['path']
            or observed.get('checkpoint_sha256') != checkpoint['checkpoint_sha256']
            or request.get('checkpoint_sha256') != checkpoint['checkpoint_sha256']
        ):
            raise ValueError('ACT 推理服务与请求的 checkpoint 身份不一致')
        task_id = 40
        task = 'make_microwave_popcorn'
        instance = request.get('instance', 0)
        rollouts = request.get('rollouts', 1)
        seed = request.get('seed', B1K2026_EVAL_SEED)
        gpu = request.get('gpu_index', 0)
        attempt = request.get('attempt', 1)
        video_steps = request.get('video_steps_per_render', 24)
        record_video = request.get('record_video', True)
        if type(instance) is not int or not 0 <= instance < 20:
            raise ValueError('ACT public-test instance 必须为 0–19 的整数')
        if type(rollouts) is not int or rollouts < 1:
            raise ValueError('ACT 每环境回合数必须为正整数')
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('ACT 评估 seed 必须为 uint32 整数')
        if type(gpu) is not int or gpu < 0:
            raise ValueError('ACT 仿真 GPU 编号必须为非负整数')
        if type(attempt) is not int or not 1 <= attempt <= 99:
            raise ValueError('ACT attempt 必须为 1–99 的整数')
        if type(video_steps) is not int or video_steps < 1 or type(record_video) is not bool:
            raise ValueError('ACT 录像参数无效')
        note = request.get('notes')
        if not isinstance(note, str) or not 1 <= len(note.strip()) <= 200:
            raise ValueError('ACT 评估备注必须为 1–200 字符')
        config = self._v12_config()
        if not config['behavior_python'].is_file() or not config['behavior_root'].is_dir():
            raise ValueError('B1K-2026 仿真环境或源码尚未就绪')
        if continuation is not None:
            output = continuation['output']
        elif remote_act:
            evaluation_root = (
                self.root
                / 'Output/B1k2026/engineering/act-workbench-integration/runs'
                / checkpoint['run_id']
                / 'evaluations'
                / f"step{int(checkpoint['optimizer_step']):06d}"
                / f'task{task_id:03d}'
            )
            used = {
                int(path.name.removeprefix('eval'))
                for path in evaluation_root.glob('eval[0-9][0-9][0-9]*')
                if path.is_dir() and any(path.iterdir())
            }
            ordinal = 1
            while ordinal in used:
                ordinal += 1
            output = evaluation_root / f'eval{ordinal:03d}'
        else:
            output = next_act_evaluation_directory(checkpoint['checkpoint']['path'], task_id)
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            if continuation is None:
                raise ValueError('ACT 评估输出目录已被占用：' + str(output))
        else:
            output.mkdir(parents=True, exist_ok=True)
        eval_output = output
        if continuation is not None:
            env_number = max(
                [int(path.name[3:]) for path in output.glob('env*') if re.fullmatch(r'env[0-9]+', path.name)]
                or [0]
            ) + 1
            eval_output = output / f'env{env_number:02d}'
            eval_output.mkdir(exist_ok=True)
            rollouts = continuation['count']
            seed_cursor = continuation.get(
                'seed_cursor',
                continuation['old'].get('seed_cursor', continuation['old'].get('rollouts', 1)),
            )
            seed = (seed + seed_cursor) % 2**32
        language = dict(mode='none', text_prompt='')
        external_process = {
            key: observed[key] for key in ('pid', 'start_ticks', 'host', 'port')
        }
        spec = dict(observed['serve_spec'])
        spec['language'] = language
        spec['external_process'] = external_process
        endpoint = dict(observed, language=language, external_process=external_process)
        endpoint['checkpoint'] = dict(checkpoint['checkpoint'])
        endpoint['training_identity'] = checkpoint
        evaluation_data = b1k2026_evaluation_data_identity(config, task, task_id, instance)
        eval_spec = dict(
            version=METHOD_FAMILY,
            benchmark='b1k2026',
            group='act',
            task_name=task,
            protocol=v12_contracts.B1K2026,
            output=str(eval_output),
            instance_indices=[instance],
            num_rollouts=rollouts,
            num_envs=1,
            seed=seed,
            policy_identity=endpoint,
            argv=[
                str(config['behavior_python']),
                '-m',
                'omnigibson.eval.eval',
                '--task-name',
                task,
                '--mode',
                'public_test',
                '--instance-indices',
                str(instance),
                '--num-rollouts',
                str(rollouts),
                '--num-envs',
                '1',
                '--host',
                host,
                '--port',
                str(port),
                '--output-dir',
                str(eval_output),
                '--write-video',
            ],
            cwd=str(config['behavior_root']),
            control_mode='act_chunk_none_temporal_ensemble_off',
            rtc=False,
            timeout_multiplier=1.5,
            timeout_basis='human_demo_mean',
            evaluation_data=evaluation_data,
            video_steps_per_render=video_steps,
            video_fps=20,
            seed_stride=1,
            env={'CUDA_VISIBLE_DEVICES': str(gpu)},
        )
        if not record_video:
            eval_spec['argv'].remove('--write-video')
        from benchmarks.b1k2026.evaluation.parallel_specs import native_runner_path
        runner = native_runner_path(self.root)
        argv = [
            str(config['behavior_python']),
            '-u',
            str(runner),
            '--serve-spec',
            json.dumps(spec, ensure_ascii=False),
            '--eval-spec',
            json.dumps(eval_spec, ensure_ascii=False),
            '--output',
            str(output),
        ]
        if continuation is not None:
            parallel = [dict(
                serve_spec=spec,
                eval_spec=eval_spec,
                output=str(eval_output),
                instance=instance,
            )]
            argv = [
                str(config['behavior_python']),
                '-u',
                str(runner),
                '--parallel-specs',
                json.dumps(parallel, ensure_ascii=False),
                '--output',
                str(output),
            ]
        plan = dict(
            kind='b1k2026_websocket',
            version=METHOD_FAMILY,
            benchmark='b1k2026',
            display_version='ACT',
            method_family=METHOD_FAMILY,
            category='engineering',
            engineering_only=True,
            engineering_smoke=True,
            research_denominator_eligible=False,
            protocol=v12_contracts.B1K2026,
            task_id=task,
            group='act',
            instance=instance,
            rollouts=(
                continuation['completed'] + continuation['count']
                if continuation is not None
                else rollouts
            ),
            output=str(output),
            artifact_path=output.relative_to(self.root).as_posix(),
            gpus=[gpu],
            gpu_index=gpu,
            instances={str(gpu): [instance]},
            notes=note.strip(),
            policy_identity=spec,
            evaluator=eval_spec,
            source_revision=LEROBOT_REVISION,
            checkpoint_sha256=checkpoint['checkpoint_sha256'],
            rtc=False,
            official=False,
            model_role='act',
            attempt=attempt,
            seed=seed,
            evaluation_data=evaluation_data,
            evaluation_protocol=dict(
                timeout_multiplier=1.5,
                timeout_basis='human_demo_mean',
            ),
            language=language,
            use_existing_policy=True,
            request=dict(request),
            record_video=record_video,
            video_steps_per_render=video_steps,
            video_fps=20,
            video_speedup=video_steps * 20 / 30,
        )
        if continuation is not None:
            plan.update(
                resume_from=output.relative_to(self.root).as_posix(),
                resume_job_id=continuation['old']['job_id'],
                resume_expected_digest=continuation['expected_digest'],
                recorded_episodes=continuation['completed'],
                additional_episodes=continuation['count'],
                resume_history=continuation['old'].get('resume_history', []) + [dict(
                    at=time.strftime('%Y-%m-%d %H:%M:%S'),
                    completed=continuation['completed'],
                    additional_episodes=continuation['count'],
                    requested_episodes=continuation['completed'] + continuation['count'],
                    seed_cursor=seed_cursor,
                )],
            )
        return dict(argv=argv, command=shlex.join(argv), plan=plan)

    def _parallel_environment_counts(self, stage_selection):
        # Three complete environments are opt-in so remote execution can use
        # the 4+3+3 allocation without widening the local evaluation gate.
        if stage_selection is not None:
            return (2, 3, 4)
        if getattr(self, 'complete_three_environment_evaluation', False):
            return (2, 3)
        return (2, 4)

    def _full_engineering_smoke(self, request, *, stage_selection, policy_only, continuation):
        smoke = request.get('engineering_smoke', False)
        identity = request.get('engineering_id')
        if stage_selection is not None or policy_only or (smoke is False and identity is None):
            return None
        if (smoke is not True or not isinstance(identity, str)
                or not re.fullmatch(r'eng[0-9]{3,}', identity)):
            raise ValueError('full engineering smoke requires an independent engineering_id')
        if (request.get('task') != 'make_microwave_popcorn'
                or type(request.get('rollouts')) is not int or request['rollouts'] != 1
                or request.get('policy_endpoints') is not None or continuation is not None):
            raise ValueError('full engineering smoke requires one new single-environment Task40 rollout')
        from workbench.experiments.engineering_catalog import engineering_catalog
        engineering_catalog(self.root, identity)
        return dict(category='engineering', engineering_smoke=True,
                    engineering_id=identity, research_denominator_eligible=False)

    def _v12_prepare(self, request, *, policy_only=False, continuation=None):
        from benchmarks.b1k2026.artifact_paths import next_task_eval_directory
        # Resolve before allocating output or contacting a policy. A full
        # selection remains the old native request; partial execution requires
        # independent physical acceptance and is deliberately unavailable.
        from benchmarks.b1k2026.task40_controls import validate_request, verify_service, KEYS, K16, stage_k16_request
        request = stage_k16_request('evaluation', request)
        selected = validate_request('evaluation', request)
        if selected and (policy_only or continuation):
            raise ValueError('full Task40 controls require a new complete evaluation')
        if selected and 'environment_rollouts' in request:
            from .full_scene_protocol import validate_mux_task40_allocation
            validate_mux_task40_allocation(request, full=True)
        stage_selection = None
        stage_registry = None
        stage_request = request.get('stage_selection')
        if 'stage_selection' in request:
            from benchmarks.b1k2026.stages.registry import StageRegistry
            from benchmarks.b1k2026.stages.request import resolve_stage_request
            task_id = B1K2026_TASK_IDS.get(request.get('task'))
            if task_id is None:
                raise ValueError('stage selection requires an explicit supported task')
            root = Path(os.environ.get('B1K2026_STAGE_REGISTRY_ROOT',
                str(self.root / 'outputs/b1k2026_stage_registry'))).resolve()
            registry = StageRegistry.load(root / f'task{task_id:03d}.json')
            stage_selection = resolve_stage_request(registry, request['stage_selection'], task_id=task_id,
                                  kind='eval', execution_verified=True)
            if stage_selection is not None:
                # Exact requested capture is validated once the instance is resolved.
                if policy_only or continuation or task_id != 40:
                    raise ValueError('native stage diagnostics require a new Task40 evaluation')
                stage_registry = registry
            request = {k: v for k, v in request.items() if k != 'stage_selection'}
        from .stage_shards import layout as stage_layout
        # This is opt-in; legacy endpoints/instances requests retain their per-worker semantics.
        lanes=stage_layout(request,stage_request)
        if lanes is not None:
            if policy_only or continuation or stage_selection is None:
                raise ValueError('certified stage lanes require a fresh evaluation')
            request=dict(request, num_envs=len(lanes),instance=lanes[0][0][0],
                         rollouts=sum(n for lane in lanes for _,_,n in lane),
                         seed=request.get('seed', B1K2026_EVAL_SEED))
            lanes=stage_layout(request,stage_request)
        allowed = {'num_envs','version', 'protocol', 'task', 'instance', 'rollouts', 'seed', 'gpu_index',
                   'policy_host', 'policy_port', 'run_tag', 'notes', 'record_video',
                   'wait_for_gpu', 'attempt', 'language_mode', 'model_role', 'checkpoint',
                   'checkpoint_sha256', 'engineering_only', 'benchmark', 'use_existing_policy'}
        allowed.update({'policy_endpoints', 'instances', 'environment_gpus', 'video_steps_per_render', 'environment_rollouts'})
        allowed.update({'engineering_smoke', 'engineering_id', 'diagnostic_capture', 'native_diagnostics', 'execution_steps', 'stage_budget_steps', 'door_condition', 'capture_job_id', 'recovery_mode', 'action_mux', 'stage_gripper_intervention', 'navigation_observation_mode', 'gripper_te_mode', 'stage_chunk_ack'})
        allowed.update({"benchmark_branch", "benchmark_commit", "paired_instance_seeds", "stage_base_pose"})
        allowed.update(KEYS)
        expected_chunk=request.get('expected_stage_chunk_sha256')
        if 'expected_stage_chunk_sha256' in request:
            if request.get('stage_chunk_ack') is not True or not isinstance(expected_chunk,str) or not re.fullmatch(r'[a-f0-9]{64}',expected_chunk):
                raise ValueError('invalid stage chunk prepare digest')
            request={k:v for k,v in request.items() if k!='expected_stage_chunk_sha256'}
        if 'stage_chunk_ack' in request:
            from .stage_runner import validate_stage_chunk_request
            validate_stage_chunk_request(request,stage_request)
            if policy_only or continuation or stage_selection is None:
                raise ValueError('stage chunk requires a new independent stage')
        if 'stage_base_pose' in request:
            from .stage_runner import validate_base_pose_request
            if policy_only or continuation or stage_selection is None:
                raise ValueError('stage_base_pose requires a new independent stage evaluation')
            request['stage_base_pose'] = validate_base_pose_request(request,
                execution=stage_selection.execution, stage_ids=stage_selection.stage_ids)
        from benchmarks.b1k2026.inference.workbench import validate_gripper_te_eval_request
        gripper_mode = validate_gripper_te_eval_request(request, stage_request)
        if gripper_mode is not None and (policy_only or continuation or stage_selection is None):
            raise ValueError('gripper TE requires a new frozen stage evaluation')
        benchmark_source = None
        benchmark_hashes = None
        if "benchmark_branch" in request or "benchmark_commit" in request:
            # First acceptance path: a single independent engineering stage,
            # existing policy, no official scores, no resume or bound capture.
            if (policy_only or continuation or stage_selection is None
                    or stage_selection.execution != "independent"
                    or len(stage_selection.stage_ids) != 1
                    or request.get("rollouts") != 1
                    or request.get("engineering_smoke") is not True
                    or request.get("native_diagnostics") is not False
                    or request.get("diagnostic_capture", False) is not False
                    or request.get("use_existing_policy") is not True
                    or request.get("policy_endpoints") is not None):
                raise ValueError("benchmark branch requires one new independent engineering stage with existing policy and native diagnostics disabled")
            from .benchmark_source import pin_source
            from .stage_bundle import EXECUTION_SOURCES
            benchmark_source, benchmark_hashes = pin_source(
                self.root, request.get("benchmark_branch"), request.get("benchmark_commit"),
                EXECUTION_SOURCES)
        expected_window_binding=request.get("expected_navigation_observation_sha256")
        expected_pose_binding=request.get('expected_stage_base_pose_sha256')
        if 'expected_stage_base_pose_sha256' in request:
            if ('stage_base_pose' not in request or not isinstance(expected_pose_binding,str)
                    or not re.fullmatch(r'[a-f0-9]{64}',expected_pose_binding)):
                raise ValueError('invalid base pose prepare binding')
            request={k:v for k,v in request.items() if k!='expected_stage_base_pose_sha256'}
        if "expected_navigation_observation_sha256" in request:
            if ("navigation_observation_mode" not in request or not isinstance(expected_window_binding,str)
                    or not re.fullmatch(r"[a-f0-9]{64}",expected_window_binding)):
                raise ValueError("invalid navigation observation prepare binding")
            request={k:v for k,v in request.items() if k!="expected_navigation_observation_sha256"}
        navigation_window = request.get("navigation_observation_mode")
        if "navigation_observation_mode" in request:
            from .stage_runner import validate_navigation_window_request
            if policy_only or continuation or stage_selection is None or stage_selection.language != "task":
                raise ValueError("new exact Task40 navigation observation only")
            validate_navigation_window_request(request,execution=stage_selection.execution,stage_ids=stage_selection.stage_ids)
        if "stage_gripper_intervention" in request:
            from .stage_runner import validate_stage_gripper_scope
            if (request.get("stage_gripper_intervention") is None or policy_only or continuation
                    or stage_selection is None or request.get("engineering_only") is not True
                    or request.get("native_diagnostics") is not False
                    or not request.get("capture_job_id") or request.get("use_existing_policy") is not True
                    or request.get("action_mux") is not None or request.get("execution_steps") is not None
                    or request.get("door_condition") is not None or request.get("recovery_mode") is not None
                    or request.get("diagnostic_capture") or benchmark_source is not None):
                raise ValueError("stage gripper intervention requires new engineering-only captured open-door, native diagnostics off and unmodified native service without Mux/recovery")
            request["stage_gripper_intervention"] = validate_stage_gripper_scope(
                request["stage_gripper_intervention"], execution=stage_selection.execution,
                stage_ids=stage_selection.stage_ids)
        if "recovery_mode" in request and (
                request["recovery_mode"] not in ("native-v1", "feedback-v1")
                or stage_selection is None or stage_selection.execution != "independent"
                or list(stage_selection.stage_ids) != ["task040_8f4e844fcf43"]
                or not request.get("capture_job_id") or not request.get("stage_budget_steps")
                or request.get("door_condition") is not None or request.get("diagnostic_capture")
                or request.get("native_diagnostics") is not False):
            raise ValueError("recovery mode requires an independent, fixed door opening video protocol")
        if 'capture_job_id' in request and stage_selection is None:
            raise ValueError('capture_job_id requires a stage evaluation')
        if 'door_condition' in request and stage_selection is None:
            raise ValueError('door_condition requires an independent grasp evaluation')
        if 'stage_budget_steps' in request and stage_selection is None:
            raise ValueError('stage_budget_steps requires a stage evaluation')
        unknown = set(request) - allowed
        if unknown:
            raise ValueError('B1K-2026 不支持的启动参数：' + ', '.join(sorted(unknown)))
        from benchmarks.b1k2026.inference.workbench import (
            action_mux_settings_from_service,
            normalize_action_mux_config,
            action_mux_service_spec,
        )
        action_mux = normalize_action_mux_config(request.get('action_mux'))
        if 'action_mux' in request:
            request = dict(request)
            if action_mux is None:
                request.pop('action_mux')
            else:
                request['action_mux'] = action_mux
        if action_mux is not None:
            if request.get('recovery_mode') or benchmark_source is not None:
                raise ValueError('Action Mux cannot combine recovery or historical source overrides')
            if request.get('execution_steps') is not None:
                raise ValueError('Action Mux cannot be combined with cached action-chunk execution')
            # Each native connection already owns a wrapper and a Mux. Only
            # admit explicitly registered shared Task40 comparisons.
            if any(k in request for k in ('policy_endpoints', 'instances', 'environment_gpus', 'environment_rollouts')):
                from .full_scene_protocol import validate_mux_task40_allocation
                if request.get('engineering_only') is not True or continuation or policy_only:
                    raise ValueError('Action Mux parallel execution requires a new engineering evaluation')
                validate_mux_task40_allocation(request, full=stage_selection is None)
        full_smoke = self._full_engineering_smoke(request, stage_selection=stage_selection,
            policy_only=policy_only, continuation=continuation)
        version = canonical_version(request.get('version'))
        if version not in v12_contracts.B1K2026_VERSIONS:
            raise ValueError('B1K-2026 requires an exact registered V0 version')
        version_root = self.root / 'Output/B1k2026/v0' / version_folder(version)
        if request.get('benchmark', 'b1k2026') != 'b1k2026':
            raise ValueError('V0_0 belongs exclusively to benchmark b1k2026')
        if request.get('protocol') != v12_contracts.B1K2026:
            raise ValueError('V0.0 必须使用原生 B1K-2026 WebSocket 协议')
        existing = request.get('use_existing_policy', False)
        if type(existing) is not bool:
            raise ValueError('use_existing_policy 必须为开关')
        host = request.get('policy_host', '127.0.0.1')
        port = request.get('policy_port', 8000)
        observed = self.policy_resolver(host, port) if existing and self.policy_resolver else None
        remote = bool(observed and observed.get('external_verifier'))
        role = request.get('model_role', 'official')
        if role not in ('official', 'self_trained'):
            raise ValueError('model_role must be official or self_trained')
        task = request.get('task', 'turning_on_radio')
        if task not in B1K2026_TASK_IDS:
            raise ValueError('unsupported B1K-2026 task')
        task_id = B1K2026_TASK_IDS[task]
        if role == 'official' and version != 'V_0_0':
            raise ValueError('official reference belongs to V0.0')
        if role == 'official' and task != 'turning_on_radio':
            raise ValueError('官方 radio 权重只允许 turning_on_radio')
        if role == 'official' and any(k in request for k in ('checkpoint', 'checkpoint_sha256')):
            raise ValueError('official radio checkpoint is fixed; use the explicit self_trained role')
        training = None
        if role == 'self_trained':
            from benchmarks.b1k2026.data.audit import TASKS
            if request.get('engineering_only') is not True:
                raise ValueError('self-trained evaluation is engineering-only until real acceptance')
            if task not in TASKS.values() or not request.get('checkpoint') or not request.get('checkpoint_sha256'):
                raise ValueError('explicit supported task and exact self-trained checkpoint/hash required')
            checkpoint = Path(request['checkpoint']).resolve(strict=not remote)
            if not checkpoint.is_relative_to(version_root):
                raise ValueError('new B1K-2026 evaluations require a canonical Output/B1k2026 checkpoint; legacy output is read-only')
            if remote:
                training = observed.get('training_identity')
                if (not training or observed.get('checkpoint', {}).get('path') != str(checkpoint)
                        or training.get('checkpoint_sha256') != request['checkpoint_sha256']):
                    raise ValueError('远端 checkpoint 必须与所选已就绪服务完全一致')
            else:
                training = v12_contracts.inspect_inference_checkpoint(checkpoint)
                if training['checkpoint_sha256'] != request['checkpoint_sha256']:
                    raise ValueError('published checkpoint identity mismatch')
            if training.get('version') != version:
                raise ValueError('requested version and checkpoint version differ')
            task_index = next(i for i, name in TASKS.items() if name == task)
            if task_index not in training['tasks']:
                raise ValueError('requested task was not in this training manifest')
            if not policy_only:
                from benchmarks.b1k2026.training_scope import checkpoint_scope, enforce_scope
                scope = observed.get('training_scope') if remote else checkpoint_scope(checkpoint, training)
                # Old remote services can be reused only after the remote adapter
                # has resolved their exact published scope. Never trust request labels.
                enforce_scope(scope, stage_request if stage_selection is not None else None, task_index)
        instance = request.get('instance', 0)
        rollouts = request.get('rollouts', 5 if stage_selection is not None else 1)
        gpu = request.get('gpu_index', 0)
        if type(instance) is not int or not 0 <= instance < 20:
            raise ValueError('public-test instance 必须为 0–19 的整数')
        if type(rollouts) is not int or rollouts < 1:
            raise ValueError('每环境回合数必须为正整数')
        video_steps = request.get('video_steps_per_render', 24)
        record_video = request.get('record_video', True)
        if type(video_steps) is not int or video_steps < 1 or type(record_video) is not bool:
            raise ValueError('录像开关及每帧步数无效')
        if type(gpu) is not int or gpu < 0:
            raise ValueError('GPU 编号必须为非负整数')
        attempt = request.get('attempt', 1)
        if type(attempt) is not int or not 1 <= attempt <= 99:
            raise ValueError('attempt 必须为 1–99 的整数')
        seed = request.get('seed', B1K2026_EVAL_SEED)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('B1K-2026 evaluation seed must be an integer in [0, 2**32)')
        paired_instance_seeds = request.get('paired_instance_seeds')
        paired_resume_instances = (continuation.get('paired_resume_instances')
                                   if continuation is not None else None)
        if paired_instance_seeds is not None:
            if task != 'make_microwave_popcorn' or stage_selection is not None:
                raise ValueError('paired_instance_seeds is only supported for complete public Task40 evaluations')
            from .full_scene_protocol import (
                validate_paired_instance_seeds, validate_paired_resume_instances)
            paired_instance_seeds = validate_paired_instance_seeds(tuple(range(301, 311)), paired_instance_seeds)
            if paired_resume_instances is not None:
                paired_resume_instances = validate_paired_resume_instances(
                    paired_resume_instances, paired_instance_seeds)
                if len(paired_resume_instances) != continuation['count']:
                    raise ValueError('paired resume scene count differs from its frozen continuation budget')
            elif (continuation is None and request.get('policy_endpoints') is None
                  and (rollouts != 10 or instance != 0)):
                raise ValueError('single-environment paired Task40 evaluation requires the first slot and all ten frozen scenes')
        elif paired_resume_instances is not None:
            raise ValueError('paired resume scenes require the frozen paired seed map')
        language_mode = request.get('language_mode', 'official_default')
        if training:
            if 'language_mode' in request and language_mode != training['language_mode']:
                raise ValueError('evaluation language must match the training manifest')
            language_mode = training['language_mode']
        if language_mode not in ('official_default', 'task_description', 'native_tasks') or (not training and language_mode == 'native_tasks'):
            raise ValueError('language_mode 必须为 official_default 或 task_description')
        config = self._v12_config()
        paths_ready = (config['python'].is_file() and config['upstream'].is_dir()) if policy_only else self._v12_paths_ready()
        if not paths_ready:
            raise ValueError('N1.7/B1K2026 独立环境或源码尚未就绪')
        language = dict(mode=language_mode, text_prompt=v12_contracts.OFFICIAL_DEFAULT_PROMPT)
        if training:
            language = dict(mode=language_mode, task_index=task_index,
                text_prompt=training['task_prompts'][str(task_index)],
                data_manifest_sha256=training['data_manifest_sha256'])
            if not language['text_prompt'].strip():
                raise ValueError('empty training task prompt')
        elif language_mode == 'task_description':
            metadata = config['task_metadata']
            raw = metadata.read_bytes()
            tasks = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
            radio = [t for t in tasks if t.get('task_index') == 0]
            if len(radio) != 1 or radio[0].get('task_name') != 'turning_on_radio' or radio[0].get('task') != v12_contracts.RADIO_TASK_DESCRIPTION:
                raise ValueError('Task0 任务语言元数据不匹配')
            language.update(text_prompt=radio[0]['task'], task_index=0,
                            metadata=str(metadata), metadata_sha256=hashlib.sha256(raw).hexdigest())
        if continuation:
            output = continuation['output']
        elif training:
            output = next_task_eval_directory(checkpoint, task_id)
        else:
            output = next_task_eval_directory(version_root, task_id, official=True)
        endpoint = dict(host=host, port=port, state='ready', version=version,
                        benchmark='b1k2026',
                        method='official', task_name='turning_on_radio', protocol=v12_contracts.B1K2026,
                        checkpoint_sha256=config['checkpoint_sha256'])
        if remote:
            spec = dict(observed['serve_spec'])
            if (spec.get('version') != version or spec.get('task_name') != task or spec.get('method') != role
                    or spec.get('checkpoint_sha256') != request.get('checkpoint_sha256', config['checkpoint_sha256'])):
                raise ValueError('所选远端服务与请求的任务、权重或来源不一致')
            endpoint.update(method=spec['method'], task_name=spec['task_name'],
                            checkpoint_sha256=spec['checkpoint_sha256'], training_identity=training)
        elif training:
            spec = v12_contracts.trained_serve_spec(
                python=config['python'],upstream=config['upstream'],checkpoint=checkpoint,
                host=host,port=port,gpu_index=gpu,task_index=task_index,
                verified_sha256=request['checkpoint_sha256'])
            endpoint.update(method='self_trained',task_name=task,
                            checkpoint_sha256=spec['checkpoint_sha256'],training_identity=training)
        else:
            spec = v12_contracts.official_serve_spec(
                python=config['python'], upstream=config['upstream'], checkpoint=config['checkpoint'],
                host=host, port=port, gpu_index=gpu,
                verified_radio_sha256=config['checkpoint_sha256'])
        spec['language'] = language
        if action_mux is not None and not existing:
            spec = action_mux_service_spec(spec, action_mux, self.root)
        if policy_only:
            return spec
        if existing:
            if not observed or any(observed.get(k) != spec.get(k) for k in
                    ('protocol', 'benchmark', 'version', 'method', 'task_name', 'checkpoint_sha256', 'language')):
                raise ValueError('请选择权重、任务和指令一致的已就绪 N1.7 推理服务')
            spec = dict(observed['serve_spec'], external_process={
                k: observed[k] for k in ('pid', 'start_ticks', 'host', 'port')})
            if remote:
                spec['external_verifier'] = observed['external_verifier']
            endpoint.update(observed)
        from benchmarks.b1k2026.inference.action_chunk import gripper_te_identity
        verify_service(spec, selected, stage_chunk=request.get('stage_chunk_ack') is True)
        if selected and (not observed or observed.get('state') != 'ready'):
            raise ValueError('full Task40 controls require a ready matching policy')
        if gripper_te_identity(spec) != gripper_mode:
            raise ValueError('selected inference service gripper TE mode does not match the explicit evaluation mode')
        if gripper_mode is not None and (spec.get('control_mode') != 'temporal_ensemble'
                or spec.get('execution_steps') is not None or spec.get('rtc') is not False
                or spec.get('session_isolation') != 'connection-v1'
                or not spec.get('gripper_te_output')):
            raise ValueError('gripper TE service identity is incomplete')
        if request.get('stage_base_pose') is not None and (not observed or observed.get('state')!='ready'):
            raise ValueError('base pose requires an actual ready policy service')
        if action_mux_settings_from_service(spec) != action_mux:
            raise ValueError('所选推理服务与评估 Action Mux 模式或阈值不一致')
        from .full_scene_protocol import validate_aa_evaluation
        validate_aa_evaluation(request, spec, stage=stage_selection is not None, continuation=continuation)
        if action_mux is not None and request.get('policy_endpoints') is not None:
            if (spec.get('session_isolation') != 'connection-v1'
                    or spec['action_mux'].get('control_port') is not None):
                raise ValueError('parallel Action Mux requires isolated connections without a fixed control port')
        from .native_diagnostic_contract import CAPABILITY, evaluation_config, routine_config
        capture_request = dict(request, native_diagnostics=False) if selected else request
        native_capture = evaluation_config(capture_request, spec, existing=existing,
            stage=stage_selection is not None, continuation=continuation['old'] if continuation else None)
        from benchmarks.b1k2026.inference.action_chunk import execution_identity, validate_execution_steps
        if 'execution_steps' in request:
            validate_execution_steps(request['execution_steps'])
            if not existing or request.get('engineering_only') is not True:
                raise ValueError('action chunk requires an existing ready engineering policy')
            expected_execution = ('receeding_horizon', request['execution_steps'])
        else:
            expected_execution = ('receeding_horizon', 16) if selected and selected[K16] else ('temporal_ensemble', None)
        from .stage_runner import REAL_NAV_ANCHOR
        if navigation_window==REAL_NAV_ANCHOR:
            from .stage_runner import real_anchor_policy_identity
            if not observed or observed.get('state')!='ready' or spec.get('gripper_te_mode') is not None:
                raise ValueError('real anchor requires an observed unmodified ready TE policy')
            real_anchor_policy_identity(spec)
        if navigation_window is not None and (spec.get("control_mode")!="temporal_ensemble"
                or spec.get("execution_steps") is not None or language["mode"]!="task_description"):
            raise ValueError("navigation observation requires the original task-description and native one-action TE policy")
        if execution_identity(spec) != expected_execution:
            raise ValueError('所选推理服务动作执行模式不匹配；请显式指定 execution_steps')
        if spec.get('execution_steps') is not None:
            if request.get('stage_chunk_ack') is not True and spec.get('stage_chunk_ack') is not request.get('stage_chunk_ack'):
                raise ValueError('stage chunk policy/evaluation ACK identity mismatch')
            if stage_selection is not None:
                if request.get('stage_chunk_ack') is not True:
                    raise ValueError('action chunk stage evaluation requires independent stage certification')
                if not observed or observed.get('state') != 'ready':
                    raise ValueError('stage chunk requires an actual ready policy')
            if native_capture:
                raise ValueError('action chunk engineering comparison requires explicit native_diagnostics=false until replan-aligned evidence is validated')
        if request.get('stage_chunk_ack') is True and execution_identity(spec)!=('receeding_horizon',16):
            raise ValueError('stage chunk requires exact K16 policy')
        if native_capture and not existing:
            spec['native_diagnostics_capability'] = CAPABILITY
            spec['native_diagnostic_output'] = str(self.root / 'outputs/shared/native_diagnostics' / (str(port)+'-'+spec['checkpoint_sha256']))
        if native_capture and native_capture.get('action_sensitivity'):
            if existing or continuation or rollouts!=1 or version not in ('V_0_0','V_0_2') or request.get('policy_endpoints') is not None:
                raise ValueError('动作敏感性仅限新建独立 V0.0/V0.2 单回合诊断服务，不复用服务或续跑')
        bound_capture = request.get('diagnostic_capture', False)
        if type(bound_capture) is not bool:
            raise ValueError('diagnostic_capture must be a boolean')
        if bound_capture != (spec.get('residual_diagnostic') == 'bound'):
            raise ValueError('diagnostic capture must match the explicitly selected bound inference service')
        if bound_capture and (not existing or not training or version != 'V_0_1' or stage_selection is None
                or continuation or rollouts != 1 or request.get('policy_endpoints') is not None
                or request.get('engineering_smoke') is not True or not record_video):
            raise ValueError('first bound diagnostic mode requires one new recorded Task40 engineering stage unit with a ready bound service')
        if not continuation and output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError('B1K-2026 评估输出必须是全新目录：' + str(output))
        output.mkdir(parents=True, exist_ok=True)
        prior_pair_outputs = set()
        if paired_resume_instances is not None:
            prior_plan = continuation['old']
            prior_children = prior_plan.get('parallel_environments') or []
            prior_paths = [child.get('output') for child in prior_children if child.get('output')]
            if not prior_paths:
                prior_paths = [(prior_plan.get('evaluator') or {}).get('output')]
            prior_env_numbers = []
            for value in prior_paths:
                if not value:
                    continue
                previous = Path(value).resolve()
                if previous == output.resolve():
                    continue
                if (not previous.is_relative_to(output.resolve())
                        or not re.fullmatch(r'env[0-9]+', previous.name)):
                    raise ValueError('frozen paired resume output is outside its allocated environment directory')
                prior_pair_outputs.add(previous)
                prior_env_numbers.append(int(previous.name[3:]))
            env_number = max(prior_env_numbers or [0]) + 1
        else:
            env_number = max([int(p.name[3:]) for p in output.glob('env*') if re.fullmatch(r'env[0-9]+', p.name)] or [0]) + 1
        eval_output = output / f'env{env_number:02d}' if continuation else output
        if continuation:
            if (paired_resume_instances is not None and eval_output.exists()
                    and eval_output.resolve() not in prior_pair_outputs and any(eval_output.iterdir())):
                raise ValueError('paired resume output environment already contains unbound data')
            eval_output.mkdir(exist_ok=True)
            rollouts = continuation['count']
        seed_cursor = continuation['old'].get('seed_cursor', continuation['old'].get('rollouts', 1)) if continuation else 0
        if continuation and 'seed_cursor' in continuation:
            seed_cursor = continuation['seed_cursor']
        effective_seed = (seed if paired_resume_instances is not None
                          else (seed + seed_cursor) % 2**32)
        evaluation_data = b1k2026_evaluation_data_identity(config, task, task_id, instance)
        eval_spec = (v12_contracts.trained_eval_spec if training else v12_contracts.official_eval_spec)(
            python=config['behavior_python'], behavior_root=config['behavior_root'], output=eval_output,
            endpoint=endpoint, instance=instance, rollouts=rollouts, seed=effective_seed)
        eval_spec['control_mode'] = spec.get('control_mode', 'temporal_ensemble')
        if selected:
            eval_spec.update(selected)
        if gripper_mode is not None:
            eval_spec['gripper_te_mode'] = gripper_mode
        if action_mux is not None:
            eval_spec['action_mux'] = action_mux
        if spec.get('execution_steps') is not None:
            eval_spec['execution_steps'] = spec['execution_steps']
        eval_spec['evaluation_data'] = evaluation_data
        if native_capture:
            eval_spec.update(native_diagnostics=native_capture,owner_output=str(output))
        eval_spec['env'] = {'CUDA_VISIBLE_DEVICES': str(gpu)}
        eval_spec.update(video_steps_per_render=video_steps, video_fps=20, seed_stride=1)
        if paired_instance_seeds is not None:
            eval_spec['paired_instance_seeds'] = paired_instance_seeds
        if paired_resume_instances is not None:
            eval_spec['paired_resume_instances'] = list(paired_resume_instances)
        if not record_video:
            eval_spec['argv'].remove('--write-video')
        note = request.get('notes') or (None if training else 'B1K-2026 / V0_0 / N1.7：official radio, RTC off')
        if not isinstance(note, str) or not 1 <= len(note) <= 200:
            raise ValueError('B1K-2026 notes 必须是 1–200 字符')
        plan = dict(kind='b1k2026_websocket', version=version,
                    benchmark='b1k2026', display_version=spec['display_version'],
                    method_family=v12_contracts.B1K2026_FAMILY,
                    protocol=v12_contracts.B1K2026, task_id=task, group=role,
                    instance=instance, rollouts=rollouts, output=str(output),
                    gpus=[gpu], gpu_index=gpu, instances={str(gpu): [instance]}, notes=note,
                    policy_identity=spec, evaluator=eval_spec,
                    source_revision=spec['source']['revision'],
                    checkpoint_sha256=spec['checkpoint_sha256'], rtc=False,
                    official=not bool(training), model_role=role)
        if selected:
            plan.update(task40_controls=selected, category='engineering', engineering_only=True,
                        research_denominator_eligible=False)
        plan['artifact_path'] = output.relative_to(self.root).as_posix()
        plan['control_mode'] = spec.get('control_mode', 'temporal_ensemble')
        if gripper_mode is not None:
            plan.update(gripper_te_mode=gripper_mode, category='engineering',
                        engineering_only=True, research_denominator_eligible=False)
        if action_mux is not None:
            plan['action_mux'] = action_mux
            if request.get('engineering_only') is True:
                plan.update(category='engineering', engineering_only=True,
                            research_denominator_eligible=False)
        if spec.get('execution_steps') is not None:
            plan.update(execution_steps=spec['execution_steps'], category='engineering',
                        engineering_only=True, research_denominator_eligible=False)
        if native_capture:
            plan['native_diagnostics'] = native_capture
        plan.update(attempt=attempt, seed=seed, evaluation_data=evaluation_data,
                    evaluation_protocol=dict(timeout_multiplier=1.5, timeout_basis='human_demo_mean'),
                    language=language, use_existing_policy=existing, request=dict(request),
                    record_video=record_video, video_steps_per_render=video_steps,
                    video_fps=20, video_speedup=video_steps * 20 / 30)
        # Freeze even disabled sampling; a continuation must not silently
        # inherit a new service's default diagnostics.
        plan['request']['native_diagnostics'] = native_capture or False
        from benchmarks.b1k2026.evaluation.parallel_specs import native_runner_path
        runner = native_runner_path(self.root)
        argv = [str(config['behavior_python']), '-u', str(runner),
                '--serve-spec', json.dumps(spec, ensure_ascii=False),
                '--eval-spec', json.dumps(eval_spec, ensure_ascii=False),
                '--output', str(eval_output)]
        endpoints = request.get('policy_endpoints')
        instances = request.get('instances')
        if lanes is not None:
            endpoints=[dict(host=host,port=port) for _ in lanes]
            instances=[lane[0][0] for lane in lanes]
        from benchmarks.b1k2026.inference.sessions import check_capacity
        consumer_rows = (
            self._evaluation_consumers_for_capacity()
            if hasattr(self, '_evaluation_consumers_for_capacity')
            else self.snapshot()
        )
        active = [
            j for j in consumer_rows
            if j.get('state') in ('running', 'starting', 'queued', 'stopping')
        ]
        if existing and endpoints is None:
            check_capacity([spec], active)
        if endpoints is None and lanes is None and any(k in request for k in ('instances', 'environment_gpus', 'environment_rollouts')):
            raise ValueError('多环境实例和 GPU 必须与推理端点一起指定')
        if endpoints is not None:
            stage_dual = stage_selection is not None
            if (not existing or not isinstance(endpoints, list)
                    or len(endpoints) not in ((1,2) if lanes is not None else self._parallel_environment_counts(stage_selection))
                    or not isinstance(instances, list) or len(instances) != len(endpoints)
                    or any(type(i) is not int or not 0 <= i < 20 for i in instances)
                    or (not stage_dual and len(set(instances)) != len(instances))):
                raise ValueError('多环境评估须指定 2 或 4 个服务会话及不同的公共测试实例')
            count = len(endpoints)
            environment_gpus = request.get('environment_gpus', [gpu] * count)
            if (not isinstance(environment_gpus, list) or len(environment_gpus) != count
                    or any(type(g) is not int or g < 0 for g in environment_gpus)):
                raise ValueError('每个评估环境必须指定有效仿真 GPU')
            if stage_dual and ((request.get('recovery_mode') and environment_gpus != [gpu]*count)
                    or instances[0] != instance or endpoints != [{'host':host,'port':port}]*count):
                raise ValueError('stage diagnostics require shared GPU and model service')
            quotas = request.get('environment_rollouts')
            if quotas is not None:
                from .auto_evaluation import stage_environment_quotas
                if (count not in (2, 3, 4)
                        or (continuation and paired_resume_instances is None)
                        or not isinstance(quotas, list)
                        or len(quotas) != count or any(type(q) is not int or q < 1 for q in quotas)
                        or quotas != stage_environment_quotas(sum(quotas), count)
                        or (request.get('rollouts') if continuation else rollouts) != quotas[0]):
                    raise ValueError('invalid per-environment rollout allocation')
            elif lanes is not None:
                quotas=[sum(n for _,_,n in lane) for lane in lanes]
            elif stage_dual and count == 3:
                raise ValueError('three environments require explicit per-environment rollouts')
            if paired_instance_seeds is not None and stage_selection is None:
                from .full_scene_protocol import rollout_instances
                if sorted(instances) != list(range(count)):
                    raise ValueError('paired Task40 environment slots must retain the frozen ordered indices')
                paired_quotas = quotas if quotas is not None else [rollouts] * count
                if continuation is None:
                    allocated = [rollout_instances(tuple(range(301, 311)), [301 + slot], rollout,
                        count, distinct=True)[0]
                        for slot, quota in enumerate(paired_quotas) for rollout in range(quota)]
                    if sorted(allocated) != list(range(301, 311)):
                        raise ValueError('paired Task40 environment quotas must cover each frozen scene exactly once')
            parallel = []
            if endpoints[0] != {'host': host, 'port': port}:
                raise ValueError('第一路服务必须与当前选择的模型服务一致')
            for slot, (choice, env_instance) in enumerate(zip(endpoints, instances)):
                if (not isinstance(choice, dict) or set(choice) != {'host', 'port'}
                        or not isinstance(choice['host'], str) or not choice['host'].strip()
                        or type(choice['port']) is not int or not 1 <= choice['port'] <= 65535):
                    raise ValueError('评估环境的推理端点无效')
                observed_policy = observed if choice == {'host': host, 'port': port} else self.policy_resolver(choice['host'], choice['port'])
                if (not observed_policy or observed_policy.get('state') != 'ready'
                        or any(observed_policy.get(k) != spec.get(k) for k in
                               ('protocol', 'benchmark', 'version', 'method', 'task_name', 'checkpoint_sha256', 'language'))):
                    raise ValueError('所有环境必须使用同一版本、任务、指令和 checkpoint')
                if observed_policy.get('port') == port and choice.get('host') == host:
                    service_spec = dict(spec)
                else:
                    service_spec = dict(observed_policy['serve_spec'])
                    validate_aa_evaluation(request, service_spec,
                                           stage=stage_selection is not None, continuation=continuation)
                from benchmarks.b1k2026.inference.action_chunk import execution_identity
                verify_service(service_spec, selected, stage_chunk=request.get("stage_chunk_ack") is True)
                if (execution_identity(service_spec) != execution_identity(spec)
                        or gripper_te_identity(service_spec) != gripper_te_identity(spec)):
                    raise ValueError('所有环境必须使用同一动作执行模式和执行步数')
                if action_mux is not None and (
                        action_mux_settings_from_service(service_spec) != action_mux
                        or service_spec.get('session_isolation') != 'connection-v1'
                        or service_spec['action_mux'].get('control_port') is not None):
                    raise ValueError('parallel Action Mux service identity differs')
                if native_capture and service_spec.get('native_diagnostics_capability')!=CAPABILITY:
                    raise ValueError('每个环境的推理服务均须支持通用诊断')
                service_spec['external_process'] = {k: observed_policy[k]
                    for k in ('pid', 'start_ticks', 'host', 'port')}
                if observed_policy.get('external_verifier'):
                    service_spec['external_verifier'] = observed_policy['external_verifier']
                if paired_resume_instances is not None:
                    child_scenes = [scene for scene in paired_resume_instances
                                    if (scene - 301) % count == env_instance]
                    quota = len(child_scenes)
                else:
                    child_scenes = None
                    quota = ((continuation['count'] + count - 1 - slot) // count) if continuation else (quotas[slot] if quotas is not None else rollouts)
                if quota == 0:
                    continue
                child_output = output / f'env{env_number + slot:02d}'
                if (paired_resume_instances is not None and child_output.exists()
                        and child_output.resolve() not in prior_pair_outputs and any(child_output.iterdir())):
                    raise ValueError('paired resume output environment already contains unbound data')
                child_eval = dict(eval_spec, output=str(child_output), instance_indices=[env_instance],
                                  seed=(effective_seed + slot) % 2**32, seed_stride=count,
                                  num_rollouts=quota, policy_identity=observed_policy)
                if child_scenes is not None:
                    child_eval['paired_resume_instances'] = child_scenes
                if lanes is not None:
                    child_eval.update(seed=lanes[slot][0][1],seed_stride=1,
                                      instance_indices=[i for i,_,_ in lanes[slot]])
                child_argv = list(eval_spec['argv'])
                for flag, value in [('--instance-indices', str(env_instance)),
                                    ('--host', choice['host']), ('--port', str(choice['port'])),
                                    ('--num-rollouts', str(quota)),
                                    ('--output-dir', str(child_output))]:
                    child_argv[child_argv.index(flag) + 1] = value
                child_eval['argv'] = child_argv
                child_eval['evaluation_data'] = b1k2026_evaluation_data_identity(config, task, task_id, env_instance)
                child_eval['env'] = {'CUDA_VISIBLE_DEVICES': str(environment_gpus[slot])}
                parallel.append({'serve_spec': service_spec, 'eval_spec': child_eval,
                                 'output': str(child_output), 'instance': env_instance})
            plan['parallel_environments'] = parallel
            plan['policy_identities'] = [child['serve_spec'] for child in parallel]
            check_capacity(plan['policy_identities'], active)
            plan['instances'] = {}
            for child in parallel:
                env_gpu = child['eval_spec']['env']['CUDA_VISIBLE_DEVICES']
                plan['instances'].setdefault(env_gpu, []).append(child['instance'])
            plan['gpus'] = sorted(int(g) for g in plan['instances'])
            plan['rollouts'] = continuation['count'] if continuation else (sum(quotas) if quotas is not None else rollouts * count)
            if action_mux is not None and stage_selection is None:
                from .auto_evaluation import SIM_ENV_BUDGET_MIB, SIM_OCCUPANCY_LIMIT_MIB, local_gpus
                gpu_rows = {row['index']: row for row in local_gpus()}
                for local_gpu in set(environment_gpus):
                    row = gpu_rows.get(local_gpu)
                    if (not row or row['used_mb'] + environment_gpus.count(local_gpu) * SIM_ENV_BUDGET_MIB
                            > min(SIM_OCCUPANCY_LIMIT_MIB, row['total_mb'])):
                        raise ValueError('Action Mux parallel allocation exceeds real-time GPU memory budget')
            argv = [str(config['behavior_python']), '-u', str(runner),
                    '--parallel-specs', json.dumps(parallel, ensure_ascii=False), '--output', str(output)]
        if continuation:
            if not endpoints:
                argv = [str(config['behavior_python']), '-u', str(runner), '--parallel-specs',
                        json.dumps([dict(serve_spec=spec, eval_spec=eval_spec,
                                         output=str(eval_output), instance=instance)], ensure_ascii=False),
                        '--output', str(output)]
            plan.update(resume_from=output.relative_to(self.root).as_posix(),
                        resume_job_id=continuation['old']['job_id'],
                        resume_expected_digest=continuation['expected_digest'],
                        recorded_episodes=continuation['completed'], additional_episodes=continuation['count'])
            plan['rollouts'] = continuation['completed'] + continuation['count']
            resume_event = dict(
                at=time.strftime('%Y-%m-%d %H:%M:%S'), completed=continuation['completed'],
                additional_episodes=continuation['count'], requested_episodes=plan['rollouts'], seed_cursor=seed_cursor)
            if paired_resume_instances is not None:
                progress = continuation['paired_progress']
                plan.update(paired_instance_evaluation=True,
                    paired_resume_instances=list(paired_resume_instances),
                    completed_instances=list(progress['completed_instances']),
                    missing_instances=list(paired_resume_instances),
                    valid_episodes=progress['valid_episodes'],
                    invalid_episodes=progress['invalid_episodes'],
                    validity_unknown_episodes=progress['validity_unknown_episodes'],
                    successful_episodes=progress['successful_episodes'],
                    failed_episodes=progress['failed_episodes'],
                    q_unknown_episodes=progress['q_unknown_episodes'],
                    valid_successful_episodes=progress['valid_successful_episodes'],
                    valid_failed_episodes=progress['valid_failed_episodes'])
                resume_event.update(remaining_instances=list(paired_resume_instances),
                    valid_episodes=progress['valid_episodes'],
                    invalid_episodes=progress['invalid_episodes'],
                    validity_unknown_episodes=progress['validity_unknown_episodes'],
                    successful_episodes=progress['successful_episodes'],
                    failed_episodes=progress['failed_episodes'],
                    q_unknown_episodes=progress['q_unknown_episodes'],
                    valid_successful_episodes=progress['valid_successful_episodes'],
                    valid_failed_episodes=progress['valid_failed_episodes'])
            plan['resume_history'] = continuation['old'].get('resume_history', []) + [resume_event]
        if stage_selection is not None:
            from .stage_bundle import diagnostic_plan, bind_recovery
            # Existing instance selector indexes the held-out demonstration
            # split in diagnostic mode; it is NOT an official public instance.
            payload=json.loads((Path(os.environ.get('B1K2026_STAGE_REGISTRY_ROOT',
                str(self.root/'outputs/b1k2026_stage_registry')))/'task040.json').read_text())
            heldout=sorted(ep['source_episode_id'] for ep in payload['episodes'] if ep.get('split')=='validation')
            if instance>=len(heldout):
                raise ValueError('held-out demonstration index out of range')
            if not training:
                raise ValueError('Task40 diagnostics require a matching self-trained policy')
            if lanes is not None:
                from .stage_shards import lane_plan, joined
                from .stage_runner import CHUNK_SOURCES
                from benchmarks.b1k2026.data.manifest import digest
                chunk=request.get('stage_chunk_ack') is True
                hashes={k:digest(self.root/k) for k in CHUNK_SOURCES} if chunk else {}
                children=[]
                for slot, group in enumerate(lanes):
                    name=f'env{slot+1:02d}'
                    def build(index,first,count):
                        if index>=len(heldout):
                            raise ValueError('held-out demonstration index out of range')
                        leaf=diagnostic_plan(self.root,stage_registry,stage_selection,heldout[index],
                            rollouts=count,seed=first,attempt=attempt,environment_id=name,
                            record_video=record_video,checkpoint_sha256=spec['checkpoint_sha256'],
                            task_prompt=language['text_prompt'],stage_budget_steps=request.get('stage_budget_steps'),
                            capture_job_id=request.get('capture_job_id'),require_certificate=True)
                        if chunk:
                            leaf['source_sha256'].update(hashes)
                            leaf.update(stage_chunk_ack=True,engineering_only=True,research_denominator_eligible=False)
                        return leaf
                    worker=lane_plan(group,build)
                    children.append(dict(output=name,plan=worker))
                    if endpoints:
                        child=plan['parallel_environments'][slot]
                        child['eval_spec'].update(stage_plan=worker,owner_output=str(output),
                            evaluation_data=dict(protocol=worker['scene_protocol'],source_episode_ids=worker['source_episode_ids'],
                                                 legacy_equivalence_verified=False))
                diagnostic=joined(children) if endpoints else children[0]['plan']
            elif endpoints is None:
                # Preserve the existing explicit single-environment route.
                diagnostic=diagnostic_plan(self.root,stage_registry,stage_selection,heldout[instance],
                    rollouts=rollouts,seed=seed,attempt=attempt,record_video=record_video,
                    checkpoint_sha256=spec['checkpoint_sha256'],task_prompt=language['text_prompt'],stage_budget_steps=request.get('stage_budget_steps'),door_condition=request.get('door_condition'),capture_job_id=request.get('capture_job_id'),stage_gripper_intervention=request.get('stage_gripper_intervention'),stage_base_pose=request.get('stage_base_pose'),navigation_observation_mode=navigation_window)
            else:
                import copy
                children=[]
                units=[]
                for slot,child in enumerate(plan['parallel_environments']):
                    name=Path(child['output']).name
                    source_index=child['instance']
                    if source_index>=len(heldout):
                        raise ValueError('held-out demonstration index out of range')
                    diagnostic_child=diagnostic_plan(self.root,stage_registry,stage_selection,heldout[source_index],
                        rollouts=child['eval_spec']['num_rollouts'],seed=(seed+slot)%2**32,seed_stride=len(plan['parallel_environments']),environment_id=name,
                        attempt=attempt,record_video=record_video,checkpoint_sha256=spec['checkpoint_sha256'],
                        task_prompt=language['text_prompt'],stage_budget_steps=request.get('stage_budget_steps'),door_condition=request.get('door_condition'),capture_job_id=request.get('capture_job_id'),stage_gripper_intervention=request.get('stage_gripper_intervention'),navigation_observation_mode=navigation_window)
                    bind_recovery(self.root, diagnostic_child, request.get('recovery_mode'))
                    diagnostic_child['valid_unit_budget']=True
                    children.append(dict(output=name,plan=diagnostic_child))
                    for unit in copy.deepcopy(diagnostic_child['units']):
                        if unit.get('video_ref'):
                            unit['video_ref']=name+'/'+unit['video_ref']
                        units.append(unit)
                    child['eval_spec'].update(stage_plan=diagnostic_child,owner_output=str(output),
                        evaluation_data=dict(protocol=diagnostic_child['scene_protocol'],
                            source_episode_id=diagnostic_child['source_episode_id'],
                            bundle_sha256=diagnostic_child['bundle_sha256'],legacy_equivalence_verified=False))
                diagnostic=dict(children[0]['plan'],units=units,environments=children)
                sources=list(dict.fromkeys(c['plan']['source_episode_id'] for c in children))
                if len(sources)>1:
                    diagnostic.update(source_episode_id=None,bundle_job=None,bundle_sha256=None,
                        source_episode_ids=sources)
            if endpoints is None:
                bind_recovery(self.root, diagnostic, request.get("recovery_mode"))
            if diagnostic.get("recovery_mode"):
                plan["recovery_mode"] = diagnostic["recovery_mode"]
            if bound_capture:
                from .bound_stage_client import SCHEMA, STRIDE, MAX_SAMPLES, SOURCE_FILES
                from benchmarks.b1k2026.data.manifest import digest
                units=diagnostic['units']
                if len(units)!=1 or units[0]['execution']!='independent' or sum(units[0]['budgets'].values())>STRIDE*MAX_SAMPLES:
                    raise ValueError('bound diagnostic sample budget requires one independent stage with at most 960 controls')
                diagnostic['bound_diagnostic']=dict(schema=SCHEMA,stride=STRIDE,max_samples=MAX_SAMPLES,
                    source_sha256={name:digest(self.root/name) for name in SOURCE_FILES})
            smoke=request.get('engineering_smoke',False)
            if type(smoke) is not bool or (smoke and not re.fullmatch(r'eng[0-9]{3,}',request.get('engineering_id',''))):
                raise ValueError('engineering smoke requires an independent engineering_id')
            if smoke:
                from workbench.experiments.engineering_catalog import engineering_catalog
                engineering_catalog(self.root, request['engineering_id'])
            # Stage engineering-only requests must retain their denominator
            # exclusion even when they use the older flag without an ENG id.
            smoke = smoke or (request.get('engineering_only') is True and navigation_window is None)
            plan.update(engineering_smoke=smoke,engineering_id=request.get('engineering_id'),
                research_denominator_eligible=stage_research_denominator_eligible(
                    engineering_smoke=smoke,navigation_window=navigation_window,diagnostic=diagnostic),
                stage_gpu_preflight=self._stage_layout_preflight(environment_gpus if endpoints else [gpu]))
            plan.update(stage_protocol=diagnostic['protocol'],stage_plan=diagnostic,
                official=False,rollouts=len(diagnostic['units']),
                video_steps_per_render=video_steps if request.get('native_diagnostics') is False and not bound_capture and not request.get('engineering_smoke') else 1,
                video_fps=20 if request.get('native_diagnostics') is False and not bound_capture and not request.get('engineering_smoke') else 30,
                video_speedup=video_steps*20/30 if request.get('native_diagnostics') is False and not bound_capture and not request.get('engineering_smoke') else 1,
                evaluation_data=dict(protocol=diagnostic['scene_protocol'],
                    source_episode_id=diagnostic['source_episode_id'],bundle_sha256=diagnostic['bundle_sha256'],
                    legacy_equivalence_verified=False),
                evaluation_protocol=dict(protocol=diagnostic['protocol'],budget_basis='explicit stage control steps' if request.get('stage_budget_steps') is not None else '2x annotated duration plus transition gap'))
            if navigation_window is not None:
                plan.update(navigation_observation_mode=navigation_window,engineering_only=True)
                plan['evaluation_protocol'].update(observation_mode=navigation_window,budget_basis='real anchor prefix<=1000; four 858-step continuations' if navigation_window==REAL_NAV_ANCHOR else 'fixed 1560+858 engineering observation',total_control_steps=4432 if navigation_window==REAL_NAV_ANCHOR else 2418)
            if lanes is not None:
                plan['evaluation_data'].update(source_episode_ids=diagnostic['source_episode_ids'],
                    sources=[dict(environment=c['output'],instance=p['instance'],source_episode_id=p['plan']['source_episode_id'],
                        bundle_job=p['plan']['bundle_job'],bundle_sha256=p['plan']['bundle_sha256'],rollouts=p['rollouts'])
                        for c in children for p in c['plan']['source_parts']])
            elif diagnostic.get('source_episode_ids'):
                plan['evaluation_data'].update(source_episode_ids=diagnostic['source_episode_ids'],
                    environments=[dict(output=c['output'],
                        source_episode_id=c['plan']['source_episode_id'],
                        bundle_job=c['plan']['bundle_job'],bundle_sha256=c['plan']['bundle_sha256'])
                        for c in diagnostic['environments']])
            plan['request']['stage_selection']=stage_request
            if request.get('stage_chunk_ack') is True:
                from .stage_runner import CHUNK_SOURCES,stage_chunk_binding
                from benchmarks.b1k2026.data.manifest import digest
                diagnostic['source_sha256'].update({k:digest(self.root/k) for k in CHUNK_SOURCES})
                diagnostic.update(stage_chunk_ack=True,engineering_only=True,research_denominator_eligible=False)
                plan['stage_chunk_ack']=eval_spec['stage_chunk_ack']=True
                frozen=stage_chunk_binding(plan)
                if expected_chunk is not None and expected_chunk!=frozen:
                    raise ValueError('stage chunk prepare binding changed; obtain a new preview')
                plan['stage_chunk_sha256']=eval_spec['stage_chunk_sha256']=frozen
                for child in plan.get('parallel_environments',[]):
                    child['eval_spec'].update(stage_chunk_sha256=frozen,stage_chunk_ack=True)
            # For the default stage profile, span the longest certified unit
            # instead of exhausting the sample cap early. Explicit profiles
            # and historical continuations remain unchanged.
            if native_capture and 'native_diagnostics' not in request and not continuation:
                horizon=max(sum(u['budgets'].values()) for u in diagnostic['units'])
                native_capture=routine_config(stage=True,horizon=horizon)
                plan['native_diagnostics']=native_capture
                plan['request']['native_diagnostics']=native_capture
                eval_spec['native_diagnostics']=native_capture
                for child in plan.get('parallel_environments',[]):
                    child['eval_spec']['native_diagnostics']=native_capture
            if benchmark_source is not None:
                diagnostic["source_sha256"] = benchmark_hashes
                plan.update(benchmark_source=benchmark_source, official=False,
                            engineering_only=True, research_denominator_eligible=False)
                eval_spec["benchmark_source"] = benchmark_source
            if action_mux is not None:
                from .stage_native import ACTION_MUX_SOURCES
                from benchmarks.b1k2026.data.manifest import digest
                mux_hashes = {name: digest(self.root / name) for name in ACTION_MUX_SOURCES}
                diagnostic['action_mux'] = action_mux
                diagnostic['source_sha256'].update(mux_hashes)
                for child in diagnostic.get('environments', []):
                    child['plan']['action_mux'] = action_mux
                    child['plan']['source_sha256'].update(mux_hashes)
            if request.get('stage_base_pose') is not None:
                from .stage_runner import base_pose_binding
                binding=base_pose_binding(plan)
                if expected_pose_binding is not None and binding!=expected_pose_binding:
                    raise ValueError('base pose prepare binding changed; obtain a new preview')
                plan['stage_base_pose_sha256']=binding
                eval_spec['stage_base_pose_sha256']=binding
            eval_spec.update(stage_plan=diagnostic,evaluation_data=plan['evaluation_data'])
            if endpoints:
                argv=[str(config['behavior_python']),'-u',str(runner),'--parallel-specs',
                      json.dumps(plan['parallel_environments'],ensure_ascii=False),'--output',str(output)]
            else:
                argv=[str(config['behavior_python']),'-u',str(runner),'--serve-spec',json.dumps(spec,ensure_ascii=False),
                      '--eval-spec',json.dumps(eval_spec,ensure_ascii=False),'--output',str(eval_output)]
        if full_smoke is not None:
            plan.update(full_smoke)
        plan['seed_cursor'] = (seed_cursor if paired_resume_instances is not None else
                               seed_cursor + (continuation['count'] if continuation else plan['rollouts']))
        if navigation_window is not None:
            from .stage_runner import navigation_window_binding
            binding=navigation_window_binding(plan)
            if expected_window_binding is not None and binding!=expected_window_binding:
                raise ValueError("navigation observation prepare binding changed; obtain a new preview")
            plan["navigation_observation_sha256"]=binding
        from .full_scene_protocol import aa_service_binding
        binding = aa_service_binding(spec)
        if binding is not None:
            plan['aa_service_sha256'] = binding
        plan['requested_episodes'] = plan['rollouts']
        return {'argv': argv, 'command': shlex.join(argv), 'plan': plan}
