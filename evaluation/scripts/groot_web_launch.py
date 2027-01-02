"""Small web adapter for the canonical evaluation CLI; no simulator imports."""

import json
import hashlib
import math
import os
from pathlib import Path
import re
import shlex
import signal
import shutil
import subprocess
import sys
import threading
import time
from functools import lru_cache
from copy import deepcopy
import uuid
from urllib.parse import urlencode

from groot_tasks import TASK_NAMES
from groot_eval_control import EvaluationControl
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT/'src'))
from benchmarks.b1k2026 import capabilities as b1k2026_capabilities
from benchmarks.b1k2026 import contracts as v12_contracts
from benchmarks.b1k2026.evaluation.parallel_specs import materialize_parallel_specs
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'train'))
from run_identity import canonical_version

V12_TRAINED_RUN = (r'v1_2__test\d{2}__exp\d{2}__run\d{3,}__step\d{6,}'
                   r'__task(?:0|40)__instance\d{2}__attempt\d{2}')
B1K2026_V0_TRAINED_RUN = (r'v0_0__test\d{2}__exp\d{2}__run\d{3,}__step\d{6,}'
                         r'__task(?:0|40)__instance\d{2}__attempt\d{2}')
B1K2026_V0_OFFICIAL_RUN = r'b1k2026__v0_0__official__instance\d{2}__attempt\d{2}'
from benchmarks.b1k2026.evaluation.workbench import (
    B1K2026EvaluationMixin, B1K2026_TASK_IDS, B1K2026_EVAL_SEED,
    B1K2026_BEHAVIOR_REVISION, b1k2026_evaluation_data_identity, v12_artifacts,
)


TASK40_EXPERIMENT_KINDS = ('task40_collect', 'task40_forward')
TASK40_DEFAULT_EXPERIMENT = 'experiment_09'
TASK40_NEXT_EXPERIMENT = 'experiment_10'
TASK40_BASELINE_EXPERIMENT = 'experiment_11'
TASK40_OPENVLA_EXPERIMENT = 'experiment_12'


def _is_act_evaluation_directory(root, output):
    """Recognize optional ACT outputs without making native paths depend on them."""
    try:
        from benchmarks.b1k2026.act.workbench import is_act_evaluation_directory
    except ModuleNotFoundError as error:
        if error.name != 'benchmarks.b1k2026.act':
            raise
        return False
    return is_act_evaluation_directory(root, output)




def task40_approach_distance(truth):
    """Pre-contact proximity of the nearest hand to the microwave door."""
    distances = truth['interaction']['door_distance_m']
    return min(distances.values(), default=math.inf)


def task40_artifacts(output):
    output = Path(output).resolve()
    files = {'job.json': '运行配置', 'results.json': '轨迹结果',
             'logs/simulator.log': '仿真日志', 'logs/forward.log': '前向日志', 'logs/failure.txt': '异常记录',
             'metrics/gpu.csv': 'GPU 采样', 'metrics/repeat_audit.json': '恢复重复性对照',
             'metrics/fixed_action_audit.json': '固定动作恢复对照',
             'metrics/accumulation_reset_audit.json': '清除渲染历史对照'}
    for path in sorted((output / 'metrics').glob('restore_*/lineage.json')):
        files[path.relative_to(output).as_posix()] = '恢复轨迹来源'
    for path in sorted((output / 'metrics').glob('episode_*/controlled_reclosure.json')):
        files[path.relative_to(output).as_posix()] = f'{path.parent.name} 受控重关记录'
    if (output / 'results.json').is_file():
        files.update({path.relative_to(output).as_posix(): path.name
                      for path in sorted((output / 'videos').glob('*.mp4'))})
    return [{'path': relative, 'label': label,
             'url': '/api/launch/artifact?' + urlencode({'run': output.name, 'path': relative})}
            for relative, label in files.items()
            if (output / relative).resolve().is_relative_to(output)
            and (output / relative).is_file()]




def _result_stamp(path):
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _receipt_stamp(path):
    try:
        return _result_stamp(path)
    except FileNotFoundError:
        return None


@lru_cache(maxsize=4096)
def _native_metrics_for_version(path, episode_stamp, receipt_stamp):
    """Cache only metrics, never payloads, control state, or an unchecked validity."""
    from benchmarks.b1k2026.evaluation.progress import derive_task40_validity, native_episode_metrics
    result = json.loads(path.read_text())
    metrics = native_episode_metrics(result)
    if not isinstance(result.get('valid'), bool) and not isinstance((result.get('workbench') or {}).get('valid'), bool):
        validity = derive_task40_validity(result, path.parent.parent)
        if isinstance(validity, bool):
            metrics['valid'] = validity
    return metrics


def read_native_metrics(path):
    # Older episodes depend on an external initial-scene receipt. Neither a
    # newly arrived receipt nor an atomic replacement may return stale scores.
    receipt = path.parent.parent/'initial-scene-checks.jsonl'
    stamp, initial = _result_stamp(path), _receipt_stamp(receipt)
    value = _native_metrics_for_version(path, stamp, initial)
    if (_result_stamp(path), _receipt_stamp(receipt)) != (stamp, initial):
        raise ValueError('native episode or initialization receipt changed during read')
    return deepcopy(value)


def _native_episode_paths(output):
    """Return stable native episode files, excluding staging files and links."""
    paths = sorted(output.glob('json/*.json')) + sorted(output.glob('env*/json/*.json'))
    return [path for path in paths if path.is_file() and not path.is_symlink()
            and not path.name.startswith('.')
            and not path.name.endswith(('.tmp.json', '.partial.json'))]


def _native_progress_summary(metrics, keys, *, default_seed=None, output=None, selected=None):
    """Count explicit terminal outcomes under the complete native identity."""
    seen = {}
    ambiguous = set()
    unknown = set()
    receipt_cache = {}

    def receipt_seeds(key, instance, rollout):
        if (output is None or not isinstance(key, str)
                or type(instance) is not int or type(rollout) is not int):
            return set(), False
        episode_path = Path(output) / key
        receipt_path = episode_path.parent.parent / 'initial-scene-checks.jsonl'
        if receipt_path.is_symlink() or not receipt_path.is_file():
            return set(), False
        receipt_path = receipt_path.resolve()
        if receipt_path not in receipt_cache:
            indexed = {}
            invalid_file = False
            try:
                if receipt_path.stat().st_size > 8 * 1024 * 1024:
                    receipt_cache[receipt_path] = ({}, True)
                else:
                    with receipt_path.open(encoding='utf-8') as handle:
                        for line in handle:
                            try:
                                receipt = json.loads(line)
                            except (ValueError, TypeError):
                                invalid_file = True
                                continue
                            if (not isinstance(receipt, dict) or receipt.get('event') != 'rollout'
                                    or type(receipt.get('rollout_id')) is not int
                                    or not isinstance(receipt.get('instance_ids'), list)):
                                continue
                            for receipt_instance in receipt['instance_ids']:
                                if type(receipt_instance) is not int:
                                    continue
                                identity = (receipt['rollout_id'], receipt_instance)
                                seeds, invalid_seed = indexed.setdefault(identity, (set(), False))
                                if type(receipt.get('seed')) is int:
                                    seeds.add(receipt['seed'])
                                else:
                                    indexed[identity] = (seeds, True)
                    receipt_cache[receipt_path] = (indexed, invalid_file)
            except OSError:
                receipt_cache[receipt_path] = ({}, False)
        indexed, invalid_file = receipt_cache[receipt_path]
        seeds, invalid_seed = indexed.get((rollout, instance), (set(), False))
        return seeds, invalid_seed or invalid_file

    for index, row in enumerate(metrics):
        if not isinstance(row, dict) or type(row.get('success')) is not bool:
            if selected is not None:
                selected.append(index)
            continue
        instance, rollout = row.get('instance_id'), row.get('rollout_id')
        key = keys[index] if index < len(keys) else None
        raw_seed = row.get('seed')
        receipt_values, receipt_invalid = receipt_seeds(key, instance, rollout)
        seed_conflict = ((len(receipt_values) > 1 and type(raw_seed) is not int) or
                         receipt_invalid or
                         ('seed' in row and type(raw_seed) is not int) or
                         (type(raw_seed) is int and receipt_values and raw_seed not in receipt_values))
        if seed_conflict:
            conflict_identity = (('episode', instance, rollout, raw_seed)
                                 if type(instance) is int and type(rollout) is int
                                 and type(raw_seed) is int else
                                 ('episode-pair', instance, rollout)
                                 if type(instance) is int and type(rollout) is int
                                 else ('file', key) if key is not None else ('row', index))
            ambiguous.add(conflict_identity)
            continue
        receipt_seed = next(iter(receipt_values)) if receipt_values else None
        seed = raw_seed if type(raw_seed) is int else receipt_seed
        if type(instance) is int and type(rollout) is int:
            if type(seed) is int:
                identity = ('episode', instance, rollout, seed)
            else:
                identity = ('file', key) if key is not None else ('row', index)
                unknown.add(identity)
        else:
            identity = ('file', key) if key is not None else ('row', index)
            unknown.add(identity)
        evidence = json.dumps(row, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
        if (type(instance) is int and type(rollout) is int
                and ('episode-pair', instance, rollout) in ambiguous):
            continue
        if identity in ambiguous:
            continue
        previous = seen.get(identity)
        if previous is not None:
            if previous[0] != evidence:
                ambiguous.add(identity)
                seen.pop(identity, None)
            continue
        seen[identity] = (evidence, index)
    indices = [index for identity, (_, index) in seen.items()
               if identity not in ambiguous and not (identity[0] == 'episode' and
                   ('episode-pair', identity[1], identity[2]) in ambiguous)]
    if selected is not None:
        selected.extend(indices)
        selected.sort()
    return dict(completed=len(indices),
                identity_ambiguous=len(ambiguous),
                identity_unknown=len(unknown - ambiguous))


def _completed_native_episode_count(metrics, keys, *, default_seed=None):
    return _native_progress_summary(metrics, keys, default_seed=default_seed)['completed']


def _read_stage_execution_summary(output, stage_plan):
    """Read only execution summaries whose sidecar is bound to the frozen plan."""
    output = Path(output)

    def one(directory, expected_plan):
        path = directory / 'stage_diagnostics.json'
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024 * 1024:
            return None
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None
        summary = payload.get('execution_summary') if isinstance(payload, dict) else None
        if (not isinstance(payload, dict) or payload.get('protocol') != 'diagnostic-stage-v1'
                or payload.get('plan') != expected_plan
                or not isinstance(summary, dict)
                or summary.get('schema') != 'b1k2026-execution-summary-v1'):
            return None
        return summary

    environments = stage_plan.get('environments') if isinstance(stage_plan, dict) else None
    if not isinstance(environments, list) or not environments:
        return one(output, stage_plan)
    summaries = []
    missing = []
    for child in environments:
        directory = child.get('output') if isinstance(child, dict) else None
        child_plan = child.get('plan') if isinstance(child, dict) else None
        if (not isinstance(directory, str) or Path(directory).name != directory
                or not directory.startswith('env') or not isinstance(child_plan, dict)):
            missing.append('invalid_environment_binding')
            continue
        summary = one(output / directory, child_plan)
        if summary is None:
            missing.append(directory)
        else:
            summaries.append((directory, summary))
    if not summaries:
        return None
    episodes = []
    unknown = []
    listed = complete = 0
    for directory, summary in summaries:
        coverage = summary.get('coverage') if isinstance(summary.get('coverage'), dict) else {}
        listed += coverage.get('listed_episodes', 0) if type(coverage.get('listed_episodes')) is int else 0
        complete += coverage.get('complete_episodes', 0) if type(coverage.get('complete_episodes')) is int else 0
        for episode in summary.get('episodes', []) if isinstance(summary.get('episodes'), list) else []:
            episodes.append({**episode, 'source_environment': directory})
        values = summary.get('unknown')
        if isinstance(values, list):
            unknown.extend(values)
    if missing:
        unknown.append('environment_execution_summary_missing')
    return dict(schema='b1k2026-execution-summary-v1',
                status='complete' if not missing and summaries and complete == listed else 'incomplete',
                coverage=dict(listed_episodes=listed, complete_episodes=complete),
                episodes=episodes, unknown=sorted(set(unknown)),
                **({'missing_environments': missing} if missing else {}))


_NATIVE_TERMINAL_STATES = frozenset(('complete', 'failed', 'paused', 'cancelled', 'interrupted'))


def _owns_live_terminal_transition(record, job_id, observed_state):
    return (isinstance(record, dict)
            and record.get('workbench_job_id') == job_id
            and record.get('state') in ('starting', 'running')
            and observed_state in _NATIVE_TERMINAL_STATES)


def _bound_terminal_state(record, job_id):
    if (isinstance(record, dict) and record.get('workbench_job_id') == job_id
            and record.get('state') in _NATIVE_TERMINAL_STATES):
        return record['state']
    return None


def _native_research_flags(*sources):
    sources = [source for source in sources if isinstance(source, dict)]
    flags = {}
    for key in ('engineering_only', 'engineering_smoke', 'engineering_id', 'research_denominator_eligible'):
        for source in sources:
            if source.get(key) is not None:
                flags[key] = source[key]
    for key in ('engineering_only', 'engineering_smoke'):
        if any(source.get(key) is True for source in sources):
            flags[key] = True
    if (flags.get('engineering_only') is True or flags.get('engineering_smoke') is True
            or any(source.get('research_denominator_eligible') is False for source in sources)):
        flags['research_denominator_eligible'] = False
    return flags


def _native_identity_matches(record, plan):
    def task(value):
        return B1K2026_TASK_IDS.get(value, value) if isinstance(value, str) else value

    return all(record.get(key) is None or plan.get(key) is None or normalize(record[key]) == normalize(plan[key])
               for key, normalize in (('task_id', task), ('checkpoint_sha256', str)))


def _native_manifest_matches(record, plan, job_id):
    if (not isinstance(record, dict) or record.get('schema') != 'b1k2026-evaluation-v1'
            or record.get('workbench_job_id') != job_id):
        return False
    if plan.get('checkpoint_sha256') is not None:
        if record.get('checkpoint_sha256') != plan['checkpoint_sha256']:
            return False
    plan_task = plan.get('task_id')
    manifest_task = record.get('task_id')
    if plan_task is not None:
        expected_task = B1K2026_TASK_IDS.get(plan_task, plan_task) if isinstance(plan_task, str) else plan_task
        if manifest_task != expected_task:
            return False
    return True


def _native_sealed_metrics(record, plan):
    if (record.get('schema') != 'b1k2026-evaluation-v1'
            or not record.get('checkpoint_sha256')
            or record.get('checkpoint_sha256') != plan.get('checkpoint_sha256')
            or record.get('task_id') is None or plan.get('task_id') is None):
        return None
    keys, metrics = record.get('native_episode_keys'), record.get('metrics')
    if (isinstance(keys, list) and isinstance(metrics, list) and len(keys) == len(metrics)
            and all(isinstance(key, str) and key.startswith(('json/', 'env'))
                    and '..' not in Path(key).parts and not Path(key).is_absolute() for key in keys)
            and all(isinstance(metric, dict) for metric in metrics)):
        return keys, metrics
    return None


def _native_episode_projection(output, keys, metrics, unreadable=0):
    from workbench.episode_validity import episode_validity_summary

    selected = []
    progress = _native_progress_summary(metrics, keys, output=output, selected=selected)
    validity = episode_validity_summary([metrics[i] for i in selected] + [{}] * unreadable)
    return dict(selected=selected, episode_validity=validity,
                recorded_episodes=validity['episodes_total'], completed_episodes=progress['completed'],
                invalid_episodes=validity['episodes_invalid'],
                validity_unknown_episodes=validity['episodes_validity_unknown'],
                progress_identity_ambiguous_episodes=progress['identity_ambiguous'],
                progress_identity_unknown_episodes=progress['identity_unknown'])


def _sealed_episode_projection(record, size):
    projection = record.get('episode_projection')
    if not isinstance(projection, dict):
        return None
    selected = projection.get('selected')
    if (not isinstance(selected, list)
            or not all(type(i) is int and 0 <= i < size for i in selected)
            or selected != sorted(set(selected))):
        return None
    return projection


class LaunchManager(B1K2026EvaluationMixin):
    evaluation_registration_supported = True

    def __init__(self, project_root, log_root=None):
        self.root = Path(project_root).resolve()
        self.evaluation = Path(os.environ.get('GROOT_EVAL_ROOT', str(self.root/'evaluation'))).resolve()
        self.script = self.root / "evaluation/scripts/run_groot_eval.sh"
        self.log_root = Path(log_root or "/nvme3/tmp/memory_vla/web_launch")
        self.jobs = []
        self.lock = threading.RLock()
        self.policy_resolver = None
        self.control = EvaluationControl(self.root, self.evaluation)
        self.task40_worker = self.root / 'evaluation/scripts/task40_restore_worker.py'
        self.task40_forward_worker = self.root / 'evaluation/scripts/task40_forward_worker.py'
        self.task40_runner = Path(os.environ.get('GROOT_TASK40_RUNNER', self.root / 'evaluation/scripts'))
        self.task40_output = self.root / 'Output/test_01/experiment_07/workbench_runs'
        self.task40_experiment = Path(os.environ.get('GROOT_TASK40_EXPERIMENT_ROOT',
            self.root / 'Output/test_01/experiment_09'))

    def pause(self, request):
        with self.lock:
            if str(request.get('run', '')).startswith(('Output/B1k2026/', 'b1k2026/')):
                return self._native_pause(request)
            return self.control.pause(request)

    def finish(self, request):
        with self.lock:
            return self.control.finish(request)

    def task40_root(self, group=TASK40_DEFAULT_EXPERIMENT):
        if group == TASK40_DEFAULT_EXPERIMENT:
            return self.task40_experiment
        if group == TASK40_NEXT_EXPERIMENT:
            return self.task40_experiment.with_name(TASK40_NEXT_EXPERIMENT)
        if group == TASK40_BASELINE_EXPERIMENT:
            storage = os.environ.get('GROOT_TASK40_BASELINE_STORAGE')
            if storage:
                return Path(storage)/group
            return self.task40_experiment.with_name(TASK40_BASELINE_EXPERIMENT)
        if group == TASK40_OPENVLA_EXPERIMENT:
            return self.task40_experiment.with_name(TASK40_OPENVLA_EXPERIMENT)
        raise ValueError('不支持的 Task40 实验目录')

    def delete(self, request):
        with self.lock:
            if str(request.get('run', '')).startswith(('Output/B1k2026/', 'b1k2026/')):
                return self._native_delete(request)
            if request.get('version') == 'V_1_2':
                return self._delete_retired_version(request)
            result = self.control.delete(request)
            self.jobs = [job for job in self.jobs if self._status(job)['folder'] != request['run']]
            return result

    def _delete_retired_version(self, request):
        """Retire only the explicitly removed native version, retaining tiny evidence."""
        output = self.evaluation / 'V_1_2'
        if output.is_symlink() or not output.is_dir():
            raise ValueError('retired version directory missing or unsafe')
        for job in self.jobs:
            if Path(job['plan']['output']).is_relative_to(output) and job['process'].poll() is None:
                raise ValueError('retired version still has an active evaluation')
        for process in Path('/proc').iterdir():
            if not process.name.isdigit() or int(process.name) == os.getpid():
                continue
            try:
                if str(output) in (process / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace'):
                    raise ValueError('retired version still referenced by active process ' + process.name)
                for fd in (process / 'fd').iterdir():
                    try:
                        opened = fd.resolve(strict=True)
                    except (OSError, RuntimeError):
                        continue
                    if opened.is_relative_to(output):
                        raise ValueError('retired version still open in active process ' + process.name)
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue
        files = {str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in output.rglob('*.json') if p.is_file() and not p.is_symlink()}
        token = hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
        preview = dict(state='preview', version='V_1_2', expected_output=str(output),
                       expected_cleanup_digest=token, recoverable=False)
        if request.get('preview') is True:
            return preview
        if (request.get('confirm') is not True or request.get('expected_output') != str(output)
                or request.get('expected_cleanup_digest') != token):
            raise ValueError('retired version cleanup requires matching preview and confirmation')
        accepted = b1k2026_capabilities.verified_radio_jobs(self.root, self.evaluation, self._v12_config())
        archive = self.root / 'outputs/b1k2026_test_archive'
        for marker in output.glob('*/*/job.json'):
            job = json.loads(marker.read_text())
            if job.get('job_id') not in accepted:
                continue
            target = archive / ('native-' + job['job_id'])
            target.mkdir(parents=True, exist_ok=True)
            for path in [marker,marker.with_name('runner.json'),*marker.parent.glob('json/*.json')]:
                destination = target / path.relative_to(marker.parent)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path,destination)
            (target / 'acceptance.json').write_text(json.dumps(dict(
                job_id=job['job_id'], original_output=str(marker.parent), runtime_verified=True,
                files_sha256={str(p.relative_to(target)):hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in target.rglob('*.json') if p.name!='acceptance.json'})))
        shutil.rmtree(output)
        self.jobs = [j for j in self.jobs if not Path(j['plan']['output']).is_relative_to(output)]
        archive.mkdir(parents=True, exist_ok=True)
        receipt = dict(preview, state='deleted', files_sha256=files, verified_job_ids=accepted)
        (archive / 'retired-v1_2-cleanup.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2))
        return receipt

    def options(self):
        evaluation = self.evaluation
        versions = {}
        for path in evaluation.iterdir():
            if path.is_dir() and re.fullmatch(r"V_\d+", path.name):
                versions[path.name] = sorted(p.name for p in path.iterdir()
                                             if p.is_dir() and not p.name.startswith("."))
        return {"tasks": [{"id": task, "name": name} for task, name in TASK_NAMES.items()],
                "versions": versions, "evaluation_root": str(evaluation),
                "model_versions": {key: b1k2026_capabilities.options(
                    self.root, evaluation, self._v12_config(), self._v12_paths_ready())
                    for key in (v12_contracts.B1K2026_VERSION,)},
                "b1k2026_version": v12_contracts.B1K2026_VERSION,
                "version_input_aliases": {},
                "task40_collect": {"sim_slots": {str(gpu): 2 for gpu in (0, 1)
                    if (self.task40_experiment / 'metrics' / f'dual_gpu{gpu}_validated.json').is_file()}}}




    def argv(self, request):
        if not isinstance(request, dict):
            raise ValueError("启动参数必须是 JSON 对象")
        if request.get('task40_restore') is True:
            return self._task40_restore_argv(request)
        if request.get('task40_collect') is True:
            return self._task40_collect(request)
        if request.get('task40_forward') is True:
            return self._task40_forward(request)
        scalars = {"version", "group", "model_name", "mode", "gpu_index", "task", "preset",
                   "seed", "seed_mode", "policy_host", "policy_port", "run_tag",
                   "episodes_per_gpu", "repetitions", "additional_episodes", "debug_max_steps", "video_steps_per_render", "policy_checkpoint", "training_id", "action_steps"}
        booleans = {"record_video", "wait_for_gpu", "diagnostics"}
        arrays = {"instances_gpu0", "instances_gpu1"}
        unknown = set(request) - scalars - booleans - arrays - {"resume_from"}
        if unknown:
            raise ValueError("不支持的启动参数：" + ", ".join(sorted(unknown)))
        argv = ["bash", str(self.script)]
        resume = request.get("resume_from")
        if resume:
            base = self.evaluation
            path = Path(resume)
            if not path.is_absolute():
                path = base / (Path(*path.parts[1:]) if path.parts[0] == 'evaluation' else path)
            path = path.resolve()
            if not path.is_relative_to(base.resolve()):
                raise ValueError("续跑目录必须位于本项目 evaluation 下")
            argv += ["--resume-from", str(path)]
            # Preserve the saved protocol, GPU assignment, model endpoint and
            # video settings. The resume form sends no default overrides.
            if any(key not in {"resume_from", "policy_host", "policy_port", "additional_episodes"} for key in request):
                raise ValueError("继续评估沿用原配置，可指定本次回合数及推理地址和端口")
            if 'additional_episodes' in request and (type(request['additional_episodes']) is not int or request['additional_episodes'] < 1):
                raise ValueError('本次回合数必须为正整数')
            _, active = self.control.processes(path)
            if active:
                raise ValueError('评估仍在运行，请先暂停并等待停止后继续')
        for key in sorted(scalars):
            value = request.get(key)
            if key == 'version':
                value = canonical_version(value)
            if value is None or value == "":
                continue
            if isinstance(value, (list, dict, bool)) or len(str(value)) > 256:
                raise ValueError(f"参数 {key} 格式不正确")
            if key == "gpu_index" and str(request.get("mode", "single1")).startswith("dual"):
                continue
            if key == "policy_host" and not re.fullmatch(r"[A-Za-z0-9_.:-]+", str(value)):
                raise ValueError("推理主机格式不正确")
            argv += ["--" + key.replace("_", "-"), str(value)]
        for key in sorted(booleans):
            if key not in request:
                continue
            if not isinstance(request[key], bool):
                raise ValueError(f"参数 {key} 必须是开关")
            if key == "record_video":
                argv.append("--record-video" if request[key] else "--no-record-video")
            elif request[key]:
                argv.append("--" + key.replace("_", "-"))
        for key in sorted(arrays):
            if request.get(key) in (None, []):
                continue
            values = request[key]
            if not isinstance(values, list) or any(type(v) is not int for v in values):
                raise ValueError(f"参数 {key} 必须是实例编号列表")
            argv += ["--" + key.replace("_", "-"), *map(str, values)]
        return argv

    def _task40_path(self, value, label, root=None):
        root = self.root if root is None else root
        if not isinstance(value, str) or not value or len(value) > 512:
            raise ValueError(f'{label}路径不能为空')
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = root / path
        path = path.resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(f'{label}必须位于当前项目目录内')
        return path

    def _task40_restore_argv(self, request):
        allowed = {'task40_restore', 'restore_checkpoint', 'restore_weights', 'sim_gpu',
                   'restore_seed', 'restore_cycles', 'restore_port', 'memory_mode'}
        if set(request) - allowed:
            raise ValueError('Task40 检查点恢复不接受普通评估参数')
        anchor = self._task40_path(request.get('restore_checkpoint'), '检查点')
        weights = self._task40_path(request.get('restore_weights'), '模型权重')
        required = ('start.json', 'anchor.json', 'sim_checkpoint.pt', 'memory_online.pt',
                    'anchor_live_observation.npz', 'prefix')
        missing = [name for name in required if not (anchor / name).exists()]
        if missing:
            raise ValueError('检查点目录不完整，缺少：' + ', '.join(missing))
        with (anchor / 'start.json').open() as stream:
            start = json.load(stream)
        with (anchor / 'sim_checkpoint.pt').open('rb') as stream:
            if not stream.read(1):
                raise ValueError('仿真检查点文件为空')
        prefix = anchor / 'prefix'
        prefix_decisions = sorted(int(path.name) for path in prefix.iterdir()
                                  if path.is_dir() and path.name.isdigit()
                                  and (path / 'decision.json').is_file())
        if not prefix_decisions or prefix_decisions != list(range(len(prefix_decisions))):
            raise ValueError('检查点缺少可回放的策略历史前缀')
        if not (weights / 'config.json').is_file() or not (weights / 'model.safetensors.index.json').is_file():
            raise ValueError('模型权重目录缺少 config.json 或 safetensors 索引')
        if not self.task40_worker.is_file() or not self.task40_runner.joinpath('paired_sim_diagnostic.py').is_file():
            raise ValueError('Task40 检查点恢复运行脚本缺失')
        sim_gpu = request.get('sim_gpu', 0)
        if type(sim_gpu) is not int or sim_gpu not in (0, 1):
            raise ValueError('仿真 GPU 必须是 0 或 1')
        policy_host = os.environ.get('GROOT_TASK40_POLICY_HOST', '172.28.62.17')
        seed = request.get('restore_seed', 73002)
        cycles = request.get('restore_cycles', 10)
        port = request.get('restore_port', 5586)
        mode = request.get('memory_mode', 'A_normal')
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('策略随机种子必须在 0 到 2^32-1 之间')
        if type(cycles) is not int or not 1 <= cycles <= 60:
            raise ValueError('连续决策数必须在 1 到 60 之间')
        if type(port) is not int or not 1024 <= port <= 65535:
            raise ValueError('策略端口必须在 1024 到 65535 之间')
        if mode not in ('A_normal', 'B_empty'):
            raise ValueError('记忆模式仅支持 A_normal 或 B_empty')
        run_id = time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]
        output = self.task40_output / run_id
        plan = {'kind': 'task40_restore', 'task_id': 40, 'version': 'Task40',
                'group': 'checkpoint_restore', 'output': str(output),
                'instances': {str(sim_gpu): [0]}, 'policy_host': policy_host,
                'restore_anchor': str(anchor), 'weights': str(weights), 'seed': seed,
                'cycles': cycles, 'memory_mode': mode, 'policy_port': port}
        argv = ['python3', '-u', str(self.task40_worker), '--root', str(self.root),
                '--output', str(output), '--anchor', str(anchor), '--weights', str(weights),
                '--sim-gpu', str(sim_gpu), '--policy-host', policy_host, '--seed', str(seed),
                '--cycles', str(cycles), '--memory-mode', mode, '--port', str(port)]
        return {'argv': argv, 'command': shlex.join(argv), 'plan': plan}

    def prepare(self, request):
        if not isinstance(request, dict):
            raise ValueError("启动参数必须是 JSON 对象")
        if request.get('method_family') == 'ACT':
            return self._act_prepare(request)
        if request.get('resume_from') and (request.get('benchmark') == 'b1k2026' or
                str(request['resume_from']).startswith(('Output/B1k2026/', 'b1k2026/'))):
            return self._native_resume(request)
        if request.get('task40_restore') is True:
            return self._task40_restore_argv(request)
        if request.get('task40_collect') is True:
            return self._task40_collect(request)
        if request.get('task40_forward') is True:
            return self._task40_forward(request)
        if canonical_version(request.get('version')) == 'V_1_2':
            raise ValueError('V1.2 已移除；B1K-2026 从 V0.0 开始')
        if canonical_version(request.get('version')) in v12_contracts.B1K2026_VERSIONS:
            return self._v12_prepare(request)
        argv = self.argv(request)
        identity=None
        if self.policy_resolver:
            host,port=request.get('policy_host','172.28.62.17'),request.get('policy_port',5556)
            if request.get('resume_from'):
                path=Path(argv[argv.index('--resume-from')+1])
                config=json.loads((path/'results.json').read_text())['configuration']
                saved_host,saved_port=config['policy_server'].rsplit(':',1)
                host,port=request.get('policy_host',saved_host),request.get('policy_port',int(saved_port))
            identity=self.policy_resolver(host,int(port))
            if identity:
                if canonical_version(identity.get('version')) in ('V_1_2', v12_contracts.B1K2026_VERSION) or identity.get('protocol')=='b1k2026_websocket':
                    raise ValueError('N1.7 websocket service cannot be evaluated by the legacy B1K2025 runner')
                group=request.get('group')
                if not request.get('resume_from') and group in ('baseline','memory','official') and identity.get('method') and group!=identity['method']:
                    raise ValueError('结果方法 '+group+' 与推理服务实际方法 '+identity['method']+' 不一致，请选择对应分组')
                if not request.get('resume_from'):
                    if not group and identity.get('method'):
                        argv += ['--group',identity['method']]
                    identity_version = canonical_version(identity.get('version')) or ''
                    if (not request.get('version') and
                            (re.fullmatch(r'V_[0-9]+(?:_[0-9]+)?', identity_version) or
                             re.fullmatch(r'V[0-9]+_[0-9]+', identity_version))):
                        argv += ['--version',identity_version]
                argv += ['--policy-identity',json.dumps(identity,ensure_ascii=False)]
        result = subprocess.run(argv + ["--dry-run"], cwd=self.root, stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, timeout=20)
        if result.returncode:
            raise ValueError((result.stderr or result.stdout).strip().splitlines()[-1])
        try:
            plan, _ = json.JSONDecoder().raw_decode(result.stdout.lstrip())
        except ValueError as error:
            raise ValueError("启动脚本未返回有效运行计划") from error
        if request.get("seed") == "random":
            argv[argv.index("--seed") + 1] = str(plan["base_seed"])
        return {"argv": argv, "command": shlex.join(argv), "plan": plan}

    def _task40_collect(self, request):
        allowed = {'task40_collect', 'sim_gpu', 'seed', 'cycles', 'instances', 'policy_host',
                   'policy_port', 'sim_slots', 'repetitions', 'restore_checkpoint', 'restore_repeats',
                   'controlled_reclosure', 'full_task_eval', 'capture_approach', 'experiment', 'renderer_aa',
                   'renderer_probe', 'renderer_gi_history', 'renderer_disable_indirect_diffuse'}
        if set(request) - allowed:
            raise ValueError('不支持的 Task40 采集参数')
        directed = None
        group = request.get('experiment', TASK40_DEFAULT_EXPERIMENT)
        experiment = self.task40_root(group)
        if 'restore_checkpoint' in request:
            archive = os.environ.get('GROOT_TASK40_ARCHIVE_ROOT')
            remote_archive = Path(archive) if archive and group == TASK40_BASELINE_EXPERIMENT else None
            if remote_archive is None and self.task40_experiment.resolve() != self.root / 'Output/test_01/experiment_09':
                raise ValueError('Task40 定向恢复仅支持本机评估')
            draft = self._task40_path(request['restore_checkpoint'], '失败检查点', root=remote_archive)
            directed = self._task40_failure_lineage(draft, archive_root=remote_archive)
        gpu = request.get('sim_gpu', 0)
        seed = request.get('seed', directed['source_seed'] if directed else None)
        cycles = request.get('cycles', 60 if directed else 300)
        slots = request.get('sim_slots', 1)
        repetitions = request.get('repetitions', 1)
        restore_repeats = request.get('restore_repeats', 1)
        renderer_aa = request.get('renderer_aa')
        renderer_probe = request.get('renderer_probe', False)
        gi_history = request.get('renderer_gi_history')
        disable_indirect_diffuse = request.get('renderer_disable_indirect_diffuse', False)
        controlled = request.get('controlled_reclosure', False)
        full_task_eval = request.get('full_task_eval', False)
        capture_approach = request.get('capture_approach', False)
        instances = request.get('instances', [directed['instance']] if directed else None)
        host = request.get('policy_host', '172.28.62.17')
        port = request.get('policy_port')
        if type(gpu) is not int or gpu not in (0, 1):
            raise ValueError('仿真 GPU 必须是 0 或 1')
        if type(slots) is not int or slots not in (1, 2):
            raise ValueError('Task40 单卡环境数只能为 1 或 2')
        if not isinstance(instances, list) or not 1 <= len(instances) <= 10 or any(type(i) is not int or i not in range(10) for i in instances) or len(set(instances)) != len(instances):
            raise ValueError('请选择 1–10 个不同的 Task40 实例')
        if type(repetitions) is not int or not 1 <= repetitions <= 10 // len(instances):
            raise ValueError('每个作业最多执行 10 条轨迹')
        if type(seed) is not int or not 0 <= seed <= 2**32 - len(instances) * repetitions:
            raise ValueError('采集种子超出范围')
        if type(cycles) is not int or not 1 <= cycles <= 300:
            raise ValueError('决策数必须在 1 到 300 之间')
        if 'restore_repeats' in request and (not directed or type(restore_repeats) is not int
                                             or restore_repeats not in (1, 2)):
            raise ValueError('Task40 恢复重复次数仅支持对同一检查点恢复 1 或 2 次')
        if 'renderer_aa' in request and (not directed or restore_repeats != 2
                                         or type(renderer_aa) is not int or renderer_aa not in (0, 3)):
            raise ValueError('渲染 AA 仅支持双次恢复诊断，取值为 0 或 3')
        if type(renderer_probe) is not bool or (renderer_probe and (
                not directed or restore_repeats != 2 or 'policy_port' in request
                or 'policy_host' in request or not 2 <= cycles <= 10)):
            raise ValueError('固定动作诊断要求恢复同一检查点两次、重放 2–10 个动作块，且不连接推理服务')
        if 'renderer_gi_history' in request and (not renderer_probe or type(gi_history) is not int or gi_history != 1):
            raise ValueError('间接光照历史长度 1 仅用于固定动作诊断')
        if 'renderer_disable_indirect_diffuse' in request and (
                not renderer_probe or type(disable_indirect_diffuse) is not bool):
            raise ValueError('关闭间接漫反射仅用于固定动作诊断')
        if type(controlled) is not bool or (controlled and directed):
            raise ValueError('Task40 受控重关必须从任务初始状态开始')
        if type(full_task_eval) is not bool or (full_task_eval and (
                directed or controlled or group not in (TASK40_NEXT_EXPERIMENT, TASK40_BASELINE_EXPERIMENT))):
            raise ValueError('完整任务评估只支持指定实验中的初始状态对照')
        if directed and (instances != [directed['instance']] or seed != directed['source_seed']
                         or repetitions != 1 or cycles > 60):
            raise ValueError('Task40 定向恢复限原父轨迹实例和种子、单环境、每次最多 60 个决策')
        if not renderer_probe and (not isinstance(host, str) or
                (host != '172.28.62.17' and group != TASK40_OPENVLA_EXPERIMENT)
                or type(port) is not int or not 1024 <= port <= 65535):
            raise ValueError('请选择已就绪的 Task40 诊断推理端口')
        identity = self.policy_resolver(host, port) if not renderer_probe and self.policy_resolver else None
        official = group in (TASK40_BASELINE_EXPERIMENT, TASK40_OPENVLA_EXPERIMENT) and (
            identity or {}).get('method') == 'official'
        rebuild = bool(directed and group in (TASK40_BASELINE_EXPERIMENT, TASK40_OPENVLA_EXPERIMENT) and not official)
        if not renderer_probe and (not identity or not (identity.get('task40_diagnostics') or official)):
            raise ValueError('该端口未运行 Task40 诊断推理服务')
        if type(capture_approach) is not bool or (capture_approach and (
                group != TASK40_BASELINE_EXPERIMENT or directed or controlled or full_task_eval
                or official or not identity.get('task40_trace'))):
            raise ValueError('首次门前检查点只从 Experiment 11 V1 的真实新轨迹采集')
        if not renderer_probe and (controlled or group == TASK40_NEXT_EXPERIMENT) and not identity.get('task40_trace'):
            raise ValueError('该 Task40 采集配置要求使用增强诊断推理端口')
        if directed and not renderer_probe and not official and (
                not identity.get('task40_trace') or (not rebuild and identity.get('checkpoint') != directed['policy_weights'])):
            raise ValueError('Task40 定向恢复要求使用与父轨迹权重一致的增强诊断推理端口')
        anchor = Path(os.environ.get('GROOT_TASK40_ANCHOR',
            self.root / 'Output/test_01/experiment_01/checkpoints')).resolve(strict=True)
        # The Experiment 12 worker uses RPC. The checkpoint path is policy
        # provenance on the inference host, including for initial collection.
        if group == TASK40_OPENVLA_EXPERIMENT:
            remote_weights = (identity or {}).get('checkpoint') or (directed or {}).get('policy_weights')
            if not remote_weights:
                raise ValueError('Experiment 12 需要推理服务登记实际 checkpoint')
            weights = Path(remote_weights)
        else:
            weights = Path(os.environ.get('GROOT_TASK40_WEIGHTS',
                self.root / 'Output/task40_memory_overnight/replay/original_step4000')).resolve(strict=True)
        output = experiment / 'runs' / uuid.uuid4().hex[:12]
        plan = {'kind': 'task40_collect', 'task_id': 40, 'version': (identity or {}).get('version'),
                'group': group, 'output': str(output), 'instances': {str(gpu): instances},
                'seed': seed, 'cycles': cycles, 'sim_slots': slots, 'repetitions': repetitions,
                'policy_host': host, 'policy_port': port,
                'policy_identity': identity}
        if rebuild:
            plan['rebuild_policy_history'] = True
        if official:
            plan['official_policy'] = True
        argv = ['python3', '-u', str(self.task40_worker), '--root', str(self.root),
                '--output', str(output), '--anchor', str(anchor), '--weights', str(weights),
                '--sim-gpu', str(gpu), '--policy-host', host, '--port', str(port or 0),
                '--seed', str(seed), '--cycles', str(cycles)]
        if directed:
            plan.update(phase='directed_restore', restore_checkpoint=str(draft),
                        lineage=directed, restore_repeats=restore_repeats)
            if group in (TASK40_BASELINE_EXPERIMENT, TASK40_OPENVLA_EXPERIMENT):
                plan['stop_at_first_open'] = True
            if restore_repeats == 2:
                argv += ['--restore-repeats', '2', '--renderer-audit']
                if renderer_aa is not None:
                    plan['renderer_aa'] = renderer_aa
                    argv += ['--renderer-aa', str(renderer_aa)]
            if renderer_probe:
                plan.update(phase='renderer_probe', policy_host=None,
                            policy_identity={'checkpoint': directed['policy_weights'], 'binding': 'archived_actions'})
                if gi_history is not None:
                    plan['renderer_gi_history'] = gi_history
                if disable_indirect_diffuse:
                    plan['renderer_disable_indirect_diffuse'] = True
        else:
            argv += ['--collect-instances', *map(str, instances), '--collect-repetitions', str(repetitions)]
            if controlled:
                plan.update(controlled_reclosure=True, phase='controlled_reclosure')
            if full_task_eval:
                plan.update(full_task_eval=True, phase='full_task_eval')
            if capture_approach:
                plan.update(capture_approach=True, phase='approach_capture')
        argv += ['--experiment-plan', json.dumps(plan, ensure_ascii=False)]
        return {'argv': argv, 'command': shlex.join(argv), 'plan': plan}

    def _task40_failure_lineage(self, checkpoint, archive_root=None):
        run = checkpoint.parent.parent
        exp = archive_root/'Output/test_01' if archive_root is not None else self.root/'Output/test_01'
        valid_runs = {exp/'experiment_07/episodes', exp/'experiment_09/runs', exp/'experiment_10/runs'}
        baseline_runs = exp/TASK40_BASELINE_EXPERIMENT/'runs' if archive_root is not None else self.task40_root(TASK40_BASELINE_EXPERIMENT)/'runs'
        valid_runs.add(baseline_runs)
        if archive_root is None:
            valid_runs.update((self.task40_experiment/'runs', self.task40_root(TASK40_NEXT_EXPERIMENT)/'runs'))
        if checkpoint.parent.name != 'checkpoints' or run.parent not in valid_runs:
            raise ValueError('失败检查点必须位于 Exp07 或 Exp09 的原始轨迹目录')

        def archive_file(folder, filename):
            file = folder / filename
            if not file.is_file() or file.resolve() != file or not file.stat().st_size:
                raise ValueError(f'Task40 归档文件缺失、为空或不在原目录：{file}')
            return file

        def read(folder, filename):
            return json.loads(archive_file(folder, filename).read_text())

        for filename in ('sim.pt', 'memory.pt', 'policy_rng_online.pt', 'observation.npz', 'physical.json'):
            archive_file(checkpoint, filename)
        try:
            source = read(checkpoint, 'source.json')
            branch, decision, step = (source[key] for key in ('branch', 'decision', 'step'))
            match = re.fullmatch(r'episode_i([0-9])_s([0-9]{1,10})_A_normal', branch)
            if not match or type(decision) is not int or decision < 1 or type(step) is not int or step != decision * 8:
                raise ValueError('失败检查点必须关联任务初始状态的完整策略决策及对应物理步')
            instance, seed = map(int, match.groups())
            parent = run / 'metrics' / branch
            trial = read(parent, 'trial.json')
            initial = read(parent, 'initial.json')
            if (trial['branch'], trial['instance'], trial['seed'], trial['start_step'], trial['mode'], trial['origin']) != (
                    branch, instance, seed, 0, 'A_normal', None) or not step < trial['end_step'] or (
                    trial['stop_reason'] == 'physx_crashed'):
                raise ValueError('失败检查点与父轨迹实例、种子或起点不一致')
            policy = initial['policy']
            if policy['seed'] != seed or not policy['policy_weights']:
                raise ValueError('父轨迹缺少匹配的策略身份')
            target = parent / f'{decision:04d}'
            anchor_decision = read(target, 'decision.json')
            session = anchor_decision['session']
            if session['episode_ids'] != [branch] or session['env_ids'] != [0]:
                raise ValueError('父轨迹的策略会话与失败检查点不一致')
            for index in range(decision + 1):
                folder = parent / f'{index:04d}'
                row = anchor_decision if index == decision else read(folder, 'decision.json')
                if (row['decision'], row['start_step'], row['instance'], row['seed'], row['session']) != (
                        index, index * 8, instance, seed, session):
                    raise ValueError('父轨迹的决策前缀不连续或跨会话')
                if index < decision:
                    if (row['end_step'], row['executed_steps']) != ((index + 1) * 8, 8):
                        raise ValueError('父轨迹的决策前缀缺少完整的动作块')
                    for filename in ('observation.npz', 'executed.npz'):
                        archive_file(folder, filename)
            if (anchor_decision['language'] != source['language'] or
                    archive_file(target, 'observation.npz').read_bytes() != (checkpoint / 'observation.npz').read_bytes()):
                raise ValueError('失败检查点与父轨迹锚点观测或指令不一致')

            baseline = initial['truth']
            evidence = source['evidence']
            approach = evidence.get('capture_stage') == 'approach'
            if approach and run.parent != baseline_runs:
                raise ValueError('首次门前检查点必须来自 Experiment 11')
            if (baseline['step'] != 0 or baseline['Open'] is not False or baseline['ToggledOn'] is not False or
                    evidence['final_open'] is not False or evidence['final_toggled_on'] is not False or
                    source['memory_replay']['online_snapshot_saved'] is not True):
                raise ValueError('失败检查点缺少闭门、未启动的在线历史')
            contacts, peak = [], 0.0
            with archive_file(parent, 'truth.jsonl').open() as stream:
                for index in range(1, step + 1):
                    truth = json.loads(next(stream, 'null'))
                    if not truth or truth['step'] != index or truth['Open'] is not False or truth['ToggledOn'] is not False:
                        raise ValueError('父轨迹物理前缀不连续或已开门、已启动')
                    interaction = truth['interaction']
                    if any(contact['body'] == interaction['door_body'] for arm in interaction['contacts'].values()
                           for contact in arm):
                        contacts.append(index)
                        peak = max(peak, abs(truth['hinge'] - baseline['hinge']))
            if approach:
                distance = task40_approach_distance(truth)
                if contacts or not math.isfinite(distance) or distance > 0.12 or abs(truth['hinge']-baseline['hinge']) > .005:
                    raise ValueError('首次门前检查点必须在接触门前且手指距离门体不超过 12 cm')
            elif len(contacts) < 3 or contacts != evidence['door_contact_steps'] or not math.isfinite(peak) or peak < 0.005:
                raise ValueError('父轨迹缺少与检查点一致的真实闭门拉动证据')
            saved_joints = read(checkpoint, 'physical.json')['joints']
            microwave, = truth['microwaves']
            if (truth['decision'] != decision - 1 or truth != anchor_decision['state_before'] or
                    saved_joints[microwave] != truth['microwaves'][microwave]['joint_positions'] or
                    saved_joints['robot_r1'] != truth['robots']['robot_r1']['joint_positions']):
                raise ValueError('失败检查点物理状态与父轨迹锚点不一致')
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError('失败检查点或父轨迹记录格式不完整') from error
        return {'source': 'directed_restore', 'prefix': str(parent), 'instance': instance, 'source_seed': seed,
                'origin_id': f'instance={instance}/seed={seed}', 'parent_branch': branch,
                'start_step': step, 'start_decision': decision,
                'anchor_stage': 'approach' if approach else 'after_attempt',
                'policy_weights': policy['policy_weights']}

    def _task40_forward(self, request):
        if set(request) - {'task40_forward', 'batch', 'policy_host', 'policy_port', 'experiment'}:
            raise ValueError('不支持的 Task40 冻结前向参数')
        group = request.get('experiment', TASK40_DEFAULT_EXPERIMENT)
        experiment = self.task40_root(group)
        batch = self._task40_path(request.get('batch'), '前向配置')
        if not batch.is_relative_to(experiment.resolve()) or batch.suffix != '.json' or not batch.is_file():
            raise ValueError('前向配置必须是所选实验下的 JSON 文件')
        host = request.get('policy_host', '172.28.62.17')
        port = request.get('policy_port')
        if not isinstance(host, str) or (host != '172.28.62.17' and group != TASK40_OPENVLA_EXPERIMENT
                ) or type(port) is not int or not 1024 <= port <= 65535:
            raise ValueError('请选择已就绪的 Task40 前向诊断端口')
        identity = self.policy_resolver(host, port) if self.policy_resolver else None
        if not identity or not identity.get('task40_trace'):
            raise ValueError('所选推理端口未启用 Task40 记忆前向诊断')
        output = experiment / 'runs' / uuid.uuid4().hex[:12]
        plan = {'kind': 'task40_forward', 'task_id': 40, 'group': group,
                'version': identity.get('version'), 'instances': {}, 'output': str(output),
                'batch': str(batch), 'policy_host': host, 'policy_port': port, 'policy_identity': identity}
        argv = ['bash', str(self.root / 'scripts/b1k_python.sh'), '-u', str(self.task40_forward_worker),
                '--root', str(self.root), '--output', str(output), '--policy-host', host,
                '--port', str(port), '--batch', str(batch), '--experiment-plan', json.dumps(plan, ensure_ascii=False)]
        return {'argv': argv, 'command': shlex.join(argv), 'plan': plan}

    @staticmethod
    def _policy_port(plan):
        if plan.get('policy_port') is not None:
            return plan['policy_port']
        server = plan.get('policy_server') or ''
        match = re.fullmatch(r'172\.28\.62\.17:(\d+)', server)
        return int(match[1]) if match else None

    def start(self, request, *, registration=None):
        from benchmarks.b1k2026.task40_controls import stage_k16_request
        if isinstance(request, dict):
            request = stage_k16_request('evaluation', request)
        if isinstance(request,dict) and request.get('stage_chunk_ack') is True and (
                not isinstance(request.get('expected_stage_chunk_sha256'),str)
                or not re.fullmatch(r'[a-f0-9]{64}',request['expected_stage_chunk_sha256'])):
            raise ValueError('stage chunk start requires the exact preview digest')
        expected_pose=None
        if isinstance(request,dict) and request.get('stage_base_pose') is not None:
            expected_pose=request.get('expected_stage_base_pose_sha256')
            if not isinstance(expected_pose,str) or not re.fullmatch(r'[0-9a-f]{64}',expected_pose):
                raise ValueError('base pose start requires the exact preview SHA256')
        from workbench.experiments.evaluation_ledger import NAVIGATION_OBSERVATION_MODE, NAVIGATION_OBSERVATION_MODES, is_navigation_observation
        expected = None
        if isinstance(request, dict) and request.get('navigation_observation_mode') in NAVIGATION_OBSERVATION_MODES:
            expected = request.get('expected_navigation_observation_sha256')
            if not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected):
                raise ValueError('navigation observation start requires the exact preview SHA256')
        expected_aa = None
        if isinstance(request, dict) and 'expected_aa_service_sha256' in request:
            request = dict(request)
            expected_aa = request.pop('expected_aa_service_sha256')
            if not isinstance(expected_aa, str) or not re.fullmatch('[0-9a-f]{64}', expected_aa):
                raise ValueError('invalid A/A service binding')
        prepared = self.prepare(request)
        plan = prepared["plan"]
        if plan.get('aa_service_sha256') != expected_aa:
            raise ValueError('A/A service changed or missing frozen preview identity')
        if (plan.get('stage_plan') or {}).get('stage_base_pose') is not None:
            if expected_pose is None or plan.get('stage_base_pose_sha256')!=expected_pose:
                raise ValueError('base pose frozen preview identity mismatch')
        if expected is not None or is_navigation_observation(plan):
            if (expected is None or not is_navigation_observation(plan)
                    or plan.get('navigation_observation_sha256') != expected):
                raise ValueError('navigation observation frozen preview identity mismatch')
        # Both native and legacy plans carry the simulator GPU assignments.
        gpus = set(plan.get("instances", {}))
        if not gpus:
            gpus = {str(gpu) for gpu in plan.get("gpus", [plan.get("gpu_index", 0)])}
        with self.lock:
            if plan.get('use_existing_policy'):
                endpoint = plan['policy_identity']
                endpoints = plan.get('policy_identities') or [endpoint]
                from benchmarks.b1k2026.inference.sessions import check_capacity
                check_capacity(endpoints, [job['plan'] for job in self.jobs if job['process'].poll() is None])
            collect = plan.get('kind') == 'task40_collect'
            experiment = plan.get('kind') in TASK40_EXPERIMENT_KINDS
            active = [job for job in self.jobs if job['process'].poll() is None]
            same_gpu = [job for job in active if gpus & {str(gpu) for gpu in job['gpus']}]
            port = self._policy_port(plan)
            if port is not None and any(
                    (experiment or job['plan'].get('kind') in TASK40_EXPERIMENT_KINDS)
                    and self._policy_port(job['plan']) == port for job in active):
                raise ValueError('该诊断推理端口已绑定另一作业')
            if plan.get('kind') == 'b1k2026_websocket':
                from benchmarks.b1k2026.evaluation.auto_evaluation import local_gpus, SIM_ENV_BUDGET_MIB, SIM_OCCUPANCY_LIMIT_MIB
                from workbench.jobs.auto_evaluation import simulation_warmed
                usage = {str(g['index']): g for g in local_gpus()}
                instances = plan.get('instances') or {}
                for gpu in gpus:
                    g = str(gpu)
                    row = usage.get(g)
                    count = len(instances.get(g, instances.get(gpu, []))) or 1
                    if (row is None or float(row['used_mb']) + count * SIM_ENV_BUDGET_MIB
                            > min(SIM_OCCUPANCY_LIMIT_MIB, float(row['total_mb']))):
                        raise ValueError('仿真 GPU 预计显存超过 46 GiB 或无法读取，请等待')
                if any(not simulation_warmed(dict(job.get('plan') or {},pid=job['process'].pid,
                        process_start=job.get('process_start'))) for job in same_gpu):
                    raise ValueError('同卡评估仍在初始化，请等待显存稳定')
                # Explicit one-job multi-env layouts retain their native
                # budget; a concurrent admission never defaults to a third
                # live environment on the same card. Unknown allocation and
                # non-native consumers cannot certify spare slots.
                for gpu in gpus:
                    peers=[job for job in same_gpu if str(gpu) in {str(g) for g in job['gpus']}]
                    if not peers:
                        continue
                    used_slots=0
                    for peer in peers:
                        registered=peer.get('plan') or {}
                        slots=(registered.get('instances') or {}).get(str(gpu))
                        if (registered.get('kind')!='b1k2026_websocket' or not isinstance(slots,list) or not slots):
                            raise ValueError('该 GPU 已有工作台评估，请选择另一张 GPU 或等待结束')
                        used_slots+=len(slots)
                    requested=instances.get(str(gpu),instances.get(gpu,[]))
                    if not isinstance(requested,list) or not requested or used_slots+len(requested)>2:
                        raise ValueError('该 GPU 已有工作台评估，请选择另一张 GPU 或等待结束')
            if same_gpu and plan.get('kind') != 'b1k2026_websocket':
                if not (collect and plan['sim_slots'] == 2 and len(same_gpu) == 1
                        and same_gpu[0]['plan'].get('kind') == 'task40_collect'):
                    raise ValueError('该 GPU 已有工作台评估，请选择另一张 GPU 或等待结束')
                first_plan = same_gpu[0]['plan']
                first_output = Path(first_plan['output'])
                first_decision = (first_plan['lineage']['start_decision']
                                  if first_plan.get('phase') == 'directed_restore' else 0)
                if not any(first_output.glob(f'metrics/*/{first_decision:04d}/decision.json')):
                    raise ValueError('首个 worker 需完成第一轮决策后才能增加同卡 worker')
            job_id = plan.get('resume_job_id') or uuid.uuid4().hex[:12]
            launch = lambda: self._start_prepared(prepared, plan, job_id, gpus, experiment)
            if registration is not None:
                return registration.submit(plan, job_id, launch)
            return launch()

    def registered_evaluation_receipt(self, context):
        """Reconcile only an actual, exact native launch, not a pre-spawn file."""
        from workbench.jobs.evaluation_registration import matching_native_plan
        if context.get('device') != 'local':
            return None
        expected = context.get('expected_evaluation_id')
        with self.lock:
            matches = [job for job in self.jobs if job['id'] == expected]
            if len(matches) != 1:
                return None
            job = matches[0]
            try:
                output = Path(job['plan']['output'])
                artifact = output.relative_to(self.root).as_posix()
                path = output / 'job.json'
                if path.is_symlink() or path.resolve() != path:
                    return None
                plan = json.loads(path.read_text())
                if (plan.get('job_id') != expected or plan.get('output') != str(output)
                        or not matching_native_plan(context, plan, artifact)):
                    return None
            except (OSError, ValueError, TypeError, KeyError):
                return None
            # self.jobs is appended only after Popen returns. On restart,
            # native restore requires an exact reattached worker or runner terminal.
            return self._native_status_isolated(job, catalog=True)

    def _start_prepared(self, prepared, plan, job_id, gpus, experiment):
        self.log_root.mkdir(parents=True, exist_ok=True)
        log_root = self.task40_root(plan['group']) / 'logs' if experiment else self.log_root
        log_root.mkdir(parents=True, exist_ok=True)
        log_path = log_root / (f"{job_id}-resume{len(plan.get('resume_history', []))}.log"
                               if plan.get('resume_from') else f"{job_id}.log")
        if experiment:
            prepared['plan']['job_id'] = job_id
            prepared['plan']['started_at'] = time.strftime("%Y-%m-%d %H:%M:%S")
            prepared['argv'][-1] = json.dumps(prepared['plan'], ensure_ascii=False)
            prepared['command'] = shlex.join(prepared['argv'])
        elif plan.get('kind') == 'b1k2026_websocket':
            output = Path(plan['output'])
            if plan.get('resume_from'):
                if (self._native_active(output) or hashlib.sha256((output / 'job.json').read_bytes()).hexdigest()
                        != plan['resume_expected_digest']):
                    raise ValueError('评估在预览后已变化或已被续跑，请刷新')
            elif output.exists() and any(output.iterdir()):
                raise ValueError('B1K-2026 评估输出目录已被占用：' + str(output))
            output.mkdir(parents=True, exist_ok=True)
            launch_argv = materialize_parallel_specs(
                prepared['argv'], output, self.root / 'evaluation/scripts/run_v12_b1k2026.py')
            if launch_argv != prepared['argv']:
                prepared.update(argv=launch_argv, command=shlex.join(launch_argv))
            plan['job_id'] = job_id
            plan['started_at'] = time.strftime("%Y-%m-%d %H:%M:%S")
            self._write_launch_record(output / 'job.json', plan)
            # Every native evaluation (including newer versions) is
            # recorded before starting a worker; no result is implied.
            policy = plan.get('policy_identity', {})
            checkpoint = policy.get('checkpoint', {}).get('path')
            training_identity = policy.get('training_identity') or {}
            step = training_identity.get('optimizer_step')
            checkpoint_id = (f"{training_identity['run_id']}__step{step:06d}"
                             if training_identity.get('run_id') and type(step) is int
                             else 'official-sha256:' + str(plan.get('checkpoint_sha256')))
            previous_evaluation = json.loads((output / 'evaluation.json').read_text()) if plan.get('resume_from') and (output / 'evaluation.json').is_file() else {}
            task_id = (
                plan.get('task_id')
                if type(plan.get('task_id')) is int
                else B1K2026_TASK_IDS.get(plan.get('task_id'))
            )
            task_name = next(
                (name for name, value in B1K2026_TASK_IDS.items() if value == task_id),
                plan.get('task_id'),
            )
            evaluation = {
                'schema': 'b1k2026-evaluation-v1', 'benchmark': 'b1k2026',
                'run_id': training_identity.get('run_id'),
                'checkpoint_id': checkpoint_id,
                'checkpoint_path': checkpoint,
                'checkpoint_sha256': plan.get('checkpoint_sha256'),
                'task_id': task_id,
                'task': task_name, 'protocol': plan.get('protocol'),
                'training_data_manifest_sha256': training_identity.get('data_manifest_sha256'),
                'evaluation_data': plan.get('evaluation_data'),
                'instance': plan.get('instance'), 'attempt': plan.get('attempt'),
                'seed': plan.get('seed'), 'workbench_job_id': job_id,
                'state': 'starting', 'metrics': previous_evaluation.get('metrics'),
                'artifacts': previous_evaluation.get('artifacts', []),
                'resume_history': plan.get('resume_history', []),
                'engineering_smoke': plan.get('engineering_smoke', False),
                'engineering_id': plan.get('engineering_id'),
                'research_denominator_eligible': plan.get('research_denominator_eligible', True),
            }
            if plan.get('stage_protocol') == 'diagnostic-stage-v1':
                evaluation.update(stage_protocol=plan['stage_protocol'],
                    engineering_smoke=plan.get('engineering_smoke',False),
                    engineering_id=plan.get('engineering_id'),
                    research_denominator_eligible=plan.get('research_denominator_eligible',True))
            evaluation.update(_native_research_flags(evaluation, plan.get('request'), plan))
            from workbench.experiments.evaluation_ledger import is_navigation_observation
            if is_navigation_observation(plan):
                evaluation.update(navigation_observation_mode=plan['stage_plan']['navigation_observation_mode'],
                    navigation_observation_sha256=plan['navigation_observation_sha256'])
            if plan.get('task40_controls'):
                evaluation['task40_controls'] = plan['task40_controls']
            if plan.get('aa_service_sha256'):
                evaluation['job_sha256'] = hashlib.sha256((output/'job.json').read_bytes()).hexdigest()
            if 'stage_chunk_sha256' in plan:
                evaluation.update(stage_chunk_ack=True,stage_chunk_sha256=plan['stage_chunk_sha256'])
            if plan.get('stage_base_pose_sha256') is not None:
                evaluation['stage_base_pose_sha256']=plan['stage_base_pose_sha256']
            self._write_launch_record(output / 'evaluation.json', evaluation)
        try:
            with log_path.open("ab") as log:
                process = subprocess.Popen(prepared["argv"], cwd=self.root, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError:
            if plan.get('kind') == 'b1k2026_websocket' and not plan.get('resume_from'):
                evaluation['state'] = 'failed'
                evaluation['error_phase'] = 'worker_start'
                self._write_launch_record(output / 'evaluation.json', evaluation)
            raise
        job = {"id": job_id, "process": process, "gpus": gpus, "log_path": log_path,
               "command": prepared["command"], "plan": prepared["plan"],
               "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "process_start": self._process_start(process.pid)}
        if plan.get('resume_from'):
            self.jobs = [previous for previous in self.jobs if previous['id'] != job_id]
        self.jobs.append(job)
        return self._status(job)

    @staticmethod
    def _write_launch_record(path, payload):
        pending = path.with_suffix('.launch-pending')
        with pending.open('w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(path)

    def _full_terminal_projection(self, output, plan, job_id, row, record, observed_state,
                                  keys, metrics, paths, *, artifact_paths=None):
        """Publish a live attempt once, or project its sealed evidence without writing."""
        bound = _native_manifest_matches(record, plan, job_id)
        if bound:
            row.update(_native_research_flags(row, record, record.get('request')))
        sealed = bound and _bound_terminal_state(record, job_id) is not None
        projection = None
        if sealed:
            if record.get('completed_at') is not None:
                row['completed_at'] = record['completed_at']
            archived = _native_sealed_metrics(record, plan)
            if archived is not None and not paths:
                keys, metrics = archived
                projection = _sealed_episode_projection(record, len(metrics))
                row['native_results'] = keys
                row['result_ready'] = bool(keys)
        if projection is None:
            projection = _native_episode_projection(output, keys, metrics, max(0, len(paths) - len(metrics)))
        selected = projection['selected']
        selected_keys = [keys[i] for i in selected]
        selected_metrics = [metrics[i] for i in selected]
        row.update({key: value for key, value in projection.items() if key != 'selected'})
        if not row.get('catalog_only') or not paths:
            row['native_metrics'] = selected_metrics
        else:
            row['native_metrics'] = [row['native_metrics'][i] for i in selected]
        row['native_episode_keys'] = selected_keys
        if row.get('paper_terminal_records_complete') and projection['progress_identity_ambiguous_episodes']:
            row['paper_terminal_records_complete'] = False

        if bound and _owns_live_terminal_transition(record, job_id, observed_state):
            if artifact_paths is None:
                artifact_paths = [path.relative_to(output).as_posix() for path in paths]
                artifact_paths += [path.relative_to(output).as_posix()
                                   for pattern in ('videos/*', 'env*/videos/*')
                                   for path in output.glob(pattern) if path.is_file()]
            terminal = dict(record, **_native_research_flags(row), state=observed_state,
                            metrics=metrics, native_episode_keys=keys, artifacts=sorted(set(artifact_paths)),
                            episode_projection=projection, returncode=row['returncode'],
                            completed_at=time.strftime('%Y-%m-%d %H:%M:%S'))
            evidence = dict(terminal, metrics=selected_metrics, native_episode_keys=selected_keys)
            try:
                from benchmarks.b1k2026.evaluation.execution_summary_adapter import (
                    full_evaluation_source_fingerprint, summarize_full_evaluation_manifest,
                )
                summary = summarize_full_evaluation_manifest(output, evidence)
                summary['source_fingerprint'] = full_evaluation_source_fingerprint(output, evidence)
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                summary = dict(schema='b1k2026-execution-summary-v1', status='incomplete',
                               coverage=dict(listed_episodes=len(selected_keys), complete_episodes=0),
                               episodes=[], unknown=['terminal_execution_evidence_unavailable'])
            if (record.get('task40_controls') or {}).get('task40_wb_avoidance') == 'v1':
                from benchmarks.b1k2026.evaluation.wb_receipts import episode_receipts
                terminal['wb_avoidance_episodes'] = episode_receipts(
                    output, selected_keys, selected_metrics, record['task40_controls'])
            terminal['execution_summary'] = summary
            self._write_launch_record(output / 'evaluation.json', terminal)
            record, sealed = terminal, True
            row['completed_at'] = terminal['completed_at']
        if sealed:
            if isinstance(record.get('execution_summary'), dict):
                row['execution_summary'] = record['execution_summary']
            if isinstance(record.get('artifacts'), list):
                row['archived_artifact_paths'] = record['artifacts']

    @staticmethod
    def _process_start(pid):
        try:
            fields = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
            return fields[19] if fields[0] != 'Z' else None
        except (OSError, IndexError):
            return None

    def stop_restore(self, request):
        if not isinstance(request, dict) or set(request) != {'job'} or not isinstance(request['job'], str):
            raise ValueError('请选择一个 Task40 恢复任务')
        with self.lock:
            job = next((item for item in self.jobs if item['id'] == request['job']), None)
            if job is None or job['plan'].get('kind') not in ('task40_restore', *TASK40_EXPERIMENT_KINDS):
                raise ValueError('找不到可停止的 Task40 恢复任务')
            pid = job['process'].pid
            expected = job.get('process_start')
            if self._process_start(pid) != expected or expected is None:
                raise ValueError('恢复进程已结束或发生变化，请刷新任务状态')
            arguments = (Path('/proc') / str(pid) / 'cmdline').read_bytes().decode(errors='replace')
            worker = self.task40_forward_worker if job['plan'].get('kind') == 'task40_forward' else self.task40_worker
            if str(worker) not in arguments:
                raise ValueError('进程身份不匹配，未发送停止信号')
            descriptor = os.pidfd_open(pid)
            try:
                signal.pidfd_send_signal(descriptor, signal.SIGTERM)
            finally:
                os.close(descriptor)
            return {'state': 'stopping', 'job': request['job'], 'message': '正在停止并清理 Task40 策略与仿真进程'}

    def _status(self, job):
        code = job["process"].poll()
        try:
            with job["log_path"].open("rb") as log:
                header = log.read(65536).decode(errors="replace")
                log.seek(max(0, os.fstat(log.fileno()).st_size - 12000))
                tail = log.read().decode(errors="replace")
        except FileNotFoundError:
            if code is None:
                raise  # A live worker losing its log needs investigation.
            header = ''
            tail = 'Historical artifacts were permanently deleted through Workbench resource cleanup.'
        plan = job["plan"]
        try:
            actual, _ = json.JSONDecoder().raw_decode(header.lstrip())
            if "output" in actual:
                plan = actual  # Actual CLI allocation wins over dry-run prediction.
        except ValueError:
            pass
        output = Path(plan["output"])
        evaluation = self.evaluation
        status = {"id": job["id"], "pid": job["process"].pid, "process_start": job.get("process_start"),
                "state": "running" if code is None else "complete" if code == 0 else "failed",
                "returncode": code, "started_at": job["started_at"], "output": str(output),
                "folder": (output.relative_to(self.root).as_posix()
                           if plan.get('kind') == 'b1k2026_websocket' and output.is_relative_to(self.root)
                           else output.relative_to(evaluation).as_posix() if output.is_relative_to(evaluation) else None),
                "result_ready": output.is_relative_to(evaluation) and (output / "results.json").is_file(),
                "command": job["command"], "log": str(job["log_path"]),
                "log_tail": "\n".join(tail.splitlines()[-20:]),
                "task_id": plan.get("task_id"), "gpus": sorted(job["gpus"]),
                "version": plan.get("version"), "group": plan.get("group"),
                "kind": plan.get("kind"), "seed": plan.get("seed"),
                "policy_identity": plan.get("policy_identity"), "policy_host": plan.get("policy_host"), "policy_port": self._policy_port(plan),
                "initiator": plan.get("initiator"),
                "process_start": job.get('process_start'), "batch": plan.get('batch')}
        if plan.get('kind') == 'b1k2026_websocket':
            status['benchmark'] = 'b1k2026'
            status['stage_protocol'] = plan.get('stage_protocol')
            status['continuous_boundary_protocol'] = plan.get('continuous_boundary_protocol')
            if plan.get('task40_controls'):
                status['task40_controls'] = plan['task40_controls']
            if 'stage_chunk_sha256' in plan:
                status.update(stage_chunk_ack=True,stage_chunk_sha256=plan['stage_chunk_sha256'])
            if plan.get('stage_base_pose_sha256') is not None:
                status['stage_base_pose_sha256']=plan['stage_base_pose_sha256']
            # Native runner duration is per launch/resume session, not the sum
            # of concurrent environment times. Historical jobs without a
            # measured terminal duration remain unknown.
            status['elapsed_wall_s'] = None
            try:
                launched_epoch = time.mktime(time.strptime(job['started_at'], '%Y-%m-%d %H:%M:%S'))
                if code is None:
                    status['elapsed_wall_s'] = max(0.0, time.time() - launched_epoch)
                else:
                    timing = json.loads((output / 'runner.json').read_text())
                    start = timing.get('started_epoch')
                    elapsed = timing.get('elapsed_wall_s')
                    if (type(start) in (int, float) and start >= launched_epoch - 2
                            and type(elapsed) in (int, float) and 0 <= elapsed < float('inf')):
                        status['elapsed_wall_s'] = elapsed
            except (OSError, ValueError, TypeError, OverflowError):
                pass
            status['policy_identities'] = plan.get('policy_identities')
            status['parallel_environments'] = plan.get('parallel_environments')
            try:
                archived = json.loads((output/'job.json').read_text(encoding='utf-8'))
            except (OSError, ValueError):
                archived = {}
            if not isinstance(archived, dict) or archived.get('job_id') != job['id']:
                archived = {}
            if not _native_identity_matches(archived, plan):
                archived = {}
            registered = job['plan']
            research_flags = _native_research_flags(archived.get('request'), archived,
                registered.get('request'), registered, plan.get('request'), plan)
            if archived:
                plan = {**archived, **{k: v for k, v in plan.items() if v is not None}}
            if code is not None:
                try:
                    runner_state = json.loads((output / 'runner.json').read_text()).get('state')
                except (OSError, ValueError):
                    runner_state = None
                if runner_state == 'paused':
                    status['state'] = 'paused'
            canonical_root = self.root / 'Output/B1k2026/v0' / {
                'V_0_0': 'v00', 'V_0_1': 'v01', 'V_0_2': 'v02'
            }.get(plan.get('version'), 'v00')
            from benchmarks.b1k2026.artifact_paths import is_evaluation_directory
            canonical = (
                output.is_relative_to(canonical_root)
                and is_evaluation_directory(output.relative_to(canonical_root).as_posix())
            ) or _is_act_evaluation_directory(self.root, output)
            status['management'] = dict(append=True, delete=True, pause=True) if canonical and (
                plan.get('version') in v12_contracts.B1K2026_VERSIONS
                or plan.get('method_family') == 'ACT'
            ) else {}
            status['environment_count'] = len(plan.get('request', {}).get('policy_endpoints') or
                                              plan.get('parallel_environments') or [None])
            status.update(record_video=plan.get('record_video'), video_steps_per_render=plan.get('video_steps_per_render'),
                          video_speedup=plan.get('video_speedup'), resume_history=plan.get('resume_history', []))
            if (plan.get('request') or {}).get('paired_instance_seeds') is not None:
                # Expose paired provenance so continuation can lock the
                # missing-scene path instead of accepting a custom budget.
                status['paired_instance_evaluation'] = True
            fields = ('official', 'rtc', 'attempt', 'instance', 'rollouts', 'protocol',
                      'language', 'checkpoint_sha256', 'source_revision', 'policy_identity',
                      'notes', 'initiator', 'display_version', 'method_family', 'evaluation_protocol')
            for key in fields:
                status[key] = plan.get(key) if plan.get(key) is not None else archived.get(key)
            artifact_reference = (
                output.relative_to(self.root).as_posix()
                if output.is_relative_to(self.root)
                else output.name
            )
            status['artifacts'] = v12_artifacts(output, artifact_reference=artifact_reference)
            from benchmarks.b1k2026.evaluation.workbench import stage_job_summary
            stage_payload = stage_job_summary(output, plan, include_records=True)
            stage_summary = stage_payload['summary'] if stage_payload is not None else None
            if plan.get('stage_protocol') == 'diagnostic-stage-v1':
                status['stage_protocol'] = plan['stage_protocol']
                status['stage_summary'] = stage_summary
                if plan.get('stage_chunk_ack'):
                    from benchmarks.b1k2026.inference.stage_chunk_ack import compact_stage_chunk_records
                    status['stage_chunk_receipts']=compact_stage_chunk_records((stage_payload or {}).get('records',[]))
                status['stage_plan'] = plan['stage_plan']
                from workbench.experiments.evaluation_ledger import stage_family_from_summary, is_navigation_observation
                observation = is_navigation_observation(plan)
                pose_diagnostic=plan['stage_plan'].get('stage_base_pose') is not None
                if pose_diagnostic:
                    status['stage_base_pose_records']=stage_payload['records'] if stage_payload else []
                if observation:
                    status['navigation_observation_mode'] = plan['stage_plan']['navigation_observation_mode']
                    status['navigation_observation_sha256'] = plan['navigation_observation_sha256']
                    status['evaluation_request'] = {'navigation_observation_mode': status['navigation_observation_mode']}
                    status['navigation_observation'] = (stage_summary or {}).get('navigation_observation')
                    status['navigation_observation_records'] = stage_payload['records'] if stage_payload else []
                if plan.get('gripper_te_mode') is not None:
                    status['gripper_te_mode'] = plan['gripper_te_mode']
                    status.setdefault('evaluation_request', {})['gripper_te_mode'] = plan['gripper_te_mode']
                status['evaluation_family'] = None if plan.get('stage_chunk_ack') else stage_family_from_summary(plan,stage_summary)
                status['stage_records'] = stage_payload['records'] if stage_payload and not observation and not pose_diagnostic else []
                if plan.get('continuous_boundary_protocol') == 'task40-nav-door-boundary-v2':
                    status['continuous_boundary'] = (stage_summary or {}).get('continuous_boundary')
                    status['legacy_shadow'] = (stage_summary or {}).get('legacy_shadow')
                    status['continuous_boundary_observation_records'] = stage_payload['records'] if stage_payload else None
                    status['execution_summary'] = _read_stage_execution_summary(output, plan['stage_plan'])
                if code is None:
                    self._attach_live_stage_progress(status, output, plan['stage_plan'])
                status['management']['append'] = False
                status['management']['resume_remaining'] = bool(not observation and plan.get('gripper_te_mode') is None and canonical and status['state'] in ('paused','failed') and (stage_summary is None or stage_summary['remaining_units']>0))
            if plan.get('aa_service_sha256'):
                status['aa_service_sha256'] = plan['aa_service_sha256']
                try:
                    launch = json.loads((output/'evaluation.json').read_text())
                    if launch.get('workbench_job_id') == job['id']:
                        status['job_sha256'] = launch['job_sha256']
                except (OSError, KeyError, ValueError, AttributeError):
                    pass
                status['management']['append'] = False
            status.update(research_flags)
            native_json = _native_episode_paths(output)
            status['result_ready'] = bool(native_json) or bool(stage_summary and stage_summary['recorded_units'])
            status['native_results'] = [str(path.relative_to(output)) for path in native_json]
            videos = [path for path in output.glob('videos/*') if path.is_file()]
            videos.extend(path for path in output.glob('env*/videos/*') if path.is_file())
            status['videos'] = [str(path.relative_to(output)) for path in sorted(videos)]
            status['native_metrics'] = []
            status['native_episode_keys'] = []
            native_validity_rows = []
            for path in native_json:
                try:
                    metrics = read_native_metrics(path)
                except (OSError, ValueError):
                    native_validity_rows.append({})
                    continue
                status['native_episode_keys'].append(path.relative_to(output).as_posix())
                status['native_metrics'].append(metrics)
                native_validity_rows.append(metrics)
            if native_json and plan.get('stage_protocol') == 'diagnostic-stage-v1':
                from workbench.episode_validity import episode_validity_summary
                validity = episode_validity_summary(native_validity_rows)
                status['episode_validity'] = validity
                status['recorded_episodes'] = validity['episodes_total']
                progress = _native_progress_summary(
                    status['native_metrics'], status['native_episode_keys'], default_seed=plan.get('seed'),
                    output=output)
                status['completed_episodes'] = progress['completed']
                status['progress_identity_ambiguous_episodes'] = progress['identity_ambiguous']
                status['progress_identity_unknown_episodes'] = progress['identity_unknown']
                status['invalid_episodes'] = validity['episodes_invalid']
                status['validity_unknown_episodes'] = validity['episodes_validity_unknown']
            from groot_live_preview import read_preview
            environments=read_preview(output)['environments']
            status['per_gpu']={}
            for environment in environments:
                current={k:v for k,v in environment.items() if k!='cameras'}
                status['per_gpu'].setdefault(str(environment['gpu_index']),{'environments':{}})['environments'][f"env{environment['env_idx']}"]=current
            # Match each episode's video by its full native path, including environment and rollout.
            status['native_episode_videos'] = [str(Path(key).with_suffix('.mp4')).replace('/json/', '/videos/')
                if '/json/' in key else str(Path(key).with_suffix('.mp4')).replace('json/', 'videos/', 1)
                for key in status['native_episode_keys']]
            record_path = output / 'evaluation.json'
            record = None
            if record_path.is_file() and status['state'] != 'running':
                try:
                    record = json.loads(record_path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    record = {}
                observed_state = status['state']
                if (plan.get('stage_protocol') != 'diagnostic-stage-v1'
                        and not _native_manifest_matches(record, plan, job['id'])):
                    record = None
                bound_terminal_state = _bound_terminal_state(record, job['id'])
                if bound_terminal_state is not None:
                    if bound_terminal_state != observed_state:
                        status['process_state'] = observed_state
                        status['archive_state_conflict'] = {
                            'manifest': bound_terminal_state, 'process': observed_state}
                    status['state'] = bound_terminal_state
                owns_transition = _owns_live_terminal_transition(record, job['id'], observed_state)
                updates = dict(
                    state=status['state'], metrics=status['native_metrics'],
                    native_episode_keys=status['native_episode_keys'],
                    artifacts=sorted(set(status['native_results'] + status['videos'])),
                    returncode=status['returncode'])
                if plan.get('research_denominator_eligible') is False:
                    updates['research_denominator_eligible'] = False
                if plan.get('stage_protocol') == 'diagnostic-stage-v1':
                    updates.update(stage_protocol=plan['stage_protocol'],stage_summary=stage_summary,
                        stage_records=status.get('stage_records',[]),
                        engineering_smoke=plan.get('engineering_smoke',False),engineering_id=plan.get('engineering_id'),
                        research_denominator_eligible=plan.get('research_denominator_eligible',not plan.get('engineering_smoke')))
                    if observation:
                        updates.update(navigation_observation_mode=status['navigation_observation_mode'],
                            navigation_observation_sha256=status['navigation_observation_sha256'],
                            navigation_observation=status['navigation_observation'],
                            navigation_observation_records=status['navigation_observation_records'])
                    if pose_diagnostic:
                        updates.update(stage_base_pose_sha256=plan['stage_base_pose_sha256'],
                                       stage_base_pose_records=status['stage_base_pose_records'])
                    if stage_payload is not None:
                        updates['artifacts']=sorted(set(updates['artifacts']+['stage_diagnostics.json']))
                # Polling an unchanged terminal job must not replace its archive:
                # delete confirmation binds the inode/mtime as well as its contents.
                def archive_value(key, value):
                    # New optional display fields must not rewrite sealed historical
                    # results merely because an older adapter omitted null keys.
                    if key == 'metrics' and isinstance(value, list):
                        return [{k: v for k, v in row.items() if v is not None}
                                for row in value]
                    return value

                if (plan.get('stage_protocol') == 'diagnostic-stage-v1' and owns_transition and any(
                        archive_value(key, record.get(key)) != archive_value(key, value)
                        for key, value in updates.items())):
                    record.update(updates, completed_at=time.strftime('%Y-%m-%d %H:%M:%S'))
                    pending = record_path.with_suffix('.pending')
                    pending.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
                    pending.replace(record_path)
            if plan.get('stage_protocol') != 'diagnostic-stage-v1':
                self._full_terminal_projection(output, plan, job['id'], status, record, status['state'],
                    status['native_episode_keys'], status['native_metrics'], native_json,
                    artifact_paths=status['native_results'] + status['videos'])
        if plan.get('kind') in TASK40_EXPERIMENT_KINDS:
            if plan.get('kind') == 'task40_collect' and 'phase' not in plan:
                # Restored workbench records contain a reduced plan.
                try:
                    archived = json.loads((output / 'job.json').read_text())
                except (OSError, ValueError):
                    archived = {}
            else:
                archived = plan
            if archived.get('phase') in ('directed_restore', 'renderer_probe'):
                status.update(phase=archived['phase'], lineage=archived.get('lineage'))
                if 'renderer_gi_history' in archived:
                    status['renderer_gi_history'] = archived['renderer_gi_history']
                if archived.get('renderer_disable_indirect_diffuse'):
                    status['renderer_disable_indirect_diffuse'] = True
            elif archived.get('phase') in ('controlled_reclosure', 'full_task_eval', 'approach_capture'):
                status['phase'] = archived['phase']
            stage_file = output / 'metrics' / 'active_stage.json'
            try:
                progress = json.loads(stage_file.read_text())
            except (OSError, ValueError):
                progress = {'stage': 'initializing'} if code is None else {}
            log_file = 'forward.log' if plan['kind'] == 'task40_forward' else 'simulator.log'
            with_log = output / 'logs' / log_file
            sim_tail = ''
            if with_log.is_file():
                with with_log.open('rb') as log:
                    log.seek(max(0, with_log.stat().st_size - 8000))
                    sim_tail = '\n'.join(log.read().decode(errors='replace').splitlines()[-15:])
            status.update(result_ready=(output / 'results.json').is_file(), artifacts=task40_artifacts(output),
                          progress=progress)
            status['forward_log_tail' if plan['kind'] == 'task40_forward' else 'sim_log_tail'] = sim_tail
        if code is not None and status['result_ready']:
            try:
                result = json.loads((output/'results.json').read_text())
                if result.get('status') in ('cancelled', 'paused', 'interrupted'):
                    status['state'] = result['status']
            except (OSError, ValueError):
                pass
        if status.get('archive_state_conflict'):
            status['state'] = status['archive_state_conflict']['manifest']
        return status

    def snapshot_for(self, run, *, kind=None, paper_evidence=False, catalog=False):
        """Resolve one registered job without rebuilding every historical result."""
        with self.lock:
            matches = [job for job in self.jobs
                       if job['id'] == run and (kind is None or job['plan'].get('kind') == kind)]
            if len(matches) > 1:
                raise ValueError("ambiguous registered evaluation identity")
            if not matches:
                return None
            job = matches[0]
            if paper_evidence:
                return (self._native_catalog_entry(job, include_pairing=True)
                        if job['plan'].get('kind') == 'b1k2026_websocket' else None)
            return (self._native_status_isolated(job, catalog=catalog) if job['plan'].get('kind') == 'b1k2026_websocket'
                    else self._status(job))

    @staticmethod
    def _trace_unit_progress(root):
        """Identify the actual attempt from its trace header and bounded tail."""
        try:
            paths = [p for p in (root / 'progress').glob('*.jsonl') if p.is_file() and not p.is_symlink()]
            if not paths:
                return None
            path = max(paths, key=lambda p: p.stat().st_mtime_ns)
            with path.open('rb') as stream:
                stat = os.fstat(stream.fileno())
                first = json.loads(stream.readline(16384))
                if first.get('event') != 'unit_start' or not isinstance(first.get('unit_id'), str):
                    return None
                stream.seek(max(0, stat.st_size - 65536))
                tail = stream.read()
            for line in reversed(tail.splitlines()):
                try:
                    event = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if not isinstance(event, dict):
                    continue
                tick = event.get('control_tick')
                if type(tick) is int and tick >= 0:
                    if event.get('event') == 'unit_stop':
                        return None
                    return {'unit_id': first['unit_id'], 'tick': tick,
                            'sample_age_s': round(max(0, time.time() - stat.st_mtime), 1)}
        except (OSError, ValueError, TypeError, AttributeError):
            return None
        return None

    @staticmethod
    def _live_stage_progress(output, stage_plan=None):
        """Bounded log tails, no heavy artifact reads; only called for active stage jobs."""
        output = Path(output)
        children = {c['output']: c['plan'] for c in (stage_plan or {}).get('environments', [])}
        roots = [output / name for name in children if Path(name).name == name and name.startswith('env')] if children else (sorted(p for p in output.glob('env[0-9]*') if p.is_dir()) or [output])
        rows = []
        for root in roots:
            path = root / 'evaluator.log'
            if not path.is_file():
                path = root / 'evaluator-parent.log'
            row = {'environment': root.name if root != output else 'env01', 'phase': 'initializing'}
            try:
                with path.open('rb') as stream:
                    stat = os.fstat(stream.fileno())
                    stream.seek(max(0, stat.st_size - 24576))
                    lines = stream.read().decode(errors='replace').splitlines()
                row['sample_age_s'] = round(max(0, time.time() - stat.st_mtime), 1)
                for line in reversed(lines):
                    marker = next((m for m in ('STAGE_PROGRESS ', 'STAGE_MILESTONE ') if m in line), None)
                    if not marker:
                        continue
                    try:
                        event = json.loads(line.split(marker, 1)[1])
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(event, dict) or type(event.get('tick')) is not int or event['tick'] < 0:
                        continue
                    phase = 'executing' if marker == 'STAGE_PROGRESS ' else {
                        'unit_start': 'restoring', 'restored': 'restoring', 'policy_reset': 'restoring',
                        'unit_stop': 'between_units', 'backend_error': 'error'}.get(event.get('event'), 'initializing')
                    row.update(phase=phase, tick=event['tick'], elapsed_s=event.get('elapsed_s'),
                               mean_seconds=event.get('mean_seconds'))
                    break
            except OSError:
                pass
            # The terminal child runner is authoritative; an old last tick
            # must not present a finished environment as stalled/running.
            try:
                runtime = json.loads((root / 'runner.json').read_text())
                state = runtime.get('state')
                if state in ('complete', 'failed', 'paused'):
                    row.update(phase=state, returncode=runtime.get('evaluator_returncode'))
                elif state == 'ready':
                    row['runner_state'] = state
            except (OSError, ValueError, TypeError, AttributeError):
                pass
            child_plan = children.get(root.name) if children else stage_plan
            if child_plan:
                row['planned'] = len(child_plan.get('units', []))
                # Validate the child's own evidence, not merely a stored count.
                try:
                    from benchmarks.b1k2026.evaluation.stage_artifacts import read_stage_artifact
                    payload = read_stage_artifact(root, child_plan, include_records=True) if root.exists() else None
                    records = {r['unit_id']: r for r in (payload or {}).get('records', [])}
                    row['valid'] = sum(r['valid'] for r in records.values())
                    from workbench.experiments.evaluation_ledger import is_navigation_observation
                    observation = is_navigation_observation(child_plan)
                    if observation:
                        row['observed'] = row['valid']
                        row['success'] = None
                    else:
                        row['success'] = sum(r['valid'] and r.get('sequence_success', False) for r in records.values())
                    actual = LaunchManager._trace_unit_progress(root) if row['phase'] not in ('complete', 'failed', 'paused', 'error') else None
                    segments = []
                    for unit in child_plan.get('units', []):
                        uid = unit['unit_id']
                        record = records.get(uid)
                        from benchmarks.b1k2026.evaluation.stage_runner import REAL_NAV_ANCHOR
                        budget = 4432 if unit.get('navigation_observation_mode')==REAL_NAV_ANCHOR else sum(unit.get('budgets', {}).values()) or None
                        segment = {'unit_id': uid, 'seed': unit.get('seed'), 'environment': row['environment'],
                                   'state': 'waiting', 'budget': budget}
                        if record is not None:
                            segment.update(state=('complete' if observation else 'success' if record.get('sequence_success') else 'failure') if record['valid'] else 'invalid',
                                           tick=record.get('steps'))
                        # An invalid record can be retried; its new active
                        # attempt is real only when a fresh trace identifies it.
                        if actual and actual['unit_id'] == uid and (record is None or not record['valid']):
                            segment.update(state='running', tick=actual['tick'], sample_age_s=actual['sample_age_s'])
                        segments.append(segment)
                    row['segments'] = segments
                except (OSError, ValueError, TypeError, KeyError, AttributeError):
                    row['record_error'] = True
            rows.append(row)
        return rows

    def _attach_live_stage_progress(self, row, output, stage_plan):
        """Expose display telemetry separately from terminal artifact summary."""
        try:
            envs = self._live_stage_progress(output, stage_plan)
            row['live_stage_progress'] = envs
            by_unit = {s['unit_id']: s for env in envs for s in env.get('segments', [])}
            row['episode_segments'] = [
                by_unit.get(u['unit_id'], {'unit_id': u['unit_id'],
                    'seed': u.get('seed'), 'state': 'unknown'})
                for u in stage_plan.get('units', [])
            ]
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            row['live_stage_progress_error'] = type(error).__name__

    def _native_catalog_entry(self, job, detail_error=None, *, include_pairing=False):
        """Read registered identity and progress without rebuilding video/preview payloads."""
        plan = dict(job['plan'])
        output = Path(plan['output'])
        research_flags = _native_research_flags(plan.get('request'), plan)
        try:
            archived = json.loads((output / 'job.json').read_text(encoding='utf-8'))
            if (isinstance(archived, dict) and archived.get('job_id') == job['id']
                    and _native_identity_matches(archived, plan)):
                research_flags = _native_research_flags(archived.get('request'), archived,
                                                        plan.get('request'), plan)
                plan = {**archived, **{k: v for k, v in plan.items() if v is not None}}
        except (OSError, ValueError):
            pass
        code = job['process'].poll()
        state = 'running' if code is None else 'complete' if code == 0 else 'failed'
        if code is not None:
            try:
                if json.loads((output / 'runner.json').read_text()).get('state') == 'paused':
                    state = 'paused'
            except (OSError, ValueError, AttributeError):
                pass
        observed_state = state
        bound_terminal_state = None
        record = None
        if code is not None:
            try:
                record = json.loads((output / 'evaluation.json').read_text(encoding='utf-8'))
            except (OSError, ValueError, TypeError):
                pass
            if (plan.get('stage_protocol') != 'diagnostic-stage-v1'
                    and not _native_manifest_matches(record, plan, job['id'])):
                record = None
            bound_terminal_state = _bound_terminal_state(record, job['id'])
            if bound_terminal_state is not None:
                state = bound_terminal_state
        fields = ('version', 'task_id', 'group', 'seed', 'notes', 'language', 'attempt',
                  'checkpoint_sha256', 'protocol', 'official', 'rtc', 'stage_protocol',
                  'continuous_boundary_protocol',
                  'display_version', 'method_family', 'rollouts', 'engineering_smoke',
                  'engineering_id', 'research_denominator_eligible', 'native_diagnostics', 'video_steps_per_render', 'video_fps', 'evaluation_protocol')
        row = {k: plan.get(k) for k in fields}
        identity = plan.get('policy_identity') or {}
        if not isinstance(identity, dict):
            identity = {}
        training = identity.get('training_identity') or {}
        if not isinstance(training, dict):
            training = {}
        compact_identity = {k: identity[k] for k in ('checkpoint', 'checkpoint_sha256',
            'training_id', 'checkpoint_step', 'method', 'host', 'port', 'gpu_index',
            'version', 'language', 'control_mode', 'pid', 'start_ticks', 'gripper_te_mode') if k in identity}
        compact_identity['training_identity'] = {k: training[k] for k in (
            'complete', 'run_id', 'optimizer_step', 'checkpoint_sha256', 'version',
            'benchmark', 'action_representation') if k in training}
        # Preserve all endpoint bindings, including shared-service dual envs.
        def compact_policy(p):
            if not isinstance(p, dict):
                return None
            external = p.get('external_process') or {}
            return {k: p.get(k, external.get(k)) for k in (
                'host', 'port', 'pid', 'start_ticks', 'gpu_index', 'checkpoint_sha256',
                'control_mode', 'gripper_te_mode') if p.get(k, external.get(k)) is not None}
        row['policy_identities'] = [v for p in (plan.get('policy_identities') or [identity])
                                    if (v := compact_policy(p))]
        folder = output.relative_to(self.root).as_posix() if output.is_relative_to(self.root) else None
        from benchmarks.b1k2026.artifact_paths import is_evaluation_directory
        canonical_root = self.root / 'Output/B1k2026/v0' / {
            'V_0_0': 'v00', 'V_0_1': 'v01', 'V_0_2': 'v02'}.get(plan.get('version'), 'v00')
        canonical = (
            output.is_relative_to(canonical_root)
            and is_evaluation_directory(output.relative_to(canonical_root).as_posix())
        ) or _is_act_evaluation_directory(self.root, output)
        management = dict(append=True, delete=True, pause=True) if canonical and (
            plan.get('version') in v12_contracts.B1K2026_VERSIONS
            or plan.get('method_family') == 'ACT'
        ) else {}
        row.update(id=job['id'], pid=job['process'].pid, process_start=job.get('process_start'),
            kind='b1k2026_websocket', benchmark='b1k2026',
            state=state, started_at=job['started_at'], output=str(output), folder=folder,
            returncode=code, gpus=sorted(job['gpus']), policy_identity=compact_identity,
            policy_host=plan.get('policy_host') or identity.get('host'),
            policy_port=self._policy_port(plan), management=management, catalog_only=True,
            command=job.get('command') if code is None else None,
            requested_episodes=plan.get('requested_episodes') or (plan.get('request') or {}).get('episodes') or plan.get('rollouts'),
            environment_count=len((plan.get('request') or {}).get('policy_endpoints') or
                                  plan.get('parallel_environments') or [None]),
            native_metrics=[], result_ready=False,
            evaluation_budget_steps=(plan.get('eval_spec') or {}).get('max_steps'),
            evaluation_request=dict((k,v) for k,v in (plan.get('request') or {}).items() if k in ('native_diagnostics','execution_steps','stage_budget_steps','capture_job_id','door_condition','video_steps_per_render','paired_instance_seeds','stage_base_pose','gripper_te_mode')))
        row['stage_protocol'] = plan.get('stage_protocol')
        row['continuous_boundary_protocol'] = plan.get('continuous_boundary_protocol')
        row.update(research_flags)
        if plan.get('task40_controls'):
            row['task40_controls'] = plan['task40_controls']
            management['append'] = False
        if plan.get('aa_service_sha256'):
            management['append'] = False
        if (plan.get('request') or {}).get('paired_instance_seeds') is not None:
            row['paired_instance_evaluation'] = True
        if include_pairing:
            row['paper_terminal_records_complete'] = False
            row['paper_evaluation_scope'] = None
            evaluator = plan.get('evaluator')
            argv = evaluator.get('argv') if isinstance(evaluator, dict) else None
            if (plan.get('research_denominator_eligible') is not False
                    and plan.get('stage_protocol') is None and plan.get('protocol') == v12_contracts.B1K2026
                    and isinstance(argv, list) and argv[1:3] == ['-m', 'omnigibson.eval.eval']
                    and argv.count('--mode') == 1 and argv[argv.index('--mode')+1:argv.index('--mode')+2] == ['public_test']
                    and isinstance(plan.get('task_id'), str) and argv.count('--task-name') == 1
                    and argv[argv.index('--task-name')+1:argv.index('--task-name')+2] == [plan['task_id']]):
                row['paper_evaluation_scope'] = 'full'
        if bound_terminal_state is not None:
            if bound_terminal_state != observed_state:
                row['process_state'] = observed_state
                row['archive_state_conflict'] = {
                    'manifest': bound_terminal_state, 'process': observed_state}
        try:
            if plan.get('stage_protocol') == 'diagnostic-stage-v1':
                stage_plan = plan.get('stage_plan') or {}
                from workbench.experiments.evaluation_ledger import uniform_stage_budget, is_navigation_observation
                observation = is_navigation_observation(plan)
                pose_diagnostic=stage_plan.get('stage_base_pose') is not None
                row['stage_plan'] = {k: stage_plan[k] for k in ('selection', 'source_episode_id','door_condition','stage_budget_steps','bundle_job','bundle_sha256','stage_labels','door_completion','stage_base_pose','continuous_boundary_protocol') if k in stage_plan}
                if 'stage_chunk_sha256' in plan:
                    row.update(stage_chunk_ack=True,stage_chunk_sha256=plan['stage_chunk_sha256'])
                if pose_diagnostic:
                    row['stage_base_pose_sha256']=plan['stage_base_pose_sha256']
                if observation:
                    mode = stage_plan['navigation_observation_mode']
                    row['navigation_observation_mode'] = mode
                    row['navigation_observation_sha256'] = plan['navigation_observation_sha256']
                    row['stage_plan']['navigation_observation_mode'] = mode
                    row['evaluation_request']['navigation_observation_mode'] = mode
                row['stage_plan']['stage_budget_steps']=uniform_stage_budget(stage_plan)
                if code is None:
                    self._attach_live_stage_progress(row, output, stage_plan)
                from benchmarks.b1k2026.evaluation.workbench import stage_job_summary
                payload = stage_job_summary(output, plan, include_records=True)
                summary = payload['summary'] if payload is not None else None
                row['stage_summary'] = summary
                row['execution_summary'] = _read_stage_execution_summary(output, stage_plan)
                if plan.get('continuous_boundary_protocol') == 'task40-nav-door-boundary-v2':
                    row['continuous_boundary'] = (summary or {}).get('continuous_boundary')
                    row['legacy_shadow'] = (summary or {}).get('legacy_shadow')
                    row['continuous_boundary_observation_records'] = payload['records'] if payload else None
                # The MCP summary needs exact unit outcomes, not heavy per-unit
                # diagnostics. Preserve the same denominator and reason fields.
                row['stage_metric_records'] = [
                    dict(valid=unit.get('valid'), sequence_success=unit.get('sequence_success'),
                         stages=[dict(status=s.get('status'), reason=s.get('reason'))
                                 for s in unit.get('stages', [])],
                         **({'unit_id': unit['unit_id']} if include_pairing else {}))
                    for unit in payload['records']
                ] if payload is not None and not observation and not pose_diagnostic else None
                if plan.get('stage_chunk_ack'):
                    from benchmarks.b1k2026.inference.stage_chunk_ack import compact_stage_chunk_records
                    row['stage_chunk_receipts']=compact_stage_chunk_records((payload or {}).get('records',[]))
                if observation:
                    row['navigation_observation'] = (summary or {}).get('navigation_observation')
                from workbench.experiments.evaluation_ledger import stage_family_from_summary
                row['evaluation_family'] = None if plan.get('stage_chunk_ack') else stage_family_from_summary(plan,summary)
                if include_pairing and payload is not None and state == 'complete' and not observation and not pose_diagnostic and not plan.get('stage_chunk_ack'):
                    row['paper_terminal_records_complete'] = True
                    row['paper_evaluation_scope'] = 'stage'
                    from workbench.paper_traceability import stage_pairing
                    row['paper_pairing'] = stage_pairing(stage_plan, payload['records'], {
                        **row, 'recovery_mode': (plan.get('request') or {}).get('recovery_mode', plan.get('recovery_mode'))})
                row['result_ready'] = bool(summary and summary.get('recorded_units'))
                management['append'] = False
                management['resume_remaining'] = bool(not observation and plan.get('gripper_te_mode') is None and canonical and state in ('paused','failed')
                    and (summary is None or summary.get('remaining_units', 0) > 0))
            else:
                paths = _native_episode_paths(output)
                row['result_ready'] = bool(paths)
                terminal_metrics = []
                terminal_keys = []
                if include_pairing:
                    row['paper_terminal_records_complete'] = (bool(paths) and state == 'complete'
                        and plan.get('research_denominator_eligible') is not False)
                for path in paths:
                    try:
                        if include_pairing and (path.is_symlink() or path.parent.is_symlink() or
                                                path.parent.parent.is_symlink() or
                                                not path.resolve().is_relative_to(output.resolve())):
                            row['paper_terminal_records_complete'] = False
                            continue
                        metrics = read_native_metrics(path)
                    except (OSError, ValueError, TypeError, KeyError):
                        if include_pairing:
                            row['paper_terminal_records_complete'] = False
                        continue
                    terminal_metrics.append(metrics)
                    terminal_keys.append(path.relative_to(output).as_posix())
                    fields = ('valid', 'success', 'steps', 'legacy_task_progress', 'task_progress', 'q_score', 'termination_reason')
                    if include_pairing:
                        fields += ('instance_id', 'rollout_id', 'evaluation_protocol')
                    row['native_metrics'].append({k: metrics[k] for k in fields if k in metrics})
                self._full_terminal_projection(output, plan, job['id'], row, record, observed_state,
                                               terminal_keys, terminal_metrics, paths)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            detail_error = detail_error or str(error)
        if detail_error:
            row['detail_error'] = detail_error
            row['management'] = {}
        return row

    def _native_status_isolated(self, job, *, catalog=False):
        if catalog:
            return self._native_catalog_entry(job)
        try:
            return self._status(job)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as error:
            # Preserve the registered job instead of hiding every evaluation.
            return self._native_catalog_entry(job, detail_error=str(error))

    def snapshot_native(self, *, catalog=False):
        with self.lock:
            rows=[self._native_status_isolated(job, catalog=catalog) for job in reversed(self.jobs)
                    if job['plan'].get('kind') == 'b1k2026_websocket']
            from workbench.experiments.evaluation_ledger import annotate
            return annotate(rows,self.root/'outputs/evaluation_display_ledger.json')

    def snapshot_legacy(self):
        with self.lock:
            return [self._status(job) for job in reversed(self.jobs)
                    if job['plan'].get('kind') != 'b1k2026_websocket']

    def snapshot(self, *, running_only=False):
        with self.lock:
            return [self._native_status_isolated(job) if job['plan'].get('kind') == 'b1k2026_websocket'
                    else self._status(job) for job in reversed(self.jobs)
                    if not running_only or job['process'].poll() is None]
