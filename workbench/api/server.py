#!/usr/bin/env python3
"""Local dashboard for launching GR00T evaluations and viewing results."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlencode, urlparse
import webbrowser

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
LEGACY_TOOLS = PROJECT_ROOT / 'evaluation/scripts'
sys.path.insert(0, str(LEGACY_TOOLS))
UI_ROOT = PROJECT_ROOT / 'workbench/ui'
TRAIN_UI = UI_ROOT / 'training'
from groot_live_preview import read_preview, subscribe
from groot_web_launch import LaunchManager, TASK40_DEFAULT_EXPERIMENT, TASK40_NEXT_EXPERIMENT, task40_artifacts, v12_contracts
from workbench.jobs.evaluation_registration import LOCAL_FULL_THREE, LOCAL_FULL_THREE_SHA, LocalFullThreeEvaluationMixin
from groot_inference_launch import InferenceManager
import vlm_diagnosis
import experiment_registry
from workbench.resources.storage import StorageService, clean_path
from workbench.resources.downloads import DownloadService
from workbench.resources.transfers import TransferService
from workbench.resources.cleanup import CleanupService
from workbench.devices.status import ServiceMonitor
import b1k_metrics
import task_stage_diagnostics
import vlm_stage_diagnosis
import vlm_service
import human_review
import episode_notes
from workbench.experiments import display_archive
from workbench.experiments.catalog import experiment_catalog, experiment_record, workflow_plans, version_introduction
from workbench.artifacts.checkpoint_notes import CheckpointNotes
from workbench.experiments.research_graph import ResearchGraph, GraphConflict, training_notes_view
from workbench.experiments.engineering_catalog import engineering_catalog
from workbench.artifacts.annotations import AnnotationStore
from workbench.ui.training_page import render_training_page
from workbench.artifacts import episodes as episode_artifacts
from workbench_annotations import episode_keys
from benchmarks.b1k2026.simulation.runtime_pool import WARM_AA_MODE


EVALUATION_ROOT = PROJECT_ROOT / 'evaluation'
REGISTRY_ANNOTATIONS = EVALUATION_ROOT.parent / "outputs" / "registry_annotations.json"
REGISTRY_ANNOTATIONS_LOCK = threading.Lock()
AGENT_BINDINGS_LOCK = threading.Lock()
RESOURCE_START_LOCK = threading.RLock()
RESEARCH_GRAPH = ResearchGraph(EVALUATION_ROOT.parent / 'outputs' / 'research_graph.json', PROJECT_ROOT / 'Output/B1k2026/engineering/graph_defaults.json')
CHECKPOINT_NOTES = CheckpointNotes(EVALUATION_ROOT.parent / 'outputs' / 'checkpoint_notes.json')
WORKBENCH_ANNOTATIONS = AnnotationStore(EVALUATION_ROOT.parent / 'outputs' / 'workbench_annotations.json')
TASK40_VIDEOS = Path("/nvme3/projects/memory_vla/outputs/overnight_memory_task40_20261114/verification/task40_vlm_blind_review/full_episodes")
TASK40_ANNOTATIONS_FILE = EVALUATION_ROOT.parent / "outputs" / "task40_annotations.json"
TASK40_ANNOTATIONS_LOCK = threading.Lock()
PAGE = UI_ROOT / "result_viewer.html"
WORKBENCH_APP_FILES = {
    "/workbench.webmanifest": "application/manifest+json",
    "/workbench_install.js": "application/javascript; charset=utf-8",
    "/workbench_theme.css": "text/css; charset=utf-8",
    "/workbench_shell.js": "application/javascript; charset=utf-8",
    "/task40_collision.js": "application/javascript; charset=utf-8",
    "/notifications.js": "application/javascript; charset=utf-8",
    "/workbench_shell.css": "text/css; charset=utf-8",
    "/workbench-icon-192.png": "image/png",
    "/workbench-icon-512.png": "image/png",
}
sys.path.insert(0, str(PROJECT_ROOT / 'train'))
from workbench.jobs.training import TrainingManager
from workbench.jobs.training_registration import start_registered_training, resume_registered_training
from workbench.experiments.submissions import SubmissionPending
from workbench.jobs.benchmarks import BenchmarkManager
from workbench.jobs.evaluation_pipeline import EvaluationPipeline, ACTIVE as PIPELINE_ACTIVE
from workbench.jobs.checkpoint_cleanup import checkpoint_subtree


class DetachedEvaluation:
    """Observe an evaluation that remains alive during a dashboard reload."""
    def __init__(self, job):
        self.pid=job['pid']
        self.start=job.get('process_start')
        self.output=Path(job['output'])
        self.returncode=job.get('returncode')
        self.kind=job.get('kind')

    def poll(self):
        path=Path('/proc')/str(self.pid)/'stat'
        try:
            fields=path.read_text().rsplit(')',1)[1].split()
            if fields[0]!='Z' and self.start and str(self.start)==fields[19]:
                return None
        except (OSError,IndexError):
            pass
        if self.returncode is not None:
            return self.returncode
        if self.kind == 'b1k2026_websocket':
            try:
                state=json.loads((self.output/'runner.json').read_text()).get('state')
            except (OSError, ValueError):
                state=None
            return {'complete':0, 'paused':130}.get(state, 1)
        result=self.output/'results.json'
        status=json.loads(result.read_text()).get('status') if result.exists() else None
        return 0 if status in ['completed','complete'] else 1


_MIGRATED_APPEND_PATH = re.compile(
    r"(?P<prefix>(?:^|(?<=[/'\"\s{]))Output/B1k2026/v0/v00/train\d{3,})/"
    r"continuations/append\d+(?P<suffix>(?:/|(?=[\"'\s,}\]]|$)))"
)


def _canonical_migrated_path(value):
    """Return the canonical Train path for a legacy append artifact path."""
    if not isinstance(value, str):
        return value
    return _MIGRATED_APPEND_PATH.sub(
        lambda match: match.group('prefix') + match.group('suffix'), value)


def _rewrite_migrated_paths(value):
    if isinstance(value, str):
        return _canonical_migrated_path(value)
    if isinstance(value, list):
        return [_rewrite_migrated_paths(item) for item in value]
    if isinstance(value, dict):
        return {key: _rewrite_migrated_paths(item) for key, item in value.items()}
    return value


def _normalize_migrated_evaluation(row):
    """Expose migrated evaluation records at the canonical Train path.

    The original execution identity remains available under ``legacy_*`` so
    immutable historical reports and hashes are not rewritten.  Normalizing
    only records whose canonical output exists also keeps pre-migration
    compatibility fixtures addressable until their artifact is migrated.
    """
    if not isinstance(row, dict):
        return row
    candidates = []
    for key in ('output', 'folder'):
        value = row.get(key)
        canonical = _canonical_migrated_path(value)
        if canonical != value:
            candidates.append((value, canonical))
    policy = row.get('policy_identity')
    checkpoint = policy.get('checkpoint') if isinstance(policy, dict) else None
    checkpoint_path = checkpoint.get('path') if isinstance(checkpoint, dict) else checkpoint
    canonical_checkpoint = _canonical_migrated_path(checkpoint_path)
    if canonical_checkpoint != checkpoint_path:
        candidates.append((checkpoint_path, canonical_checkpoint))
    if not candidates:
        return row
    canonical_output = _canonical_migrated_path(row.get('output'))
    if not canonical_output or not Path(canonical_output).exists():
        return row
    result = dict(row)
    # Keep exact values for audit/reproducibility while canonicalizing the
    # operational fields consumed by the launch and result-analysis UIs.
    for key in ('output', 'folder', 'command', 'run', 'artifact_path'):
        value = result.get(key)
        canonical = _canonical_migrated_path(value)
        if canonical != value:
            result.setdefault('legacy_' + key, value)
            result[key] = canonical
    for key in ('command', 'argv', 'plan', 'policy_identity', 'policy_identities',
                'parallel_environments', 'eval_spec', 'training_identity'):
        if key in result:
            original = result[key]
            rewritten = _rewrite_migrated_paths(original)
            if rewritten != original:
                result.setdefault('legacy_' + key, original)
                result[key] = rewritten
    result['migration_reference'] = dict(
        schema='b1k2026-continuation-migration-v1',
        legacy_path=candidates[0][0], canonical_path=candidates[0][1],
        preserved=True)
    return result


def restore_evaluation_jobs(manager, records):
    for row in reversed(records):
        row = _normalize_migrated_evaluation(row)
        if row.get('kind') == 'b1k2026_websocket' and not Path(row['output']).is_dir():
            continue
        # A saved active native row may predate persisted process_start.
        # Let canonical runner discovery reattach it rather than poisoning
        # the known-ID set with a stale handle.
        if row.get('kind')=='b1k2026_websocket' and row.get('returncode') is None:
            live_start=manager._process_start(row['pid']) if row.get('pid') else None
            if not live_start or str(row.get('process_start'))!=str(live_start):
                continue
        manager.jobs.append(dict(id=row['id'],process=DetachedEvaluation(row),gpus=set(row['gpus']),
            log_path=Path(row['log']),command=row['command'],started_at=row['started_at'],
            process_start=row.get('process_start'),
            plan={k:row.get(k) for k in ['output','task_id','version','group','kind','seed','policy_identity','policy_identities','parallel_environments','policy_port','batch','notes','language','attempt']}))
    # The isolated 2026 commissioning service has its own in-memory jobs.
    # Recover terminal native runs from their original metadata when the
    # primary dashboard loads, without rewriting native results or history.
    known = {job['id'] for job in manager.jobs}
    # SIGTERM can replace the HTTP process before its in-memory snapshot is
    # saved. Canonical metadata plus the exact runner argv/start token still
    # identifies detached native workers without restarting any rollout.
    live_native = {}
    from benchmarks.b1k2026.evaluation.parallel_specs import is_native_runner
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv = (proc/'cmdline').read_bytes().decode().strip('\0').split('\0')
            if not is_native_runner(argv, manager.root) or '--output' not in argv:
                continue
            output = argv[argv.index('--output')+1]
            token = manager._process_start(int(proc.name))
            if token is not None:
                live_native[output] = dict(pid=int(proc.name),process_start=token,
                                           command=shlex.join(argv))
        except (OSError,UnicodeError,IndexError):
            continue
    native_paths = [p for group in ('official','self_trained')
                    for p in (manager.evaluation / 'V_1_2' / group).glob('*/job.json')]
    native_paths.extend(p for group in ('official','self_trained')
                        for p in (manager.evaluation / 'b1k2026' / v12_contracts.B1K2026_VERSION / group).glob('*/job.json'))
    artifact_roots = [manager.root / 'Output/B1k2026/v0' / version for version in ('v00', 'v01', 'v02', 'v03', 'v04')]
    for artifact_root in artifact_roots:
        if not artifact_root.is_dir():
            continue
        native_paths.extend(artifact_root.glob('train*/step*/eval*/job.json'))
        native_paths.extend(artifact_root.glob('train*/step*/eval/task*/eval*/job.json'))
        native_paths.extend(artifact_root.glob('train*/preflight*/step*/eval*/job.json'))
        native_paths.extend(artifact_root.glob('train*/preflight*/step*/eval/task*/eval*/job.json'))
        native_paths.extend(artifact_root.glob('train*/continuations/append*/step*/eval*/job.json'))
        native_paths.extend(artifact_root.glob('train*/continuations/append*/step*/eval/task*/eval*/job.json'))
        native_paths.extend(artifact_root.glob('train*/continuations/correction*/step*/eval*/job.json'))
        native_paths.extend(artifact_root.glob('train*/continuations/correction*/step*/eval/task*/eval*/job.json'))
        native_paths.extend(artifact_root.glob('train_official/step*/eval*/job.json'))
        native_paths.extend(artifact_root.glob('train_official/step*/eval/task*/eval*/job.json'))
        native_paths.extend(artifact_root.glob('official/step*/eval*/job.json'))
        native_paths.extend(artifact_root.glob('official/step*/eval/task*/eval*/job.json'))
    act_root = manager.root / 'Output/B1k2026/engineering/act-workbench-integration'
    if act_root.is_dir():
        native_paths.extend(
            act_root.glob('runs/b1k2026__act__task40__engineering*/evaluations/step*/task*/eval*/job.json')
        )
    for path in sorted(native_paths):
        runner_path = path.with_name('runner.json')
        if not runner_path.is_file():
            continue
        plan = _normalize_migrated_evaluation(json.loads(path.read_text()))
        runner = json.loads(runner_path.read_text())
        state = runner.get('state')
        canonical = any(path.is_relative_to(root) for root in artifact_roots) or path.is_relative_to(act_root)
        terminal = ('complete', 'paused', 'failed') if canonical else ('complete',)
        live = live_native.get(str(path.parent)) if canonical else None
        if (state not in terminal and not live) or plan.get('job_id') in known:
            continue
        job_id = plan['job_id']
        evaluator_argv = runner.get('evaluator_argv') or []
        canonical_argv = [_canonical_migrated_path(value) for value in evaluator_argv]
        restored_plan = dict(plan)
        if canonical_argv != evaluator_argv:
            restored_plan['legacy_evaluator_argv'] = evaluator_argv
            restored_plan['evaluator_argv'] = canonical_argv
        manager.jobs.append(dict(
            id=job_id, process=DetachedEvaluation(dict(pid=live['pid'] if live else 0,
                process_start=live['process_start'] if live else None, output=str(path.parent),
                kind='b1k2026_websocket', returncode=None if live else {'complete':0, 'paused':130, 'failed':1}[state])),
            gpus=set(plan['gpus']), log_path=manager.log_root / f'{job_id}.log',
            command=live['command'] if live else shlex.join(canonical_argv), started_at=plan['started_at'],
            process_start=live['process_start'] if live else None, plan=restored_plan,
        ))
        known.add(job_id)


def video_files(run_dir: Path) -> dict[str, Path]:
    """Expose sealed episodes under the same URL before and after archiving.

    The recorder flushes/closes the MP4 before reset renames it with _s0/_s1.
    Plain UUID files in .runtime are still being recorded and stay hidden.
    This is read-only: the running launcher retains ownership of all files.
    """
    videos = {}
    for path in (run_dir / ".runtime").glob("gpu*/*/videos/*.mp4"):
        attempt = path.parents[2].name
        if (re.fullmatch(r"gpu[0-9]+(?:_resume[0-9]+)?", attempt)
                and re.search(r"_s[01](?:_|$)", path.stem) and path.is_file()):
            videos[f"videos/{attempt}/{path.name}"] = path
    # Archived files take precedence as the launcher moves finished artifacts.
    for path in (run_dir / "videos").rglob("*.mp4"):
        if path.is_file():
            videos[path.relative_to(run_dir).as_posix()] = path
    return videos


def _public_result_parts(parts):
    return len(parts) <= 3 and all(
        not part.startswith('.') and part not in ('diagnostics', 'videos', 'scripts')
        for part in parts)


def _result_file_stamp(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _read_legacy_result(root, result_path, parts, *, summary):
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    result["_folder"] = result_path.parent.relative_to(root).as_posix()
    container = result_path.parent.parent.name
    config = result.get("configuration", {})
    version = result.get("version") or config.get("version")
    group = result.get("group") or config.get("group")
    if version == 'baseline' or (version and re.fullmatch(r'experiment_[1-9][0-9]*', version)):
        group, version = version.replace('experiment_', 'experment_', 1), 'V_1'
    if len(parts) == 3:
        version, group = parts[:2]
    result["version"] = version or 'V_1'
    result["group"] = group or container.replace('experiment_', 'experment_', 1)
    result["_episodes"] = []
    journal = result_path.parent / "episodes.jsonl"
    try:
        journal_text = journal.read_text(encoding="utf-8")
    except FileNotFoundError:
        journal_text = ""
    for line in journal_text.splitlines():
        try:
            result["_episodes"].append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not summary:
        review_records = human_review.all_reviews(result_path.parent)
        result['_human_reviews'] = review_records
        task_id = result.get('task_id')
        if task_id is None:
            task_id = config.get('task_id')
        try:
            review_stages = human_review.stage_options(task_id) if task_id is not None else []
        except (ValueError, TypeError):
            review_stages = []
        for episode in result['_episodes']:
            note = episode_notes.read(result_path.parent, episode.get('episode_index'))
            episode['notes'] = note.get('notes', '') if note else ''
            review_record = review_records.get(f"episode:{episode.get('episode_index')}", {})
            annotated = human_review.is_annotated(review_record)
            episode['human_review_needs_update'] = (
                annotated and human_review.needs_update(review_record, review_stages))
            episode['human_reviewed'] = annotated and not episode['human_review_needs_update']
    # Recover only recorded native terminal facts, without rewriting old runs.
    for episode in result['_episodes']:
        episode['b1k_metrics'] = b1k_metrics.episode_metrics(episode)
    result['b1k_metrics'] = b1k_metrics.summarize(
        result['_episodes'], result.get('evaluation_mode'), result.get('requested_episodes'))
    # Include legacy/resumed runs without modifying their result files.
    # Missing Q is unknown, rather than a zero or an inferred task progress.
    valid = [episode for episode in result["_episodes"] if episode.get("valid")]
    # Normalize display only; never rewrite legacy results or infer missing goal values.
    if result["_episodes"]:
        for key in ("task_progress", "cumulative_goal_progress", "final_goal_progress"):
            values = [e[key] for e in valid if e.get(key) is not None]
            result["mean_" + key] = sum(values) / len(values) if values else None
            result[key + "_episodes"] = len(values)
    q_scores = [episode["q_score"] for episode in valid if episode.get("q_score") is not None]
    result["q_score_episodes"] = len(q_scores)
    result["missing_q_score_episodes"] = len(valid) - len(q_scores)
    result["mean_q_score"] = (
        sum(q_scores) / len(q_scores)
        if q_scores and result.get("evaluation_mode") == "official-eval" else None
    )
    if summary:
        # Preserve all derived metrics, but don't enumerate media or read
        # notes and worker logs for an MCP inventory query.
        result.pop("_episodes", None)
        result.pop("_human_reviews", None)
        result.pop("_video_episodes", None)
        result.pop("_videos", None)
        result.pop("_logs", None)
        return result
    result["_video_episodes"] = {
        episode["video_file"]: episode for episode in result["_episodes"]
        if episode.get("video_file")
    }
    result["_videos"] = sorted(video_files(result_path.parent))
    result["_logs"] = {}
    for log_path in result_path.parent.glob("gpu*.log"):
        try:
            with log_path.open("rb") as stream:
                size = stream.seek(0, 2)
                stream.seek(max(0, size - 65536))
                tail = stream.read(65536)
            result["_logs"][log_path.name] = "".join(tail.decode("utf-8", errors="replace").splitlines(keepends=True)[-100:])
        except OSError:
            pass
    return result


@lru_cache(maxsize=1024)
def _legacy_summary(root, result_path, parts, _result_stamp, _journal_stamp):
    # Never persist this cache; additions/removals/replacements/appends are read
    # from disk on the next request, even for running or interrupted evaluations.
    return _read_legacy_result(root, result_path, parts, summary=True)


def load_run(root, folder):
    """Read one existing legacy result without opening neighbouring runs."""
    directory = Path(folder)
    if ('\\' in folder or '\x00' in folder or directory.is_absolute() or directory.as_posix() != folder
            or not _public_result_parts(directory.parts)):
        raise ValueError('无效评估目录')
    path = root / directory / 'results.json'
    if not path.resolve().is_relative_to(root.resolve()):
        return None
    return _read_legacy_result(root, path, directory.parts, summary=False)


def _legacy_result_paths(root):
    # Scan each public container once, and preserve the previous deeper-first
    # ordering if two result files have the same modification time.
    boundary = root.resolve()
    paths = [[] for _ in range(4)]
    stack = [(root, ())]
    while stack:
        directory, parts = stack.pop()
        try:
            with os.scandir(directory) as entries:
                children = []
                for entry in entries:
                    path = Path(entry.path)
                    if entry.name == 'results.json' and entry.is_file():
                        paths[len(parts)].append(path)
                    elif len(parts) < 3 and _public_result_parts((*parts, entry.name)) and entry.is_dir():
                        if not entry.is_symlink() or path.resolve().is_relative_to(boundary):
                            children.append((path, (*parts, entry.name)))
                stack.extend(reversed(children))
        except (FileNotFoundError, NotADirectoryError, PermissionError):
            continue
    return (path for group in reversed(paths) for path in group)


def load_runs(root: Path, *, summary=False) -> list[dict]:
    runs, seen, boundary = [], set(), root.resolve()
    candidates = ((path, stamp) for path in _legacy_result_paths(root)
                  if (stamp := _result_file_stamp(path)) is not None)
    for result_path, stamp in sorted(candidates, key=lambda item: item[1][3], reverse=True):
        parts = result_path.parent.relative_to(root).parts
        if not _public_result_parts(parts):
            continue
        identity = result_path.resolve()
        if identity in seen or not identity.is_relative_to(boundary):
            continue
        seen.add(identity)
        journal = _result_file_stamp(result_path.with_name('episodes.jsonl')) if summary else None
        if summary and stamp[2] <= 128 * 1024 and (journal is None or journal[2] <= 2 * 1024 * 1024):
            row = deepcopy(_legacy_summary(root, result_path, parts, stamp, journal))
        else:
            row = _read_legacy_result(root, result_path, parts, summary=summary)
        if row is not None:
            runs.append(row)
    return runs


def percent(value):
    return "-" if value is None else f"{float(value) * 100:.1f}%"


def number(value, digits=1):
    return "-" if value is None else f"{float(value):.{digits}f}"


def elapsed(run: dict) -> str:
    seconds = run.get("elapsed_wall_s")
    if seconds is None:
        return "运行中"
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {seconds:02d}s"


def load_workbench_devices(project_root: Path) -> dict:
    path = Path(project_root) / "configs" / "workbench_devices.json"
    try:
        devices = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(devices, dict):
        raise ValueError(f"设备配置必须是 JSON 对象: {path}")
    return devices


def print_report(root: Path) -> int:
    runs = load_runs(root)
    if not runs:
        print(f"未找到结果: {root} 下的 results.json（默认 V_1/baseline/运行目录）")
        return 0
    print("评估结果")
    print("=" * 116)
    print(f"{'目录':28} {'状态':10} {'回合':10} {'成功率':9} {'平均Q':9} {'Q记录/有效':10} {'进度':9} {'耗时':10}")
    for run in runs:
        completed = run.get("completed_episodes", run.get("recorded_episodes", 0))
        requested = run.get("requested_episodes", "?")
        print(f"{run['_folder']:28} {run.get('status', '-'):10} {str(completed) + '/' + str(requested):10} "
              f"{percent(run.get('success_rate')):9} {number(run.get('mean_q_score'), 4):9} "
              f"{str(run['q_score_episodes']) + '/' + str(completed):10} "
              f"{number(run.get('mean_task_progress')):>7}% {elapsed(run):10}")
    latest = runs[0]
    config = latest.get("configuration", {}) or {}
    print("\n最新运行:")
    print(f"  模式: {latest.get('evaluation_mode', '-')}  Task: {latest.get('task_id', '-')} {latest.get('task_name', '')}")
    print(f"  成功: {latest.get('successful_episodes', 0)}/{latest.get('completed_episodes', 0)} ({percent(latest.get('success_rate'))})  平均进度: {number(latest.get('mean_task_progress'))}%")
    print(f"  平均Q (0–1): {number(latest.get('mean_q_score'), 4)}  Q记录: {latest['q_score_episodes']}/{latest.get('completed_episodes', 0)} 有效回合；缺失不按0计算，fast-debug不汇总正式Q")
    print(f"  环境: {config.get('mode', '-')}  seed: {config.get('base_seed', '-')} ({config.get('seed_mode', '-')})  Policy: {config.get('policy_server', '-')}")
    print("\n最近回合: GPU/env  instance  seed  success  valid  Q(0–1)  progress  actions")
    for episode in latest.get("_episodes", [])[-8:]:
        print(f"  {episode.get('gpu_index', '-')}/{episode.get('env_idx', '-'):>1}       {episode.get('instance_id', '-'):>3}     "
              f"{episode.get('seed', '-'):>4}  {str(episode.get('success', '-')):<7}  {str(episode.get('valid', '-')):<5}  "
              f"{number(episode.get('q_score'), 4):>7}  "
              f"{number(episode.get('task_progress')):>7}%  {episode.get('sim_steps', '-')}")
    return 0


class Handler(BaseHTTPRequestHandler):
    root = EVALUATION_ROOT
    service_monitor = None
    launch_manager = None
    inference_manager = None
    native_inference_manager = None
    native_inference_devices = None
    a6000_evaluation = None
    act_inference = None
    act_training = None
    act_initialization_error = None
    b1k2026_training = None
    training_manager = None
    training_devices = None
    evaluation_devices = None
    inference_devices = None
    benchmark_manager = None
    evaluation_record = None
    evaluation_pipeline = None
    evaluation_submission_register = None
    auto_evaluation = None
    agent_experiment_root = EVALUATION_ROOT.parent / 'Output'
    storage_service = None
    task40_launch_lock = threading.Lock()
    notifications = None

    def _inference_for(self, device='a100', benchmark=None, method_family=None):
        if method_family == 'ACT':
            if getattr(self, 'act_inference', None) is None:
                raise ValueError('ACT 推理后端未初始化')
            if device != 'a100':
                raise ValueError('ACT 推理和训练仅允许 A100')
            return self.act_inference
        if benchmark == 'b1k2026':
            if self.native_inference_devices and device in self.native_inference_devices:
                return self.native_inference_devices[device]
            if device != 'local' or self.native_inference_manager is None:
                raise ValueError('N1.7 独立推理当前使用已验证的本机 4090 环境')
            return self.native_inference_manager
        if benchmark not in (None, '', 'b1k'):
            raise ValueError('未知推理 benchmark')
        if not self.inference_devices:
            return self.inference_manager
        if device not in self.inference_devices:
            raise ValueError('未知推理设备')
        return self.inference_devices[device]

    def _evaluation_for(self, device='local', run=None, benchmark=None):
        if run and str(run).startswith(('Output/B1k2026/', 'b1k2026/')):
            if self.a6000_evaluation is not None and self.a6000_evaluation.owns_run(run):
                return self.a6000_evaluation
            self.launch_manager.native_run(run)
            return self.launch_manager
        if run and self.evaluation_devices:
            path=self.launch_manager.control.run({'run':run})
            marker=path/'.device.json'
            device=json.loads(marker.read_text())['device'] if marker.exists() else 'local'
        if device=='local': return self.launch_manager
        if benchmark == 'b1k2026' and device == 'a6000' and self.a6000_evaluation is not None:
            return self.a6000_evaluation
        if not self.evaluation_devices or device not in self.evaluation_devices:
            raise ValueError('未知评估设备')
        return self.evaluation_devices[device]

    def _training_for(self, device='a100', benchmark=None, method_family=None, run=None):
        if (method_family == 'ACT' or (isinstance(run, str)
                and run.startswith('b1k2026__act__task40__engineering'))):
            if getattr(self, 'act_training', None) is None:
                raise ValueError('ACT 训练后端未初始化')
            if device not in (None, '', 'a100'):
                raise ValueError('ACT 工程训练仅允许 A100')
            return self.act_training
        if benchmark == 'b1k2026' and device == 'a100':
            manager = getattr(self, 'b1k2026_training', None)
            if manager is None:
                raise ValueError('A100 B1K-2026 training configuration is missing')
            return manager
        if self.training_devices is None:
            if device != 'a100':
                raise ValueError('训练设备未配置')
            return self.training_manager
        if device not in self.training_devices:
            raise ValueError('未知训练设备')
        return self.training_devices[device]

    def _act_plan_options(self):
        """Expose only the validated latest ACT workflow, without bypassing start gates."""
        directory = self.agent_experiment_root / 'B1k2026/engineering/act-workbench-integration'
        if not directory.is_dir() or directory.resolve() != directory.absolute():
            return {'ready': False, 'reason': 'ACT workflow directory unavailable', 'nodes': []}
        plans = workflow_plans(directory)
        files = sorted((directory / 'workflow').glob('plan-v[0-9][0-9][0-9].json'))
        if not files or not plans['versions'] or plans['versions'][-1]['version'] != files[-1].stem.removeprefix('plan-'):
            return {'ready': False, 'reason': 'ACT latest workflow invalid or missing', 'nodes': []}
        plan = plans['versions'][-1]
        return {'ready': True, 'version': plan['version'], 'nodes': [
            {key: node[key] for key in ('id', 'title', 'acceptance', 'review_experiment') if key in node}
            for node in plan['nodes']]}

    def _optional_act_read(self, role, action):
        """Read an additive ACT view without taking down native inventory.

        ACT is optional and may target a different deployed source snapshot.
        An A100 snapshot without the local ``benchmarks`` package must not make
        the shared GR00T training/inference inventory unavailable. The failure
        remains visible in the response diagnostic.
        """
        manager = getattr(self, 'act_inference' if role == 'inference' else 'act_training', None)
        diagnostic = {
            'backend': 'act',
            'role': role,
            'operation': action,
            'state': 'not_configured',
            'available': False,
            'error_type': None,
            'error': None,
        }
        if manager is None:
            initialization_error = getattr(self, 'act_initialization_error', None)
            if initialization_error:
                return None, {
                    **diagnostic,
                    'state': 'unavailable',
                    'error_type': 'InitializationError',
                    'error': str(initialization_error)[:600],
                }
            return None, diagnostic
        try:
            value = getattr(manager, action)()
        except Exception as error:
            message = ' '.join(str(error).split())[:600]
            return None, {
                **diagnostic,
                'state': 'unavailable',
                'error_type': type(error).__name__,
                'error': message or type(error).__name__,
            }
        diagnostic = {
            **diagnostic,
            'state': 'available',
            'available': True,
        }
        if isinstance(value, dict):
            readiness = value.get('ready')
            entries = [
                row for row in (value.get('model_versions') or {}).values()
                if isinstance(row, dict)
            ]
            entry_flags = [
                row.get('launch_ready', row.get('ready'))
                for row in entries
                if isinstance(row.get('launch_ready', row.get('ready')), bool)
            ]
            if readiness is None and entry_flags:
                readiness = all(entry_flags)
            if readiness is False:
                reason = value.get('reason')
                if not reason:
                    reason = next(
                        (row.get('reason') for row in entries if row.get('reason')),
                        None,
                    )
                diagnostic.update(
                    state='degraded',
                    available=False,
                    error_type='CapabilityUnavailable',
                    error=(reason or 'ACT 能力未就绪')[:600],
                )
        return value, diagnostic

    def _json(self, value, status=200):
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _checkpoint_note_devices(self):
        devices = {'a100': {'label': 'A100', 'host': '172.28.62.17'},
                   'local': {'label': '4090', 'host': '127.0.0.1'}}
        devices.update(load_workbench_devices(EVALUATION_ROOT.parent))
        for key, manager in (self.inference_devices or {}).items():
            devices[key] = dict(devices.get(key, {}), host=manager.bind_host)
        return {key: {'label': value.get('label', key),
                      'host': value.get('host', '').split('@')[-1]} for key, value in devices.items()}

    def _agent_live_jobs(self, directory):
        jobs = []
        unavailable = self.launch_manager is None
        if self.launch_manager is not None:
            try:
                jobs.extend(self.launch_manager.snapshot(running_only=True))
            except (OSError, ValueError) as error:
                self.log_error('agent experiment jobs: %s', error)
                unavailable = True
        for manager in (self.evaluation_devices or {}).values():
            if manager.error:
                unavailable = True
            else:
                jobs.extend(manager.snapshot())
        runs_dir = (directory / 'runs').resolve()
        return {
            'partial': unavailable,
            'jobs': [{key: job.get(key) for key in ('id', 'state', 'device', 'gpus', 'kind', 'phase', 'progress')}
                     for job in jobs if job.get('state') in ('running', 'queued', 'starting')
                     and job.get('output') and Path(job['output']).parent == runs_dir],
        }

    def _save_registry_annotation(self):
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != self.headers.get("Host"):
            raise ValueError("请从本评估页面提交修改")
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 4096:
            raise ValueError("台账修改内容长度不正确")
        request = json.loads(self.rfile.read(length))
        if not isinstance(request, dict) or set(request) - {"key", "label", "notes", "hidden"}:
            raise ValueError("台账修改字段不正确")
        key = request.get("key")
        if not isinstance(key, str) or len(key) > 2048:
            raise ValueError("台账记录标识不正确")
        current = self._registry_data()
        if not any(item.get("kind") in {"eval", "dataset", "weights"} and item.get("id") == key
                   for item in current.get("items", [])):
            raise ValueError("找不到对应台账记录，请先重新扫描")
        label, notes, hidden = request.get("label", ""), request.get("notes", ""), request.get("hidden", False)
        if not isinstance(label, str) or len(label) > 48:
            raise ValueError("标记最多 48 个字符")
        if not isinstance(notes, str) or len(notes) > 500:
            raise ValueError("备注最多 500 个字符")
        if not isinstance(hidden, bool):
            raise ValueError("归档状态不正确")
        with REGISTRY_ANNOTATIONS_LOCK:
            try:
                annotations = json.loads(REGISTRY_ANNOTATIONS.read_text())
                if not isinstance(annotations, dict):
                    annotations = {}
            except (OSError, ValueError):
                annotations = {}
            entry = {"label": label.strip(), "notes": notes.strip(), "hidden": hidden}
            if not any(entry.values()):
                annotations.pop(key, None)
            else:
                annotations[key] = entry
            REGISTRY_ANNOTATIONS.parent.mkdir(parents=True, exist_ok=True)
            temp = REGISTRY_ANNOTATIONS.with_suffix(".json.tmp")
            temp.write_text(json.dumps(annotations, ensure_ascii=False, indent=2))
            os.replace(temp, REGISTRY_ANNOTATIONS)
        return annotations

    def _storage(self):
        if type(self).storage_service is None:
            project = EVALUATION_ROOT.parent
            type(self).storage_service = StorageService(project, load_workbench_devices(project), experiment_registry.cached)
        return type(self).storage_service

    def _downloads(self):
        project = EVALUATION_ROOT.parent
        return DownloadService(project, load_workbench_devices(project))

    def _transfers(self):
        project = EVALUATION_ROOT.parent
        return TransferService(project, load_workbench_devices(project))

    def _download_request(self):
        origin = self.headers.get('Origin')
        if origin and urlparse(origin).netloc != self.headers.get('Host'):
            raise ValueError('请从本工作台提交下载')
        length = int(self.headers.get('Content-Length', '0'))
        if not 0 < length <= 4096:
            raise ValueError('下载请求长度不正确')
        payload = json.loads(self.rfile.read(length))
        if not isinstance(payload, dict) or payload.get('action') not in ('preview','start'):
            raise ValueError('请选择下载预检或启动')
        service = self._transfers() if urlparse(self.path).path.endswith('/transfers') else self._downloads()
        return service.request(payload['action'], payload.get('recipe_id'), payload.get('expected_job_id'))

    def _registry_data(self, force=False):
        data = dict(experiment_registry.cached(force=force))
        registered = {(item['host'],clean_path(item['path'])):item for item in self._storage().registered()}
        rows = []
        for item in data.get('items', []):
            key = (item.get('host'),clean_path(item.get('path')))
            custom = registered.pop(key, {}) if item.get('kind') in ('dataset','weights') else {}
            rows.append({**item, **custom})
        data['items'] = rows + list(registered.values())
        return data

    def _storage_write(self):
        origin = self.headers.get('Origin')
        if origin and urlparse(origin).netloc != self.headers.get('Host'):
            raise ValueError('请从本工作台提交修改')
        length = int(self.headers.get('Content-Length', '0'))
        if not 0 < length <= 262144:
            raise ValueError('资源操作请求长度不正确')
        payload = json.loads(self.rfile.read(length))
        if not isinstance(payload, dict):
            raise ValueError('资源操作请求应为 JSON 对象')
        if payload.get('action') not in ('register', 'mkdir', 'trash', 'restore','file_manage'):
            raise ValueError('未知的资源操作')
        if payload['action']!='file_manage' and length>16384:
            raise ValueError('资源操作请求长度不正确')
        host = payload.pop('host','4090')
        if payload['action']=='trash':
            with RESOURCE_START_LOCK:
                self._check_resource_trash(host)
                return self._storage().request(host,payload)
        return self._storage().request(host,payload)

    def _cleanup_request(self):
        origin = self.headers.get('Origin')
        if origin and urlparse(origin).netloc != self.headers.get('Host'):
            raise ValueError('请从本工作台提交清理')
        length = int(self.headers.get('Content-Length', '0'))
        if not 0 < length <= 8192:
            raise ValueError('清理请求长度不正确')
        payload = json.loads(self.rfile.read(length))
        action = payload.get('action') if isinstance(payload, dict) else None
        if action not in ('preview', 'start'):
            raise ValueError('请选择清理预览或提交')
        if action == 'start':
            with RESOURCE_START_LOCK:
                return CleanupService(PROJECT_ROOT).start(
                    payload.get('job_id'), payload.get('digest'), payload.get('confirm'))
        return CleanupService(PROJECT_ROOT).preview()

    def _check_resource_trash(self,host):
        """Fail closed for generic resource deletion when exact live dependencies are unknown."""
        device={'A100':'a100','A6000':'a6000','4090':'local'}.get(host)
        if device is None:
            raise ValueError('未核实的设备不能执行删除')
        managers=[]
        if device=='local':
            managers.extend([self.launch_manager,self.benchmark_manager])
            local_training = (self.training_devices or {}).get('local')
            if local_training is not None:
                managers.append(local_training)
        else:
            managers.append((self.training_devices or {}).get(device))
            managers.append((self.inference_devices or {}).get(device))
            if device=='a6000':
                managers.append((self.evaluation_devices or {}).get(device))
        if self.service_monitor is None:
            raise ValueError('设备实时服务状态不可查；保留资源')
        observed=self.service_monitor.snapshot().get('remote' if device=='a100' else device,{})
        if observed.get('ok') is not True or not isinstance(observed.get('processes'),list):
            raise ValueError('设备实时进程状态不可查；保留资源')
        if any(row.get('kind') in ('training','inference','evaluation') for row in observed['processes']):
            raise ValueError('发现实际运行进程，通用删除暂时禁止')
        terminal={'stopped','failed','exited','complete','completed','cancelled','paused','interrupted','deleted'}
        for manager in managers:
            if manager is None or getattr(manager,'error',None):
                raise ValueError('无法确认该设备的依赖状态；保留资源')
            snapshot=manager.snapshot()
            rows=snapshot.get('jobs') if isinstance(snapshot,dict) else snapshot
            if not isinstance(rows,list):
                raise ValueError('无法确认该设备的作业清单；保留资源')
            if any((row.get('state') or row.get('status')) not in terminal for row in rows):
                raise ValueError('设备存在活动/排队作业，通用删除暂时禁止；训练 checkpoint 请用受保护的专用入口')

    def _agent_training_binding(self, request):
        """Validate an Agent's explicit plan reference, without changing scientific settings."""
        binding = request.pop('agent_plan', None)
        if request.get('initiator') != 'agent':
            if binding is not None:
                raise ValueError('agent_plan 仅用于 Agent 作业')
            return None
        if not isinstance(request.get('notes'), str) or not request['notes'].strip():
            raise ValueError('Agent 训练必须填写简短版本与目的备注')
        run = request.get('run_id', '')
        match = re.fullmatch(r'v[0-9_]+__test(\d{2})__exp(\d{2})__run\d+(?:__preflight\d+)?', run) if isinstance(run,str) else None
        b1k2026_match = re.fullmatch(r'b1k2026__v0__v(?:00|01|02|03|04)__train\d{3,}(?:__preflight\d{3,})?', run) if isinstance(run,str) else None
        act_match = re.fullmatch(r'b1k2026__act__task40__engineering\d{3,}', run) if isinstance(run,str) else None
        if not (match or b1k2026_match or act_match) or not isinstance(binding, dict) or set(binding) != {'version','node'}:
            raise ValueError('Agent 新训练必须绑定规范 run_id 和 agent_plan（version、node）')
        if act_match:
            directory = self.agent_experiment_root / 'B1k2026/engineering/act-workbench-integration'
        elif b1k2026_match or request.get('benchmark') == 'b1k2026' or run.startswith('v0_0__'):
            directory = self.agent_experiment_root / 'B1k2026/v0' / ('v04' if '__v04__' in run else 'v03' if '__v03__' in run else 'v02' if '__v02__' in run else 'v01' if '__v01__' in run else 'v00')
        else:
            directory = (self.agent_experiment_root / 'B1k2026/v0/v00' if b1k2026_match else
                         self.agent_experiment_root / ('test_'+match[1]) / ('experiment_'+match[2]))
        if not directory.is_dir() or directory.resolve()!=directory.absolute():
            raise ValueError('实验目录不存在或为软链接')
        plans = workflow_plans(directory)
        files = sorted((directory/'workflow').glob('plan-v[0-9][0-9][0-9].json'))
        latest_file = files[-1].stem.removeprefix('plan-') if files else None
        if (not plans['versions'] or not latest_file
                or plans['versions'][-1]['version'] != latest_file):
            raise ValueError('本实验缺少有效的最新工作流计划')
        plan = plans['versions'][-1]
        if binding['version'] != plan['version']:
            raise ValueError('必须绑定本实验最新计划版本')
        node = next((n for n in plan['nodes'] if n['id']==binding['node']),None)
        if node is None:
            raise ValueError('计划节点不存在')
        if node.get('review_experiment'):
            record = experiment_record(directory.parent,directory.name)
            if record['gates'].get(node['review_experiment'])!='true':
                raise ValueError('前置实验尚未验收')
        return dict(run_id=run, version=plan['version'], node=node['id'], experiment=str(directory),
                    notes=request['notes'], recorded_at=time.time())

    def _record_agent_binding(self, binding, device, value=None, *, verified_absent=False):
        folder = EVALUATION_ROOT.parent/'outputs/workbench_agent_bindings'
        folder.mkdir(parents=True,exist_ok=True)
        path = folder/(binding['run_id']+'.json')
        # Preserve a previously recorded successful submission on retry.
        previous = json.loads(path.read_text()) if path.is_file() else None
        if value is None and previous is not None:
            if not (verified_absent and previous.get('status') == 'submission_pending'
                    and all(previous.get(k) == binding.get(k) for k in ('run_id','version','node','notes'))
                    and previous.get('device') == device):
                raise ValueError('该 Agent run 已有提交记录，请查询训练作业后核对，不要重复提交')
        payload = {**binding,'device':device,'status':'submitted' if value is not None else 'submission_pending'}
        if value is not None:
            payload['receipt']=value
        if previous:
            history = previous.get('reconciled_submissions', [])
            if value is None:
                history = [*history, {k:v for k,v in previous.items() if k != 'reconciled_submissions'}]
            if history:
                payload['reconciled_submissions'] = history
        tmp=path.with_suffix('.pending')
        tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2))
        tmp.replace(path)

    def _release_training_slot(self, manager, request):
        """Archive obsolete bindings only after native zero-step release."""
        import hashlib
        from benchmarks.b1k2026.identity import parse_run_id, run_id
        run=request.get('run')
        ident=parse_run_id(run)
        if request.get('mode') in ('status','recover'):
            from workbench.jobs import slot_release_recovery as recovery
            from benchmarks.b1k2026.training.cleanup_recovery import exact
            token=request.get('expected_cleanup_digest')
            exact(run,token)
            if set(request)-{'run','mode','kind','expected_cleanup_digest'} or request.get('kind') not in ('release','cleanup'):
                raise ValueError('exact recovery identity required')
            if request['kind']=='cleanup':
                if request['mode']!='status':
                    raise ValueError('cleanup reconciliation is read-only')
                return manager.cleanup_recovery_status(dict(run=run,token=token,kind='cleanup'))
            with AGENT_BINDINGS_LOCK:
                if request['mode']=='status':
                    return recovery.inspect(EVALUATION_ROOT.parent,manager,run,token)
                if self.auto_evaluation is not None and self.auto_evaluation.protected(run):
                    raise ValueError('slot retained by auto evaluation')
                return recovery.finish(EVALUATION_ROOT.parent,manager,run,token)
        if (ident['preflight_id'] or run!=run_id(ident['train_number'],ident['model_version'])
                or set(request)-{'run','preview','expected_cleanup_digest'}
                or type(request.get('preview')) is not bool):
            raise ValueError('exact parent slot and explicit preview required')
        with AGENT_BINDINGS_LOCK:
            if self.auto_evaluation is not None and self.auto_evaluation.protected(run):
                raise ValueError('slot retained by auto evaluation')
            native=manager.release_slot(dict(run=run,preview=True))
            folder=EVALUATION_ROOT.parent/'outputs/workbench_agent_bindings'
            paths=sorted([*folder.glob(run+'.json'),*folder.glob(run+'__preflight*.json')])
            hashes={}
            for p in paths:
                if p.is_symlink() or not p.is_file():
                    raise ValueError('unsafe binding record')
                record=json.loads(p.read_text())
                if record.get('run_id')!=p.stem:
                    raise ValueError('binding identity mismatch')
                if p.stem==run and native['slot_state']=='empty' and record.get('status')!='submission_pending':
                    raise ValueError('empty directory has historical formal submission; retain number')
                hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
            token=hashlib.sha256(json.dumps({'native':native['expected_cleanup_digest'],'bindings':hashes},sort_keys=True).encode()).hexdigest()
            plan={**native,'binding_records':hashes,'expected_cleanup_digest':token}
            if request['preview']:
                return plan
            if request.get('expected_cleanup_digest')!=token:
                raise ValueError('release preview changed')
            from workbench.jobs import slot_release_recovery as recovery
            recovery.prepare(EVALUATION_ROOT.parent,run,token,native,hashes)
            result=manager.release_slot(dict(run=run,preview=False,expected_cleanup_digest=native['expected_cleanup_digest']))
            if result.get('state')!='released' or result.get('run')!=run:
                raise ValueError('native release not confirmed')
            return recovery.finish(EVALUATION_ROOT.parent,manager,run,token)

    def _start_registered_evaluation(self, manager, request, *, device, benchmark,
                                     entrypoint="direct", prepare="prepare", start="start"):
        from workbench.experiments.submissions import SubmissionRegister, submission_path
        from workbench.jobs.evaluation_registration import start_evaluation
        if device == 'local' and self.benchmark_manager is not None:
            gpus = request.get('environment_gpus')
            gpus = gpus if isinstance(gpus,list) else [request.get('gpu_index',0)]
            if any(row.get('status') in ('starting','running','stopping')
                   and row.get('config',{}).get('mode') == WARM_AA_MODE
                   and row['config'].get('gpu') in gpus for row in self.benchmark_manager.snapshot()['jobs']):
                raise ValueError('所选GPU正在验证仿真复用，完成后再登记正式评估')
        register = self.evaluation_submission_register or SubmissionRegister(submission_path(PROJECT_ROOT))
        return start_evaluation(register, manager, request, device=device, benchmark=benchmark,
                                entrypoint=entrypoint, prepare=prepare, start=start,
                                request_key=self.headers.get('Idempotency-Key'))

    def _launch_post(self, route):
        manager = (self.benchmark_manager if route.startswith('/api/benchmarks/') else
                   self.training_manager if route.startswith('/api/training/') else
                   self.inference_manager if route.startswith('/api/inference/') else self.launch_manager)
        if manager is None:
            self._json({"error": "启动服务未初始化"}, 503)
            return
        start_lock = RESOURCE_START_LOCK if route.endswith(('/start','/resume','/dataset','/checkpoint-delete','/delete','/validation-start','/migrate-continuation','/release-slot')) or route == '/api/inference/stop' else None
        if start_lock is not None:
            start_lock.acquire()
        try:
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                raise ValueError("请使用 JSON 启动参数")
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                raise ValueError("请从本评估页面提交启动请求")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192:
                raise ValueError("启动参数长度不正确")
            request = json.loads(self.rfile.read(length))
            if not isinstance(request,dict):
                raise ValueError('启动参数必须是 JSON 对象')
            if route == '/api/benchmarks/start' and (request.get('mode') in ('native_frame0_full_replay','native_frame0_prefix_replay')
                    or request.get('frame0_prefix_reference') is True):
                binding = request.get('expected_frame0_contract_sha256')
                if not isinstance(binding, str) or not re.fullmatch(r'[a-f0-9]{64}', binding):
                    raise ValueError('frame-0 replay start requires the exact preview contract SHA256')
            if route == "/api/benchmarks/queue":
                self._json(manager.queue_action(request))
                return
            training_submission = (dict(request) if route in
                                   ('/api/training/start', '/api/training/resume') else None)
            if route == '/api/training/start':
                request.pop('research_scheme', None)
            elif route == '/api/training/resume':
                request.pop('submission_request_id', None)
            auto_config = None
            auto_requested = 'auto_evaluation' in request
            auto_value = request.pop('auto_evaluation', None)
            if auto_requested and (
                    route not in ('/api/training/preview', '/api/training/start')
                    or self.auto_evaluation is None):
                raise ValueError('自动评估当前仅支持 B1K-2026 正式训练')
            if (route in ('/api/training/preview', '/api/training/start')
                    and self.auto_evaluation is not None):
                from workbench.jobs.auto_evaluation import resolve_training_config
                auto_config = resolve_training_config(
                    request, auto_value, explicit=auto_requested)
            binding = self._agent_training_binding(request) if route in ('/api/training/preview','/api/training/start') else None
            if route.startswith('/api/training/'):
                device = request.pop('device', 'a100')
                manager = self._training_for(
                    device,
                    request.get('benchmark'),
                    request.get('method_family'),
                    request.get('run') or request.get('run_id'),
                )
            elif route.startswith('/api/launch/'):
                device=request.pop('device','local')
                if LOCAL_FULL_THREE in request or LOCAL_FULL_THREE_SHA in request:
                    if (LOCAL_FULL_THREE not in request or device != 'local'
                            or route not in ('/api/launch/preview', '/api/launch/start')
                            or (route.endswith('/start') and (LOCAL_FULL_THREE_SHA not in request
                                or not self.headers.get('Idempotency-Key')))
                            or (route.endswith('/preview') and LOCAL_FULL_THREE_SHA in request)):
                        raise ValueError('local_full_three is only supported by manual local preview and registered start')
                benchmark = request.get('benchmark') or (request.get('evaluation') or {}).get('benchmark')
                manager=self._evaluation_for(
                    device,
                    request.get('run') or request.get('resume_from'),
                    benchmark,
                )
            elif route.startswith('/api/inference/'):
                device=request.pop('device','a100')
                inference_benchmark = request.pop('benchmark', None)
                method_family = request.get('method_family')
                manager = self._inference_for(
                    device, inference_benchmark, method_family
                )
                if route == '/api/inference/stop':
                    # The family selects the manager; close still uses the
                    # manager's exact pid/start-tick identity contract.
                    request.pop('method_family', None)
                if route == '/api/inference/stop' and self.evaluation_pipeline is not None:
                    for job in self.evaluation_pipeline.snapshot(inference_benchmark or 'b1k'):
                        evaluation = job['request']['evaluation']
                        endpoints = evaluation.get('policy_endpoints') or [{'host': evaluation.get('policy_host'), 'port': evaluation.get('policy_port')}]
                        if job['state'] in PIPELINE_ACTIVE and any(p.get('host') == manager.bind_host and p.get('port') == request.get('port') for p in endpoints):
                            raise ValueError('该推理服务正用于统一启动任务，请等待评估提交或失败后操作')
            action = route.rsplit('/', 1)[-1]
            training_benchmark = request.get('benchmark')
            if route.startswith('/api/training/') and action not in ('preview','start'):
                request.pop('benchmark',None)
            operation = {'preview': 'prepare', 'start': 'start', 'sync': 'sync', 'stop': 'stop', 'dataset': 'prepare_dataset',
                         'pause':'pause','delete':'delete','finish':'finish','restore-stop':'stop_restore','cancel':'cancel','resume':'resume',
                         'checkpoint-delete':'delete_checkpoint','validation-preview':'validation_preview',
                         'validation-start':'validation_start','validation-stop':'validation_stop',
                         'migration-preview':'migration_preview','migrate-continuation':'migrate_continuation','release-slot':'release_slot'}[action]
            if route == '/api/launch/start' and (request.get('task40_collect') is True
                                                 or request.get('task40_forward') is True):
                with self.task40_launch_lock:
                    managers = [self.launch_manager, *(self.evaluation_devices or {}).values()]
                    for other in managers:
                        if other is manager:
                            continue
                        if any(row['state'] == 'running' and row.get('policy_port') == request.get('policy_port')
                               for row in other.snapshot()):
                            raise ValueError('该端口已绑定另一设备上的活动评估')
                    value = self._start_registered_evaluation(
                        manager, request, device=device, benchmark=benchmark or 'b1k')
                    if manager is self.launch_manager and self.evaluation_record is not None:
                        records = self.launch_manager.snapshot()
                        self.evaluation_record.parent.mkdir(parents=True, exist_ok=True)
                        pending = self.evaluation_record.with_suffix('.pending')
                        pending.write_text(json.dumps(records, ensure_ascii=False))
                        pending.replace(self.evaluation_record)
            elif route == '/api/launch/start':
                value = self._start_registered_evaluation(
                    manager, request, device=device, benchmark=benchmark or 'b1k')
            elif route == '/api/benchmarks/start' and request.get('mode') == WARM_AA_MODE:
                key=self.headers.get('Idempotency-Key')
                if not key or self.launch_manager is None:
                    raise ValueError('仿真复用验收必须通过带登记回执的工程入口提交')
                if any(row.get('state') in ('queued','starting','running','stopping')
                       and (not row.get('gpus') or str(request.get('gpu')) in {str(g) for g in row['gpus']})
                       for row in self.launch_manager.snapshot()):
                    raise ValueError('正式评估占用所选GPU，不提交隔离验收')
                value=manager.start(request,submission_key=key)
            elif route == '/api/benchmarks/start' and self.headers.get('Idempotency-Key') is not None:
                value = manager.start(request, submission_key=self.headers['Idempotency-Key'])
            elif route == '/api/training/release-slot':
                if training_benchmark!='b1k2026' or device!='a100':
                    raise ValueError('native A100 training slot required')
                value=self._release_training_slot(manager,request)
            elif route == '/api/training/validation-start':
                value = self._start_registered_evaluation(
                    manager, request, device=device, benchmark=training_benchmark or 'b1k2026',
                    entrypoint='validation', prepare='validation_preview', start='validation_start')
            elif route == '/api/training/checkpoint-delete':
                value = self._delete_training_checkpoint(manager, request)
            elif route == '/api/training/delete' and request.get('delete_files') is True and training_benchmark == 'b1k2026':
                value = self._delete_training_checkpoint(manager, request, delete_run=True)
            elif route == '/api/training/start':
                if binding:
                    def record_pending():
                        # Previously pending binding recovery still needs an
                        # authoritative negative check. Registration fences
                        # the launch before either binding write or dispatch.
                        inventory = manager.snapshot()
                        rows = inventory.get('jobs', []) if isinstance(inventory, dict) else inventory
                        absent = isinstance(rows, list) and not any(
                            row.get('run', row.get('id')) == binding['run_id'] for row in rows)
                        self._record_agent_binding(binding, device, verified_absent=absent)
                    with AGENT_BINDINGS_LOCK:
                        value = start_registered_training(PROJECT_ROOT, RESEARCH_GRAPH, manager,
                            request, training_submission, device, before_launch=record_pending,
                            after_launch=lambda receipt: self._record_agent_binding(binding, device, receipt))
                else:
                    value = start_registered_training(PROJECT_ROOT, RESEARCH_GRAPH, manager,
                        request, training_submission, device)
            elif route == '/api/training/resume':
                value = resume_registered_training(PROJECT_ROOT, manager, request,
                    training_submission, device, training_benchmark)
            else:
                value = getattr(manager, operation)(request)
                if binding and isinstance(value,dict):
                    value = {**value,'agent_plan':binding}
        except SubmissionPending as error:
            self._json({'error': str(error), 'state': 'submission_pending'}, 503)
            return
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            self._json({"error": str(error)}, 400)
            return
        finally:
            if start_lock is not None:
                start_lock.release()
        if auto_config is not None and isinstance(value, dict):
            if route.endswith('/preview'):
                value = {**value, 'auto_evaluation': auto_config}
            else:
                try:
                    with RESOURCE_START_LOCK:
                        value = {**value, 'auto_evaluation': self.auto_evaluation.register(request['run_id'], auto_config)}
                except Exception as error:
                    pending = None
                    pending_error = None
                    try:
                        pending = self.auto_evaluation.queue_registration(
                            request['run_id'], auto_config, training_receipt=value, error=error)
                    except Exception as queue_error:
                        pending_error = str(queue_error)
                    value = {
                        **value,
                        'auto_evaluation_error': str(error),
                        'auto_evaluation_config': auto_config,
                        'auto_evaluation_pending': pending,
                        **({'auto_evaluation_pending_error': pending_error}
                           if pending_error else {}),
                    }
        self._json(value, 200 if (route.endswith("/preview")
                                  or route == "/api/training/validation-preview") else 202)

    def _delete_training_checkpoint(self, manager, request, delete_run=False):
        """Pin service starts while checking dependencies and removing weights."""
        if type(request.get('include_evaluations', False)) is not bool:
            raise ValueError('是否删除下级评估必须是开关')
        host = manager.host.split('@')[-1]
        inference = list((self.inference_devices or {}).values()) or [self.inference_manager]
        if self.native_inference_manager is not None:
            inference.append(self.native_inference_manager)
        inference.extend((self.native_inference_devices or {}).values())
        if self.act_inference is not None:
            inference.append(self.act_inference)
        inference = list({id(m):m for m in inference if m is not None}.values())
        matching = [m for m in inference if m is not None and m.bind_host == host]
        checkpoint = request.get('checkpoint', '')
        if self.auto_evaluation is not None and self.auto_evaluation.protected(request.get('run'), None if delete_run else checkpoint):
            raise ValueError('该权重仍有待执行或待核对的自动评估；暂不可删除')
        # Hidden historical runs do not appear in normal detail. Their exact
        # native disposal preview validates the actual artifact identity.
        canonical = delete_run and re.fullmatch(r'b1k2026__v0__v(?:00|01|02|03|04)__train\d{3,}', str(request.get('run','')))
        if canonical:
            disposal = manager.delete({**request,'preview':True})
            output = disposal.get('expected_output')
            if disposal.get('run') != request['run'] or not output:
                raise ValueError('native historical cleanup identity mismatch')
        else:
            output = manager.detail(request)['job'].get('output') if delete_run else None
        def uses(path):
            if isinstance(path,dict):
                path=path.get('path')
            return bool(path and (Path(path).is_relative_to(output) if output else path == checkpoint))
        with ExitStack() as stack:
            for service in matching:
                snapshot=service.snapshot()
                if hasattr(service,'lock'):
                    stack.enter_context(service.lock)
                rows=getattr(service,'jobs',snapshot.get('jobs',[]) if isinstance(snapshot,dict) else snapshot)
                for job in rows:
                    spec=job.get('serve_spec') or {}
                    if (job.get('state') not in {'stopped', 'failed', 'exited', 'complete', 'completed'}
                            and any(uses(p) for p in (job.get('checkpoint'),job.get('checkpoint_resolved'),spec.get('checkpoint')))):
                        raise ValueError('该 checkpoint 正被推理服务使用，请先停止对应服务（端口 '+str(job.get('port'))+'）')
            evaluations = [self.launch_manager, *(self.evaluation_devices or {}).values()]
            for evaluation in evaluations:
                if evaluation is None:
                    continue
                for job in evaluation.snapshot():
                    identities = job.get('policy_identities') or [job.get('policy_identity') or {}]
                    if (job.get('state') not in {'stopped', 'failed', 'exited', 'complete', 'completed', 'cancelled', 'paused', 'interrupted'}
                            and any(identity.get('host') == host and uses(identity.get('checkpoint')) for identity in identities)):
                        raise ValueError('该 checkpoint 正被评估任务 '+str(job.get('id'))+' 使用，请等待结束')
            if not delete_run and request.get('include_evaluations') is True:
                if manager is self.act_training:
                    raise ValueError('ACT 检查点暂不支持合并删除评估，请分别管理评估')
                if not str(request.get('run', '')).startswith('b1k2026__'):
                    raise ValueError('此历史训练尚不支持合并删除，请单独管理评估')
                return checkpoint_subtree(manager, [self.launch_manager], request, host)
            return manager.delete(request) if delete_run else manager.delete_checkpoint(request)

    def _preview_run(self, name):
        if name.startswith(('b1k2026/','libero/')):
            try:
                manager=self.launch_manager if name.startswith('b1k2026/') else self.benchmark_manager
                run,_=episode_artifacts.resolve(name,manager.root,self.launch_manager,self.benchmark_manager)
                return run
            except (ValueError,KeyError,OSError):
                return None
        root = self.root.resolve()
        run = (root / name).resolve()
        if not name or not run.is_relative_to(root) or not (run / "results.json").is_file():
            return None
        return run

    def _vlm_diagnose(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError("诊断参数长度不正确")
            request = json.loads(self.rfile.read(length))
            run = self._preview_run(request.get("run", ""))
            if run is None:
                raise ValueError("找不到该运行目录")
            video = video_files(run).get(request.get("path", ""))
            if video is None or not video.is_file():
                raise ValueError("找不到该回合录像")
            value = vlm_diagnosis.diagnose(
                run, video,
                endpoint=request.get("endpoint") or vlm_diagnosis.DEFAULT_ENDPOINT,
                task=request.get("task", ""),
                episode=str(request.get("episode", "")),
                instruction=request.get("instruction", ""),
                frames=int(request.get("frames") or 0),
                notes=request.get("notes", ""),
                task_name=request.get("task_name", ""),
                force=bool(request.get("force")),
            )
        except (ValueError, OSError, subprocess.SubprocessError, RuntimeError) as error:
            self._json({"error": str(error)}, 400)
            return
        except Exception as error:  # noqa: BLE001 - 远端服务异常直接回报界面
            self._json({"error": f"{type(error).__name__}: {error}"}, 502)
            return
        self._json(value, 200)

    def _vlm_batch(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(length)) if 0 < length <= 65536 else {}
            run = self._preview_run(request.get("run", ""))
            if run is None:
                raise ValueError("找不到该运行目录")
            value = vlm_diagnosis.start_batch(
                run,
                endpoint=request.get("endpoint") or vlm_diagnosis.DEFAULT_ENDPOINT,
                frames=int(request.get("frames") or 0),
                task_name=request.get("task_name", ""),
                force=bool(request.get("force")),
            )
        except (ValueError, OSError) as error:
            self._json({"error": str(error)}, 400)
            return
        self._json(value, 200)

    def _stage_review(self):
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 262144:
                raise ValueError('复核参数长度不正确')
            request = json.loads(self.rfile.read(length))
            run = self._preview_run(request.get('run', ''))
            if run is None:
                raise ValueError('找不到该运行目录')
            if urlparse(self.path).path.endswith('/batch'):
                self._json(task_stage_diagnostics.archive_run(run))
                return
            report = task_stage_diagnostics.analyze_run(run)
            matches = [r for r in report['episodes'] if r['identity']['episode_index'] == request.get('episode_index')]
            if len(matches) != 1:
                raise ValueError('找不到唯一回合')
            episode = next(row for row in task_stage_diagnostics.read_jsonl(run/'episodes.jsonl')
                           if row.get('episode_index') == request['episode_index'])
            if urlparse(self.path).path.endswith('/diagnose'):
                video = video_files(run).get(episode.get('video_file'))
                if video is None:
                    raise ValueError('找不到回合录像')
                self._json(vlm_stage_diagnosis.diagnose(run,episode,video,force=bool(request.get('force'))))
                return
            self._json(task_stage_diagnostics.save_review(run, episode, request))
        except (ValueError, OSError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
            self._json({'error':str(error)}, 400)

    def _human_episode_review(self, request):
        run, identity = self._episode_target(request)
        if identity.get('task_id') is None:
            result = json.loads((run / 'results.json').read_text(encoding='utf-8'))
            identity['task_id'] = result.get('task_id', result.get('configuration', {}).get('task_id'))
        if request.get('action') == 'delete':
            return {'deleted': human_review.delete(run, identity)}
        options = human_review.stage_options(human_review.task_key(identity.get('task_id'),identity.get('task_scope')))
        review = request.get('review', {})
        if not isinstance(review, dict):
            raise ValueError('标注内容格式不正确')
        previous = human_review.read(run, identity) or {}
        review = {name: previous.get(name) for name in human_review.FIELDS}
        review.update(request.get('review', {}))
        review['reviewed'] = True
        selected_stage = review.get('reached_stage') if isinstance(review, dict) else None
        if not selected_stage or not review.get('root_cause') or not review.get('specific_reason'):
            raise ValueError('请依次选择失败阶段、主要根因和根因分类')
        stage = next((item for item in options if item['id'] == selected_stage), None)
        if selected_stage and stage is None:
            raise ValueError('请刷新后重新选择当前 Task 的失败阶段')
        if stage:
            review['stage_label'] = stage['label']
        causes = stage.get('causes', []) if stage else []
        selected_cause = review.get('root_cause')
        cause = next((item for item in causes if item['id'] == selected_cause), None)
        if selected_cause and cause is None:
            raise ValueError('所选主要根因不属于当前阶段，请重新选择')
        if cause:
            review['root_cause_label'] = cause['label']
        specific_reason = next((item for item in cause.get('notes', [])
                                if item['id'] == review.get('specific_reason')), None) if cause else None
        if specific_reason is None:
            raise ValueError('所选根因分类不属于当前根因，请重新选择')
        review['specific_reason_label'] = specific_reason['label']
        secondary_cause_id = review.get('secondary_root_cause')
        secondary_specific_id = review.get('secondary_specific_reason')
        secondary_cause = None
        secondary_specific = None
        if secondary_cause_id and not secondary_specific_id:
            raise ValueError('旧版补充原因缺少分类')
        if secondary_cause_id:
            secondary_cause = next((item for item in causes if item['id'] == secondary_cause_id), None)
            if secondary_cause is None:
                raise ValueError('旧版补充原因根因不属于当前阶段')
            secondary_specific = next((item for item in secondary_cause.get('notes', [])
                                       if item['id'] == secondary_specific_id), None)
            if secondary_specific is None:
                raise ValueError('旧版补充原因不属于所选根因分类')
            review['secondary_root_cause_label'] = secondary_cause['label']
            review['secondary_specific_reason_label'] = secondary_specific['label']
        else:
            review['secondary_root_cause'] = None
            review['secondary_root_cause_label'] = ''
            if secondary_specific_id:
                secondary_specific = next((item for item in stage.get('supplements', [])
                                           if item['id'] == secondary_specific_id), None)
                if secondary_specific is None:
                    raise ValueError('补充原因不属于当前阶段，请刷新后重新选择')
                review['secondary_specific_reason_label'] = secondary_specific['label']
            else:
                review['secondary_specific_reason_label'] = ''
        return human_review.save(
            run, identity, review, {item['id'] for item in options},
            {item['id'] for item in causes}, {item['id'] for item in cause.get('notes', [])},
            {item['id'] for item in causes},
            ({item['id'] for item in stage.get('supplements', [])}
             | {item['id'] for category in causes for item in category.get('notes', [])}))

    def _workbench_annotations(self, request, write=False):
        benchmark, run = request.get('benchmark'), request.get('run')
        keys = episode_keys(benchmark, run, self.launch_manager, self.benchmark_manager)
        if write:
            return WORKBENCH_ANNOTATIONS.save(benchmark, run, keys, request.get('episode'), request.get('value'))
        return {'annotations': WORKBENCH_ANNOTATIONS.read(benchmark, run, keys)}

    def _episode_target(self, request):
        scope=request.get('run','')
        if scope.startswith(('b1k2026/','libero/')):
            manager=self.launch_manager if scope.startswith('b1k2026/') else self.benchmark_manager
            run, rows = episode_artifacts.resolve(scope,manager.root,self.launch_manager,self.benchmark_manager)
            return run,episode_artifacts.target(rows,request.get('episode_index'),request.get('episode_key'))
        run=self._preview_run(scope)
        if run is None:
            raise ValueError('找不到评估目录')
        return run,human_review.target(run,episode_index=request.get('episode_index'))

    def do_POST(self):
        # The opt-in paper handoff uses separate private scratch, not a
        # workbench mutation or operation ledger; never log its payload.
        paper_route = urlparse(self.path).path
        if paper_route == '/api/paper-review-handoff' or paper_route.startswith('/api/paper-review-handoff/'):
            from workbench.paper_handoff import ROUTES, handle_post
            if paper_route in ROUTES:
                return handle_post(self, PROJECT_ROOT, paper_route)
            self.close_connection = True
            return self._json({'error': '没有该交接入口'}, 404)
        from workbench.maintenance import maintenance_guard, MaintenanceBusy
        try:
            with maintenance_guard(PROJECT_ROOT):
                return self._do_post()
        except MaintenanceBusy as error:
            self.close_connection = True
            self._json({'error':str(error)}, 503)

    def _do_post(self):
        route = urlparse(self.path).path
        if route == '/api/paper-revision-trash':
            from workbench.paper_revision_trash import handle
            return handle(self, PROJECT_ROOT, write=True)
        if route == '/api/paper-plan-review/roadmap':
            from workbench.paper_daily_roadmap import handle
            return handle(self, PROJECT_ROOT, write=True)
        if route == '/api/paper-plan-review/decision':
            from workbench.paper_plan_review import handle
            return handle(self, PROJECT_ROOT, write=True)
        if route in ('/api/paper-manuscripts/create', '/api/paper-manuscripts/update', '/api/paper-manuscripts/comments'):
            from workbench.paper_manuscript import handle
            return handle(self, PROJECT_ROOT, write=True)
        if route in ('/api/notifications/settings', '/api/notifications/test'):
            try:
                if self.notifications is None:
                    self._json({'error':'通知服务未初始化'},503)
                    return
                origin = self.headers.get('Origin')
                if origin and urlparse(origin).netloc != self.headers.get('Host'):
                    raise ValueError('请从工作台提交')
                length = int(self.headers.get('Content-Length','0'))
                if self.headers.get('Content-Type','').split(';')[0] != 'application/json' or not 0 < length <= 8192:
                    raise ValueError('请提交有效 JSON')
                request = json.loads(self.rfile.read(length))
                if route.endswith('/test'):
                    if request != {}: raise ValueError('测试参数无效')
                    result = self.notifications.test()
                else:
                    result = self.notifications.configure(request)
                self._json(result)
            except (ValueError, TypeError, OSError) as error:
                # Never return arbitrary exception text that may contain credentials.
                self._json({'error':'通知设置或测试请求无效，请核对地址和启用状态'},400)
            except Exception:
                self._json({'error':'通知存储不可用'},503)
            return
        if route == '/api/benchmarks/publish-stage-bundle':
            try:
                origin = self.headers.get('Origin')
                if origin and urlparse(origin).netloc != self.headers.get('Host'):
                    raise ValueError('请从工作台提交')
                length = int(self.headers.get('Content-Length', '0'))
                if self.headers.get('Content-Type', '').split(';')[0] != 'application/json' or not 0 < length <= 8192:
                    raise ValueError('请提交有效 JSON')
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict) or set(request) - {'job_id','preview','expected_revision'}:
                    raise ValueError('不支持的认证发布参数')
                from benchmarks.b1k2026.evaluation.stage_bundle import publication
                with RESOURCE_START_LOCK:
                    result = publication(PROJECT_ROOT, request['job_id'], preview=request.get('preview', True),
                                         expected_revision=request.get('expected_revision'))
                self._json(result, 200)
            except (ValueError,OSError,KeyError,TypeError) as error:
                self._json({'error':str(error)},400)
            return
        if route in ('/api/training/auto-evaluation', '/api/training/auto-evaluation/cancel', '/api/training/auto-evaluation/recover', '/api/training/auto-evaluation/attach', '/api/training/auto-evaluation/control'):
            try:
                if self.auto_evaluation is None:
                    raise ValueError('自动评估未初始化')
                origin = self.headers.get('Origin')
                if origin and urlparse(origin).netloc != self.headers.get('Host'):
                    raise ValueError('请从工作台提交')
                length = int(self.headers.get('Content-Length', '0'))
                if self.headers.get('Content-Type', '').split(';')[0] != 'application/json' or not 0 < length <= 16384:
                    raise ValueError('请提交有效 JSON')
                request = json.loads(self.rfile.read(length))
                with RESOURCE_START_LOCK:
                    if route.endswith('/cancel'):
                        result=self.auto_evaluation.cancel(request['plan_id'],request['step'])
                    elif route.endswith('/control'):
                        if set(request) != {'plan_id','step','action'}:
                            raise ValueError('无效队列操作参数')
                        result=self.auto_evaluation.queue_control(request['plan_id'],request['step'],request['action'])
                    elif route.endswith('/attach'):
                        if set(request) - {'run','config','preview','expected_revision'}:
                            raise ValueError('不支持的挂接参数')
                        result=self.auto_evaluation.attach(request['run'], request['config'],
                            preview=request.get('preview', True), expected_revision=request.get('expected_revision'))
                        self._json(result, 200 if request.get('preview', True) else 202)
                        return
                    elif route.endswith('/recover'):
                        result=self.auto_evaluation.recover(request)
                    else:
                        result=self.auto_evaluation.register(request['run'], request['config'])
                    self._json(result, 202)
            except (ValueError, OSError, KeyError, TypeError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route in ('/api/launch/pipeline', '/api/launch/pipeline/delete'):
            try:
                if self.evaluation_pipeline is None:
                    self._json({'error': '统一启动服务未初始化'}, 503)
                    return
                origin = self.headers.get('Origin')
                if origin and urlparse(origin).netloc != self.headers.get('Host'):
                    raise ValueError('请从工作台提交启动请求')
                if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                    raise ValueError('请提交 JSON 参数')
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 16384:
                    raise ValueError('统一启动参数长度不正确')
                request = json.loads(self.rfile.read(length))
                if route.endswith('/delete'):
                    self._json(self.evaluation_pipeline.delete(request))
                else:
                    self._json({'job': self.evaluation_pipeline.submit(request)}, 202)
            except (ValueError, OSError) as error:
                from workbench.experiments.submissions import SubmissionPending
                if isinstance(error, SubmissionPending):
                    self._json({'error': str(error), 'state': 'submission_pending'}, 503)
                else:
                    self._json({'error': str(error)}, 400)
            return
        if route in ('/api/vlm/service/start', '/api/vlm/service/stop'):
            try:
                origin = self.headers.get('Origin')
                if origin and urlparse(origin).netloc != self.headers.get('Host'):
                    raise ValueError('请从本工作台管理视觉诊断服务')
                self._json(vlm_service.service('start' if route.endswith('/start') else 'stop'))
            except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route == display_archive.ROUTE:
            try:
                origin = self.headers.get('Origin')
                if origin and urlparse(origin).netloc != self.headers.get('Host'):
                    raise ValueError('请从本工作台修改展示归档')
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 192 * 1024:
                    raise ValueError('展示归档请求长度不正确')
                payload = json.loads(self.rfile.read(length))
                result = display_archive.DisplayArchive(PROJECT_ROOT).apply(
                    payload, local=self.launch_manager, remote=self.a6000_evaluation)
                self._json(result)
            except display_archive.PreviewConflict as error:
                self._json({'error': str(error)}, 409)
            except (ValueError, TypeError) as error:
                self._json({'error': str(error)}, 400)
            except (OSError, RuntimeError) as error:
                self._json({'error': str(error)}, 503)
            return
        if route == '/api/workbench/annotations':
            try:
                origin = self.headers.get('Origin')
                if origin and urlparse(origin).netloc != self.headers.get('Host'):
                    raise ValueError('请从本工作台保存标注')
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 32768:
                    raise ValueError('标注请求长度不正确')
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError('标注请求格式不正确')
                self._json(self._workbench_annotations(request, write=True))
            except (ValueError, OSError, TypeError, KeyError, AttributeError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route == '/api/episode-notes':
            try:
                origin = self.headers.get('Origin')
                if origin and urlparse(origin).netloc != self.headers.get('Host'):
                    raise ValueError('请从本工作台保存备注')
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 32768:
                    raise ValueError('回合备注请求长度不正确')
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict) or not {'run','episode_index','notes'} <= set(request) or set(request)-{'run','episode_index','notes','episode_key'}:
                    raise ValueError('请提供评估目录、回合编号和备注')
                run,identity = self._episode_target(request)
                self._json(episode_notes.save(run, request['episode_index'], request['notes'],identity))
            except (ValueError, OSError, TypeError) as error:
                self._json({'error':str(error)}, 400)
            return
        if route == '/api/research-line-memory':
            from sqlite3 import Error as DatabaseError
            from workbench.experiments.research_line_memory import append
            try:
                origin = self.headers.get('Origin')
                if origin and (urlparse(origin).scheme not in ('https','http')
                               or urlparse(origin).netloc != self.headers.get('Host')):
                    raise ValueError('请从本工作台保存研究线记忆')
                if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                    raise ValueError('请提交 JSON 参数')
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 32768:
                    raise ValueError('记忆请求长度不正确')
                query = parse_qs(urlparse(self.path).query, max_num_fields=1)
                payload = json.loads(self.rfile.read(length))
                if (not isinstance(payload, dict) or set(query) != {'line'}
                        or query['line'] != [payload.get('line')]):
                    raise ValueError('研究线范围不一致')
                self._json(append(RESEARCH_GRAPH, payload))
            except GraphConflict as error:
                self._json({'error': str(error)}, 409)
            except LookupError:
                self._json({'error': '未找到该研究线'}, 404)
            except (ValueError, OSError, TypeError, DatabaseError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route == '/api/research-graph':
            try:
                origin = self.headers.get('Origin')
                if origin and urlparse(origin).netloc != self.headers.get('Host'):
                    raise ValueError('请从本工作台保存图谱')
                if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                    raise ValueError('请提交 JSON 参数')
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 2 * 1024 * 1024:
                    raise ValueError('图谱请求长度不正确')
                self._json(RESEARCH_GRAPH.save(json.loads(self.rfile.read(length))))
            except GraphConflict as error:
                self._json({'error': str(error)}, 409)
            except (ValueError, OSError, TypeError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route == '/api/checkpoint-notes':
            try:
                origin = self.headers.get('Origin')
                if origin and urlparse(origin).netloc != self.headers.get('Host'):
                    raise ValueError('请从本工作台保存备注')
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 32768:
                    raise ValueError('checkpoint 备注请求长度不正确')
                request = json.loads(self.rfile.read(length))
                self._json(CHECKPOINT_NOTES.save(request, self._checkpoint_note_devices()))
            except (ValueError, OSError, TypeError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route == '/api/human-review/options':
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 4096:
                    raise ValueError('选项参数长度不正确')
                request = json.loads(self.rfile.read(length))
                options = human_review.update_annotation_options(
                    human_review.task_key(request.get('task_id'),request.get('task_scope')), request.get('kind'), request.get('action'),
                    request.get('stage_id'), request.get('cause_id'), request.get('label'),
                    request.get('option_id'))
                self._json({'stages': options})
            except (ValueError, OSError, TypeError, json.JSONDecodeError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route == '/api/human-review/stages':
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 4096:
                    raise ValueError('阶段参数长度不正确')
                request = json.loads(self.rfile.read(length))
                options = human_review.update_stage_options(
                    human_review.task_key(request.get('task_id'),request.get('task_scope')), request.get('action'),
                    request.get('label'), request.get('option_id'), request.get('before_id'))
                self._json({'stages': options})
            except (ValueError, OSError, TypeError, json.JSONDecodeError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route == '/api/human-review':
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 16384:
                    raise ValueError('标注参数长度不正确')
                request = json.loads(self.rfile.read(length))
                self._json(self._human_episode_review(request))
            except (ValueError, OSError, TypeError, json.JSONDecodeError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route in ('/api/vlm/stages/review', '/api/vlm/stages/batch', '/api/vlm/stages/diagnose'):
            self._stage_review()
            return
        if route in ('/api/resources/downloads', '/api/resources/transfers'):
            try:
                self._json(self._download_request())
            except (ValueError, OSError, subprocess.SubprocessError, KeyError) as error:
                self._json({'error':str(error)},400)
            return
        if route == '/api/registry/storage':
            try:
                self._json(self._storage_write())
            except (ValueError, OSError, TypeError, subprocess.SubprocessError) as error:
                self._json({'error':str(error)}, 400)
            return
        if route == '/api/resources/cleanup':
            try:
                self._json(self._cleanup_request())
            except (ValueError, OSError, subprocess.SubprocessError, KeyError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route == "/api/registry/annotations":
            try:
                self._json(self._save_registry_annotation())
            except (ValueError, OSError, json.JSONDecodeError) as error:
                self._json({"error": str(error)}, 400)
            return
        if route == "/api/task40/annotations":
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length < 1 or length > 8192:
                    raise ValueError('invalid request size')
                payload = json.loads(self.rfile.read(length))
                case_id = payload.get('case_id', '')
                if not re.fullmatch(r'C\d{2}', case_id):
                    raise ValueError('invalid case_id')
                with TASK40_ANNOTATIONS_LOCK:
                    data = json.loads(TASK40_ANNOTATIONS_FILE.read_text()) if TASK40_ANNOTATIONS_FILE.is_file() else {}
                    data[case_id] = {k: v for k, v in payload.items()}
                    TASK40_ANNOTATIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
                    TASK40_ANNOTATIONS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2))
                self._json(data)
            except (ValueError, OSError, json.JSONDecodeError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route == "/api/vlm/diagnose":
            self._vlm_diagnose()
            return
        if route == "/api/vlm/batch":
            self._vlm_batch()
            return
        if route in ('/api/benchmarks/preview', '/api/benchmarks/start', '/api/benchmarks/stop', '/api/benchmarks/delete', '/api/benchmarks/queue'):
            self._launch_post(route)
            return
        if route in ("/api/launch/preview", "/api/launch/start", "/api/launch/pause", "/api/launch/delete", "/api/launch/finish", "/api/launch/restore-stop", "/api/inference/preview", "/api/inference/start", "/api/inference/stop",
                     "/api/training/preview", "/api/training/start", "/api/training/sync", "/api/training/stop", "/api/training/cancel", "/api/training/delete", "/api/training/checkpoint-delete", "/api/training/resume", "/api/training/dataset",
                     "/api/training/validation-preview", "/api/training/validation-start", "/api/training/validation-stop",
                     "/api/training/migration-preview", "/api/training/migrate-continuation", "/api/training/release-slot"):
            self._launch_post(route)
            return
        if route != "/api/preview":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 4096:
                raise ValueError("Invalid preview request size")
            request = json.loads(self.rfile.read(length))
            run = self._preview_run(request.get("run", ""))
            if run is None:
                self.send_error(404, "Run not found")
                return
            if not isinstance(request.get("enabled"), bool):
                raise ValueError("enabled must be boolean")
            if request["enabled"] and (run/'results.json').is_file() and json.loads((run / "results.json").read_text()).get("status") != "running":
                raise ValueError("Preview requires a running evaluation")
            subscribe(run, request.get("client"), request["enabled"])
        except (ValueError, TypeError, AttributeError) as error:
            self.send_error(400, str(error))
            return
        self.send_response(204)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _video_file(self):
        query = parse_qs(urlparse(self.path).query)
        run_name = query.get("run", [""])[0]
        relative_name = query.get("path", [""])[0]
        root = self.root.resolve()
        run_dir = (root / run_name).resolve()
        if not run_name or not relative_name or not run_dir.is_relative_to(root):
            return None
        candidate = video_files(run_dir).get(relative_name)
        if candidate is None:
            return None
        video_path = candidate.resolve()
        if not video_path.is_relative_to(run_dir) or not video_path.is_file():
            return None
        return video_path

    def _serve_video(self, video_path=None):
        video_path = video_path or self._video_file()
        if video_path is None:
            self.send_error(404, "Video not found")
            return
        stat = video_path.stat()
        size = stat.st_size
        etag = f'"{stat.st_dev:x}-{stat.st_ino:x}-{size:x}-{stat.st_mtime_ns:x}"'
        start, end, status = 0, size - 1, 200
        range_header = self.headers.get("Range", "")
        # A completed file can be reused on revalidation. Growing/replaced
        # recordings get a different validator and must not reuse old bytes.
        if not range_header and self.headers.get("If-None-Match") == etag:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "private, no-cache")
            self.end_headers()
            return
        if self.headers.get("If-Range") not in (None, etag):
            range_header = ""
        if range_header.startswith("bytes="):
            requested = range_header[6:].split(",", 1)[0].strip()
            try:
                first, last = requested.split("-", 1)
                if first:
                    start = int(first)
                    end = int(last) if last else size - 1
                else:
                    length = int(last)
                    start = max(0, size - length)
                if start < 0 or start >= size or end < start:
                    raise ValueError
                end = min(end, size - 1)
                status = 206
            except ValueError:
                self.send_error(416, "Invalid video range")
                return
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "private, no-cache")
        self.send_header("ETag", etag)
        self.end_headers()
        try:
            with video_path.open("rb") as handle:
                handle.seek(start)
                remaining = length
                while remaining:
                    chunk = handle.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            # Seeking or switching episodes routinely cancels the old stream.
            return

    def do_GET(self):
        request_url = urlparse(self.path)
        route = request_url.path
        if route in ('/paper', '/paper/') and request_url.query != 'fragment=1':
            # Keep existing bookmarks; the page itself now lives inside Workbench.
            # A Location without a fragment preserves the incoming browser hash.
            try:
                old_query = parse_qs(request_url.query, max_num_fields=32)
            except ValueError:
                old_query = {}
            location = '/workbench?' + urlencode({
                'section': 'paper',
                **{key: old_query[key][0] for key in ('paper', 'revision', 'mode', 'baseline')
                   if key in old_query and len(old_query[key]) == 1
                   and len(old_query[key][0]) <= 128},
            })
            self.send_response(302)
            self.send_header('Location', location)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if route == '/api/paper-review-handoff' or route.startswith('/api/paper-review-handoff/'):
            return self._json({'error': '没有该交接入口'}, 404)
        if route == '/api/paper-revision-trash':
            from workbench.paper_revision_trash import handle
            return handle(self, PROJECT_ROOT)
        if route == '/api/paper-plan-review/roadmap':
            from workbench.paper_daily_roadmap import handle
            return handle(self, PROJECT_ROOT, write=False)
        if route == '/api/paper-plan-review' or route.startswith('/api/paper-plan-review/'):
            from workbench.paper_plan_review import handle
            return handle(self, PROJECT_ROOT)
        if (route == '/api/paper-manuscripts'
                or route.startswith('/api/paper-manuscripts/')):
            from workbench.paper_manuscript import handle
            return handle(self, PROJECT_ROOT, write=False)
        if route == '/api/notifications':
            if self.notifications is None:
                self._json({'error':'通知服务未初始化'},503)
            else:
                try: self._json(self.notifications.public())
                except Exception: self._json({'error':'通知存储不可用'},503)
            return
        if route == '/api/workbench/job-sources':
            if (self.training_manager is None or self.launch_manager is None
                    or self.inference_manager is None or self.native_inference_manager is None
                    or self.b1k2026_training is None):
                self._json({'error':'作业数据源未完全初始化'},503)
                return
            self._json({'schema':'workbench-job-sources-v1','benchmarks':{
                'b1k2026':{'training':['a100'],
                    'inference':sorted((self.native_inference_devices or {'local':self.native_inference_manager}).keys())},
                'b1k':{'training':sorted((self.training_devices or {'a100':self.training_manager}).keys()),
                    'inference':sorted((self.inference_devices or {'a100':self.inference_manager}).keys())}}})
            return
        if route == '/api/task40-collisions':
            try:
                from workbench.artifacts.task40_collision_report import registered_view
                q = parse_qs(urlparse(self.path).query)
                def resolve_job(scope):
                    return episode_artifacts.resolve(scope, self.launch_manager.root,
                                                     self.launch_manager, self.benchmark_manager)
                self._json(registered_view(q.get("run", []), resolve_job,
                                           include_rows=q.get("rows") == ["1"]))
            except (ValueError, OSError, TypeError, KeyError, AttributeError) as error:
                self._json({"error": str(error)}, 400)
            return
        if route == '/api/task40-flow':
            try:
                from workbench.artifacts.episode_diagnostics import read_task40_batch, get_ordered_report
                query = {k:v[0] for k,v in parse_qs(urlparse(self.path).query).items()}
                scope=query.get('run','')
                if not scope.startswith('b1k2026/'):
                    raise ValueError('需要已登记的 B1K2026 评估')
                directory,rows=episode_artifacts.resolve(scope,self.launch_manager.root,
                    self.launch_manager,self.benchmark_manager)
                if query.get("ordered")=="1":
                    self._json(get_ordered_report(directory, rows))
                    return
                diagnosis=query.get('diagnosis')=='1'
                self._json(read_task40_batch(directory,rows,offset=int(query.get('offset','0')),
                    limit=int(query.get('limit', 1 if diagnosis else 20)),include_diagnosis=diagnosis))
            except (ValueError,OSError,TypeError,KeyError,AttributeError) as error:
                self._json({'error':str(error)},400)
            return
        if route in ('/api/episode-diagnostics', '/api/episode-diagnostics/image'):
            try:
                from workbench.artifacts import episode_diagnostics
                query = {k:v[0] for k,v in parse_qs(urlparse(self.path).query).items()}
                scope=query.get('run','')
                key=query.get('episode_key','')
                if not scope.startswith('b1k2026/') or not key.startswith('native:'):
                    raise ValueError('诊断读取需要真实 B1K2026 回合身份')
                directory,rows=episode_artifacts.resolve(scope,self.launch_manager.root,
                    self.launch_manager,self.benchmark_manager)
                matches=[row for row in rows if row.get('key')==key]
                if len(matches)!=1:
                    raise ValueError('找不到唯一的已结束回合')
                row=matches[0]
                if route.endswith('/image'):
                    body=episode_diagnostics.image(directory,row,query.get('frame',''))
                    self.send_response(200)
                    self.send_header('Content-Type','image/png')
                    self.send_header('X-Content-Type-Options','nosniff')
                    self.send_header('Cache-Control','private, no-cache')
                    self.send_header('Content-Length',str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    profile=query.get('profile','full')
                    if profile == 'grouped_offline':
                        self._json(episode_diagnostics.read_grouped_offline(
                            directory, row, job_id=scope.split('/', 1)[1]))
                    else:
                        self._json(episode_diagnostics.read(directory,row,profile=profile)
                                   if profile!='full' else episode_diagnostics.read(directory,row))
            except (ValueError,OSError,TypeError,KeyError,AttributeError) as error:
                self._json({'error':str(error)},400)
            return
        if route == '/api/training/auto-evaluation':
            self._json(self.auto_evaluation.snapshot() if self.auto_evaluation else {'available': False, 'plans': []})
            return
        if route == '/api/resources/control-scans':
            from workbench.resources.control_scans import scan_catalog
            try:
                query = parse_qs(urlparse(self.path).query)
                self._json(scan_catalog(PROJECT_ROOT,int(query.get('task',['40'])[0]),
                                        query.get('report',[None])[0]))
            except (ValueError,OSError,TypeError,KeyError) as error:
                self._json({'error':str(error)},400)
            return
        if route in ('/api/b1k2026/stages/options', '/api/b1k2026/stages/preview'):
            from benchmarks.b1k2026.stages.catalog import registry_options, sampling_preview
            try:
                query = parse_qs(urlparse(self.path).query)
                task = int(query.get('task', [''])[0])
                device = query.get('device', [''])[0]
                if route.endswith('/options'):
                    value = registry_options(PROJECT_ROOT, task, device)
                else:
                    value = sampling_preview(PROJECT_ROOT, task, device, query.get('stage', []),
                        query.get('sha', [''])[0], int(query.get('stride', ['1'])[0]))
                self._json(value)
            except (ValueError, OSError, TypeError, KeyError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route == '/api/launch/pipeline':
            benchmark = parse_qs(urlparse(self.path).query).get('benchmark', ['b1k'])[0]
            if self.evaluation_pipeline is None:
                self._json({'api_version': 1, 'available': False, 'error': '统一启动服务未初始化'}, 503)
                return
            self._json({'api_version': 1, 'available': True, 'management': {'delete': True},
                        'jobs': self.evaluation_pipeline.snapshot(benchmark),
                        'reaper_health': self.evaluation_pipeline.reaper_snapshot()})
            return
        if route in ('/api/vlm/service', '/api/vlm/service/logs'):
            try:
                self._json(vlm_service.service('logs' if route.endswith('/logs') else 'status'))
            except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
                self._json({'error': str(error)}, 503)
            return
        if route == display_archive.ROUTE:
            try:
                self._json(display_archive.DisplayArchive(PROJECT_ROOT).listing())
            except (OSError, ValueError) as error:
                self._json({'error': str(error)}, 503)
            return
        if urlparse(self.path).path == '/api/workbench/annotations':
            try:
                request = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                self._json(self._workbench_annotations(request))
            except (ValueError, OSError, TypeError, KeyError, AttributeError) as error:
                self._json({'error': str(error)}, 400)
            return
        if urlparse(self.path).path == '/api/episode-notes':
            try:
                query = {k:v[0] for k,v in parse_qs(urlparse(self.path).query).items()}
                query['episode_index']=int(query.get('episode_index',''))
                run,identity = self._episode_target(query)
                self._json(episode_notes.read(run,query['episode_index'],identity) or dict(episode_index=query['episode_index'],notes=''))
            except (ValueError, OSError, TypeError) as error:
                self._json({'error':str(error)},400)
            return
        route = urlparse(self.path).path
        if route == '/api/engineering-status':
            from workbench.api.engineering_status import snapshot
            section = parse_qs(urlparse(self.path).query).get('section', [None])[0]
            try:
                self._json(snapshot(PROJECT_ROOT, section))
            except ValueError:
                self._json({'error': '未知工程状态分类'}, 400)
            return
        if route == '/api/engineering-catalog':
            try:
                report_id = parse_qs(urlparse(self.path).query).get('report', [None])[0]
                self._json(engineering_catalog(PROJECT_ROOT, report_id))
            except (ValueError, OSError, TypeError, KeyError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route == '/api/research-line-memory':
            from sqlite3 import Error as DatabaseError
            from workbench.experiments.research_line_memory import catalog, read
            try:
                query = parse_qs(request_url.query, keep_blank_values=True, max_num_fields=3)
                if any(len(values) != 1 for values in query.values()):
                    raise ValueError('研究线请求包含重复参数')
                if set(query) <= {'line', 'limit'} and 'line' in query:
                    value = read(RESEARCH_GRAPH, query['line'][0], history_limit=int(query.get('limit', [5])[0]))
                elif set(query) <= {'scope', 'offset', 'limit'} and 'scope' in query:
                    value = catalog(RESEARCH_GRAPH, query['scope'][0], int(query.get('offset', [0])[0]),
                                    int(query.get('limit', [25])[0]))
                else:
                    raise ValueError('须提供准确的研究线标识，或按研究范围分页')
                self._json(value)
            except LookupError:
                self._json({'error': '未找到该研究线'}, 404)
            except (ValueError, OSError, TypeError, DatabaseError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route == '/api/research-graph/history':
            from workbench.experiments.research_graph_history import read_history
            try:
                query = parse_qs(request_url.query, keep_blank_values=True, max_num_fields=1)
                if set(query) != {'group'} or len(query['group']) != 1:
                    raise ValueError('须提供一个科研对照标识')
                plans = None
                if self.auto_evaluation is not None:
                    try:
                        plans = self.auto_evaluation.snapshot().get('plans')
                    except (OSError, ValueError, TypeError, AttributeError):
                        pass  # Unavailable queue is not proof of missing evidence.
                value = read_history(RESEARCH_GRAPH, query['group'][0], plans)
                if value is None:
                    self._json({'error': '未找到科研对照'}, 404)
                else:
                    self._json(value)
            except (ValueError, OSError, TypeError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route == '/api/research-graph':
            try:
                self._json(RESEARCH_GRAPH.read())
            except (ValueError, OSError, TypeError) as error:
                self._json({'error': str(error)}, 500)
            return
        if route == '/api/research-graph/submissions':
            from workbench.experiments.submission_view import submission_view
            from sqlite3 import Error as DatabaseError
            try:
                scope = parse_qs(urlparse(self.path).query).get('benchmark', ['all'])[0]
                self._json(submission_view(EVALUATION_ROOT.parent, scope, self.evaluation_pipeline))
            except (DatabaseError, OSError, ValueError, TypeError):
                self._json({'error': '暂时无法读取实验登记'}, 503)
            return
        if route == '/api/checkpoint-notes':
            try:
                self._json({'notes': CHECKPOINT_NOTES.read(), 'devices': self._checkpoint_note_devices()})
            except (ValueError, OSError) as error:
                self._json({'error': str(error)}, 500)
            return
        if route == '/checkpoint_notes.js':
            body = (UI_ROOT / 'checkpoint_notes.js').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'application/javascript; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
            return
        if route == '/api/workbench/paper-evidence-link':
            from workbench.experiment_paper_evidence import (
                InvalidEvaluationEvidenceQuery, experiment_paper_evidence,
            )
            manager = self.launch_manager
            try:
                try:
                    query = parse_qs(request_url.query, keep_blank_values=True, max_num_fields=4)
                except ValueError as error:
                    raise InvalidEvaluationEvidenceQuery("须使用准确的原生评估 ID") from error
                if set(query) != {'evaluation'} or len(query['evaluation']) != 1:
                    raise InvalidEvaluationEvidenceQuery("须使用准确的原生评估 ID")
                self._json(experiment_paper_evidence(PROJECT_ROOT, query['evaluation'][0], lambda job_id: (
                    manager.snapshot_for(job_id, kind='b1k2026_websocket', paper_evidence=True)
                    if manager is not None else None)))
            except InvalidEvaluationEvidenceQuery:
                self._json({'error': '论文证据查询参数无效'}, 400)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                self._json({'error': '评估或论文登记暂不可核对'}, 503)
            return
        if route == '/api/paper-traceability':
            from workbench.mcp.isolated_tests import read_receipt
            from workbench.paper_traceability import (
                InvalidReaderQuery, StaleEvidenceRevision, UnknownDraft, traceability,
            )
            query = parse_qs(urlparse(self.path).query, keep_blank_values=True)
            keys = {'draft': 'draft_id', 'revision': 'revision_id', 'view': 'view',
                    'paper': 'selected_paper', 'claim': 'selected_claim', 'paper_commit': 'evidence_commit',
                    'from': 'compare_from', 'to': 'compare_to', 'offset': 'compare_offset'}
            manager = self.launch_manager
            try:
                if any(len(query.get(key, [])) > 1 for key in keys):
                    raise InvalidReaderQuery("论文字段不能重复")
                options = {value: query[key][0] for key, value in keys.items() if key in query}
                self._json(traceability(PROJECT_ROOT, lambda job_id: (
                    manager.snapshot_for(job_id, kind='b1k2026_websocket', paper_evidence=True)
                    if manager is not None else None),
                    lambda receipt_id: read_receipt(PROJECT_ROOT, receipt_id), **options))
            except InvalidReaderQuery:
                self._json({'error': '论文读取参数无效'}, 400)
            except StaleEvidenceRevision:
                self._json({'error': '稿件版本已变更，请刷新后再查看证据。'}, 409)
            except UnknownDraft:
                self._json({'error': '找不到已登记的稿件、版本或证据'}, 404)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                self._json({'error': '论文登记清单暂不可用'}, 503)
            return
        if route == '/api/agent-experiments':
            query = parse_qs(urlparse(self.path).query)
            selected = query.get('experiment', [None])[0]
            try:
                if 'version_intro' in query:
                    name = query['version_intro'][0]
                    intro = version_introduction(self.agent_experiment_root, name)
                    self._json({'version': name, 'intro': intro})
                    return
                catalog = experiment_catalog(self.agent_experiment_root)
                names = list(catalog)
                if selected is None and query.get('view', [''])[0] == 'catalog':
                    self._json({'experiments': names})
                    return
                if selected is not None and selected not in catalog:
                    self._json({'error': '找不到该实验目录'}, 404)
                else:
                    default = next((key for key in reversed(names) if '/' not in key),
                                   names[-1] if names else None)
                    key = selected or default
                    detail = live = None
                    if key:
                        root, name = catalog[key]
                        detail = experiment_record(root, name)
                    if selected is None and detail:
                        siblings = {n: k for k, (r, n) in catalog.items() if r == root}
                        waiting_on = next((upstream for upstream, value in detail['gates'].items()
                                           if value != 'true' and upstream in siblings), None)
                        if waiting_on:
                            name = waiting_on
                            key = siblings[name]
                            detail = experiment_record(root, name)
                    if detail:
                        detail['id'] = key
                        live = self._agent_live_jobs(root / name)
                    self._json({'experiments': names,
                                'detail': detail,
                                'live': live})
            except (OSError, UnicodeError) as error:
                self.log_error('agent experiment records: %s', error)
                self._json({'error': '无法读取实验记录'}, 500)
            return
        if route in WORKBENCH_APP_FILES:
            body = PAGE.with_name(route[1:]).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", WORKBENCH_APP_FILES[route])
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
            return
        if route == '/api/launch/artifact':
            query = parse_qs(urlparse(self.path).query)
            run = query.get('run', [''])[0]
            path = query.get('path', [''])[0]
            outputs = []
            from groot_web_launch import V12_TRAINED_RUN, B1K2026_V0_TRAINED_RUN, B1K2026_V0_OFFICIAL_RUN
            if run.startswith(('Output/B1k2026/v0/v00/', 'Output/B1k2026/v0/v01/', 'Output/B1k2026/v0/v02/', 'Output/B1k2026/v0/v03/', 'Output/B1k2026/v0/v04/')):
                from groot_web_launch import v12_artifacts
                from benchmarks.b1k2026.artifact_paths import is_evaluation_directory
                from benchmarks.b1k2026.evaluation.workbench import native_video_path
                artifact_root = (self.launch_manager.root / 'Output/B1k2026/v0' / run.split('/')[3]).resolve()
                output = (self.launch_manager.root / run).resolve()
                relative = output.relative_to(artifact_root).as_posix() if output.is_relative_to(artifact_root) else ''
                valid_layout = is_evaluation_directory(relative, allow_legacy=True)
                try:
                    marker = json.loads((output / 'job.json').read_text())
                except (OSError, ValueError):
                    marker = {}
                if valid_layout and marker.get('kind') == 'b1k2026_websocket':
                    if path.endswith('.mp4'):
                        video = native_video_path(output, path)
                        if video is None:
                            self.send_error(404)
                        else:
                            self._serve_video(video)
                        return
                    if path in {item['path'] for item in v12_artifacts(output, artifact_reference=run)}:
                        outputs.append(output)
            elif run.startswith('evaluation/'):
                from groot_web_launch import v12_artifacts
                evaluation_root = self.launch_manager.evaluation.resolve()
                output = (self.launch_manager.root / run).resolve()
                if (
                    output.is_relative_to(evaluation_root)
                    and path in {
                        item['path']
                        for item in v12_artifacts(
                            output, artifact_reference=run
                        )
                    }
                ):
                    outputs.append(output)
            elif re.fullmatch(B1K2026_V0_TRAINED_RUN, run) or re.fullmatch(B1K2026_V0_OFFICIAL_RUN, run):
                from groot_web_launch import v12_artifacts
                group = 'self_trained' if run.startswith('v0_0__') else 'official'
                root = (self.launch_manager.evaluation / 'b1k2026' / v12_contracts.B1K2026_VERSION / group).resolve()
                output = (root / run).resolve()
                if output.parent == root and path in {item['path'] for item in v12_artifacts(output)}:
                    outputs.append(output)
            elif (re.fullmatch(r'public_test_instance_\d{2}(?:_attempt_\d{2})?', run)
                    or re.fullmatch(V12_TRAINED_RUN, run)):
                from groot_web_launch import v12_artifacts
                group = 'self_trained' if run.startswith('v1_2__') else 'official'
                root = (self.launch_manager.evaluation / 'V_1_2' / group).resolve()
                output = (root / run).resolve()
                if output.parent == root and path in {item['path'] for item in v12_artifacts(output)}:
                    outputs.append(output)
            elif re.fullmatch(r'[a-f0-9]{12}', run):
                for group in (TASK40_DEFAULT_EXPERIMENT, TASK40_NEXT_EXPERIMENT):
                    root = self.launch_manager.task40_root(group).resolve() / 'runs'
                    output = (root / run).resolve()
                    if output.parent == root and path in {item['path'] for item in task40_artifacts(output)}:
                        outputs.append(output)
            else:
                self.send_error(404)
                return
            if len(outputs) != 1:
                self.send_error(404)
                return
            artifact = outputs[0] / path
            if artifact.suffix == '.mp4':
                self._serve_video(artifact)
            else:
                data = artifact.read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8' if artifact.suffix == '.json'
                                 else 'text/plain; charset=utf-8')
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(data)
            return
        if route == '/api/human-review/stages':
            query = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            try:
                task_id = int(query.get('task_id', ''))
                self._json({'task_id': task_id, 'stages': human_review.stage_options(human_review.task_key(task_id,query.get('task_scope')))})
            except (ValueError, OSError, TypeError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route in ('/api/human-review', '/api/workbench/episode-annotations'):
            query = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            try:
                combined = route.endswith('/episode-annotations')
                if combined and ('episode_index' in query or not query.get('run','').startswith(('b1k2026/','libero/'))):
                    raise ValueError('需要已登记的评估身份')
                if 'episode_index' not in query and query.get('run','').startswith(('b1k2026/','libero/')):
                    manager=self.launch_manager if query['run'].startswith('b1k2026/') else self.benchmark_manager
                    run,rows=episode_artifacts.resolve(query['run'],manager.root,self.launch_manager,self.benchmark_manager)
                    summaries={}
                    stage_options={}
                    for row in rows:
                        identity=episode_artifacts.target(rows,row['episode_index'],row['key'])
                        review=human_review.read(run,identity)
                        note=episode_notes.read(run,row['episode_index'],identity)
                        options=[]
                        if review:
                            task=human_review.task_key(row['task_id'],row.get('task_scope'))
                            if task not in stage_options:
                                stage_options[task]=human_review.stage_options(task)
                            options=stage_options[task]
                        summaries[row['key']]=dict(review=review,notes=note,
                            reviewed=human_review.is_annotated(review),
                            needs_update=human_review.needs_update(review,options) if review else False)
                    result={'episodes':summaries}
                    if combined:
                        benchmark,_,job_id=query['run'].partition('/')
                        keys={row['key'].removeprefix('native:') if benchmark=='b1k2026' else row['key'] for row in rows}
                        result['annotations']=WORKBENCH_ANNOTATIONS.read(benchmark,job_id,keys)
                    self._json(result);return
                try:
                    episode_index = int(query.get('episode_index', ''))
                except ValueError as error:
                    raise ValueError('回合编号无效') from error
                run,identity = self._episode_target(dict(query,episode_index=episode_index))
                if identity.get('task_id') is None:
                    result = json.loads((run / 'results.json').read_text(encoding='utf-8'))
                    identity['task_id'] = result.get('task_id', result.get('configuration', {}).get('task_id'))
                review = human_review.read(run, identity)
                options = human_review.stage_options(human_review.task_key(identity.get('task_id'),identity.get('task_scope')))
                if review:
                    stage = next((item for item in options if item['id'] == review.get('reached_stage')), None)
                    cause = next((item for item in (stage or {}).get('causes', [])
                                  if item['id'] == review.get('root_cause')), None)
                    review['root_cause_label'] = review.get('root_cause_label') or (cause or {}).get('label')
                self._json({'review': review})
            except (ValueError, OSError, TypeError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route in ('/api/vlm/stages', '/api/vlm/stages/export', '/api/vlm/stages/compare'):
            query = {k:v[0] for k,v in parse_qs(urlparse(self.path).query).items()}
            try:
                run = self._preview_run(query.get('run', ''))
                if run is None:
                    raise ValueError('找不到该运行目录')
                report = task_stage_diagnostics.analyze_run(run)
                report['recommendations'] = task_stage_diagnostics.recommendations(report)
                if route.endswith('/compare'):
                    other = self._preview_run(query.get('other', ''))
                    if other is None:
                        raise ValueError('找不到对比运行目录')
                    self._json(task_stage_diagnostics.compare(report, task_stage_diagnostics.analyze_run(other)))
                elif route.endswith('/export'):
                    format = query.get('format', 'json')
                    body = task_stage_diagnostics.export(report, format).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', {'json':'application/json','csv':'text/csv','md':'text/markdown'}[format]+'; charset=utf-8')
                    self.send_header('Content-Disposition', f'attachment; filename="task40_stages.{format}"')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self._json(report)
            except (ValueError, OSError, TypeError) as error:
                self._json({'error':str(error)}, 400)
            return
        if route == '/task40_diagnostics.js':
            body = (UI_ROOT / 'task40_diagnostics.js').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'application/javascript; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
            return
        ai_assets = {
            '/file-management': ('file_management.html', 'text/html'),
            '/file_management.js': ('file_management.js', 'application/javascript'),
            '/workbench_adapters.js': ('workbench_adapters.js', 'application/javascript'),
            '/stage_selector.js': ('stage_selector.js', 'application/javascript'),
            '/stage_selector.css': ('stage_selector.css', 'text/css'),
            '/stage_scope.js': ('stage_scope.js', 'application/javascript'),
            '/n17_training.js': ('n17_training.js', 'application/javascript'),
            '/workbench': ('unified_workbench.html', 'text/html'),
            '/workbench/': ('unified_workbench.html', 'text/html'),
            '/unified_workbench.js': ('unified_workbench.js', 'application/javascript'),
            '/workbench_experiment_hierarchy.js': ('workbench_experiment_hierarchy.js', 'application/javascript'),
            '/workbench_experiment_submissions.js': ('workbench_experiment_submissions.js', 'application/javascript'),
            '/workbench_paper_evidence.js': ('workbench_paper_evidence.js', 'application/javascript'),
            '/workbench_paper_evidence.css': ('workbench_paper_evidence.css', 'text/css'),
            '/research_graph.js': ('research_graph.js', 'application/javascript'),
            '/research_line_memory.js': ('research_line_memory.js', 'application/javascript'),
            '/research_graph_history.js': ('research_graph_history.js', 'application/javascript'),
            '/research_graph.css': ('research_graph.css', 'text/css'),
            '/unified_workbench.css': ('unified_workbench.css', 'text/css'),
            '/workbench_embed.css': ('workbench_embed.css', 'text/css'),
            '/agent_experiments.js': ('agent_experiments.js', 'application/javascript'),
            '/paper': ('paper_reader.html', 'text/html'),
            '/paper/': ('paper_reader.html', 'text/html'),
            '/paper_daily_roadmap.mjs': ('paper_daily_roadmap.mjs', 'application/javascript'),
            '/paper_plan_review.js': ('paper_plan_review.js', 'application/javascript'),
            '/paper_plan_review.css': ('paper_plan_review.css', 'text/css'),
            '/paper_workspace.js': ('paper_workspace.js', 'application/javascript'),
            '/paper_authoring.js': ('paper_authoring.js', 'application/javascript'),
            '/paper_authoring.css': ('paper_authoring.css', 'text/css'),
            '/paper_author_backup.js': ('paper_author_backup.js', 'application/javascript'),
            '/paper_reader.js': ('paper_reader.js', 'application/javascript'),
            '/paper_reader.css': ('paper_reader.css', 'text/css'),
            '/paper_review_notes.js': ('paper_review_notes.js', 'application/javascript'),
            '/paper_review_notes.css': ('paper_review_notes.css', 'text/css'),
            '/paper_review_handoff.js': ('paper_review_handoff.js', 'application/javascript'),
            '/paper_review_candidate.js': ('paper_review_candidate.js', 'application/javascript'),
            '/paper_review_candidate.css': ('paper_review_candidate.css', 'text/css'),
            '/paper_math.js': ('paper_math.js', 'application/javascript'),
            '/paper_katex_v0191.js': ('paper_katex_v0191.js', 'application/javascript'),
            '/paper_manuscript.js': ('paper_manuscript.js', 'application/javascript'),
            '/paper_manuscript.css': ('paper_manuscript.css', 'text/css'),
            '/ai/preview': ('ai_workbench.html', 'text/html'),
            '/ai/preview/': ('ai_workbench.html', 'text/html'),
            '/ai_workbench.html': ('ai_workbench.html', 'text/html'),
            '/ai_workbench.css': ('ai_workbench.css', 'text/css'),
            '/ai_workbench.js': ('ai_workbench.js', 'application/javascript'),
            '/ai/architecture': ('ai_architecture.html', 'text/html'),
            '/ai/architecture/': ('ai_architecture.html', 'text/html'),
            '/ai_architecture.html': ('ai_architecture.html', 'text/html'),
            '/ai_architecture.css': ('ai_architecture.css', 'text/css'),
            '/ai_architecture.js': ('ai_architecture.js', 'application/javascript'),
        }
        if route in ai_assets:
            name, content_type = ai_assets[route]
            body = (UI_ROOT / name).read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', content_type + '; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
            return
        if route == '/resource_downloads.js':
            body = (UI_ROOT / 'resource_downloads.js').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type','application/javascript; charset=utf-8')
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(body)
            return
        if route in ('/api/resources/downloads', '/api/resources/transfers'):
            query = {k:v[0] for k,v in parse_qs(urlparse(self.path).query).items()}
            try:
                action = query.get('action','options')
                if action not in ('options','status'):
                    raise ValueError('GET 仅支持查询')
                service = self._transfers() if route.endswith('/transfers') else self._downloads()
                self._json(service.request(action,query.get('recipe_id')))
            except (ValueError,OSError,subprocess.SubprocessError,KeyError) as error:
                self._json({'error':str(error)},400)
            return
        if route == '/registry_storage.js':
            body = (UI_ROOT / 'registry_storage.js').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'application/javascript; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
            return
        if route == '/api/registry/storage':
            query = {k:v[0] for k,v in parse_qs(urlparse(self.path).query).items()}
            try:
                action = query.get('action','browse')
                if action == 'hosts':
                    self._json({'hosts':self._storage().hosts()})
                elif action in ('browse','disks','size','stat'):
                    self._json(self._storage().request(query.pop('host','4090'), query))
                else:
                    raise ValueError('未知的资源查询')
            except (ValueError, OSError, subprocess.SubprocessError) as error:
                self._json({'error':str(error)}, 400)
            return
        if route == '/api/resources/cleanup':
            query = {k:v[0] for k,v in parse_qs(urlparse(self.path).query).items()}
            try:
                action = query.get('action')
                service = CleanupService(PROJECT_ROOT)
                if action == 'preview':
                    self._json(service.preview())
                elif action == 'status' and re.fullmatch(r'[a-f0-9]{32}', query.get('job_id', '')):
                    self._json(service.summary(service.status(query['job_id'])))
                else:
                    raise ValueError('仅支持 preview 或 status')
            except (ValueError, OSError, subprocess.SubprocessError, KeyError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route == "/api/registry/annotations":
            try:
                self._json(json.loads(REGISTRY_ANNOTATIONS.read_text()))
            except (OSError, ValueError):
                self._json({})
            return
        if route in ("/registry", "/api/registry"):
            if route == "/registry":
                try:
                    body = (UI_ROOT / "registry_view.html").read_bytes()
                except OSError as error:
                    self.send_error(500, f"Cannot read registry page: {error}")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            query = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            try:
                self._json(self._registry_data(force=query.get("force") == "1"))
            except Exception as error:
                self._json({"error": str(error)}, 500)
            return
        if route in ("/api/vlm/health", "/api/vlm/cached", "/api/vlm/batch"):
            query = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            try:
                if route.endswith("health"):
                    value = vlm_diagnosis.health(
                        query.get("endpoint") or vlm_diagnosis.DEFAULT_ENDPOINT)
                elif route.endswith("batch"):
                    run = self._preview_run(query.get("run", ""))
                    if run is None:
                        raise ValueError("找不到该运行目录")
                    value = vlm_diagnosis.batch_state(run)
                else:
                    run = self._preview_run(query.get("run", ""))
                    if run is None:
                        raise ValueError("找不到该运行目录")
                    video = video_files(run).get(query.get("path", ""))
                    if video is None or not video.is_file():
                        raise ValueError("找不到该回合录像")
                    value = {"diagnosis": vlm_diagnosis.cached(run, video)}
                self._json(value)
            except (ValueError, OSError) as error:
                self._json({"error": str(error)}, 400)
            return
        if route == '/api/benchmarks/video':
            try:
                query={k:v[0] for k,v in parse_qs(urlparse(self.path).query).items()}
                if self.benchmark_manager is None: raise ValueError('Benchmark 工作台未初始化')
                self._serve_video(self.benchmark_manager.video_path(query))
            except (ValueError,OSError) as error:
                self._json({'error':str(error)},404)
            return
        if route == '/benchmarks.js':
            code = (UI_ROOT / 'benchmark_results_shared.js').read_bytes()
            code += (UI_ROOT / 'benchmark_workbench.js').read_bytes()
            code += b'\n'+(UI_ROOT / 'libero_workflow.js').read_bytes()
            template = (UI_ROOT / 'benchmark_workbench.html').read_text()
            body = ('window.__benchmarkHTML = '+json.dumps(template)+';\n').encode()+code
            self.send_response(200)
            self.send_header('Content-Type', 'application/javascript; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
            return
        if route == '/api/benchmarks/image':
            try:
                if self.benchmark_manager is None:
                    raise ValueError('Benchmark 工作台未初始化')
                query = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                body = self.benchmark_manager.image_path(query).read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', 'image/png')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (ValueError, OSError) as error:
                self._json({'error': str(error)}, 404)
            return
        if route in ('/api/benchmarks/options', '/api/benchmarks/jobs', '/api/benchmarks/detail'):
            if self.benchmark_manager is None:
                self._json({'error': 'Benchmark 工作台未初始化'}, 503)
                return
            try:
                query = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                value = (self.benchmark_manager.options() if route.endswith('/options') else
                         self.benchmark_manager.snapshot() if route.endswith('/jobs') else
                         self.benchmark_manager.detail(query))
                self._json(value)
            except (ValueError, OSError, subprocess.SubprocessError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route in ('/training.js', '/training.html'):
            template = render_training_page(ui_root=TRAIN_UI)
            body = template.encode()
            if route.endswith('.js'):
                # Keep a tab's training markup and handlers from the same load.
                prefix = 'window.__grootTrainingPageHTML = ' + json.dumps(template) + ';\n'
                body = prefix.encode() + (TRAIN_UI / 'dashboard_shared.js').read_bytes() + (TRAIN_UI / 'dashboard.js').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'application/javascript; charset=utf-8' if route.endswith('.js') else 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
            return
        if route.startswith('/api/training/'):
            if self.training_manager is None:
                self._json({'error': '训练工作台未初始化'}, 503)
                return
            try:
                action = route.rsplit('/', 1)[-1]
                query = {k: v[0] for k,v in parse_qs(urlparse(self.path).query).items()}
                device, benchmark = query.pop('device','a100'), query.pop('benchmark',None)
                method_family, run = query.pop('method_family', None), query.get('run') or query.get('run_id')
                manager=self._training_for(device, benchmark, method_family, run)
                if action == 'options':
                    value = manager.options()
                    if benchmark == 'b1k2026' and device == 'a100' and method_family != 'ACT':
                        act_options, act_diagnostic = self._optional_act_read('training', 'options')
                        value = dict(value)
                        value['optional_backends'] = {
                            **(value.get('optional_backends') or {}),
                            'ACT': act_diagnostic,
                        }
                        if not isinstance(act_options, dict):
                            self._json(value)
                            return
                        value = dict(value)
                        value['model_versions'] = {
                            **(value.get('model_versions') or {}),
                            **{key: dict(item, backend='act')
                               for key, item in (act_options.get('model_versions') or {}).items()},
                        }
                        value['registered_model_versions'] = {
                            **(value.get('registered_model_versions') or {}),
                            **{key: dict(item, backend='act')
                               for key, item in (act_options.get('registered_model_versions') or {}).items()},
                        }
                        value['datasets'] = [
                            *(value.get('datasets') or []),
                            *[dict(item, backend='act') for item in (act_options.get('datasets') or [])],
                        ]
                        value['checkpoints'] = [
                            *(value.get('checkpoints') or []),
                            *[dict(item, backend='act') for item in (act_options.get('checkpoints') or [])],
                        ]
                        value['gpus'] = act_options.get('gpus') or value.get('gpus') or []
                        value['act'] = {**act_options, 'diagnostic': act_diagnostic,
                                        'agent_plan': self._act_plan_options()}
                    elif method_family == 'ACT':
                        value = {**value, 'agent_plan': self._act_plan_options()}
                elif action == 'jobs':
                    value = manager.snapshot()
                    if benchmark == 'b1k2026' and device == 'a100' and method_family != 'ACT':
                        act_value, act_diagnostic = self._optional_act_read('training', 'snapshot')
                        act_jobs = (
                            act_value.get('jobs', [])
                            if isinstance(act_value, dict) else []
                        )
                        existing = value.get('jobs', []) if isinstance(value, dict) else value
                        value = {
                            **(value if isinstance(value, dict) else {}),
                            'jobs': [*existing, *act_jobs],
                            'optional_backends': {
                                **((value.get('optional_backends') or {}) if isinstance(value, dict) else {}),
                                'ACT': act_diagnostic,
                            },
                        }
                elif action == 'detail': value = manager.detail(query)
                elif action == 'evidence':
                    name,body=manager.evidence(query)
                    self.send_response(200)
                    self.send_header('Content-Type','application/zip')
                    self.send_header('Content-Disposition',f'attachment; filename="{name}"')
                    self.send_header('Content-Length',str(len(body)))
                    self.send_header('Cache-Control','no-store')
                    self.end_headers()
                    self.wfile.write(body)
                    return
                elif action == 'sync': value = manager.sync_state()
                else:
                    self.send_error(404)
                    return
                if action in ('jobs', 'detail'):
                    try:
                        value = training_notes_view(value, RESEARCH_GRAPH.read(), device, benchmark)
                    except (ValueError, OSError, TypeError):
                        # Annotation failure must never hide live training jobs.
                        pass
                self._json(value)
            except (ValueError, OSError, subprocess.SubprocessError) as error:
                self._json({'error': str(error)}, 400)
            return
        if route in ("/api/launch/options", "/api/launch/jobs", "/api/inference/options", "/api/inference/jobs"):
            inference = route.startswith('/api/inference/')
            manager = self.inference_manager if inference else self.launch_manager
            if manager is None:
                self._json({"error": "启动服务未初始化"}, 503)
            else:
                try:
                    query=parse_qs(urlparse(self.path).query)
                    benchmark = query.get('benchmark', [''])[0]
                    if (not inference and route.endswith('/jobs')
                            and benchmark == 'b1k2026'):
                        rows=[]
                        errors={}
                        job_id=query.get('job_id',[None])[0]
                        if job_id is not None and not re.fullmatch(r'[a-zA-Z0-9_-]{1,128}',job_id):
                            raise ValueError('评估作业身份无效')
                        for key, evaluation_manager in (
                            ('local', self.launch_manager),
                            ('a6000', self.a6000_evaluation),
                        ):
                            if evaluation_manager is None:
                                continue
                            try:
                                if job_id is not None and hasattr(evaluation_manager, 'snapshot_for'):
                                    opts = {'catalog': True} if key == 'local' and query.get('view') == ['catalog'] else {}
                                    entry = evaluation_manager.snapshot_for(job_id, kind='b1k2026_websocket', **opts)
                                    snapshot = [entry] if entry is not None else []
                                    if key == 'local' and snapshot:
                                        from workbench.experiments.evaluation_ledger import describe_registered
                                        snapshot = [describe_registered(entry, evaluation_manager.root/'outputs/evaluation_display_ledger.json')]
                                else:
                                    snapshot = (
                                    evaluation_manager.snapshot_native(catalog=True)
                                    if hasattr(evaluation_manager, 'snapshot_native') and query.get('view', [''])[0] == 'catalog'
                                    else evaluation_manager.snapshot_native()
                                    if hasattr(evaluation_manager, 'snapshot_native')
                                    else evaluation_manager.snapshot()
                                )
                                rows.extend(
                                    dict(job, device=job.get('device') or key, registry_source=key)
                                    for job in snapshot
                                    if job.get('kind') == 'b1k2026_websocket'
                                    and (job_id is None or job.get('id') == job_id)
                                )
                            except (ValueError, OSError, subprocess.SubprocessError) as error:
                                errors[key]=str(error)
                        from workbench.experiments.evaluation_ledger import (
                            coverage, historical_reference, merge_registered_sources)
                        rows = merge_registered_sources(rows)
                        result={'device_errors':errors}
                        try:
                            result['jobs'] = display_archive.DisplayArchive(PROJECT_ROOT).project(rows)
                        except (OSError, ValueError) as error:
                            # This optional overlay is not a device or a coverage input.
                            result['display_archive_error'] = str(error)
                            result['jobs'] = [dict(row, display_archived=False, display_archive_reason=None) for row in rows]
                        if job_id is None and query.get('coverage', ['1'])[0] != '0':
                            plans=self.auto_evaluation.snapshot().get('plans',[]) if self.auto_evaluation else []
                            result['evaluation_coverage']=coverage(rows,plans,inventory_complete=not errors)
                        elif job_id is not None and not rows and not errors and self.auto_evaluation:
                            reference=historical_reference(self.auto_evaluation.snapshot().get('plans',[]),job_id)
                            if reference is not None:
                                result['historical_reference']=reference
                        self._json(result)
                        return
                    if inference:
                        device=query.get('device',['a100'])[0]
                        method_family=query.get('method_family',[None])[0]
                        manager=self._inference_for(device, benchmark or None, method_family)
                    if not inference and route.endswith('/options'):
                        manager=self._evaluation_for(
                            query.get('device',['local'])[0],
                            benchmark=benchmark or None,
                        )
                    if not inference and route.endswith('/jobs') and benchmark == 'b1k2026' and hasattr(manager, 'snapshot_native'):
                        catalog = parse_qs(urlparse(self.path).query).get('view', [''])[0] == 'catalog'
                        value = manager.snapshot_native(catalog=True) if catalog else manager.snapshot_native()
                    elif not inference and route.endswith('/jobs') and benchmark == 'b1k' and hasattr(manager, 'snapshot_legacy'):
                        value = manager.snapshot_legacy()
                    else:
                        value = manager.options() if route.endswith('/options') else manager.snapshot()
                        if (inference and method_family != 'ACT' and benchmark == 'b1k2026'
                                and device == 'a100' and self.act_inference is not None):
                            act_action = 'options' if route.endswith('/options') else 'snapshot'
                            act_value, act_diagnostic = self._optional_act_read('inference', act_action)
                            if route.endswith('/options'):
                                value = dict(value)
                                value['optional_backends'] = {
                                    **(value.get('optional_backends') or {}),
                                    'ACT': act_diagnostic,
                                }
                                if isinstance(act_value, dict):
                                    value['checkpoints'] = [
                                        *(value.get('checkpoints') or []),
                                        *[dict(row, backend='act') for row in act_value.get('checkpoints', [])],
                                    ]
                                    value['gpus'] = act_value.get('gpus') or value.get('gpus') or []
                                    value['act'] = {**act_value, 'diagnostic': act_diagnostic}
                            else:
                                act_jobs = (
                                    act_value.get('jobs', [])
                                    if isinstance(act_value, dict) else []
                                )
                                value = {
                                    **(value if isinstance(value, dict) else {}),
                                    'jobs': [
                                        *(value.get('jobs', []) if isinstance(value, dict) else value),
                                        *act_jobs,
                                    ],
                                    'optional_backends': {
                                        **((value.get('optional_backends') or {}) if isinstance(value, dict) else {}),
                                        'ACT': act_diagnostic,
                                    },
                                }
                    if inference and isinstance(value, list):
                        value = {'jobs': value}
                    if inference and benchmark == 'b1k2026' and isinstance(value, dict):
                        rows = value.get('jobs')
                        if isinstance(rows, list):
                            value = dict(value, jobs=[
                                _rewrite_migrated_paths(row)
                                if isinstance(row, dict) and row.get('state') in
                                ('stopped', 'complete', 'failed', 'exited') else row
                                for row in rows])
                    if not inference and route.endswith('/jobs'):
                        value=[dict(job,device=job.get('device') or 'local') for job in value]
                        if benchmark == 'b1k2026':
                            native_rows=[job for job in value if job.get('kind') == 'b1k2026_websocket']
                            from workbench.experiments.evaluation_ledger import coverage
                            plans=self.auto_evaluation.snapshot().get('plans',[]) if self.auto_evaluation else []
                            self._json({'jobs': native_rows,'evaluation_coverage':coverage(native_rows,plans),
                                        'device_errors': {}})
                            return
                        errors={}
                        for key,remote in (self.evaluation_devices or {}).items():
                            try:
                                value.extend(dict(job,device=job.get('device') or key) for job in remote.snapshot())
                                if remote.error: errors[key]=remote.error
                            except (ValueError,OSError,subprocess.SubprocessError) as error: errors[key]=str(error)
                        if benchmark == 'b1k':
                            value = [job for job in value if job.get('kind') != 'b1k2026_websocket']
                        self._json({'jobs':value,'device_errors':errors})
                        return
                    if not inference and route.endswith('/options') and manager is self.launch_manager:
                        from workbench.devices.status import collect_snapshot
                        value['gpus']=collect_snapshot().get('gpus',[])
                        value['ready']=True
                    if not inference and route.endswith('/options'):
                        benchmark = query.get('benchmark', [''])[0]
                        if benchmark == 'b1k2026':
                            native = {k: v for k, v in value.get('model_versions', {}).items()
                                      if v.get('benchmark') == 'b1k2026'}
                            model = native.get('V_0_0', native.get('V_1_2', {}))
                            value = dict(value, benchmark=benchmark, versions={}, model_versions=native,
                                         tasks=model.get('task_catalog', []))
                        elif benchmark == 'b1k':
                            value = dict(value, benchmark=benchmark, model_versions={
                                k: v for k, v in value.get('model_versions', {}).items()
                                if v.get('benchmark') != 'b1k2026'})
                    self._json(value if inference or route.endswith('/options') else {"jobs": value})
                except (ValueError, OSError, subprocess.SubprocessError) as error:
                    self._json({"error": str(error)}, 400)
            return
        if route == "/api/results":
            query = parse_qs(urlparse(self.path).query)
            view = query.get('view', [''])[0]
            if view == 'detail':
                folders = query.get('folder', [])
                try:
                    if len(folders) != 1:
                        raise ValueError('需要唯一的评估目录')
                    run = load_run(self.root, folders[0])
                except ValueError as error:
                    self._json({'error': str(error)}, 400)
                    return
                if run is None:
                    self._json({'error': '原始评估结果不可读'}, 404)
                else:
                    self._json({'run': run})
                return
            body = json.dumps({"updated_at": time.strftime("%H:%M:%S"), "runs": load_runs(self.root, summary=view == 'summary')}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
        elif route == "/api/services":
            value = self.service_monitor.snapshot() if self.service_monitor else {
                "local": {"ok": None}, "remote": {"ok": None}}
            body = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
        elif route == "/api/preview":
            query = parse_qs(urlparse(self.path).query)
            run = self._preview_run(query.get("run", [""])[0])
            if run is None:
                self.send_error(404, "Run not found")
                return
            body = json.dumps(read_preview(run), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
        elif route == "/video":
            self._serve_video()
            return
        elif route in ("/", "/index.html", "/ai", "/ai/"):
            try:
                body = PAGE.read_bytes()
            except OSError as error:
                self.send_error(500, f"Cannot read viewer page: {error}")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
        elif route == '/task40':
            try:
                body = (UI_ROOT / 'task40_annotate.html').read_bytes()
            except OSError as error:
                self.send_error(500, f"Cannot read annotation page: {error}")
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
            return
        if route == '/api/task40/annotations':
            try:
                data = json.loads(TASK40_ANNOTATIONS_FILE.read_text()) if TASK40_ANNOTATIONS_FILE.is_file() else {}
            except (OSError, ValueError):
                data = {}
            self._json(data)
            return
        if route == '/api/task40/video':
            query = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            case = query.get('case', '')
            if not re.fullmatch(r'C\d{2}', case):
                self.send_error(400, 'invalid case')
                return
            vp = TASK40_VIDEOS / f'sequence_{case}.mp4'
            if not vp.is_file():
                self.send_error(404, 'video not found')
                return
            self._serve_video(vp)
            return
        elif route not in ('/api/results', '/api/services', '/api/preview', '/', '/index.html', '/ai', '/ai/'):
            self.send_error(404)
            return
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format, *_args):
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="查看 evaluation 下的 GR00T 评估结果")
    parser.add_argument("--root", type=Path, default=EVALUATION_ROOT, help="结果根目录")
    parser.add_argument("--once", action="store_true", help="只输出终端汇总")
    parser.add_argument("--host", default="127.0.0.1", help="本地监听地址")
    parser.add_argument("--port", type=int, default=8765, help="本地网页端口")
    parser.add_argument("--no-browser", action="store_true", help="只启动服务，不自动打开浏览器")
    parser.add_argument("--policy-monitor-host", default="172.28.62.17", help="通过现有SSH检查推理服务的A100主机")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if args.once:
        return print_report(root)
    if not PAGE.is_file():
        parser.error(f"viewer page not found: {PAGE}")
    Handler.root = root
    from workbench.jobs.registered_benchmarks import RegisteredBenchmarkManager
    Handler.benchmark_manager = RegisteredBenchmarkManager(EVALUATION_ROOT.parent)
    class LocalLaunchManager(LocalFullThreeEvaluationMixin, LaunchManager):
        pass

    Handler.launch_manager = LocalLaunchManager(EVALUATION_ROOT.parent)
    evaluation_record=EVALUATION_ROOT.parent/'outputs/shared/web_launch/evaluation_jobs.json'
    Handler.evaluation_record = evaluation_record
    restore_evaluation_jobs(Handler.launch_manager,
                            json.loads(evaluation_record.read_text()) if evaluation_record.exists() else [])
    Handler.inference_manager = InferenceManager(EVALUATION_ROOT.parent, args.policy_monitor_host)
    Handler.launch_manager.policy_resolver = Handler.inference_manager.resolve
    inference_record=EVALUATION_ROOT.parent/'outputs/shared/web_launch/inference_jobs.json'
    if inference_record.exists():
        saved=json.loads(inference_record.read_text())
        if saved.get('host')==args.policy_monitor_host:
            Handler.inference_manager.jobs=saved.get('jobs',[])
    Handler.training_manager = TrainingManager(EVALUATION_ROOT.parent, args.policy_monitor_host)
    try:
        devices = load_workbench_devices(EVALUATION_ROOT.parent)
    except (OSError, ValueError) as error:
        parser.error(f"设备配置无效: {error}")
    Handler.training_devices={'a100':Handler.training_manager}
    from benchmarks.b1k2026.training.workbench import V12TrainingManager
    Handler.training_devices['local'] = V12TrainingManager(EVALUATION_ROOT.parent)
    if devices.get('a100',{}).get('b1k2026'):
        from benchmarks.b1k2026.training.remote_workbench import V12RemoteTrainingManager
        Handler.b1k2026_training = V12RemoteTrainingManager(EVALUATION_ROOT.parent,devices['a100'])
    if devices.get('a100') and Handler.b1k2026_training is not None:
        try:
            from benchmarks.b1k2026.act.remote_workbench import RemoteACTTrainingManager
            from benchmarks.b1k2026.act.remote_inference import RemoteACTInferenceManager
            Handler.act_training = RemoteACTTrainingManager(
                EVALUATION_ROOT.parent,
                devices['a100'],
                source_manager=Handler.b1k2026_training,
            )
            Handler.act_inference = RemoteACTInferenceManager(Handler.act_training)
        except Exception as error:
            Handler.act_training = None
            Handler.act_inference = None
            Handler.act_initialization_error = (
                f"ACT 可选后端初始化失败: {type(error).__name__}: {error}"
            )
    for key,device in devices.items():
        if key != 'a100':
            Handler.training_devices[key]=TrainingManager(EVALUATION_ROOT.parent,device['host'],key,device)
    from groot_device_eval import DeviceEvaluationManager
    Handler.evaluation_devices={key:DeviceEvaluationManager(EVALUATION_ROOT.parent,key,device,Handler.training_devices[key])
        for key,device in devices.items() if device.get('evaluation')}
    Handler.inference_devices={'a100':Handler.inference_manager}
    Handler.inference_devices.update({key:InferenceManager(EVALUATION_ROOT.parent,device['host'],device)
        for key,device in devices.items() if device.get('evaluation')})
    from native_inference_launch import NativeInferenceManager
    Handler.native_inference_manager = NativeInferenceManager(Handler.launch_manager)
    Handler.native_inference_devices = {'local': Handler.native_inference_manager}
    if getattr(Handler, 'b1k2026_training', None):
        from benchmarks.b1k2026.inference.remote_workbench import RemoteNativeInferenceManager
        Handler.native_inference_devices['a100'] = RemoteNativeInferenceManager(
            Handler.launch_manager, Handler.b1k2026_training)
    def resolve_policy(host,port):
        for manager in Handler.native_inference_devices.values():
            if host == manager.bind_host:
                try:
                    value = manager.resolve(host, port)
                    if value:
                        return value
                except ValueError:
                    # A100 also hosts historical 2025 services; resolve by port.
                    if host == '127.0.0.1':
                        raise
        if Handler.act_inference is not None and host == Handler.act_inference.bind_host:
            # GR00T and ACT share the A100 host. Native identity wins for its
            # exact port; an unresolved port may then be identified as ACT.
            # ACT failures stay visible instead of being converted to a miss.
            value = Handler.act_inference.resolve(host, port)
            if value:
                return value
        if host == Handler.native_inference_manager.bind_host:
            return Handler.native_inference_manager.resolve(host,port)
        for manager in Handler.inference_devices.values():
            if host==manager.bind_host: return manager.resolve(host,port)
        return None
    if devices.get('a6000',{}).get('b1k2026'):
        from benchmarks.b1k2026.evaluation.a6000_workbench import (
            A6000NativeEvaluationManager,
        )
        Handler.a6000_evaluation = A6000NativeEvaluationManager(
            EVALUATION_ROOT.parent,
            devices['a6000'],
            TransferService(EVALUATION_ROOT.parent, devices),
            Handler.launch_manager,
            resolve_policy,
        )
    Handler.launch_manager.policy_resolver=resolve_policy
    for manager in Handler.evaluation_devices.values():
        manager.policy_resolver=resolve_policy
    def sync_pipeline_native():
        result = Handler.b1k2026_training.sync({'once': True, 'if_changed': True})
        if result.get('state') != 'synced' or not result.get('digest') or result.get('error'):
            raise ValueError(result.get('error') or 'N1.7 源码同步未完成')
    from workbench.experiments.submissions import SubmissionRegister, submission_path
    Handler.evaluation_submission_register = SubmissionRegister(submission_path(PROJECT_ROOT))
    Handler.evaluation_pipeline = EvaluationPipeline(
        EVALUATION_ROOT.parent / 'outputs/shared/web_launch/pipeline',
        RESOURCE_START_LOCK,
        lambda device, benchmark, method_family=None:
            Handler._inference_for(Handler, device, benchmark, method_family),
        lambda device, benchmark=None:
            Handler._evaluation_for(Handler, device, benchmark=benchmark),
        sync_pipeline_native, submission_register=Handler.evaluation_submission_register)
    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as error:
        parser.error(f"cannot start viewer at {args.host}:{args.port}: {error}")
    Handler.service_monitor = ServiceMonitor(args.policy_monitor_host,
        additional_hosts={key:device['host'] for key,device in devices.items() if key!='a100'})
    Handler.service_monitor.start()
    def all_evaluation_consumers():
        values = Handler.launch_manager.snapshot()
        if Handler.a6000_evaluation is not None:
            values.extend(Handler.a6000_evaluation.snapshot())
        # A persistent reaper, not the short-lived evaluator, owns the optional
        # report builder. Notification settings cannot disable report creation.
        try:
            from workbench.artifacts.episode_diagnostics import observe_ordered_reports
            observe_ordered_reports(PROJECT_ROOT, values)
        except Exception:
            pass  # Never block resource reclamation on a derived report.
        return values
    if Handler.b1k2026_training is not None and 'a100' in Handler.native_inference_devices:
        from workbench.jobs.auto_evaluation import AutoEvaluation
        from benchmarks.b1k2026.evaluation.auto_evaluation import B1K2026AutoAdapter
        Handler.auto_evaluation = AutoEvaluation(
            EVALUATION_ROOT.parent / 'outputs/shared/web_launch/auto_evaluation',
            Handler.evaluation_pipeline,
            B1K2026AutoAdapter(
                PROJECT_ROOT,
                Handler.b1k2026_training,
                Handler.native_inference_devices['a100'],
                Handler.launch_manager,
                Handler.a6000_evaluation,
            ),
            RESOURCE_START_LOCK)
        Handler.auto_evaluation.start()
    def pending_native_plans():
        return Handler.auto_evaluation.snapshot()["plans"] if Handler.auto_evaluation else []
    def active_diagnostic_consumers():
        inventory = Handler.benchmark_manager.snapshot()
        rows = inventory.get("jobs")
        if not isinstance(rows, list):
            raise ValueError("diagnostic consumer inventory unavailable")
        # Return actual active diagnostic identities, not a global busy bit.
        return [row for row in rows if not row.get("legacy") and
                row.get("status", row.get("state")) not in
                ("complete", "failed", "cancelled", "stopped", "exited", "interrupted")]
    Handler.evaluation_pipeline.start_reaper(
        all_evaluation_consumers, pending_plans=pending_native_plans,
        managed_manager=(lambda: Handler.native_inference_devices["a100"])
            if "a100" in Handler.native_inference_devices else None,
        other_consumers=active_diagnostic_consumers,
        resource_waiting_tick=lambda: Handler.benchmark_manager.service_waiting(
            RESOURCE_START_LOCK, Handler.launch_manager.snapshot),
        additional_managers=([lambda: Handler.native_inference_devices["local"]]
            + ([lambda: Handler.act_inference] if Handler.act_inference is not None else [])))
    from workbench.notifications import NotificationCenter, poll_workbench
    Handler.notifications = NotificationCenter()
    notification_base = f"http://127.0.0.1:{server.server_address[1]}"
    Handler.notifications.start(lambda center: poll_workbench(center, notification_base))
    url = f"http://{args.host}:{server.server_address[1]}/"
    print(f"GR00T 评估结果面板: {url}", flush=True)
    print(f"扫描目录: {root}", flush=True)
    print("按 Ctrl+C 关闭面板服务（不会停止评估）", flush=True)
    if not args.no_browser:
        webbrowser.open(url, new=2)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\n结果面板已关闭。", flush=True)
    finally:
        records=Handler.launch_manager.snapshot()
        for row in records:
            row['process_start']=Handler.launch_manager._process_start(row['pid'])
        evaluation_record.parent.mkdir(parents=True,exist_ok=True)
        evaluation_record.write_text(json.dumps(records,ensure_ascii=False))
        inference_record.parent.mkdir(parents=True,exist_ok=True)
        inference_record.write_text(json.dumps(dict(host=args.policy_monitor_host,jobs=Handler.inference_manager.jobs),ensure_ascii=False))
        Handler.notifications.close()
        server.server_close()
        Handler.evaluation_pipeline.close()
        from workbench.artifacts.episode_diagnostics import close_ordered_reports
        close_ordered_reports()
        if Handler.auto_evaluation:
            Handler.auto_evaluation.close()
        Handler.service_monitor.close()
        for manager in Handler.training_devices.values():
            manager.close()
        if Handler.b1k2026_training is not None:
            Handler.b1k2026_training.close()
        for manager in Handler.evaluation_devices.values():
            manager.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
