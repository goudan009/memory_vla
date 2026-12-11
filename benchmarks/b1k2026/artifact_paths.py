"""Canonical ASCII-only artifact paths for new B1K-2026 V0_0 records.

Historical workbench paths remain readable and are never moved by this module.
"""
from __future__ import annotations

import re
from pathlib import Path


ARTIFACT_ROOT = Path("Output/B1k2026/v0/v00")
RUN_ID = re.compile(r"^b1k2026__v0__(?P<version>v00|v01|v02|v03)__train(?P<train>\d{3,})(?:__preflight(?P<preflight>\d{3,}))?$")
LEGACY_RUN_ID = re.compile(r"^v0_0__test(?P<test>\d{2})__exp(?P<exp>\d{2})__run(?P<run>\d{3,})(?:__preflight(?P<preflight>\d{3}))?$")
TRAIN_DIR = re.compile(r"train\d{3,}")
STEP_DIR = re.compile(r"step\d{6,}")
EVAL_DIR = re.compile(r"eval\d{3,}")
TASK_DIR = re.compile(r"task\d{3,}")


def is_evaluation_directory(relative: str, *, allow_legacy: bool = False) -> bool:
    """One layout contract for native controls and published artifact readers.

    Existing append outputs remain readable without moving active evaluations.
    Preflight and task-less historical layouts are only for read-only readers.
    """
    training = r"train[0-9]{3,}/(?:continuations/(?:append|correction)[0-9]{3,}/)?"
    if allow_legacy:
        training = r"train[0-9]{3,}/(?:(?:(?:continuations/(?:append|correction)[0-9]{3,})|preflight[0-9]{3})/)?"
    task = r"eval/task[0-9]{3,}/"
    if allow_legacy:
        task = rf"(?:{task})?"
    return bool(re.fullmatch(
        rf"(?:{training}|train_official/|official/)step[0-9]{{6,}}/{task}eval[0-9]{{3,}}",
        relative))


def project_root_from_output(output) -> Path:
    """Resolve the repository root from a canonical B1K-2026 job output path."""
    path = Path(output).resolve()
    for parent in (path, *path.parents):
        if parent.name == "Output":
            return parent.parent
    raise ValueError("B1K-2026 output must be beneath the project's Output directory")


def artifact_root_from_output(output) -> Path:
    project = project_root_from_output(output)
    relative = Path(output).resolve().relative_to(project)
    if relative.parts[:3] == ("Output", "B1k2026", "v0") and len(relative.parts)>=4 and relative.parts[3] in ("v01","v02","v03"):
        return project / "Output/B1k2026/v0" / relative.parts[3]
    return project / ARTIFACT_ROOT


def identity_parts(run_id: str) -> dict[str, str | None]:
    match = RUN_ID.fullmatch(run_id or "")
    if not match:
        legacy = LEGACY_RUN_ID.fullmatch(run_id or "")
        if not legacy:
            raise ValueError("invalid B1K-2026 run identity")
        return dict(train=str(int(legacy["run"])), test=legacy["test"],
                    exp=legacy["exp"], run=legacy["run"], preflight=legacy["preflight"],
                    legacy="true")
    return dict(train=str(int(match["train"])), test=None, exp=None, run=None,
                preflight=(f"{int(match['preflight']):03d}" if match['preflight'] else None), legacy=None)


def version_artifact_root(project_root, run_id: str) -> Path:
    match = RUN_ID.fullmatch(run_id or "")
    version = match["version"] if match else "v00"
    # Reject unknown identities rather than silently redirecting their output.
    identity_parts(run_id)
    return Path(project_root).resolve() / "Output/B1k2026/v0" / version


def train_directory(project_root, run_id: str, *, training_number: int | None = None) -> Path:
    parts = identity_parts(run_id)
    ordinal = training_number if training_number is not None else int(parts["train"])
    if type(ordinal) is not int or ordinal < 1:
        raise ValueError("training artifact number must be a positive integer")
    return version_artifact_root(project_root, run_id) / f"train{ordinal:03d}"


def run_directory(project_root, run_id: str, *, training_number: int | None = None) -> Path:
    base = train_directory(project_root, run_id, training_number=training_number)
    parts = identity_parts(run_id)
    preflight = parts["preflight"]
    return base / f"preflight{preflight}" if preflight else base


def find_run_directory(project_root, legacy_training_root, run_id: str) -> Path:
    """Find exactly one new or legacy run directory; never infer an ID mapping."""
    identity_parts(run_id)
    root = version_artifact_root(project_root, run_id)
    candidates = []
    if root.is_dir():
        candidates.extend(root.glob("train*/job.json"))
        candidates.extend(root.glob("train*/preflight*/job.json"))
    legacy = Path(legacy_training_root).resolve() / run_id / "job.json"
    if legacy.is_file():
        candidates.append(legacy)
    matches = []
    for marker in candidates:
        try:
            import json
            if json.loads(marker.read_text()).get("run_id") == run_id:
                matches.append(marker.parent)
        except (OSError, ValueError, TypeError):
            continue
    unique = sorted(set(matches))
    if len(unique) > 1:
        raise ValueError("duplicate B1K-2026 run identity exists in multiple artifact paths")
    if unique:
        return unique[0]
    if legacy.is_file():
        return legacy.parent
    raise FileNotFoundError(f"B1K-2026 run not found: {run_id}")


def checkpoint_directory(training_directory, optimizer_step: int) -> Path:
    if type(optimizer_step) is not int or optimizer_step < 0:
        raise ValueError("optimizer step must be a nonnegative integer")
    return Path(training_directory) / f"step{optimizer_step:06d}" / "checkpoint"


def step_directory_for_run(project_root, run_id: str, optimizer_step: int) -> Path:
    if type(optimizer_step) is not int or optimizer_step < 0:
        raise ValueError("optimizer step must be a nonnegative integer")
    return train_directory(project_root, run_id) / f"step{optimizer_step:06d}"


def next_eval_in_step(step_directory) -> Path:
    root = Path(step_directory).resolve()
    if not STEP_DIR.fullmatch(root.name):
        raise ValueError("evaluation parent must be stepNNNNNN")
    return _next_eval(root)


def _next_eval(root: Path) -> Path:
    used = set()
    for path in root.glob("eval*") if root.is_dir() else ():
        if (path.is_dir() and EVAL_DIR.fullmatch(path.name)
                and (any(path.iterdir()) or (path / "job.json").is_file())):
            used.add(int(path.name[4:]))
    ordinal = 1
    while ordinal in used:
        ordinal += 1
    return root / f"eval{ordinal:03d}"


def next_eval_directory(checkpoint, *, official: bool = False) -> Path:
    checkpoint = Path(checkpoint).resolve()
    if official:
        # Official weights are externally trained artifacts. Keep their
        # continuation-friendly lineage explicit without inventing a trainNNN.
        return _next_eval(checkpoint / "train_official" / "step150000")
    else:
        step = checkpoint.parent
        if not STEP_DIR.fullmatch(step.name) or checkpoint.name != "checkpoint":
            raise ValueError("self-trained checkpoint must be at stepNNNNNN/checkpoint")
        root = step
    return next_eval_in_step(root)


def next_task_eval_directory(checkpoint, task_id: int, *, official: bool = False) -> Path:
    """Allocate an evaluation directory scoped to an exact task and checkpoint.

    The returned path is ``stepNNNNNN/eval/taskNNN/evalNNN``. The caller owns
    creation under its Workbench lock; an occupied path is never overwritten.
    """
    if type(task_id) is not int or task_id < 0:
        raise ValueError("evaluation task ID must be a nonnegative integer")
    checkpoint = Path(checkpoint).resolve()
    if official:
        step = checkpoint / "train_official" / "step150000"
    else:
        step = checkpoint.parent
        if not STEP_DIR.fullmatch(step.name) or checkpoint.name != "checkpoint":
            raise ValueError("self-trained checkpoint must be at stepNNNNNN/checkpoint")
    task_root = step / "eval" / f"task{task_id:03d}"
    return _next_eval(task_root)
