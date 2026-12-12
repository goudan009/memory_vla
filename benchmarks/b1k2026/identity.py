"""B1K-2026 run identity; independent of the shared legacy test/experiment scheme."""
from __future__ import annotations

import re
from pathlib import Path
from .version_registry import VERSION_FOLDERS, FOLDER_VERSIONS

VERSION_PATTERN = "(?:" + "|".join(map(re.escape, VERSION_FOLDERS)) + ")"


RUN_ID = re.compile(rf"^b1k2026__v0__(?P<version>{VERSION_PATTERN})__train(?P<train>\d{{3,}})(?:__preflight(?P<preflight>\d{{3,}}))?$")
CHECKPOINT_ID = re.compile(
    rf"^(?P<run>b1k2026__v0__{VERSION_PATTERN}__train\d{{3,}})__step(?P<step>\d{{6,}})$"
)


def run_id(train_number: int, version="v00") -> str:
    if type(train_number) is not int or train_number < 1:
        raise ValueError("train_number must be a positive integer")
    if version not in VERSION_FOLDERS:
        raise ValueError("unsupported B1K-2026 method version")
    return f"b1k2026__v0__{version}__train{train_number:03d}"


def parse_run_id(value: str) -> dict[str, str | int]:
    match = RUN_ID.fullmatch(value or "")
    if not match:
        raise ValueError("B1K-2026 run ID must use a registered model version and trainNNN")
    return {"benchmark": "b1k2026", "model_family": "v0", "model_version": match["version"],
            "train_id": f"train{int(match['train']):03d}", "train_number": int(match["train"]),
            "preflight_id": (f"preflight{int(match['preflight']):03d}" if match['preflight'] else None),
            "model_version_id": FOLDER_VERSIONS[match["version"]]}


def preflight_id(train_number: int, preflight_number: int, version="v00") -> str:
    if type(preflight_number) is not int or preflight_number < 1:
        raise ValueError("preflight_number must be a positive integer")
    return f"{run_id(train_number, version)}__preflight{preflight_number:03d}"


def checkpoint_id(value: str, optimizer_step: int) -> str:
    parse_run_id(value)
    if type(optimizer_step) is not int or optimizer_step < 0:
        raise ValueError("optimizer_step must be a nonnegative integer")
    return f"{value}__step{optimizer_step:06d}"


def parse_checkpoint_id(value: str) -> dict[str, str | int]:
    match = CHECKPOINT_ID.fullmatch(value or "")
    if not match:
        raise ValueError("invalid B1K-2026 checkpoint ID")
    result = parse_run_id(match["run"])
    result.update(run_id=match["run"], optimizer_step=int(match["step"]))
    return result


def allocate_train_number(version_root: str | Path, *, identity_root=None, pending_request=None, device=None) -> int:
    root = Path(version_root)
    used = {int(path.name[5:]) for path in root.glob("train*")
            if path.is_dir() and re.fullmatch(r"train\d{3,}", path.name)}
    # A distinct experiment number can be reserved by a changed append phase.
    import json
    # Protected submission receipts survive directory cleanup. They reserve the
    # parent number even when an old engineering run was never made formal.
    project = next((p.parent for p in root.parents if p.name == 'Output'), root)
    history_roots = {project, Path(identity_root) if identity_root is not None else project}
    version = root.name
    for history_root in history_roots:
        for marker in (history_root / 'outputs/workbench_agent_bindings').glob(
                'b1k2026__v0__' + version + '__train*.json'):
            record = json.loads(marker.read_text())
            identity = parse_run_id(record['run_id'])
            if record['run_id'] != marker.stem or identity['model_version'] != version:
                raise ValueError('submission identity history mismatch')
            # The API writes its own pending receipt before dispatch, then
            # publishes it in the remote metadata snapshot. Do not let that
            # exact in-flight request consume its own next number. Successful
            # receipts, other identities, devices and changed notes still
            # reserve numbers. Existing on-disk train directories remain used.
            if (isinstance(pending_request, dict)
                    and pending_request.get('initiator') == 'agent'
                    and pending_request.get('run_id') == record['run_id']
                    and pending_request.get('notes') == record.get('notes')
                    and device == record.get('device') == 'a100'
                    and record.get('status') == 'submission_pending'):
                continue
            used.add(identity['train_number'])
    for marker in root.glob('train*/continuations/append*/job.json'):
        try:
            number = json.loads(marker.read_text()).get('experiment_training_number')
            if type(number) is int and number > 0:
                used.add(number)
        except (OSError, ValueError):
            continue
    number = 1
    while number in used:
        number += 1
    return number


def validate_training_slot(version_root, value, *, engineering, accept_preflight=None, identity_root=None):
    """Recheck the advertised allocation under Workbench's submission lock.

    A preflight reserves its parent train directory; formal training consumes
    that reservation only with evidence belonging to the same training.
    """
    root = Path(version_root)
    identity = parse_run_id(value)
    parent = root / identity['train_id']
    if (parent / 'job.json').exists():
        raise ValueError('training identity already exists; resume the original job')
    if engineering:
        if not parent.exists() and identity['train_number'] != allocate_train_number(root, identity_root=identity_root):
            raise ValueError('use the next Workbench allocated training identity')
    else:
        evidence = parse_run_id(accept_preflight or '')
        if (evidence['model_version'] != identity['model_version']
                or evidence['train_id'] != identity['train_id'] or not evidence['preflight_id']
                or not ((parent / evidence['preflight_id']).is_dir()
                        or (root / 'preflight_evidence' / (accept_preflight + '.json')).is_file())):
            raise ValueError('formal training requires a preflight from the same training reservation')
