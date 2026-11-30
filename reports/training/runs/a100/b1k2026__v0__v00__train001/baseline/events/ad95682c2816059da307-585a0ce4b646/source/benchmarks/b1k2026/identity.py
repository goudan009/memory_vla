"""B1K-2026 run identity; independent of the shared legacy test/experiment scheme."""
from __future__ import annotations

import re
from pathlib import Path


RUN_ID = re.compile(r"^b1k2026__v0__v00__train(?P<train>\d{3,})(?:__preflight(?P<preflight>\d{3,}))?$")
CHECKPOINT_ID = re.compile(
    r"^(?P<run>b1k2026__v0__v00__train\d{3,})__step(?P<step>\d{6,})$"
)


def run_id(train_number: int) -> str:
    if type(train_number) is not int or train_number < 1:
        raise ValueError("train_number must be a positive integer")
    return f"b1k2026__v0__v00__train{train_number:03d}"


def parse_run_id(value: str) -> dict[str, str | int]:
    match = RUN_ID.fullmatch(value or "")
    if not match:
        raise ValueError("B1K-2026 run ID must be b1k2026__v0__v00__trainNNN")
    return {"benchmark": "b1k2026", "model_family": "v0", "model_version": "v00",
            "train_id": f"train{int(match['train']):03d}", "train_number": int(match["train"]),
            "preflight_id": (f"preflight{int(match['preflight']):03d}" if match['preflight'] else None),
            "model_version_id": "V_0_0"}


def preflight_id(train_number: int, preflight_number: int) -> str:
    if type(preflight_number) is not int or preflight_number < 1:
        raise ValueError("preflight_number must be a positive integer")
    return f"{run_id(train_number)}__preflight{preflight_number:03d}"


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


def allocate_train_number(version_root: str | Path) -> int:
    root = Path(version_root)
    used = {int(path.name[5:]) for path in root.glob("train*")
            if path.is_dir() and re.fullmatch(r"train\d{3,}", path.name)}
    number = 1
    while number in used:
        number += 1
    return number
