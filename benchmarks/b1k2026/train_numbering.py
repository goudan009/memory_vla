"""Display-only V0 training-number projection.

Physical train numbers remain the identity used by run IDs, artifact paths,
job keys, checkpoint IDs, queues and evaluators. The V0.0 main view projects
the protected 008-012 evidence sequence to Train001-005 and future physical
numbers starting at 013 to Train006 onward. No caller may use these values to
rewrite an existing artifact or derive a new physical run ID.
"""
from __future__ import annotations

from .version_registry import VERSION_FOLDERS
V00_HISTORICAL_NUMBERS = frozenset((1, 2, 3, 4, 5, 6, 7))
V00_MAIN_START = 8
V00_MAIN_DISPLAY_START = 1
V00_NEXT_PHYSICAL_NUMBER = 13
V00_NEXT_DISPLAY_NUMBER = 6


def _train_id(number: int) -> str:
    return f"train{number:03d}"


def project_train_number(version: str, physical_number: int) -> dict[str, object]:
    """Return presentation fields without changing the physical identity."""
    if version not in VERSION_FOLDERS:
        raise ValueError("unsupported B1K-2026 method version")
    if type(physical_number) is not int or physical_number < 1:
        raise ValueError("physical train number must be a positive integer")

    physical_id = _train_id(physical_number)
    if version == "v00" and physical_number in V00_HISTORICAL_NUMBERS:
        return {
            "physical_train_id": physical_id,
            "physical_train_number": physical_number,
            "display_train_id": f"history_{physical_id}",
            "display_train_number": None,
            "display_train_label": f"历史 {physical_id}",
            "numbering_view": "historical",
            "identity_note": "已转历史视图；原 run、路径、checkpoint ID 与 SHA 不变",
        }

    display_number = (
        physical_number - V00_MAIN_START + V00_MAIN_DISPLAY_START
        if version == "v00" else physical_number
    )
    note = "逻辑主视图编号；物理 run 与产物路径保持原值"
    view = "main"
    if version == "v02":
        note = "V0.2 同名公开 run ID 的不同代次仍须按 checkpoint SHA 和代次区分"
        view = "identity_guarded"
    return {
        "physical_train_id": physical_id,
        "physical_train_number": physical_number,
        "display_train_id": _train_id(display_number),
        "display_train_number": display_number,
        "display_train_label": f"训练{display_number:02d}",
        "numbering_view": view,
        "identity_note": note,
    }


def project_run_identity(parsed: dict[str, object]) -> dict[str, object]:
    """Project an identity returned by ``identity.parse_run_id``."""
    version = parsed.get("model_version")
    number = parsed.get("train_number")
    if not isinstance(version, str) or type(number) is not int:
        raise ValueError("parsed B1K-2026 identity is incomplete")
    result = project_train_number(version, number)
    if parsed.get("preflight_id"):
        result = dict(
            result,
            display_train_id=f"{result['display_train_id']}__{parsed['preflight_id']}",
            display_train_label=f"{result['display_train_label']} · {parsed['preflight_id']}",
        )
    return result


def mapping_manifest() -> dict[str, object]:
    """Stable rollback and allocation projection for persisted evidence."""
    return {
        "schema": "memoryvla-v0-train-number-projection-v1",
        "policy": (
            "Display-only projection. Physical run IDs, train directories, "
            "checkpoint IDs, queue keys and evaluation paths are immutable."
        ),
        "versions": {
            "v00": {
                "historical_physical_numbers": sorted(V00_HISTORICAL_NUMBERS),
                "main": [
                    {"physical_train_id": _train_id(number),
                     "physical_train_number": number,
                     "display_train_id": _train_id(
                         number - V00_MAIN_START + V00_MAIN_DISPLAY_START),
                     "display_train_number": (
                         number - V00_MAIN_START + V00_MAIN_DISPLAY_START)}
                    for number in range(V00_MAIN_START, V00_NEXT_PHYSICAL_NUMBER)
                ],
                "next_allocation": {
                    "physical_train_id": _train_id(V00_NEXT_PHYSICAL_NUMBER),
                    "physical_train_number": V00_NEXT_PHYSICAL_NUMBER,
                    "display_train_id": _train_id(V00_NEXT_DISPLAY_NUMBER),
                    "display_train_number": V00_NEXT_DISPLAY_NUMBER,
                },
            },
            "v01": {"main": [{"physical_train_number": 1, "display_train_number": 1}]},
            "v02": {
                "identity_guarded": True,
                "current": {
                    "physical_train_number": 1,
                    "display_train_number": 1,
                    "identity_note": "当前原生 checkpoint-10000 与历史 2k 不是同一证据",
                },
                "historical_evidence": {
                    "public_train_id": "train001",
                    "checkpoint_sha256": (
                        "5442efc9c1943576ae58c74168ddf5c5b5caeeb3ad1bd7e230230a08a55e997f"
                    ),
                },
            },
            "v03": {"main": [{"physical_train_number": 1, "display_train_number": 1}]},
            "v04": {"main": [{"physical_train_number": 1, "display_train_number": 1}]},
        },
        "rollback": {
            "action": "Remove display projection only; never rename physical paths.",
            "physical_identity_source": "run_id and trainNNN directory",
        },
    }
