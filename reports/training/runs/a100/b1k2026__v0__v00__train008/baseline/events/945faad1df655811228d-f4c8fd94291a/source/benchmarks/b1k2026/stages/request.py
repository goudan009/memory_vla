"""Strict stage request contract for future preview/start adapters.

This module does not enable execution. Callers must resolve the registry from
trusted task/device-scoped resources, never from a client-provided file path.
"""
from .registry import StageRegistry


def resolve_stage_request(registry: StageRegistry, request, *, task_id, kind,
                          execution_verified=False, skill_language_verified=False):
    if kind not in ("train", "eval"):
        raise ValueError("invalid stage request kind")
    if type(task_id) is not int or registry.task_id != task_id:
        raise ValueError("stage registry task mismatch")
    if request is None:
        return None  # legacy native full task
    if not isinstance(request, dict) or set(request) != {
            "stage_ids", "execution", "language", "registry_sha256"}:
        raise ValueError("invalid stage selection fields")
    if request["registry_sha256"] != registry.sha256:
        raise ValueError("stage registry changed; re-run preview")
    selection = registry.select(request["stage_ids"], execution=request["execution"],
                                language=request["language"])
    if kind == "train" and selection.execution != "continuous":
        raise ValueError("training selection uses continuous sampling contract")
    full = (selection.stage_ids == registry.ids and selection.language == "task"
            and selection.execution == "continuous")
    if full:
        return None  # preserve native execution, even without stage capability
    if kind == "eval" and selection.execution == "continuous":
        positions = [registry.ids.index(s) for s in selection.stage_ids]
        if positions != list(range(positions[0], positions[-1]+1)):
            raise ValueError("nonconsecutive selection requires independent evaluation")
    if execution_verified is not True:
        raise ValueError("stage execution not verified for this task/device")
    if selection.language == "skill" and skill_language_verified is not True:
        raise ValueError("skill language not verified for this task/device")
    return selection
