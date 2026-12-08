"""Immutable, opt-in training recipe binding. No production route enabled."""
import copy
import hashlib
import json
from functools import partial
from benchmarks.b1k2026.stages.registry import StageRegistry
from benchmarks.b1k2026.stages.request import resolve_stage_request


def validate_sampling(request):
    # Keep binding/freezing usable in the control server, without importing
    # GR00T. The native dataset validates these fields again on construction.
    stride, phase = request.get('observation_stride', 1), request.get('sampling_phase', 0)
    if type(stride) is not int or stride not in (1, 2, 4, 8):
        raise ValueError('observation_stride must be 1, 2, 4 or 8')
    if type(phase) is not int or phase != 0:
        raise ValueError('sampling_phase must be 0')
    return stride, phase


def _selection(registry, request):
    # Validate the complete wire contract, including execution and language.
    # This only resolves identity; it does not grant an execution capability.
    resolve_stage_request(registry, request, task_id=registry.task_id,
                          kind="train", execution_verified=True)
    selected = registry.select(request["stage_ids"], execution=request["execution"],
                               language=request["language"])
    return dict(stage_ids=list(selected.stage_ids), execution=selected.execution,
                language=selected.language, registry_sha256=registry.sha256)


def freeze_stage_binding(request, registry_payload, manifest, manifest_sha256):
    """Freeze trusted catalog data for preview/start; never accepts a path.

    The caller must obtain registry_payload from its task/device-scoped catalog.
    A returned binding is a data identity, not a preflight or capability receipt.
    Full-task selection remains on the original native factory.
    """
    registry = StageRegistry(registry_payload)
    selection = _selection(registry, request["stage_selection"])
    binding = dict(schema_version=1, registry_payload=copy.deepcopy(registry_payload),
                   registry_sha256=registry.sha256,
                   data_manifest_sha256=manifest_sha256, stage_selection=selection,
                   observation_stride=validate_sampling(request)[0],
                   sampling_phase=validate_sampling(request)[1])
    binding["binding_sha256"] = binding_digest(binding)
    # Exercise the same checks that a frozen worker/resume will use. This does
    # not instantiate datasets, load weights, or enable partial execution.
    _validate_binding(request, manifest, manifest_sha256, binding)
    return binding


def binding_digest(binding):
    payload = {key: value for key, value in binding.items() if key != "binding_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _validate_binding(request, manifest, manifest_sha256, binding):
    if not isinstance(binding, dict) or binding.get("schema_version") != 1:
        raise ValueError("versioned frozen stage binding required")
    if binding.get("binding_sha256") != binding_digest(binding):
        raise ValueError("frozen stage binding digest mismatch")
    if binding.get("data_manifest_sha256") != manifest_sha256:
        raise ValueError("stage binding data manifest mismatch")
    if (not isinstance(manifest_sha256, str) or len(manifest_sha256) != 64
            or any(c not in "0123456789abcdef" for c in manifest_sha256)):
        raise ValueError("data manifest SHA256 required")
    registry = StageRegistry(binding["registry_payload"])
    if binding.get("registry_sha256") != registry.sha256:
        raise ValueError("frozen stage registry digest mismatch")
    if binding.get("stage_selection") != _selection(registry, request["stage_selection"]):
        raise ValueError("frozen stage selection changed")
    stride, phase = validate_sampling(request)
    if (binding.get("observation_stride"), binding.get("sampling_phase")) != (stride, phase):
        raise ValueError("frozen stage observation sampling changed")
    views = manifest["views"]
    if views["train"]["tasks"] != [registry.task_id] or views["validation"]["tasks"] != [registry.task_id]:
        raise ValueError("stage selection requires one matching native task")
    train = views["train"]["episodes"]
    val = views["validation"]["episodes"]
    if (not train or not val or any(type(eid) is not int for eid in train + val)
            or len(set(train)) != len(train) or len(set(val)) != len(val)
            or set(train) & set(val) or set(train) | set(val) != set(registry.episodes)):
        raise ValueError("stage registry/native split mismatch")
    # Audit registries carry split labels. Retain compatibility with normalized
    # registries without labels, but never ignore a supplied conflicting label.
    for episode in binding["registry_payload"]["episodes"]:
        expected = "train" if episode["source_episode_id"] in train else "validation"
        if episode.get("split", expected) != expected:
            raise ValueError("stage occurrence split changed")
    return registry


def stage_dataset_factory(request, manifest, manifest_sha256, *, binding=None,
                          execution_verified=False):
    """Called by the future worker only after real preflight gates pass.

    The binding contains registry_payload, registry_sha256, data_manifest_sha256
    and the exact request selection. Embed it in a frozen plan; never reload
    mutable catalog files during training or resume.
    """
    from .sampling import ObservationStrideDataset
    stride,phase=validate_sampling(request)
    mode=request.get("sampling_mode","native_shards")
    if mode not in ("native_shards","global_random"):
        raise ValueError("unknown sampling mode")
    native=partial(ObservationStrideDataset,observation_stride=stride,sampling_phase=phase,
                   sampling_mode=mode)
    selection_request=request.get("stage_selection")
    if selection_request is None:
        if binding is not None:
            raise ValueError("stage binding without stage request")
        return native
    registry=_validate_binding(request, manifest, manifest_sha256, binding)
    selection=resolve_stage_request(registry,selection_request,task_id=registry.task_id,
        kind="train",execution_verified=execution_verified)
    if selection is None:
        return native
    from .stage_sampling import StageFilteredDataset
    return partial(StageFilteredDataset,stage_registry=registry,stage_selection=selection,
                   observation_stride=stride,sampling_phase=phase,sampling_mode=mode)
