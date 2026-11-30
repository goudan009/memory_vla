"""Immutable, opt-in training recipe binding. No production route enabled."""
from functools import partial
from .sampling import ObservationStrideDataset, validate_sampling
from benchmarks.b1k2026.stages.registry import StageRegistry
from benchmarks.b1k2026.stages.request import resolve_stage_request


def stage_dataset_factory(request, manifest, manifest_sha256, *, binding=None,
                          execution_verified=False):
    """Called by the future worker only after real preflight gates pass.

    The binding contains registry_payload, registry_sha256, data_manifest_sha256
    and the exact request selection. Embed it in a frozen plan; never reload
    mutable catalog files during training or resume.
    """
    stride,phase=validate_sampling(request)
    native=partial(ObservationStrideDataset,observation_stride=stride,sampling_phase=phase)
    selection_request=request.get("stage_selection")
    if selection_request is None:
        if binding is not None:
            raise ValueError("stage binding without stage request")
        return native
    if not isinstance(binding,dict):
        raise ValueError("missing frozen stage binding")
    if binding.get("data_manifest_sha256")!=manifest_sha256:
        raise ValueError("stage binding data manifest mismatch")
    registry=StageRegistry(binding["registry_payload"])
    if binding.get("registry_sha256")!=registry.sha256:
        raise ValueError("frozen stage registry digest mismatch")
    views=manifest["views"]
    if views["train"]["tasks"]!=[registry.task_id] or views["validation"]["tasks"]!=[registry.task_id]:
        raise ValueError("stage selection requires one matching native task")
    train=set(views["train"]["episodes"])
    val=set(views["validation"]["episodes"])
    if not train or not val or train&val or train|val!=set(registry.episodes):
        raise ValueError("stage registry/native split mismatch")
    selection=resolve_stage_request(registry,selection_request,task_id=registry.task_id,
        kind="train",execution_verified=execution_verified)
    if selection is None:
        return native
    from .stage_sampling import StageFilteredDataset
    return partial(StageFilteredDataset,stage_registry=registry,stage_selection=selection,
                   observation_stride=stride,sampling_phase=phase)
