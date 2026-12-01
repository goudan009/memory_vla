"""Frozen held-out anchors for the dedicated stage engineering preflight."""
from pathlib import Path

from .stage_submission import validate_stage_training_plan, STAGE_SOURCE_FILES

PROTOCOL = 'n17-stage-heldout-five-anchors-v1'


def verify_validation_binding(stage_plan, manifest, identity, root):
    from benchmarks.b1k2026.data.manifest import digest
    binding = validate_stage_training_plan(stage_plan, manifest)
    if (identity.get('training_protocol') != stage_plan['training_protocol']
            or identity.get('stage_binding_sha256') != binding['binding_sha256']):
        raise ValueError('validation checkpoint stage binding changed')
    for name in STAGE_SOURCE_FILES:
        if digest(Path(root) / name) != stage_plan['adapter_source_sha256'][name]:
            raise ValueError('stage validation execution source changed: ' + name)
    return binding


def stage_anchors(stage_plan, episode, length, delta_indices, action_offsets):
    import numpy as np
    from benchmarks.b1k2026.stages.registry import StageRegistry
    from benchmarks.b1k2026.stages.planning import training_anchors
    registry = StageRegistry(stage_plan['stage_binding']['registry_payload'])
    if registry.lengths.get(episode) != length:
        raise ValueError('stage validation episode length changed')
    request = stage_plan['request']
    selected = registry.select(**{key:request['stage_selection'][key]
                                  for key in ('stage_ids', 'execution', 'language')})
    first = max(0, -min(delta_indices))
    last = length - 1 - max(0, max(delta_indices))
    eligible = training_anchors(registry, selected, episode, valid_length=max(0, last + 1),
        action_offsets=action_offsets, stride=request.get('observation_stride', 1),
        phase=request.get('sampling_phase', 0))
    eligible = [frame for frame in eligible if frame >= first]
    if not eligible:
        return []  # Explicitly absent stage, never whole-task anchors.
    return [eligible[int(i)] for i in np.unique(np.linspace(0, len(eligible)-1, 5, dtype=int))]
