"""Frozen Task40 seed panels for Issue #96; no job is launched here."""
from .full_scene_protocol import PAIRED_TASK40_INSTANCE_IDS, validate_paired_instance_seeds

SPLIT_VERSION = "task40-action-mux-screening-v1"
# Same supported public-instance IDs, disjoint rollout seeds. Tuples keep
# the preregistration immutable; callers receive a fresh request mapping.
_SCREENING = tuple(zip(PAIRED_TASK40_INSTANCE_IDS, range(760301, 760311)))
_HELD_OUT = tuple(zip(PAIRED_TASK40_INSTANCE_IDS, range(960301, 960311)))


def paired_seed_table(split: str) -> dict[str, int]:
    """Return the exact Workbench `paired_instance_seeds` request value."""
    if split == "screening":
        pairs = _SCREENING
    elif split == "held_out":
        pairs = _HELD_OUT
    else:
        raise ValueError("split must be screening or held_out")
    return validate_paired_instance_seeds(PAIRED_TASK40_INSTANCE_IDS,
                                         {str(i): seed for i, seed in pairs})
