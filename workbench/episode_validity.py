"""Shared strict validity accounting for recorded evaluation episodes."""


def deduplicate_native_rows(rows):
    """Collapse proven duplicate native identities; mark contradictory copies unknown."""
    projected = []
    identity_positions = {}
    conflicts = 0
    for row in rows:
        identity = None
        if (isinstance(row, dict)
                and all(type(row.get(key)) is int for key in ("instance_id", "rollout_id", "seed"))):
            identity = tuple(row[key] for key in ("instance_id", "rollout_id", "seed"))
        if identity is None or identity not in identity_positions:
            if identity is not None:
                identity_positions[identity] = len(projected)
            projected.append(row)
            continue
        index = identity_positions[identity]
        previous = projected[index]
        if previous.get("_identity_conflict"):
            continue
        if previous != row:
            projected[index] = {"_identity_conflict": True, "valid": None}
            conflicts += 1
    return projected, conflicts


def episode_validity_summary(rows):
    """Count unique proven native episodes; malformed or contradictory rows are unknown."""
    rows, conflicts = deduplicate_native_rows(rows)
    valid = sum(isinstance(row, dict) and row.get("valid") is True for row in rows)
    invalid = sum(isinstance(row, dict) and row.get("valid") is False for row in rows)
    summary = {
        "episodes_total": len(rows),
        "episodes_valid": valid,
        "episodes_invalid": invalid,
        "episodes_validity_unknown": len(rows) - valid - invalid,
    }
    if conflicts:
        summary["episodes_identity_conflicts"] = conflicts
    return summary
