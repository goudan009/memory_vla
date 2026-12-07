"""Pure CPU planning; no GR00T/Isaac imports and no side effects."""
from .registry import _integer


def _selection(registry, selection):
    return registry.select(selection.stage_ids, execution=selection.execution,
                           language=selection.language)


def _episode(registry, source_episode_id):
    if source_episode_id not in registry.episodes:
        raise ValueError(f"episode absent from stage registry: {source_episode_id}")
    return registry.episodes[source_episode_id]


def training_anchors(registry, selection, source_episode_id, *,
                     valid_length, action_offsets, stride=1, phase=0):
    """Map native anchor domain to source-frame indices without copying data.

    valid_length is the upstream effective observation length (exclusive).
    All actual supervised action offsets must remain inside selected intervals.
    With skill language, crossing a skill boundary is disallowed.
    Full selection with task language must bypass this filter in the trainer
    to preserve native sampling, including annotation gaps and RNG state.
    """
    selection = _selection(registry, selection)
    occurrences = _episode(registry, source_episode_id)
    valid_length = _integer(valid_length, "valid_length")
    stride = _integer(stride, "stride", 1)
    phase = _integer(phase, "phase")
    if phase >= stride or valid_length > registry.lengths[source_episode_id]:
        raise ValueError("invalid native length or stride phase")
    offsets = tuple(action_offsets)
    if not offsets or any(type(v) is not int for v in offsets):
        raise ValueError("actual supervised action offsets required")
    if selection.stage_ids == registry.ids and selection.language == "task":
        return range(phase, valid_length, stride)
    intervals = []
    for o in occurrences:
        if o.stage_id not in selection.stage_ids:
            continue
        if selection.language == "skill" and not o.skill_prompt:
            raise ValueError(f"missing skill prompt: {o.occurrence_id}")
        if intervals and intervals[-1][1] == o.start and selection.language == "task":
            intervals[-1] = (intervals[-1][0], o.end)
        else:
            intervals.append((o.start, o.end))
    # Include anchor itself as well as all supervised offsets.
    low, high = min(0, *offsets), max(0, *offsets)
    anchors = []
    for start, end in intervals:
        first = max(start, start - low, phase)
        first += (phase - first) % stride
        stop = min(valid_length, end - high)
        anchors.extend(range(first, stop, stride))
    return tuple(anchors)


def evaluation_plan(registry, selection, source_episode_id=None):
    """Return declarative units, never execute or claim snapshot readiness.

    Full task + task language + continuous follows the existing official
    runner, not a demonstration reset. Partial selections are diagnostic.
    """
    selection = _selection(registry, selection)
    if (selection.stage_ids == registry.ids and selection.execution == "continuous"
            and selection.language == "task"):
        return {"route": "official_full", "registry_sha256": registry.sha256,
                "units": []}
    occurrences = _episode(registry, source_episode_id)
    chosen = [o for o in occurrences if o.stage_id in selection.stage_ids]
    if set(o.stage_id for o in chosen) != set(selection.stage_ids):
        raise ValueError("source episode lacks one or more selected stages")
    if selection.execution == "continuous":
        pos = [registry.ids.index(s) for s in selection.stage_ids]
        if pos != list(range(pos[0], pos[-1] + 1)):
            raise ValueError("nonconsecutive selection requires independent execution")
        for a,b in zip(chosen,chosen[1:]):
            if a.end == b.start:
                continue
            if (selection.language != "task" or
                    (a.end,b.start) not in registry.transition_gaps[source_episode_id]):
                raise ValueError("episode contains unaudited gap or unselected intervening skill")
        if tuple(dict.fromkeys(o.stage_id for o in chosen)) != selection.stage_ids:
            raise ValueError("episode stage order differs from selected semantic order")
        if any(registry.ids.index(a.stage_id) > registry.ids.index(b.stage_id)
               for a, b in zip(chosen, chosen[1:])):
            raise ValueError("episode revisits earlier stage")
        groups = [chosen]
    else:
        groups = [[o] for o in chosen]
    units = []
    for group in groups:
        initial = group[0]
        missing = []
        if not initial.state_ref:
            missing.append(f"{initial.occurrence_id}:state_ref")
        for o in group:
            if not o.goal_ref:
                missing.append(f"{o.occurrence_id}:goal_ref")
            if selection.language == "skill" and not o.skill_prompt:
                missing.append(f"{o.occurrence_id}:skill_prompt")
        units.append({"unit_id": f"ep{source_episode_id}-f{initial.start}-f{group[-1].end}",
                      "execution": selection.execution,
                      "source_episode_id": source_episode_id,
                      "start_frame": initial.start, "end_frame_exclusive": group[-1].end,
                      "state_ref": initial.state_ref, "missing": missing,
                      "transition_gaps": [[a.end,b.start] for a,b in zip(group,group[1:]) if a.end<b.start],
                      "stages": [{"stage_id": o.stage_id, "occurrence_id": o.occurrence_id,
                                  "goal_ref": o.goal_ref,
                                  "prompt": registry.task_prompt if selection.language == "task"
                                  else o.skill_prompt} for o in group]})
    return {"route": "diagnostic_stage", "execution": selection.execution,
            "language": selection.language, "registry_sha256": registry.sha256,
            "units": units, "execution_verified": False}
