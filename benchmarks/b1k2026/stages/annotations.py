"""Official skill annotations: raw coordinates and contextual semantic alignment.

No ordinal-to-stage fallback. Gaps stay unlabelled; concurrent labels are
rejected by normalized v1. Original dictionaries remain in derived evidence.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import json

from .registry import _integer, _digest


def signature(skill):
    """Objects are identities, not just skill categories or display strings."""
    return json.dumps({k: skill[k] for k in
                      ("skill_id", "skill_description", "object_id",
                       "manipulating_object_id", "skill_type")},
                     sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def parse_annotation(payload):
    meta = payload["meta_data"]
    start, end = meta["valid_duration"]
    start = _integer(start, "valid start")
    end = _integer(end, "valid end", start + 1)
    if _integer(meta["task_duration"], "task duration", 1) != end - start:
        raise ValueError("task_duration differs from raw valid_duration")
    skills = payload["skill_annotation"]
    if not skills:
        raise ValueError("empty skill_annotation")
    previous, seen, gaps = start, set(), []
    for skill in skills:
        idx = _integer(skill["skill_idx"], "skill_idx")
        lo, hi = skill["frame_duration"]
        lo, hi = _integer(lo, "skill start"), _integer(hi, "skill end")
        if idx in seen or not previous <= lo < hi <= end:
            raise ValueError("duplicate skill_idx, overlapping or invalid raw interval")
        for key in ("skill_id", "skill_description", "object_id", "skill_type"):
            if not isinstance(skill[key], list) or not skill[key]:
                raise ValueError(f"missing skill field: {key}")
        signature(skill)
        if lo > previous:
            gaps.append([previous, lo])
        previous = hi
        seen.add(idx)
    if previous < end:
        gaps.append([previous, end])
    return dict(valid_duration=[start, end], gaps=gaps, skills=deepcopy(skills))


def learn_template(training_annotations):
    """Use training-only modal semantic sequence, including object identities.

    Neighbor signatures distinguish repeated skills at different semantic
    positions. IDs encode a signature plus its context, never skill_idx.
    """
    sequences = Counter(tuple(signature(s) for s in a["skills"])
                        for a in training_annotations)
    if not sequences:
        raise ValueError("training annotations required")
    ranked = sequences.most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        raise ValueError("ambiguous training semantic template")
    sequence = ranked[0][0]
    stages = []
    for i, sig in enumerate(sequence):
        context = [sequence[i-1] if i else None,
                   sequence[i+1] if i+1 < len(sequence) else None]
        value = json.loads(sig)
        label = " / ".join(value["skill_description"]) + " · " + ", ".join(
            o for objects in value["object_id"] for o in objects)
        if sequence.count(sig) > 1:
            neighbor = json.loads(context[1]) if context[1] else None
            label += " → " + (" / ".join(neighbor["skill_description"]) if neighbor else "end")
        stages.append(dict(stage_id="task040_" + _digest([sig, context])[:12],
                           label=label, signature=sig, context=context))
    if len({s["stage_id"] for s in stages}) != len(stages):
        raise ValueError("semantic context insufficient to distinguish repeats")
    return stages


def align_skills(parsed, stages):
    signatures = [signature(s) for s in parsed["skills"]]
    mapped, unmatched = [], []
    by_signature = defaultdict(list)
    for stage in stages:
        by_signature[stage["signature"]].append(stage)
    for i, (skill, sig) in enumerate(zip(parsed["skills"], signatures)):
        candidates = by_signature[sig]
        known_signature = bool(candidates)
        if len(candidates) > 1 or (candidates and signatures.count(sig) > 1):
            context = [signatures[i-1] if i else None,
                       signatures[i+1] if i+1 < len(signatures) else None]
            scores = [(sum(a == b for a, b in zip(s["context"], context)), s)
                      for s in candidates]
            best = max(score for score, _ in scores)
            candidates = [s for score, s in scores if score == best and score > 0]
        if len(candidates) != 1:
            unmatched.append(dict(skill_idx=skill["skill_idx"],
                                  reason="unknown object/skill signature" if not known_signature
                                  else "unresolved repeated semantic position",
                                  raw=deepcopy(skill)))
            continue
        stage = candidates[0]
        lo, hi = skill["frame_duration"]
        # Deliberately omit skill_prompt: category alone is not a verified
        # executable instruction, and no state/goal has been validated yet.
        mapped.append(dict(stage_id=stage["stage_id"],
                           occurrence_id=f"skill_{skill['skill_idx']}", start=lo, end=hi,
                           raw_annotation=deepcopy(skill)))
    return mapped, unmatched
