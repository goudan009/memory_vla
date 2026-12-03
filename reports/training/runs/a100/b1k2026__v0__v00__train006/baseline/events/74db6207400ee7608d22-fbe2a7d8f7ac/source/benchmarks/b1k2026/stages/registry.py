"""Normalized stage registry v1, independent of upstream annotation formats."""
from dataclasses import dataclass
import hashlib
import json


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _string(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Stage:
    stage_id: str
    label: str


@dataclass(frozen=True)
class Occurrence:
    stage_id: str
    occurrence_id: str
    start: int
    end: int  # exclusive; local to original source episode
    skill_prompt: str | None = None
    state_ref: str | None = None
    goal_ref: str | None = None


@dataclass(frozen=True)
class Selection:
    stage_ids: tuple[str, ...]
    execution: str
    language: str


class StageRegistry:
    """One task, one pinned dataset and annotation revision; source episode IDs.

    A stage is a semantic position in the task, not a skill category or raw
    ordinal. Missing stages are explicit by absence. Overlapping intervals are
    rejected in v1 rather than silently resolving concurrent annotations.
    """
    def __init__(self, payload):
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise ValueError("expected stage registry schema_version 1")
        self.task_id = _integer(payload["task_id"], "task_id")
        self.dataset_revision = _string(payload["dataset_revision"], "dataset_revision")
        self.annotation_revision = _string(payload["annotation_revision"], "annotation_revision")
        self.task_prompt = _string(payload["task_prompt"], "task_prompt")
        self.stages = tuple(Stage(_string(s["stage_id"], "stage_id"),
                                  _string(s["label"], "label")) for s in payload["stages"])
        self.ids = tuple(s.stage_id for s in self.stages)
        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError("stage IDs must be nonempty and unique")
        self.episodes = {}
        self.lengths = {}
        self.transition_gaps = {}
        for ep in payload["episodes"]:
            eid = _integer(ep["source_episode_id"], "source_episode_id")
            length = _integer(ep["length"], "episode length", 1)
            if eid in self.episodes:
                raise ValueError("duplicate source episode ID")
            occurrences = []
            seen = set()
            previous_end = 0
            for item in ep["occurrences"]:
                stage_id = item["stage_id"]
                oid = _string(item["occurrence_id"], "occurrence_id")
                start = _integer(item["start"], "start")
                end = _integer(item["end"], "end")
                if (stage_id not in self.ids or oid in seen or
                        not previous_end <= start < end <= length):
                    raise ValueError(f"invalid or overlapping occurrence {eid}/{oid}")
                seen.add(oid)
                previous_end = end
                optional = {k: _string(item[k], k) if item.get(k) is not None else None
                            for k in ("skill_prompt", "state_ref", "goal_ref")}
                occurrences.append(Occurrence(stage_id, oid, start, end, **optional))
            # Gaps are eligible for continuous diagnostic planning only if
            # they are explicitly recorded and contain no original skill.
            # Missing/unmatched raw skills must never be mistaken for gaps.
            gaps = set()
            raw = ep.get("raw_annotation", {}).get("skill_annotation", [])
            raw_ranges = [tuple(s["frame_duration"]) for s in raw]
            for interval in ep.get("annotation_gaps", []):
                lo, hi = interval
                lo = _integer(lo, "gap start")
                hi = _integer(hi, "gap end")
                if not lo < hi <= length:
                    raise ValueError("invalid annotation gap")
                if raw_ranges and not any(a < hi and lo < b for a,b in raw_ranges):
                    if not any(o.start < hi and lo < o.end for o in occurrences):
                        gaps.add((lo,hi))
            self.transition_gaps[eid] = frozenset(gaps)
            self.episodes[eid] = tuple(occurrences)
            self.lengths[eid] = length
        if not self.episodes:
            raise ValueError("empty episode registry")
        self.sha256 = _digest(payload)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as handle:
            return cls(json.load(handle))

    def select(self, stage_ids, *, execution="continuous", language="task"):
        if not isinstance(stage_ids, (tuple, list)) or not stage_ids:
            raise ValueError("select at least one stage")
        if any(not isinstance(s, str) or s not in self.ids for s in stage_ids):
            raise ValueError("unknown stage ID")
        if len(set(stage_ids)) != len(stage_ids):
            raise ValueError("duplicate stage ID")
        if execution not in ("continuous", "independent") or language not in ("task", "skill"):
            raise ValueError("invalid execution or language")
        ordered = tuple(s for s in self.ids if s in stage_ids)
        return Selection(ordered, execution, language)

    def options(self):
        return {"schema_version": 1, "task_id": self.task_id,
                "registry_sha256": self.sha256,
                "stages": [{"stage_id": s.stage_id, "label": s.label,
                            "episode_count": sum(any(o.stage_id == s.stage_id for o in occ)
                                                 for occ in self.episodes.values())}
                           for s in self.stages]}
