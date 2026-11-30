"""Diagnostic stage metrics, separate from official full-task success/Q-score.

One record per planned unit. Stages are ordered occurrences, not arbitrary
frames. A stage never reached after an earlier failure is not a failed attempt
for conditional SR, but remains in the valid planned-stage denominator.
"""
from collections import Counter, defaultdict


def aggregate_stage_units(units):
    """Aggregate validated terminal unit records; return explicit denominators.

    Unit schema: unit_id, execution, valid (bool), stages=[{stage_id,
    occurrence_id, status: success|failed|not_reached}]. Invalid units retain
    counts but do not enter performance denominators. Each independent unit
    contains exactly one stage. Cancelled/incomplete jobs must not be supplied.
    """
    seen = set()
    stages = defaultdict(Counter)
    units_by_execution = defaultdict(Counter)
    transitions = defaultdict(Counter)
    for unit in units:
        uid = unit["unit_id"]
        if not isinstance(uid, str) or not uid or uid in seen:
            raise ValueError("unit_id must be nonempty and unique")
        seen.add(uid)
        execution = unit["execution"]
        if execution not in ("continuous", "independent") or type(unit["valid"]) is not bool:
            raise ValueError("invalid unit execution or validity")
        seq = unit["stages"]
        if not seq or (execution == "independent" and len(seq) != 1):
            raise ValueError("invalid stage unit cardinality")
        occ = set()
        for row in seq:
            if not isinstance(row["stage_id"], str) or not row["stage_id"]:
                raise ValueError("stage_id must be nonempty")
            oid = row["occurrence_id"]
            if not isinstance(oid, str) or not oid or oid in occ:
                raise ValueError("duplicate or invalid occurrence")
            occ.add(oid)
        uc = units_by_execution[execution]
        uc["planned"] += 1
        if not unit["valid"]:
            uc["invalid"] += 1
            for row in seq:
                stages[(execution,row["stage_id"])]["invalid"] += 1
            continue
        uc["valid"] += 1
        statuses = [row["status"] for row in seq]
        if any(s not in ("success","failed","not_reached") for s in statuses):
            raise ValueError("unknown terminal stage status")
        if statuses[0] == "not_reached":
            raise ValueError("valid unit must attempt its first stage")
        stopped = False
        for i, row in enumerate(seq):
            status = row["status"]
            if stopped and status != "not_reached":
                raise ValueError("later stage cannot execute after first failed stage")
            if not stopped and status == "not_reached":
                raise ValueError("unreached stage without predecessor failure")
            c = stages[(execution,row["stage_id"])]
            c["valid"] += 1
            c[status] += 1
            if i and statuses[i-1] == "success":
                prev = seq[i-1]["stage_id"]
                tr = transitions[(prev,row["stage_id"])]
                tr["attempted"] += 1
                tr["success"] += int(status == "success")
            stopped = stopped or status == "failed"
        uc["success"] += int(all(s == "success" for s in statuses))

    def rate(n,d):
        return n / d if d else None

    return {
        "protocol": "diagnostic-stage-v1",
        "units": [
            dict(execution=e, planned=c["planned"], invalid=c["invalid"],
                 valid=c["valid"], success=c["success"],
                 success_rate=rate(c["success"],c["valid"]))
            for e,c in sorted(units_by_execution.items())],
        "stages": [
            dict(execution=e,stage_id=s,valid=c["valid"],invalid=c["invalid"],
                 success=c["success"],failed=c["failed"],not_reached=c["not_reached"],
                 attempted=c["success"]+c["failed"],
                 planned_success_rate=rate(c["success"],c["valid"]),
                 attempted_success_rate=rate(c["success"],c["success"]+c["failed"]))
            for (e,s),c in sorted(stages.items())],
        "transitions": [
            dict(from_stage=a,to_stage=b,attempted=c["attempted"],
                 success=c["success"],conditional_success_rate=rate(c["success"],c["attempted"]))
            for (a,b),c in sorted(transitions.items())],
    }
