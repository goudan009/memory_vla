"""Task40 sampled unexpected contacts. No simulator, scoring or SQLite dependency."""
from collections import Counter, defaultdict
import re

from .episode_query_index import _contact_fields

SCHEMA = "task40-collision-report-v1"
STAGES = (
    ("nav_to_mw", "near_microwave", "接近微波炉"),
    ("open_door", "open", "打开炉门"),
    ("nav_to_counter", "near_countertop", "接近放袋台面"),
    ("grasp_bag", "held", "真实持袋"),
    ("carry_to_mw", "return_near_microwave", "持袋返回微波炉"),
    ("place_in_mw", "stable_inside", "松爪并在炉内稳定放置"),
    ("close_and_cook", "cooked", "关门、启动并熟化"),
)
IDS = tuple(s[0] for s in STAGES)
WINDOW = 90
TOP = 12
DEFINITIONS = dict(
    stages=[dict(id=i, end_milestone=e, label=l) for i, e, l in STAGES],
    sampling=dict(modality="rigid_contact_pairs", nominal_hz=[5,6], nominal_control_hz=30,
                  scheduled_control_ticks="tick 1 and multiples of 6", sustained_min_samples=3,
                  first_window_control_steps=WINDOW, measures_force=False, causal=False),
    boundary="Control steps are 1-based; the milestone sample belongs to the outgoing stage. "
             "Next stage starts at t+1. Carry ends on a new near-microwave edge after native held, or "
             "at first inside as a labeled upper bound when the separate arrival was not observed. "
             "Stable_inside is verified free placement. "
             "Cooking requires closed_inside -> ready_start -> cooked. Later evidence can start a "
             "later interval; skipped milestones earn no completion or transition denominator.",
    contact="5–6 Hz sampled rigid contacts, not impact force, severity, continuous time or causation. "
            "Finger/gripper on popcorn or oven door is expected; oven body/button only in close_and_cook.",
    event="One uninterrupted run of any unexpected pair(s), once per sample; empty, unknown or a "
          "missed scheduled tick breaks it. >=3 consecutive positive samples is sustained (~0.5 s). "
          "Stage runs restart at entry; the whole-episode run does not.",
    rates="Any/sustained rates use episodes with classifiable exposure. Zero requires nonempty "
          "complete sampling. Frame percentage uses measured frames only. Events/100 steps uses "
          "fully measured intervals, with its own event count and control-step denominator.",
    fixed_window="Landmark comparison: all first 90 control steps in this stage, all scheduled samples, "
                 "known stage outcome. Short stages and incomplete windows are excluded, never padded.",
    transition="Next-stage completion, conditional on a directly observed handoff, a known next "
               "outcome and classifiable exposure in the previous stage only. Descriptive, not causal.",
)
_MICROWAVE = re.compile(r"microwave(?:[._].*)?$", re.I)
_POPCORN = re.compile(r"popcorn(?:__?bag)?(?:\.n\.\d+_?\d*|_(?:[a-z]{6}_)?\d+)?$", re.I)
_BODY = re.compile(r"(?:base_link|body|link_1|(?:.*_)?(?:button|switch|knob)(?:_.*)?)$", re.I)


def expected(pair, stage, targets=None):
    robot, other = pair
    effector = robot.rsplit("/", 1)[-1].lower()
    if not any(s in effector for s in ("finger", "gripper")):
        return False
    parts = other.lower().strip("/").split("/")
    # OG prefixes object prims, but spatial_truth binds the registry name.
    # Only normalize object comparisons; microwave link/stage checks use the raw link.
    names = [part.removeprefix("articulated__") for part in parts]
    targets = targets or {}
    bag = targets.get("bag")
    if (any(_POPCORN.fullmatch(p) and (not bag or p == bag or "bag" not in p)
            for p in names) or (bag and bag in names)):
        return True
    for i, part in enumerate(names):
        oven = targets.get("microwave")
        if (part == oven if oven else _MICROWAVE.fullmatch(part)) and i + 1 < len(parts):
            link = parts[i + 1]
            return link == "link_0" or (stage == "close_and_cook" and bool(_BODY.fullmatch(link)))
    return False


def project_motion(row):
    """Keep only the task truth and one deduplicated, measured contact sample."""
    sp = row.get("spatial_truth") or {}
    av, pairs = _contact_fields(sp.get("contacts"))
    return dict(event=row["event"], tick=row["tick"],
                spatial_truth={"task40_interaction": sp.get("task40_interaction") or {}},
                targets={k:v["object_name"].lower() for k,v in (sp.get("targets") or {}).items()
                         if k in ("bag","microwave") and isinstance(v, dict) and isinstance(v.get("object_name"), str)},
                contact_available=av, pairs=pairs)


def _spans(flow, steps):
    # Prefer the verified sequential edge over a pre-entry observation. After
    # a jump, independent edges may locate time but never fill missed stages.
    events = flow["events"]
    strict = {ev["id"]: ev for ev in flow["ordered"]}
    hold = strict.get("held") or events.get("held", {}).get("first")
    inside = strict.get("inside") or events.get("inside", {}).get("first")
    arrivals = [e for e in flow.get("near_microwave_edges", ()) if hold and
                e["tick"] > hold["tick"] and e["after_tick"] >= hold["tick"]]
    arrival = min(arrivals, key=lambda e:e["tick"]) if arrivals else None
    proxy = not arrival or (inside and inside["tick"] < arrival["tick"])
    arrival = inside if proxy else arrival
    carry_source = "inside_upper_bound" if proxy else "near_microwave_reentry"
    edges = []
    for i, (_, key, _) in enumerate(STAGES):
        ev = arrival if i == 4 else strict.get(key) or events.get(key, {}).get("first")
        if ev:
            edges.append((ev["tick"], i, ev.get("after_tick", -1)))
    spans = {}
    active, start = 0, 1
    for tick, idx, after in sorted(edges):
        if idx < active or tick < start-1 or tick > steps:
            continue
        # This stage's transition must lie after entry. In particular a coarse
        # progress checkpoint straddling the previous edge is ambiguous.
        witnessed = idx == active and after >= start-1
        if idx == len(STAGES)-1:
            chain = [strict.get(k) or events.get(k, {}).get("first")
                     for k in ("closed_inside", "ready_start", "cooked")]
            if not (all(chain) and start <= chain[0]["tick"] < chain[1]["tick"] < tick
                    and chain[1].get("after_tick", -1) >= chain[0]["tick"]
                    and chain[2].get("after_tick", -1) >= chain[1]["tick"]):
                continue
        status = "completed" if witnessed else "skipped"
        spans[IDS[active]] = (start, tick, status)
        for j in range(active+1, idx+1):
            spans[IDS[j]] = (None, None, "skipped")
        active, start = idx + 1, tick + 1
    if active < len(IDS):
        event = events.get(STAGES[active][1], {})
        if active == 4 and flow.get("last_away_tick", -1) >= start:
            event = events.get("inside", {})
        # A late cooked or held flag is not proof of the required ordered edge.
        outcome = "not_completed" if event.get("status") == "not_observed" else "unknown"
        spans[IDS[active]] = (start, steps, outcome)
    return spans, carry_source if arrival else None


def _meter():
    return dict(samples=0, expected_samples=0, hit_frames=0, events=0, longest=0)


def _observe(meter, available, hit, streak):
    meter["expected_samples"] += 1
    if available != 1:
        return 0
    meter["samples"] += 1
    if not hit:
        return 0
    meter["hit_frames"] += 1
    meter["events"] += int(not streak)
    streak += 1
    meter["longest"] = max(meter["longest"], streak)
    return streak


def _negative(m):
    return False if m["samples"] and m["samples"] == m["expected_samples"] else None


def _finish(m, steps):
    complete = m["samples"] and m["samples"] == m["expected_samples"]
    return dict(**m, steps=steps,
                hit_frame_pct=100*m["hit_frames"]/m["samples"] if m["samples"] else None,
                events_per_100_steps=100*m["events"]/steps if complete and steps else None,
                any=True if m["hit_frames"] else _negative(m),
                sustained=True if m["longest"] >= 3 else _negative(m))


def _pair_key(pair):
    robot, other = pair
    # Drop the environment namespace, not the object or its link identity.
    other = re.split(r"(?:^|/)scene_\d+/", other, maxsplit=1)[-1].lstrip("/")
    return robot.rsplit("/", 1)[-1], other


def episode(steps, flow, motion):
    spans, carry_source = _spans(flow, steps)
    samples = {r["tick"]: r for r in motion if r["contact_available"] is not None}
    intervals = [(a,b,k) for k,(a,b,_) in spans.items() if a is not None and a<=b]
    global_meter, global_streak = _meter(), 0
    meters = {k: _meter() for k in spans}
    windows = {k: _meter() for k in spans}
    streaks = defaultdict(int)
    pairs = defaultdict(Counter)
    # Tick 1, then multiples of 6 are the recorder's scheduled samples. Missing
    # expected samples break runs; the five ordinary unsampled ticks do not.
    ticks = sorted({1, *range(6, steps+1, 6), *samples})
    cursor = 0
    for t in ticks:
        while cursor < len(intervals) and t > intervals[cursor][1]:
            cursor += 1
        stage = intervals[cursor][2] if cursor < len(intervals) and intervals[cursor][0] <= t else None
        r = samples.get(t, {})
        av = r.get("contact_available")
        hits = {_pair_key(p) for p in r.get("pairs", ()) if not expected(p, stage, r.get("targets"))}
        global_streak = _observe(global_meter, av, bool(hits), global_streak)
        pairs["global"].update(hits)
        if stage:
            streaks[stage] = _observe(meters[stage], av, bool(hits), streaks[stage])
            pairs[stage].update(hits)
            if t < spans[stage][0]+WINDOW:
                _observe(windows[stage], av, bool(hits), 0)
    stages = {}
    for k, (start,end,outcome) in spans.items():
        length = 0 if start is None else max(0, end-start+1)
        m = _finish(meters[k], length)
        w = windows[k]
        first90 = (bool(w["hit_frames"]) if length >= WINDOW and w["samples"] and
                   w["samples"] == w["expected_samples"] else None)
        stages[k] = dict(**m, start=start, end=end, outcome=outcome, first90=first90)
    if "carry_to_mw" in stages:
        stages["carry_to_mw"]["boundary_source"] = carry_source
    return dict(global_metrics=_finish(global_meter, steps), stages=stages), pairs


def _group():
    return dict(completed=0, eligible=0, rate=None)


def _record(group, outcome):
    group["eligible"] += 1
    group["completed"] += int(outcome == "completed")


def _rate(n, d):
    return n/d if d else None


def _counts(items):
    totals = Counter()
    for values in items:
        totals["intervals"] += 1
        for k in ("samples", "expected_samples", "hit_frames", "events", "steps"):
            totals[k] += values[k]
        for k in ("any", "sustained"):
            if values[k] is not None:
                totals[k+"_eligible"] += 1
                totals[k+"_episodes"] += int(values[k])
        if values["samples"] and values["samples"] == values["expected_samples"]:
            totals["rate_events"] += values["events"]
            totals["rate_control_steps"] += values["steps"]
    data = {k:totals[k] for k in ("intervals","samples","expected_samples","hit_frames","events","steps",
                                  "rate_events","rate_control_steps","any_eligible","any_episodes",
                                  "sustained_eligible","sustained_episodes")}
    return dict(**data, any_rate=_rate(totals["any_episodes"], totals["any_eligible"]),
                sustained_rate=_rate(totals["sustained_episodes"], totals["sustained_eligible"]),
                events_per_100_steps=_rate(100*totals["rate_events"], totals["rate_control_steps"]),
                hit_frame_pct=_rate(100*totals["hit_frames"], totals["samples"]))


def summarize(rows, pair_totals):
    """Counts pool exactly: pair_totals retains the untruncated batch tail."""
    stages, transitions = [], []
    def groups(rows, exposure, outcome):
        out = {k:_group() for k in ("exposed", "unexposed")}
        unknown = 0
        for r in rows:
            x, y = exposure(r), outcome(r)
            if x is None or y not in ("completed", "not_completed"):
                unknown += 1
            else:
                _record(out["exposed" if x else "unexposed"], y)
        for v in out.values():
            v["rate"] = _rate(v["completed"], v["eligible"])
        return dict(**out, excluded=unknown)

    def top(scope, *, by_episodes=False):
        first, second = (3, 2) if by_episodes else (2, 3)
        ordered = sorted(pair_totals.get(scope, []), key=lambda p:(-p[first],-p[second],p[0],p[1]))
        return [dict(robot_link=r, other_link=o, frames=n, episodes=e) for r,o,n,e in ordered[:TOP]]
    valid = [r for r in rows if r.get("valid") is True]
    measured = [r for r in valid if "global_metrics" in r]
    for i, key in enumerate(IDS):
        idx = [r["stages"][key] for r in measured if key in r["stages"]]
        intervals = [r for r in idx if r["steps"]]
        stages.append(dict(id=key, **_counts(intervals),
                           short_windows=sum(r["steps"]<WINDOW for r in intervals),
                           early_completions=sum(r["steps"]<WINDOW and r["outcome"]=="completed" for r in intervals),
                           skipped=sum(r["outcome"]=="skipped" for r in idx),
                           outcome_unknown=sum(r["outcome"]=="unknown" for r in idx),
                           first90=groups(intervals, lambda r:r["first90"], lambda r:r["outcome"]),
                           top_pairs=top(key)))
        if i:
            prev = IDS[i-1]
            handoffs = [(a,b) for row in measured if (a:=row["stages"].get(prev)) and
                        a["outcome"]=="completed" and a["steps"] and (b:=row["stages"].get(key))
                        and b["steps"] and b["start"]==a["end"]+1]
            transitions.append(dict(previous=prev, next=key, **groups(handoffs,
                lambda ab:ab[0]["sustained"], lambda ab:ab[1]["outcome"])))
    return dict(schema=SCHEMA, definitions=DEFINITIONS, total=len(rows), valid=len(valid),
                invalid=sum(r.get("valid") is False for r in rows),
                validity_unknown=sum(r.get("valid") is None for r in rows),
                without_contacts=sum(not r.get("global_metrics", {}).get("samples") for r in valid),
                global_metrics=_counts(r["global_metrics"] for r in measured),
                stages=stages, transitions=transitions, top_pairs=top("global"),
                top_pairs_by_episodes=top("global", by_episodes=True))


def merge_pairs(parts):
    """Exact sufficient counts across independent episodes or disjoint registered jobs."""
    totals = defaultdict(lambda:defaultdict(lambda:[0,0]))
    for part in parts:
        for scope, entries in part.items():
            for r,o,n,e in entries:
                value = totals[scope][(r,o)]
                value[0] += n
                value[1] += e
    return {k:[[r,o,*v] for (r,o),v in sorted(counter.items())] for k,counter in totals.items()}
