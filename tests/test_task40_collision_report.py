"""Issue #179: pure stats, sealed terminal artifacts, registered HTTP and real MCP dispatch."""
import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmarks.b1k2026.evaluation import spatial_truth
from benchmarks.b1k2026.evaluation.common_motion import MotionRecorder
from workbench.artifacts import episode_diagnostics as ed, episode_query_index as index
from workbench.artifacts import task40_collision as rules, task40_collision_report as report


ARM = "/World/scene_0/controllable__r1pro/right_wrist"
FINGER = "/World/scene_0/controllable__r1pro/right_gripper_finger"
CAB = "/World/scene_0/cabinet_1/base_link"
OVEN = "/World/scene_0/microwave_hjjxmi_0/"
SCENE = "/World/scene_0/"
TARGETS = {"bag": "popcorn_bag_73", "microwave": "microwave_hjjxmi_0"}


def pair(robot=ARM, other=CAB, kind="external"):
    return dict(robot_link=robot, other_link=other, kind=kind)


def sensor(*p):
    return dict(available=True, pairs=list(p))


def flow(**ticks):
    events = {id:dict(status="not_observed", first=None) for _,id,_ in rules.STAGES}
    events.update({key:dict(status="not_observed", first=None) for key in ("inside","closed_inside","ready_start")})
    for key,t in ticks.items():
        events[key] = dict(status="observed", first={"tick":t, "after_tick":t-1})
    return dict(events=events, ordered=[])


def samples(steps, hits=(), missing=(), failed=()):
    return [rules.project_motion(dict(event="step", tick=t, spatial_truth={"contacts":
        dict(available=False) if t in failed else sensor(*([pair()]*2 if t in hits else []))}))
            for t in (1,*range(6,steps+1,6)) if t not in missing]


def counts(*rows):
    return rules.summarize([dict(valid=True, **r) for r in rows], {})


def test_source_and_historical_filters_do_not_relax_restore_gate(monkeypatch):
    floor="/World/scene_0/floors_hdqgyw_0/base_link"
    raw=sensor(pair(ARM,floor),pair(ARM,"/World/GroundPlane"),pair(ARM,"/robot_r1/unlisted"),
               pair(ARM,"/World/scene_0/controllable__r1pro/other"),
               pair(ARM,CAB),pair(ARM,"/flooring/panel"),pair(ARM,"/floor_lamp/link"),
               pair(ARM,"/registered/support"),pair(ARM,"/stove/z","ground"),pair(ARM,"/self","self"))
    raw["floor_roots"]=[dict(path="/registered/support",source="scene.category=floors.link")]
    monkeypatch.setattr(spatial_truth,"robot_contacts",lambda _r,**kw:copy.deepcopy(raw))
    recorded=spatial_truth.recorded_robot_contacts(None)
    assert [p["kind"] for p in recorded["pairs"]]==[
        "external","external","self","self","external","external","external","external","external","self"]
    assert spatial_truth.robot_contacts(None)["pairs"][0]["kind"]=="external"
    assert index._contact_fields(raw)[1]==sorted([(ARM,o) for o in (CAB,floor,"/World/GroundPlane","/registered/support","/stove/z","/flooring/panel","/floor_lamp/link")])
    assert index._contact_fields(sensor(pair(ARM,floor),pair(ARM,"/robot_r1/link")))==(1,[(ARM,floor)])
    assert index._contact_fields(dict(available=False))==(0,[])
    assert index._contact_fields(None)==(None,[])
    original=index.detector_sha256()
    sha=index._sha_file
    monkeypatch.setattr(index,"_sha_file",lambda p:"changed" if Path(p).name=="spatial_truth.py" else sha(p))
    assert original!=index.detector_sha256()


@pytest.mark.parametrize("robot,other,stage,want",[
    (FINGER,"/popcorn__bag.n.01_1/base_link","grasp_bag",True),
    (FINGER,"/popcorn_bag_73/base_link","nav_to_mw",True),
    (FINGER,"/popcorn_0/base_link","carry_to_mw",True),
    (ARM,"/popcorn_bag_73/base_link","grasp_bag",False),
    (FINGER,"/popcorn_maker_2/base_link","grasp_bag",False),
    (FINGER,OVEN+"link_0","open_door",True),(ARM,OVEN+"link_0","open_door",False),
    (FINGER,OVEN+"link_0_fake","open_door",False),
    (FINGER,OVEN+"base_link","place_in_mw",False),
    (FINGER,OVEN+"base_link","close_and_cook",False),
    (FINGER,OVEN+"button","close_and_cook",False),
    (ARM,OVEN+"button","close_and_cook",False),
    (FINGER,OVEN+"shelf","close_and_cook",False),
    (FINGER,CAB,"close_and_cook",False),
])
def test_expected_only_for_effector_object_link_stage(robot,other,stage,want):
    assert rules.expected((robot,other),stage)==want


def test_registered_object_beats_lookalike():
    targets=dict(bag="popcorn_bag_73",microwave="microwave_hjjxmi_0")
    assert not rules.expected((FINGER,"/popcorn_1/base_link"),"grasp_bag",targets)
    assert not rules.expected((FINGER,"/popcorn_bag_74/base_link"),"grasp_bag",targets)
    assert not rules.expected((FINGER,"/microwave_other_1/link_0"),"open_door",targets)


@pytest.mark.parametrize("prefix", ["articulated__", ""], ids=["omnigibson", "legacy"])
@pytest.mark.parametrize("targets", [TARGETS, None], ids=["bound", "fallback"])
def test_usd_target_object_names(prefix, targets):
    bag = SCENE + prefix + "popcorn_bag_73/"
    oven = SCENE + prefix + "microwave_hjjxmi_0/"
    for other, stage in [(bag + "base_link", "grasp_bag"), (bag + "label", "carry_to_mw"),
                         (oven + "link_0", "open_door")]:
        assert rules.expected((FINGER, other), stage, targets), (other, stage)


@pytest.mark.parametrize("effector,other,stage", [
    ("right_gripper_link", "articulated__popcorn_bag_74/base_link", "grasp_bag"),
    ("right_gripper_link", "articulated__microwave_other_1/link_0", "open_door"),
    ("right_gripper_link", "articulated__oven_ffitak_0/link_0", "open_door"),
    ("right_gripper_link", "unrelated__popcorn_bag_73/base_link", "grasp_bag"),
    ("right_gripper_link", "articulated__microwave_hjjxmi_0/base_link", "open_door"),
    ("right_gripper_link", "articulated__microwave_hjjxmi_0/button", "place_in_mw"),
    ("right_gripper_link", "articulated__microwave_hjjxmi_0/articulated__link_0", "open_door"),
    ("base_link", "articulated__popcorn_bag_73/base_link", "grasp_bag"),
    ("torso", "articulated__microwave_hjjxmi_0/base_link", "close_and_cook"),
    ("right_realsense_link", "articulated__microwave_hjjxmi_0/link_0", "open_door"),
])
def test_usd_target_identity_effector_and_stage_are_not_wildcards(effector, other, stage):
    robot = SCENE + "controllable__r1pro/" + effector
    assert not rules.expected((robot, SCENE + other), stage, TARGETS)


def test_run_count_dedup_gap_unavailable_and_phase_boundaries():
    r,pairs=rules.episode(42,flow(near_microwave=12),samples(42,(6,12,18,30,42),missing=(24,),failed=(36,)))
    all_=r["global_metrics"]
    assert (all_["events"],all_["longest"],all_["sustained"],all_["samples"],all_["expected_samples"])==(3,3,True,6,8)
    assert (r["stages"]["nav_to_mw"]["sustained"],r["stages"]["open_door"]["sustained"])==(False,None)
    assert r["stages"]["open_door"]["start"]==13
    assert list(pairs["global"].values())==[5]  # Duplicate manifold pair never counted twice.
    assert counts(r)["global_metrics"]["events_per_100_steps"] is None
    clean,_=rules.episode(30,flow(),samples(30,(6,12,24)))
    a=counts(clean)["global_metrics"]
    assert a["rate_events"]==2 and a["events_per_100_steps"]==pytest.approx(200/30)
    assert a["hit_frame_pct"]==50


def test_first90_landmark_and_previous_only_conditional_denominators():
    # Two reached handoffs: A has previous exposure but no early next exposure;
    # B has sustained contacts only in the NEXT phase and cannot move to exposed.
    a,_=rules.episode(240,flow(near_microwave=120,open=222),samples(240,(90,96,102,216)))
    b,_=rules.episode(240,flow(near_microwave=120),samples(240,(96,126,132,138)))
    short,_=rules.episode(55,flow(near_microwave=12),samples(55,(18,24,30)))
    unknown,_=rules.episode(240,flow(near_microwave=120),samples(240,(126,),missing=(6,)))
    result=counts(a,b,short,unknown)
    phase={x["id"]:x for x in result["stages"]}
    f=phase["nav_to_mw"]["first90"]
    assert f==dict(exposed=dict(completed=1,eligible=1,rate=1),unexposed=dict(completed=1,eligible=1,rate=1),excluded=2)
    assert phase["nav_to_mw"]["early_completions"]==1
    f=phase["open_door"]["first90"]
    assert (f["exposed"]["eligible"],f["exposed"]["completed"],f["unexposed"]["eligible"],f["unexposed"]["completed"])==(2,0,1,1)
    x=result["transitions"][0]
    assert x["exposed"]==dict(completed=1,eligible=1,rate=1)
    assert x["unexposed"]==dict(completed=0,eligible=2,rate=0)
    assert x["excluded"]==1
    assert x["exposure_tiers"]==dict(sustained=dict(eligible=1,completed=1,rate=1.),
                                  brief_only=dict(eligible=1,completed=0,rate=0.),
                                  clean=dict(eligible=1,completed=0,rate=0.))
    assert x["tier_excluded"]==1


def test_skipped_stage_is_not_a_failed_or_successful_handoff():
    f=flow(near_microwave=60, held=120, inside=180, stable_inside=216)
    a,_=rules.episode(240,f,samples(240,(108,114,120)))
    s=a["stages"]
    assert s["open_door"]["outcome"]=="skipped"
    assert s["nav_to_counter"]["start"] is None and s["grasp_bag"]["steps"]==0
    assert s["carry_to_mw"]["start"]==121 and s["carry_to_mw"]["end"]==180
    assert s["carry_to_mw"]["boundary_source"]=="inside_upper_bound"
    assert counts(a)["transitions"][0]["unexposed"]["eligible"]==0
    f["near_microwave_edges"]=[dict(tick=145,after_tick=140)]
    b,_=rules.episode(240,f,samples(240))
    assert b["stages"]["carry_to_mw"]["end"]==145
    assert b["stages"]["carry_to_mw"]["boundary_source"]=="near_microwave_reentry"


def job(root, *, steps=210, with_contacts=True, spatial_samples=None):
    (root/"env01/json").mkdir(parents=True)
    (root/"env01/progress").mkdir()
    def official(t):
        return [dict(id=0,label="native goal",satisfied=False,ever_satisfied=False)]
    conditions=("microwave_opened","popcorn_bag_in_microwave","microwave_turned_on","robot_near_microwave","robot_near_countertop","popcorn_cooked")
    prog=[dict(action_steps=t, task_conditions=official(t), legacy_task_progress_status="recorded",
               legacy_task_checks=[dict(label=k,satisfied=(k=="robot_near_microwave" and t>=96)) for k in conditions])
          for t in (1,96,steps)]
    (root/"env01/progress/301_0.jsonl").write_text("\n".join(json.dumps(x) for x in prog))
    m=MotionRecorder(root/"env01",301,0)
    for t in range(1,steps+1):
        sp=dict(task40_interaction=dict(open=t>=193,held=False,inside=False,toggled_on=False))
        if spatial_samples is not None:
            sp.update(spatial_samples.get(t, {}))
        elif with_contacts and (t==1 or t%6==0):
            ps=([pair(),pair()] if t in (6,12,18,192) else [pair("/controllable__r1pro/wheel_motor_link1","/floors_tile_0/base_link")])
            sp["contacts"]=sensor(*ps)
        m.record(t,[0.]*23,spatial_truth=sp)
    receipt=m.finish(steps)
    native=dict(instance_id=301,rollout_id=0,steps=steps,success=False,valid=True,
                workbench=dict(common_motion=receipt,action_steps=steps,task_conditions=official(steps),
                               progress_timeline="progress/301_0.jsonl",action_clock=dict(source="omnigibson_sim_step_dt",seconds_per_tick=1/30)))
    (root/"env01/json/a.json").write_text(json.dumps(native))
    identity={k:native[k] for k in ("instance_id","rollout_id","steps","success","valid")}
    manifest=dict(state="complete",task_id=40,schema="b1k2026-evaluation-v1",native_episode_keys=["env01/json/a.json"],
                  metrics=[identity],research_denominator_eligible=False)
    (root/"evaluation.json").write_text(json.dumps(manifest))
    return [dict(identity,task_id=40,key="native:env01/json/a.json",episode_index=1)], root/"env01"/receipt["relative"]


def test_report_from_sealed_trace_keeps_only_unexpected_usd_pairs(tmp_path):
    # Replay the recorded USD path format with the recorder's nested target bindings.
    bound = {role: {"object_name": name} for role, name in TARGETS.items()}
    def observed(*other_links):
        return dict(targets=bound, contacts=sensor(*(pair(FINGER, SCENE + link) for link in other_links)))

    wrong_bag = "articulated__popcorn_bag_74/base_link"
    rows, _ = job(tmp_path, spatial_samples={
        1: observed("articulated__popcorn_bag_73/base_link", "articulated__microwave_hjjxmi_0/link_0"),
        6: observed("articulated__popcorn_bag_73/label", wrong_bag),
        12: observed("articulated__popcorn_bag_73/label"),
    })
    result = report.build(tmp_path, rows)
    metrics = result["global_metrics"]
    assert (metrics["samples"], metrics["hit_frames"]) == (3, 2)
    assert result["top_pairs"] == [
        dict(robot_link=FINGER.rsplit("/", 1)[-1], other_link="articulated__microwave_hjjxmi_0/link_0", frames=1, episodes=1),
        dict(robot_link=FINGER.rsplit("/", 1)[-1], other_link=wrong_bag, frames=1, episodes=1)
    ]


def test_actual_terminal_cache_backfill_source_isolation_and_revisions(tmp_path,monkeypatch):
    root=tmp_path/"batch"; rows,trace=job(root)
    before={p:p.read_bytes() for p in root.rglob("*") if p.is_file()}
    first=report.build(root,rows)
    assert first["scope"]=="engineering" and first["rows"][0]["stages"]["open_door"]["end"]==193
    assert first["global_metrics"]["hit_frames"]==4 and first["top_pairs"][0]["episodes"]==1
    target=root/"diagnostics"/report.NAME
    stamp=target.stat().st_mtime_ns
    with monkeypatch.context() as m:
        m.setattr(ed,"_full_episode",lambda *a,**k:pytest.fail("cached reads must not parse motion or progress"))
        assert report.get(root,rows)==first
        assert list(report.backfill(tmp_path,experiment=True))==[(str(root),first["revision"],1)]
        assert target.stat().st_mtime_ns==stamp
    assert all(p.read_bytes()==data for p,data in before.items())
    trace.write_bytes(trace.read_bytes()+b"\n")  # wrong hash: not collision-free evidence
    changed=report.build(root,rows)
    assert changed["revision"]!=first["revision"] and changed["without_contacts"]==1
    assert changed["global_metrics"]["any_rate"] is None
    data=json.loads((root/"evaluation.json").read_text());data["state"]="running"
    (root/"evaluation.json").write_text(json.dumps(data))
    assert list(report.backfill(tmp_path,experiment=True))==[]
    with pytest.raises(ValueError):report.get(root,rows)



def test_large_trace_projected_without_changing_strict_ordinary_bound(tmp_path,monkeypatch):
    rows,_=job(tmp_path)
    path,native=ed._full_result_binding(tmp_path,rows[0])
    receipt=native["workbench"]["common_motion"]
    monkeypatch.setattr(ed,"MAX_TRACE",1024)
    with pytest.raises(ValueError):ed._validated_common_motion(path.parent.parent,native,receipt)
    reduced=ed._validated_common_motion(path.parent.parent,native,receipt,project=rules.project_motion)
    assert len(reduced)==native["steps"]+2 and "action" not in reduced[1]
    assert reduced[6]["contact_available"]==1

def test_terminal_worker_publishes_both_siblings_and_lazy_historical(tmp_path,monkeypatch):
    rows,_=job(tmp_path)
    monkeypatch.setattr(ed,"_REPORT_RUNNING",set());monkeypatch.setattr(ed,"_REPORT_STOP",False)
    monkeypatch.setattr(ed,"_REPORT_RETRY",ed._FlowOrderedDict())
    assert ed.request_ordered_report(tmp_path,rows,identity="terminal")
    ed._REPORT_THREAD.join(10)
    for name in (ed._REPORT_NAME,report.NAME):
        assert json.loads((tmp_path/"diagnostics"/name).read_text())["status"]=="complete"
    (tmp_path/"diagnostics"/report.NAME).unlink()
    pending=report.get(tmp_path,rows)
    assert pending["status"]=="pending"
    ed._REPORT_THREAD.join(10)
    assert report.get(tmp_path,rows)["global_metrics"]["any_rate"]==1


def test_pooled_not_average_fractions_or_truncated_top_n(tmp_path):
    r1=tmp_path/"a";r2=tmp_path/"b";jobs={"b1k2026/a":(r1,job(r1)[0]),"b1k2026/b":(r2,job(r2,with_contacts=False)[0])}
    for d,rows in jobs.values():report.build(d,rows)
    pooled=report.registered_view(list(jobs),jobs.__getitem__)
    assert pooled["total"]==2 and pooled["without_contacts"]==1
    assert pooled["global_metrics"]["any_rate"]==1 and pooled["global_metrics"]["any_eligible"]==1
    assert "rows" not in pooled and "rows" not in pooled["batches"][0]
    assert all("_pair_counts" not in b for b in pooled["batches"])
    with pytest.raises(ValueError): report.registered_view([*jobs,*jobs],jobs.__getitem__)
    tied=[["arm","common",9,3]]
    totals=rules.merge_pairs([{"global":[["arm",f"cab_{i}",10,1] for i in range(12)]+tied},
                              {"global":[["arm",f"stove_{i}",10,2] for i in range(12)]+tied}])
    pooled=rules.summarize([],totals)
    assert pooled["top_pairs"][0]==dict(robot_link="arm",other_link="common",frames=18,episodes=6)
    assert pooled["top_pairs_by_episodes"][1]["other_link"].startswith("stove_")


def test_resumed_manifest_honors_sealed_projection(tmp_path):
    rows,_=job(tmp_path)
    path=tmp_path/"evaluation.json"; m=json.loads(path.read_text())
    m["native_episode_keys"].insert(0,"env01/json/discarded.json")
    m["metrics"].insert(0,dict(m["metrics"][0],valid=False))
    m["episode_projection"]=dict(selected=[1]);path.write_text(json.dumps(m))
    assert list(report.backfill(tmp_path))[0][-1]==1
    assert report.get(tmp_path,rows)["total"]==1
    m["episode_projection"]=dict(selected=[1,1]);path.write_text(json.dumps(m))
    with pytest.raises(ValueError):list(report.backfill(tmp_path))


def test_registered_http_and_mcp_serialization(tmp_path,monkeypatch):
    # Use actual HTTP route and real decorated MCP dispatch; no production services.
    from workbench.api.server import Handler
    from workbench.mcp import server
    rows,_=job(tmp_path);report.build(tmp_path,rows)
    run="b1k2026/abc123def456"; results=[]
    stored=dict(id=run.split("/")[1],kind="b1k2026_websocket",task_id="make_microwave_popcorn",
                output=str(tmp_path),native_episode_keys=["env01/json/a.json"],native_metrics=rows)
    manager=SimpleNamespace(root=tmp_path,snapshot_for=lambda x,kind:stored if x==stored["id"] else None)
    def http(route):
        ctx=SimpleNamespace(path=route,launch_manager=manager,benchmark_manager=None,
                            _json=lambda value,status=200:results.append((status,json.loads(json.dumps(value,allow_nan=False)))))
        Handler.do_GET(ctx);return results[-1]
    status, api=http("/api/task40-collisions?run="+run)
    assert status==200 and api["status"]=="complete" and "rows" not in api and "_pair_counts" not in api
    assert http("/api/task40-collisions?run="+run+"&rows=1")[1]["rows"][0]["key"]==rows[0]["key"]
    assert http("/api/task40-collisions?run="+run+"&run="+run)[0]==400
    assert http("/api/task40-collisions?run=b1k2026/not-registered")[0]==400
    monkeypatch.setattr(server.operations.jobs,"_find",AsyncMock(return_value=stored))
    async def fake(path,params):
        from urllib.parse import urlencode
        assert path=="/api/task40-collisions"
        return http(path+"?"+urlencode(params))[1]
    monkeypatch.setattr(server.operations.workbench,"_request",fake)
    ask=lambda **kw:asyncio.run(server.results_query(view="collision_report",job_id=stored["id"],**kw))
    assert ask()["global_metrics"]==api["global_metrics"]
    assert ask()["self_collision"]==api["self_collision"]
    assert ask(field="top_self_pairs")["items"]==api["top_self_pairs"]
    assert ask(field="unclassified_external_objects")["items"]==api["unclassified_external_objects"]
    assert ask(field="rows",limit=1)["items"][0]["global_metrics"]["sustained"]
    assert len(ask(field="stages",limit=2)["items"])==2
    assert ask(episode_key=rows[0]["key"])["ok"] is False
    assert ask(field="unsanctioned")["ok"] is False
