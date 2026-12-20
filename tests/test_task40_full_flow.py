import json
from workbench.artifacts.task40_flow import analyze, batch
from workbench.artifacts.episode_diagnostics import read_task40_batch


def motion(t, **truth):
    return {"event":"step", "tick":t, "spatial_truth":{"task40_interaction":truth}}


def test_ordered_chain_distinguishes_premature_start_and_transient_placement():
    rows=[
        motion(1, near_microwave=False, near_countertop=False, open=False, on_bar=True,
               held=False, inside=False, toggled_on=False, cooked=False),
        motion(2, near_microwave=True, open=False, inside=False, toggled_on=True),
        motion(3, open=True, inside=False, toggled_on=False, near_countertop=False),
        motion(4, near_countertop=True, held=False),
        motion(5, on_bar=False, held=True, inside=False),
        motion(6, held=True, inside=True),
        motion(7, held=False, inside=True),
        motion(8, held=False, inside=False),
        motion(9, held=True, inside=True),
        motion(10, held=False, inside=True),
        motion(11, held=False, inside=True),
        motion(12, held=False, inside=True, open=True),
        motion(13, held=False, inside=True, open=False, toggled_on=False),
        motion(14, held=False, inside=True, open=False, toggled_on=True, cooked=False),
        motion(15, cooked=True),
    ]
    flow=analyze([],rows,steps=15,success=False,control_hz=2.0)
    assert flow["events"]["early_start"]["first"]["tick"]==2
    assert flow["events"]["inside"]["first"]["tick"]==6
    assert flow["events"]["released_inside"]["first"]["tick"]==12
    assert flow["events"]["ready_start"]["first"]["tick"]==14
    assert [e["tick"] for e in flow["ordered"]]==[2,3,4,5,6,12,13,14,15]
    assert not flow["success"]  # no synthetic replacement for native success


def test_unknown_and_lack_of_contiguous_release_evidence():
    f=analyze([], [motion(1,held=True,inside=True),motion(2,held=False,inside=True),
                   motion(4,held=False,inside=True),motion(5,held=False,inside=True)],
             steps=5,success=False)
    assert f["events"]["released_inside"]["status"]=="unknown"
    assert f["events"]["open"]["status"]=="unknown"
    summary=batch([{"instance_id":301,"success":False,"flow":f},
                   {"instance_id":301,"success":False,"flow":None},
                   {"instance_id":302,"valid":False,"success":True}],total=3)
    assert summary["instances"]=={301:2}
    assert summary["successful"]==0 and summary["valid"]==2 and summary["invalid"]==1
    assert summary["legacy_mean"] is None
    assert next(m for m in summary["milestones"] if m["id"]=="open")["unknown"]==2


def test_historical_registered_batch_without_motion(tmp_path):
    base=tmp_path/"env01"
    (base/"json").mkdir(parents=True)
    (base/"progress").mkdir()
    def truth(t):
        values=[t>=3,False,t>=4,True,False]
        labels=["microwave_opened","popcorn_bag_in_microwave","microwave_turned_on",
                "robot_near_microwave","popcorn_bag_picked_up"]
        return [{"label":name,"satisfied":val} for name,val in zip(labels,values)]
    def conditions(t):
        return [dict(id=0,label="official",satisfied=False,ever_satisfied=False)]
    rows=[dict(action_steps=t,task_conditions=conditions(t),legacy_task_progress_status="recorded",
               legacy_task_checks=truth(t)) for t in (1,3,4,5)]
    (base/"progress/301_0.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    row=dict(key="native:env01/json/a.json",task_id=40,episode_index=1,instance_id=301,
             rollout_id=0,steps=5,success=False)
    (base/"json/a.json").write_text(json.dumps(dict(instance_id=301,rollout_id=0,steps=5,success=False,
        workbench=dict(task_conditions=conditions(5),progress_timeline="progress/301_0.jsonl",
                       legacy_task_progress=37.5))))
    report=read_task40_batch(tmp_path,[row])
    assert report["legacy_mean"]==37.5 and report["legacy_count"]==1
    f=report["rows"][0]["flow"]
    assert f["events"]["open"]["first"]["tick"]==3
    assert f["events"]["early_start"]["first"]["tick"]==4
    assert f["events"]["held"]["status"]=="unknown"
    assert not f["evidence"]["tactile"] and not f["evidence"]["spatial"]


def test_train003_temporarily_placed_then_lost_and_unavailable_clock():
    events=[motion(t, held=t<2797, inside=2210<=t<2806) for t in range(1,4858)]
    report=analyze([],events,steps=4857,success=False,control_hz=30)
    assert report["events"]["released_inside"]["first"]["tick"]==2799
    assert report["events"]["stable_inside"]["status"]=="not_observed"
    assert report["events"]["placement_lost"]["first"]["tick"]==2806
    assert report["events"]["inside_terminal"]["status"]=="not_observed"
    unknown=analyze([],events,steps=4857,success=False)
    assert unknown["events"]["stable_inside"]["status"]=="unknown"
    assert unknown["events"]["placement_lost"]["first"]["tick"]==2806


def test_stable_elapsed_seconds_inclusive_and_gaps():
    rows=[motion(t,held=t<6,inside=True) for t in range(1,38)]
    report=analyze([],rows,steps=37,success=True,control_hz=30)
    assert report["events"]["stable_inside"]["first"]["tick"]==36
    assert report["events"]["inside_terminal"]["first"]["tick"]==37
    assert report["events"]["placement_lost"]["status"]=="not_observed"
    lacking=analyze([],rows[:11]+rows[12:],steps=37,success=True,control_hz=30)
    assert lacking["events"]["stable_inside"]["status"]=="unknown"
    assert lacking["events"]["inside_terminal"]["first"]["tick"]==37


def test_four_model_30_and_50_pages_and_duplicate_keys(monkeypatch, tmp_path):
    import pytest
    from workbench.artifacts import episode_diagnostics as ed
    from workbench.artifacts.task40_flow import compact_diagnosis
    base=tmp_path/"env01"/"json"
    base.mkdir(parents=True)
    calls=[]
    def synthetic(root,row,**_):
        calls.append(row["key"])
        f=analyze([], [motion(1,held=True,inside=False), motion(2,held=True,inside=True),
            motion(3,held=False,inside=True),motion(4,held=False,inside=True),motion(5,held=False,inside=True)],
            steps=5,success=False)
        flag="observed" if row["instance_id"]%2==0 else "candidate"
        f["diagnosis"]=compact_diagnosis({"events":[{"kind":"tracking_stall","start_tick":4,"confidence":flag}],
            "coverage":{"tracking_stall":5}})
        return {"flow":f}
    monkeypatch.setattr(ed,"_full_episode",synthetic)
    for model,n in enumerate((30,50,30,50)):
        rows=[]
        for i in range(n):
            key=f"env01/json/m{model}r{i}.json"
            (tmp_path/key).write_text("{}")
            rows.append(dict(key="native:"+key,task_id=40,instance_id=i,rollout_id=i,steps=5,success=False,valid=True))
        pages=[ed.read_task40_batch(tmp_path,rows,offset=j,limit=10,include_diagnosis=True) for j in range(0,n,10)]
        assert sum(r["research_matrix"]["valid"] for r in pages)==n
        assert sum(r["research_matrix"]["motion"]["tracking_stall"]["candidate_only"] for r in pages)==n//2
        assert sum(r["research_matrix"]["motion"]["tracking_stall"]["confirmed"] for r in pages)==n//2
        assert sum(r["research_matrix"]["hold_tracking"]["unknown"] for r in pages)==n
        assert sum(r["research_matrix"]["events"]["stable_inside"]["unknown"] for r in pages)==n
        assert pages[-1]["next_offset"] is None
        assert len({r["revision"] for r in pages})==1
        assert pages[0]["job_research_matrix"] is None and pages[0]["aggregate_remaining"]==n-10
        assert pages[-1]["job_research_matrix"]["scope"]=="job"
        assert pages[-1]["job_research_matrix"]["valid"]==n and pages[-1]["aggregate_remaining"]==0
        size=len(calls);cached=ed.read_task40_batch(tmp_path,rows,limit=10,include_diagnosis=True)
        assert cached["research_matrix"]==pages[0]["research_matrix"] and len(calls)==size
        (tmp_path/rows[0]["key"][7:]).write_text("{ }")
        invalidated=ed.read_task40_batch(tmp_path,rows,limit=10,include_diagnosis=True)
        assert invalidated["revision"]!=cached["revision"] and len(calls)==size+1
        with pytest.raises(ValueError,match="重复"):
            ed.read_task40_batch(tmp_path,rows+[rows[0]],limit=10)
