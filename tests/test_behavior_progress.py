import math
import unittest
from workbench.artifacts.failure_timeline import analyze, legacy_truth
from workbench.artifacts.r1pro_control_pose import NAMES, INTERLEAVED_NAMES, layout, historical_layout

def row(t,x=0.,truth=None,bag=(1.,0.,.5),command=0.):
    a=[0.]*23;a[0]=command
    return dict(tick=t,action=a,robot_pose=dict(position=[0.,0.,0.],quaternion=[0.,0.,0.,1.]),
        eef={s:dict(position=[x,0.,.5]) for s in ("left","right")},
        targets={"bag":dict(position=list(bag),reference="object_origin"),
                 "microwave":dict(position=[0.,0.,.5],reference="object_origin")},
        truth=truth or {})

class BehaviorTests(unittest.TestCase):
    def test_historical_mapping_is_evidence_not_truth(self):
        controls=layout(INTERLEAVED_NAMES);samples=[]
        for t in range(200):
            a=[0.]*23;q=[0.]*28
            for c in controls:
                if c["kind"]!="angle":continue
                v=.55*math.sin(t*(.021+.0061*c["index"])+c["index"]*.37)
                v=max(math.radians(c["lower"]),min(math.radians(c["upper"]),v))
                a[c["index"]]=q[c["state_indices"][0]]=v
            samples.append(dict(tick=t,q=q,action=a))
        mapped,audit=historical_layout(samples)
        self.assertEqual(audit["candidate_layout"],"interleaved")
        self.assertEqual(audit["status"],"candidate_supported",msg=str(audit))
        self.assertEqual(mapped,controls)
        self.assertEqual(historical_layout([dict(tick=t,q=[0.]*28,action=[0.]*23) for t in range(200)])[0],None)
        self.assertEqual(layout(INTERLEAVED_NAMES)[15]["state_indices"],[11])
    def test_legacy_all_checks_preserve_semantics(self):
        labels={"robot_near_microwave":True,"robot_near_countertop":False,"microwave_opened":True,
            "popcorn_bag_picked_up":True,"popcorn_bag_in_microwave":False,"microwave_closed":False,
            "microwave_turned_on":False,"popcorn_cooked":False}
        z=legacy_truth(dict(legacy_task_progress_status="recorded",legacy_task_checks=[dict(label=k,satisfied=v) for k,v in labels.items()]))
        self.assertEqual(z["on_bar"],False)
        self.assertNotIn("held",z)
        self.assertTrue(z["near_microwave"])
    def test_idle_and_oscillation_are_candidate_events(self):
        rows=[row(t,truth=dict(open=False,inside=False,toggled_on=False)) for t in range(1,361)]
        out=analyze(rows,steps=360,success=False)
        e=next(e for e in out["events"] if e["kind"]=="behavior_idle")
        self.assertEqual(e["confidence"],"candidate")
        self.assertIsNone(out["first_observed_event_id"])
        rows=[row(t,x=.045*math.sin(t*.14),truth=dict(open=False,inside=False,toggled_on=False)) for t in range(1,361)]
        out=analyze(rows,steps=360,success=False)
        self.assertTrue(any(e["kind"]=="behavior_oscillation" for e in out["events"]))
    def test_no_behavior_in_success_or_unobserved_windows(self):
        rows=[row(t,truth=dict(open=False,inside=False,toggled_on=False)) for t in range(1,361)]
        self.assertFalse(any(e["kind"].startswith("behavior_") for e in analyze(rows,steps=360,success=True)["events"]))
        rows=[row(t) for t in range(1,361)]
        self.assertFalse(any(e["kind"].startswith("behavior_") for e in analyze(rows,steps=360,success=False)["events"]))
    def test_placement_uses_observed_approach_beyond_origin_threshold(self):
        rows=[row(t,truth=dict(open=True,inside=False,on_bar=t<20,near_microwave=t>=180),
                  bag=(max(.42,1.5-t*.004),0,.5+(.05 if t>=20 else 0))) for t in range(1,301)]
        out=analyze(rows,steps=300,success=False)
        e=next(e for e in out["events"] if e["kind"]=="placement_attempt_unfinished")
        self.assertEqual(e["evidence"]["near_microwave_observed_tick"],180)
        self.assertGreater(e["evidence"]["min_bag_microwave_origin_distance_m"],.35)

    def test_bag_transport_without_placement(self):
        rows=[row(t,truth=dict(open=True,inside=False,on_bar=t<20),bag=(max(.2,1.-t*.004),0,.5+(.05 if t>=20 else 0))) for t in range(1,301)]
        out=analyze(rows,steps=300,success=False)
        e=next(e for e in out["events"] if e["kind"]=="placement_attempt_unfinished")
        self.assertEqual(e["confidence"],"candidate")
        self.assertTrue(any(m["kind"]=="bag_left_support" for m in out["execution_milestones"]))
        self.assertIsNone(out["physical_outcome"]["states"]["held"]["last"])

if __name__=="__main__":unittest.main()
