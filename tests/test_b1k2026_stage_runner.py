import unittest
from benchmarks.b1k2026.evaluation.stage_runner import run_stage_unit


class FixtureBackend:
    def __init__(self, goals):
        self.goals=goals
        self.ticks=0
        self.restores=0
        self.resets=0
        self.changes=[]
    def restore(self, ref):
        self.restores+=1
    def reset_policy(self, prompt):
        self.resets+=1
    def change_prompt(self,prompt):
        self.changes.append(prompt)
    def observe(self):
        return self.ticks
    def infer_chunk(self, obs, prompt):
        return [1,1,1]
    def step(self, action):
        self.ticks+=1
        return False
    def precondition(self, stage):
        return True
    def goal(self,ref):
        return self.ticks>=self.goals[ref]


def unit():
    return dict(unit_id="u1",source_episode_id=10,state_ref="snapshot",missing=[],
        stages=[dict(stage_id=s,occurrence_id=s,goal_ref=s,prompt="task")
                for s in ("a","b")])


class StageRunnerTest(unittest.TestCase):
    def test_base_pose_configure_precedes_restore_and_terminal_receipt_survives(self):
        u=unit()
        u['stages']=u['stages'][:1]
        u['stages'][0]['stage_id']='task040_8f4e844fcf43'
        u['stage_base_pose']=dict(forward_m=.1,left_m=0,yaw_deg=0)
        backend=FixtureBackend({'a':2})
        calls=[]
        backend.configure_base_pose=lambda config: calls.append(('pose',config))
        backend.restore=lambda ref: calls.append(('restore',ref))
        backend.base_pose_receipt=dict(actual_position=[1,2,0])
        backend.door_pose_outcome=dict(angle_ge_80_any=True,native_open_any=True)
        row=run_stage_unit(u,backend,execution='independent',budgets={'a':4})
        self.assertEqual([x[0] for x in calls],['pose','restore'])
        self.assertEqual(row['stage_base_pose'],u['stage_base_pose'])
        self.assertEqual(row['stage_base_pose_receipt'],backend.base_pose_receipt)
        self.assertEqual(row['door_pose_outcome'],backend.door_pose_outcome)
        self.assertTrue(row['sequence_success'])
        backend=FixtureBackend({'a':2})
        row=run_stage_unit(u,backend,execution='independent',budgets={'a':4})
        self.assertFalse(row['valid'])
        self.assertEqual(backend.ticks,0)

    def test_continuous_no_reset(self):
        b=FixtureBackend({"a":2,"b":4})
        r=run_stage_unit(unit(),b,execution="continuous",budgets={"a":4,"b":4})
        self.assertTrue(r["sequence_success"])
        self.assertEqual((b.restores,b.resets,b.ticks),(1,1,4))
        self.assertEqual([s["steps"] for s in r["stages"]],[2,2])

    def test_timeout(self):
        b=FixtureBackend({"a":9,"b":12})
        r=run_stage_unit(unit(),b,execution="continuous",budgets={"a":3,"b":3})
        self.assertEqual([s["status"] for s in r["stages"]],["failed","not_reached"])
        self.assertFalse(r["sequence_success"])

    def test_invalid_snapshot(self):
        b=FixtureBackend({"a":0,"b":2})
        r=run_stage_unit(unit(),b,execution="continuous",budgets={"a":3,"b":3})
        self.assertFalse(r["valid"])
        self.assertEqual(b.ticks,0)

    def test_prompt_change(self):
        u=unit()
        u["stages"][1]["prompt"]="second skill"
        b=FixtureBackend({"a":2,"b":4})
        self.assertTrue(run_stage_unit(u,b,execution="continuous",budgets={"a":3,"b":3})["sequence_success"])
        self.assertEqual(b.changes,["second skill"])

class NavigationWindowBackend(FixtureBackend):
    def __init__(self, *, gate=3000, open_tick=3000, angle=0., toggle=3000,
                 done_tick=3000, missing=(), fatal_goal=None, initial_open=False):
        super().__init__({})
        self.gate,self.open_tick,self.angle,self.toggle=gate,open_tick,angle,toggle
        self.done_tick,self.missing,self.fatal_goal=done_tick,missing,fatal_goal
        self.initial_open=initial_open
        self.actions=[]
    def infer_chunk(self,obs,prompt):return [obs]
    def step(self,action):
        self.actions.append(action)
        self.ticks+=1
        return self.ticks>=self.done_tick
    def precondition(self,stage):
        from benchmarks.b1k2026.evaluation.stage_runner import NAVIGATION_STAGES
        return stage["stage_id"]==NAVIGATION_STAGES[0] or self.ticks<self.toggle
    def goal(self,ref):
        from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState
        if self.fatal_goal is not None and self.ticks==100:raise InvalidStageState(self.fatal_goal)
        return self.ticks>=self.gate if ref=="a" else self.ticks>=self.open_tick and self.angle>=87
    def goal_hold_steps(self,stage,default):return default if stage["goal_ref"]=="a" else 15
    def navigation_window_readback(self,nav_ref):
        if self.ticks in self.missing:return {}
        opened=self.initial_open or self.ticks>=self.open_tick
        return dict(strict_navigation=self.ticks>=self.gate,native_open=opened,
                    raw_hinge_deg=self.angle if opened else 0.,opening_deg=self.angle if opened else 0.,
                    toggled_on=self.ticks>=self.toggle,inside=False,held=False)


def navigation_unit():
    from benchmarks.b1k2026.evaluation.stage_runner import NAVIGATION_WINDOW,NAVIGATION_STAGES
    u=unit()
    for s,i in zip(u["stages"],NAVIGATION_STAGES):s["stage_id"]=i
    return dict(u,execution="continuous",engineering_only=True,navigation_observation_mode=NAVIGATION_WINDOW,
                budgets={"a":1560,"b":858},hold_steps=3)


def test_navigation_window_real_case_semantics_and_legacy_separation():
    from benchmarks.b1k2026.evaluation.stage_runner import run_stage_unit
    u=navigation_unit()
    # Synthetic clocks reflect six real observed case types, not trace replay.
    cases=[(dict(open_tick=838,angle=83.33),1560,2418,True,False),
           (dict(open_tick=853,angle=89.08,gate=1800),1560,2418,True,False),
           (dict(open_tick=983,angle=29.99),1560,2418,False,False),
           (dict(gate=814,toggle=766,done_tick=816),816,816,False,True),
           (dict(),1560,2418,False,False),
           (dict(missing=range(800,850)),1560,2418,None,False)]
    for kwargs,shadow_steps,steps,at80,early in cases:
        b=NavigationWindowBackend(**kwargs)
        r=run_stage_unit(u,b,execution="continuous",budgets=u["budgets"],hold_steps=3)
        o=r["navigation_observation"]
        assert r["valid"] and not r["sequence_success"] and not r["research_denominator_eligible"]
        assert r["steps"]==steps==b.ticks and r["legacy_shadow"]["steps"]==shadow_steps
        assert o["actual_steps_known"] and o["tail_steps"]==steps-shadow_steps
        assert o["raw_hinge_80"]["ever"] is at80
        assert o["premature_toggle"]["ever"] is (None if kwargs.get("missing") else early)
        assert b.actions==list(range(steps)) and b.restores==b.resets==1 and b.changes==[]
        if kwargs.get("gate")==1800:
            assert o["strict_gate"]["first_pass_tick"]==1802
            assert r["stages"][0]["status"]=="failed"
    # Strict success before full budget does not shorten the engineering run.
    b=NavigationWindowBackend(gate=100,open_tick=200,angle=88.)
    r=run_stage_unit(u,b,execution="continuous",budgets=u["budgets"],hold_steps=3)
    assert r["legacy_shadow"]["sequence_success"] and r["steps"]==2418
    assert r["navigation_observation"]["raw_80_relative_to_gate"]=="after_observed_gate"
    # Strict door already achieved at gate entry invalidates legacy only.
    b=NavigationWindowBackend(gate=200,open_tick=100,angle=89.)
    r=run_stage_unit(u,b,execution="continuous",budgets=u["budgets"],hold_steps=3)
    assert not r["legacy_shadow"]["valid"] and r["valid"] and r["steps"]==2418
    assert r["navigation_observation"]["raw_80_relative_to_gate"]=="before_observed_gate"


def test_navigation_window_invalid_initial_unknown_and_native_fault_are_conservative():
    from benchmarks.b1k2026.evaluation.stage_runner import run_stage_unit,InvalidStageState
    u=navigation_unit()
    for kwargs in (dict(initial_open=True),dict(missing=[0])):
        r=run_stage_unit(u,NavigationWindowBackend(**kwargs,angle=89.),execution="continuous",budgets=u["budgets"],hold_steps=3)
        assert not r["valid"] and r["steps"]==0
    r=run_stage_unit(u,NavigationWindowBackend(fatal_goal="unknown candidate-specific grasp truth"),
                     execution="continuous",budgets=u["budgets"],hold_steps=3)
    assert r["valid"] and not r["legacy_shadow"]["valid"] and r["steps"]==2418
    r=run_stage_unit(u,NavigationWindowBackend(fatal_goal="native backend failure"),
                     execution="continuous",budgets=u["budgets"],hold_steps=3)
    assert not r["valid"] and r["steps"]==100
    b=NavigationWindowBackend()
    def failed_step(action):raise InvalidStageState("native apply failed")
    b.step=failed_step
    r=run_stage_unit(u,b,execution="continuous",budgets=u["budgets"],hold_steps=3)
    assert not r["valid"] and r["navigation_observation"]["actual_steps"] is None
    import pytest
    def paused_step(action):raise KeyboardInterrupt("paused")
    b.step=paused_step
    with pytest.raises(KeyboardInterrupt):
        run_stage_unit(u,b,execution="continuous",budgets=u["budgets"],hold_steps=3)


def test_real_navigation_anchor_single_capture_same_hash_order_no_anchor_and_invalid():
    from benchmarks.b1k2026.evaluation.stage_runner import REAL_NAV_ANCHOR, InvalidStageState, NAVIGATION_STAGES
    class ActualContractMock:
        def __init__(self,fault=None):
            self.t=0; self.branch=None; self.restore_order=[]; self.captures=0;self.resets=0;self.fault=fault
        def restore(self,ref):
            assert ref=='snapshot'
        def reset_policy(self,prompt):
            self.resets+=1
        def observe(self):
            return self.t
        def infer_chunk(self,obs,prompt):
            a=[0.]*23;a[22]=(-1. if self.fault=='prior_close' and self.t==600 else 1.)
            return [a]
        def step(self,action):
            self.t+=1
            return None if self.fault=='unknown_termination' else False
        def real_anchor_readback(self,*args):
            if self.fault=='unknown':
                raise InvalidStageState('readback unknown')
            return dict(position=[0.,0.,0.],yaw_rad=0.,distance_m=.1 if self.t>=600 else .5,
                yaw_error_rad=.1,opening_deg=0.,open=False,toggled_on=False,inside=False,on_bar=True,held_any=False,
                registered_non_ground_contact=self.fault=='contact' and self.t==601,
                max_nonbase_speed=1. if self.fault=='moving' else 0.,right_fingers_m=[.05,.05],
                door_start_rad=0.,door_target_rad=1.55,right_command=args[-1])
        def capture_real_anchor(self,unit,row):
            self.captures+=1;assert row['tick']==650
            return dict(state_sha256='a'*64,observation=row)
        def restore_real_anchor(self,u,branch,anchor):
            self.restore_order.append((branch,anchor['state_sha256']))
            self.branch=branch
            if self.fault=='restore' and branch=='B1':
                raise InvalidStageState('roundtrip failed')
            return {},{},{}
        def navigation_window_readback(self,ref):
            return dict(raw_hinge_deg=0.,opening_deg=0.,native_open=False)
        def goal(self,ref):
            return False
        def verify_real_anchor_policy(self):pass
    u=dict(unit(),source_episode_id=8180,seed=20261224,engineering_only=True,
        navigation_observation_mode=REAL_NAV_ANCHOR,video_ref='videos/mock.mp4')
    for s,stage in zip(u['stages'],NAVIGATION_STAGES):s['stage_id']=stage
    for fault in (None,'prior_close','contact','unknown','moving','restore','unknown_termination'):
        b=ActualContractMock(fault)
        r=run_stage_unit(u,b,execution='continuous',budgets=dict(a=1560,b=858),hold_steps=3)
        o=r['navigation_observation']
        assert r['research_denominator_eligible'] is False
        if fault is None:
            assert r['valid'] and b.captures==1 and b.resets==5 and r['steps']==650+4*858
            assert b.restore_order==[(name,'a'*64) for name in ('A1','B1','B2','A2')]
            assert all(br['valid'] and br['steps']==858 and not br['door_pose_outcome']['angle_ge_80_any'] for br in o['branches'])
        elif fault=='restore':
            assert not r['valid'] and b.captures==1 and len(b.restore_order)==2 and o['branches'][0]['valid']
            assert o['branches'][1]['invalid_reason']=='roundtrip failed'
        else:
            assert not r['valid'] and b.captures==0 and not b.restore_order and o['anchor'] is None
            if fault=='unknown_termination':assert r['steps']==o['prefix_steps']==1 and not o['prefix_steps_known']
