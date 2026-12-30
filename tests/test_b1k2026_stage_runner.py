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
