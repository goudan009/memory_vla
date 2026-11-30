import unittest
from benchmarks.b1k2026.simulation.official_stage_store import state_fields,within_pose
from benchmarks.b1k2026.simulation.official_stage_certify import goal_for
from benchmarks.b1k2026.evaluation.task40_predicates import STAGE_IDS
from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState


class OfficialCertificationTests(unittest.TestCase):
    def test_native_required_state(self):
        robot=dict(controller_groups={'arm':{'goal':[1.]}},ag_obj_constraint_params={},
            joint_pos=[1.],non_kin={})
        data=dict(state=dict(registry=dict(object_registry={'robot':robot},system_registry={'popcorn':{'n_particles':270}})))
        state=state_fields(data,'robot')
        self.assertEqual(state['system_registry']['popcorn']['n_particles'],270)
        self.assertEqual(state['objects']['robot']['joint_pos'],[1.])
        del robot['controller_groups']
        with self.assertRaises(InvalidStageState):
            state_fields(data,'robot')

    def test_pose_gate(self):
        self.assertTrue(within_pose({'p':1e-6},1e-4))
        self.assertFalse(within_pose({'p':1e-3},1e-4))
        self.assertFalse(within_pose({},1e-4))

    def test_navigation_uses_official_end_boundary(self):
        request=dict(stage_id=STAGE_IDS[0],end_action_index_exclusive=780)
        frames={'780':dict(robot_pose=dict(position=[1.,2.,3.],quaternion=[0.,0.,0.,1.]))}
        goal=goal_for(request,frames,dict(position_tolerance_m=.1,yaw_tolerance_rad=.1))
        self.assertEqual(goal['navigation']['xy'],[1.,2.])
        self.assertEqual(goal['navigation']['source_frame'],780)
        with self.assertRaises(KeyError):
            goal_for(request,{},dict(position_tolerance_m=.1,yaw_tolerance_rad=.1))
        self.assertEqual(goal_for(dict(stage_id=STAGE_IDS[1]),{},{}),dict(stage_id=STAGE_IDS[1]))
