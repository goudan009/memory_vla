import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from benchmarks.b1k2026.simulation.official_stage_store import state_fields,within_pose
from benchmarks.b1k2026.simulation.official_stage_certify import goal_for
from benchmarks.b1k2026.evaluation.task40_predicates import STAGE_IDS
from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState


class OfficialCertificationTests(unittest.TestCase):
    def test_restore_resets_native_particle_allocator_before_loading_scene(self):
        from benchmarks.b1k2026.simulation.official_stage_store import OfficialSceneStore
        calls=[]
        class System:
            counter=540
            def reset(self):
                calls.append('native_system_reset')
                self.counter=0
        system=System()
        robot=SimpleNamespace(name='robot')
        scene=SimpleNamespace(active_systems={'popcorn':system},objects=[SimpleNamespace(
            clear_states_cache=lambda:calls.append('clear_states_cache'))])
        env=SimpleNamespace(scene=scene,task=object(),robots=[[robot]])
        data=dict(state=dict(registry=dict(object_registry={'robot':dict(
            controller_groups={},ag_obj_constraint_params={})},system_registry={})))
        truth=dict(open=False,inside=False,on_bar=True,toggled_on=False,
                   held=False,grasp_unknown=False)
        pose={'objects':{'robot':{'position':[0.,0.,0.],'quaternion':[0.,0.,0.,1.]}},
              'robot_joints':[0.]}
        class Sim:
            scenes=[scene]
            def restore(self,paths):
                calls.append('native_scene_restore')
                if system.counter!=0:
                    raise ValueError('native particle allocator retained prior episode IDs')
            def save(self):
                return [json.dumps(data)]
            def step_physics(self):
                calls.append('physics')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'candidate.json'
            path.write_text(json.dumps(data))
            store=OfficialSceneStore(tmp,Sim(),env,robot,{})
            entry=dict(bindings={},pose_inventory=pose,truth=truth)
            stale=dict(truth,on_bar=False)
            with patch.object(store,'snapshot_path',return_value=path), \
                 patch.object(store,'observe',side_effect=[stale,truth]), \
                 patch('benchmarks.b1k2026.simulation.official_stage_store.restore_bindings'), \
                 patch('benchmarks.b1k2026.simulation.official_stage_store.pose_inventory',return_value=pose):
                result=store.probe_restore(entry,propagation_steps=1,roundtrip_atol=0,stability_atol=0)
            self.assertTrue(result['roundtrip']['passed'])
            self.assertTrue(result['stability']['passed'])
            self.assertEqual(result['roundtrip']['truth'],stale)
            self.assertEqual(result['stability']['truth'],truth)
            self.assertEqual(calls,['native_system_reset','native_scene_restore','physics',
                                    'clear_states_cache'])
            with patch.object(store,'snapshot_path',return_value=path), \
                 patch.object(store,'observe',side_effect=[truth,stale]), \
                 patch('benchmarks.b1k2026.simulation.official_stage_store.restore_bindings'), \
                 patch('benchmarks.b1k2026.simulation.official_stage_store.pose_inventory',return_value=pose):
                invalid=store.probe_restore(entry,propagation_steps=1,roundtrip_atol=0,stability_atol=0)
            self.assertFalse(invalid['stability']['passed'])

    def test_state_differences_retain_measured_values(self):
        from benchmarks.b1k2026.simulation.stage_states import compare_state
        result=compare_state(
            {'positions':[[1.,2.]],'particle_counter':270,'held':False},
            {'positions':[[1.002,2.]],'particle_counter':540,'held':True},atol=1e-4)
        self.assertFalse(result['passed'])
        self.assertAlmostEqual(result['max_abs_error'],.002)
        details={d['path']:d for d in result['details']}
        self.assertEqual(details['state/particle_counter']['expected'],270)
        self.assertEqual(details['state/particle_counter']['actual'],540)
        self.assertAlmostEqual(details['state/positions/0/0']['absolute_error'],.002)
        self.assertTrue(details['state/held']['actual'])
        # Numerical tolerance must never swallow a discrete mismatch.
        self.assertFalse(compare_state({'id':270},{'id':540},atol=1000)['passed'])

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
