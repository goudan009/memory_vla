import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.b1k2026.evaluation.isaac_stage_backend import IsaacStageBackend
from benchmarks.b1k2026.evaluation.stage_runner import run_stage_unit
from test_b1k2026_stage_runner import unit

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'native torch required; no simulator is launched')
class IsaacBackendContractTests(unittest.TestCase):
    def pose_fixture(self):
        import json
        from benchmarks.b1k2026.evaluation.isaac_stage_backend import apply_stage_base_pose
        class Robot(SimpleNamespace):
            @property
            def aabb(self): return self.p-.1,self.p+.1
        robot = Robot(name='robot', base_idx=torch.arange(6))
        robot.p = torch.tensor([1., 2., .1], dtype=torch.float64)
        robot.q = torch.tensor([0., 0., 2**-.5, 2**-.5], dtype=torch.float64)
        robot.j = torch.zeros(28, dtype=torch.float64)
        robot.controllers = {'base': ('base', 0)}
        robot.controller_state = dict(goal=[0.,0.,.00855], filled=True)
        robot.background = dict(n_particles=1,particle_counter=1,positions=[[0.,0.,0.]],orientations=[[0.,0.,0.,1.]],lin_velocities=[[0.,0.,0.]],ang_velocities=[[0.,0.,0.]],scales=[[1.,1.,1.]],min_scale=[1.,1.,1.],max_scale=[1.,1.,1.])
        robot.jv=[0.]*28
        robot.gripper_filters={n:dict(current_idx=0,fully_filled=True,past_samples=[[0.,0.] for _ in range(5)])
            for n in ('gripper_left','gripper_right')}
        robot.get_position_orientation = lambda **kw: (robot.p.clone(), robot.q.clone())
        robot.get_joint_positions = lambda: robot.j.clone()
        def move(p, q, **kw):
            self.assertEqual(kw, dict(frame='world'))
            robot.p, robot.q = p.clone(), q.clone()
            robot.j[:3] = p
        robot.set_position_orientation = move
        robot.clear_states_cache = lambda: None
        obj = SimpleNamespace(name='microwave', clear_states_cache=lambda: None,
            get_position_orientation=lambda: (torch.zeros(3), torch.tensor([0.,0.,0.,1.])))
        obj.p=torch.zeros(3)
        obj.get_position_orientation=lambda: (obj.p.clone(),torch.tensor([0.,0.,0.,1.]))
        obj.aabb=(torch.tensor([-1.,-1.,-1.]),torch.tensor([1.,1.,1.]))
        bag=SimpleNamespace(aabb=obj.aabb)
        bar=SimpleNamespace(aabb=obj.aabb)
        class MacroPhysicalParticleSystem:
            name='popcorn'; n_particles=1;particle_idns=[0];particle_contact_radius=.01
            def get_particles_position_orientation(self):
                return torch.tensor(robot.background['positions']),torch.tensor(robot.background['orientations'])
        system=MacroPhysicalParticleSystem()
        scene = SimpleNamespace(objects=[robot, obj],active_systems={'popcorn':system})
        env = SimpleNamespace(scene=scene, robots=[[robot]])
        def saved():
            objects = {'robot':dict(joint_pos=robot.j.tolist(), joint_vel=robot.jv,
                controller_groups={'base':dict(robot.controller_state), **{n:dict(vel_filter=f) for n,f in robot.gripper_filters.items()}}, ag_obj_constraint_params={}, non_kin={}),
                'microwave':dict(joint_pos=[0.], joint_vel=[0.], non_kin={})}
            return [json.dumps(dict(state=dict(object_registry=objects, system_registry={'popcorn':robot.background})))]
        sim = SimpleNamespace(save=saved, ticks=0, get_sim_step_dt=lambda:1/30,
            get_physics_dt=lambda:1/120,get_rendering_dt=lambda:1/30)
        def tick():
            sim.ticks += 1
            for f in robot.gripper_filters.values(): f['current_idx']=(f['current_idx']+1)%5
        sim.step_physics = tick
        from copy import deepcopy
        sim.dump_state = lambda: deepcopy((robot.p,robot.q,robot.j,robot.controller_state,robot.background))
        def load(state):
            robot.p,robot.q,robot.j,robot.controller_state,robot.background = deepcopy(state)
        sim.load_state = load
        store = SimpleNamespace(robot=robot, sim=sim, env=env)
        predicates = SimpleNamespace(robot=robot, goals={'door':dict(stage_id='task040_8f4e844fcf43')},
            objects={'microwave':obj,'bag':bag,'bar':bar}, truth=lambda ref:dict(open=False,held=False,inside=False,on_bar=True,toggled_on=False))
        # CPU mock of the actual contact API schema, never a native result.
        contact = dict(available=True,pairs=[],source='RigidContactAPI.current_only',sensor_rows=2,robot_link_count=2)
        def apply(*args):
            import sys
            view=SimpleNamespace(dump_state=lambda *a:deepcopy(robot.controller_state),
                load_state=lambda *a:setattr(robot,'controller_state',deepcopy(a[-1])))
            with patch.dict(sys.modules,{'omnigibson.controllers.controller_view':SimpleNamespace(ControllerView=view),
                'omnigibson.systems.macro_particle_system':SimpleNamespace(MacroPhysicalParticleSystem=MacroPhysicalParticleSystem)}), patch('benchmarks.b1k2026.evaluation.isaac_stage_backend.microwave_door_readback',side_effect=lambda obj: dict(angle_rad=getattr(obj, 'test_hinge', 0.))):
                return apply_stage_base_pose(*args)
        return apply, store, predicates, contact

    def test_base_pose_all_seven_conditions_physically_move_readback_and_preserve_joints(self):
        from benchmarks.b1k2026.evaluation.stage_runner import BASE_POSE_CONDITIONS
        for values in BASE_POSE_CONDITIONS:
            with self.subTest(values=values):
                apply,store,predicates,contact = self.pose_fixture()
                config = dict(zip(('forward_m','left_m','yaw_deg'), values))
                with patch('benchmarks.b1k2026.evaluation.spatial_truth.robot_contacts', return_value=contact):
                    receipt = apply(store,predicates,config)
                self.assertEqual(store.sim.ticks,4)
                self.assertAlmostEqual(receipt['actual_position'][0],1-values[1])
                self.assertAlmostEqual(receipt['actual_position'][1],2+values[0])
                self.assertEqual(receipt['nonbase_joint_max_error_rad'],0.)
                self.assertTrue(receipt['state_fields']['passed'])
                self.assertEqual(receipt['control_steps'],0)
                self.assertEqual([r['tick'] for r in receipt['contact_ticks']],[1,2,3,4])
                self.assertEqual(receipt['initial_truth'],receipt['final_truth'])

    def test_base_pose_setter_controller_reset_is_restored_before_physics(self):
        apply,store,predicates,contact=self.pose_fixture()
        move=store.robot.set_position_orientation
        def resetting(*a,**kw):
            move(*a,**kw)
            store.robot.controller_state=dict(goal=[0.,0.,0.],filled=False)
        store.robot.set_position_orientation=resetting
        with patch('benchmarks.b1k2026.evaluation.spatial_truth.robot_contacts',return_value=contact):
            receipt=apply(store,predicates,dict(forward_m=0.,left_m=0.,yaw_deg=0.))
        self.assertTrue(receipt['immediate_state_fields']['passed'])
        self.assertEqual(store.robot.controller_state,dict(goal=[0.,0.,.00855],filled=True))

    def test_base_pose_setter_nonbase_mutation_rejected_before_propagation(self):
        apply,store,predicates,contact=self.pose_fixture()
        move=store.robot.set_position_orientation
        def corrupt(*a,**kw):
            move(*a,**kw)
            store.robot.j[8]=.1
        store.robot.set_position_orientation=corrupt
        from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState
        with patch('benchmarks.b1k2026.evaluation.spatial_truth.robot_contacts',return_value=contact):
            with self.assertRaisesRegex(InvalidStageState,'immediate'):
                apply(store,predicates,dict(forward_m=0.,left_m=0.,yaw_deg=0.))
        self.assertEqual(store.sim.ticks,0)

    def test_base_pose_local_particle_motion_does_not_require_nested_restore(self):
        apply,store,predicates,contact=self.pose_fixture()
        tick=store.sim.step_physics
        def dynamic():
            tick()
            store.robot.background['positions'][0][0]+=.01
            store.robot.background['lin_velocities'][0][0]+=.2
            store.robot.background['ang_velocities'][0][0]+=1.
        store.sim.step_physics=dynamic
        with patch('benchmarks.b1k2026.evaluation.spatial_truth.robot_contacts',return_value=contact):
            receipt=apply(store,predicates,dict(forward_m=.1,left_m=0.,yaw_deg=0.))
        self.assertEqual([r['dynamics']['positions'][0][0] for r in receipt['particle_samples']],
                         [0.,0.,.01,.02,.03,.04])
        self.assertEqual(receipt['particle_contact_isolation'],'unknown')
        self.assertEqual(receipt['reference_physics_steps'],0)
        self.assertTrue(receipt['state_fields']['passed'])
        self.assertFalse(receipt['solver_rng_equivalence_verified'])

    def test_base_pose_hinge_and_joint_drift_rejected_without_boolean_change(self):
        import json
        from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState
        for field in ('joint','hinge'):
            with self.subTest(field=field):
                apply,store,predicates,contact=self.pose_fixture()
                sim,oven=store.sim,predicates.objects['microwave']
                save,tick=sim.save,sim.step_physics
                oven.test_hinge=oven.test_joint=0.
                def read():
                    doc=json.loads(save()[0])
                    doc['state']['object_registry']['microwave']['joint_pos']=[oven.test_joint]
                    return [json.dumps(doc)]
                def step():
                    tick()
                    attr='test_joint' if field=='joint' else 'test_hinge'
                    setattr(oven,attr,getattr(oven,attr)+.0025)
                sim.save=read;sim.step_physics=step
                with patch('benchmarks.b1k2026.evaluation.spatial_truth.robot_contacts',return_value=contact):
                    with self.assertRaises(InvalidStageState) as cm:
                        apply(store,predicates,dict(forward_m=0.,left_m=0.,yaw_deg=0.))
                self.assertEqual(sim.ticks,2)
                self.assertFalse(cm.exception.base_pose_receipt['propagation_checks'][-1]['articulations']['passed'])

    def test_base_pose_background_scale_and_region_do_not_imply_contact(self):
        apply,store,predicates,contact=self.pose_fixture()
        bg=store.robot.background
        # min/max are template multipliers, saved scales include the template.
        bg.update(min_scale=[.8]*3,max_scale=[1.2]*3,scales=[[.014,.025,.009]])
        bg['positions'][0]=[.999,0.,0.]
        tick=store.sim.step_physics
        def crossing_boundary():
            tick()
            bg['positions'][0][0]+=.001
        store.sim.step_physics=crossing_boundary
        for offset in (0.,.1):
            with self.subTest(offset=offset),patch(
                    'benchmarks.b1k2026.evaluation.spatial_truth.robot_contacts',return_value=contact):
                receipt=apply(store,predicates,dict(forward_m=offset,left_m=0.,yaw_deg=0.))
            self.assertEqual(len(receipt['particle_samples']),6)
            self.assertEqual(receipt['particle_contact_isolation'],'unknown')
            self.assertTrue(all(r['particle_metadata']['passed'] for r in receipt['propagation_checks']))

    def test_base_pose_particle_metadata_and_unknown_are_never_accepted(self):
        from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState
        for fault in ('nan','id','scale','unknown','count','shape','min_scale','bounds','replaced','missing','missing_counter'):
            with self.subTest(fault=fault):
                apply,store,predicates,contact=self.pose_fixture()
                tick=store.sim.step_physics
                def dynamic():
                    tick()
                    bg=store.robot.background
                    if fault=='replaced': store.env.scene.active_systems['popcorn']=type(store.env.scene.active_systems['popcorn'])()
                    elif fault=='bounds': bg['min_scale']=[2.,2.,2.]
                    elif fault=='count': bg['n_particles']=0
                    elif fault=='shape': bg['positions']=[[0.,0.]]
                    elif fault=='min_scale': bg['min_scale']=[0.,1.,1.]
                    elif fault=='missing': del bg['lin_velocities']
                    elif fault=='missing_counter': del bg['particle_counter']
                    elif fault=='nan': bg['ang_velocities'][0][0]=float('nan')
                    elif fault=='scale': bg['scales'][0][0]=2.
                    elif fault=='id': store.env.scene.active_systems['popcorn'].particle_idns=[8]
                if fault=='unknown':store.env.scene.active_systems={}
                store.sim.step_physics=dynamic
                with patch('benchmarks.b1k2026.evaluation.spatial_truth.robot_contacts',return_value=contact):
                    with self.assertRaises(InvalidStageState):
                        apply(store,predicates,dict(forward_m=.1,left_m=0.,yaw_deg=0.))

    def test_base_pose_setter_exact_including_particles_and_no_native_rollback(self):
        from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState
        for fault in ('object','particle','unrestorable'):
            with self.subTest(fault=fault):
                apply,store,predicates,contact=self.pose_fixture()
                move=store.robot.set_position_orientation
                def corrupt(*a,**kw):
                    move(*a,**kw)
                    if fault=='object': predicates.objects['microwave'].p[0]+=.01
                    if fault=='particle': store.robot.background['positions'][0][0]+=.001
                store.robot.sim=None
                store.robot.set_position_orientation=corrupt
                def forbidden(*a): raise AssertionError('nested native rollback')
                store.sim.load_state=store.sim.dump_state=forbidden
                with patch('benchmarks.b1k2026.evaluation.spatial_truth.robot_contacts',return_value=contact):
                    if fault=='unrestorable':
                        self.assertTrue(apply(store,predicates,dict(forward_m=.1,left_m=0.,yaw_deg=0.))['state_fields']['passed'])
                    else:
                        with self.assertRaises(InvalidStageState):
                            apply(store,predicates,dict(forward_m=.1,left_m=0.,yaw_deg=0.))
                        self.assertEqual(store.sim.ticks,0)

    def test_base_pose_velocity_only_with_physical_bound(self):
        from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState
        for value in (.01,1.):
            apply,store,predicates,contact=self.pose_fixture()
            tick=store.sim.step_physics
            def dynamic():
                tick();store.robot.jv[8]=value
            store.sim.step_physics=dynamic
            with patch('benchmarks.b1k2026.evaluation.spatial_truth.robot_contacts',return_value=contact):
                if value>.36:
                    with self.assertRaises(InvalidStageState):
                        apply(store,predicates,dict(forward_m=.1,left_m=0.,yaw_deg=0.))
                else:
                    self.assertTrue(apply(store,predicates,dict(forward_m=.1,left_m=0.,yaw_deg=0.))['state_fields']['passed'])

    def test_base_pose_filter_advances_but_corrupted_history_is_rejected(self):
        from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState
        for fault in ('normal','index','history'):
            apply,store,predicates,contact=self.pose_fixture()
            tick=store.sim.step_physics
            def step():
                tick()
                f=store.robot.gripper_filters['gripper_right']
                if fault=='index': f['current_idx']=0
                if fault=='history': f['past_samples'][4]=[.001,.001]
            store.sim.step_physics=step
            with patch('benchmarks.b1k2026.evaluation.spatial_truth.robot_contacts',return_value=contact):
                if fault=='normal':
                    receipt=apply(store,predicates,dict(forward_m=.1,left_m=0.,yaw_deg=0.))
                    self.assertEqual(receipt['propagation_checks'][-1]['gripper_filter']['gripper_right']['after']['current_idx'],4)
                else:
                    with self.assertRaises(InvalidStageState):
                        apply(store,predicates,dict(forward_m=.1,left_m=0.,yaw_deg=0.))

    def test_base_pose_transient_contact_and_unknown_rejected_at_each_physics_tick(self):
        from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState
        for fault in ('contact','unknown'):
            for tick in range(1,5):
                with self.subTest(fault=fault,tick=tick):
                    apply,store,predicates,contact=self.pose_fixture()
                    bad=dict(contact,pairs=[dict(robot_link='r',other_link='door',kind='external')]) if fault=='contact' else dict(available=False)
                    rows=[contact]*7
                    rows[tick]=bad
                    with patch('benchmarks.b1k2026.evaluation.spatial_truth.robot_contacts',side_effect=rows):
                        with self.assertRaises(InvalidStageState):
                            apply(store,predicates,dict(forward_m=.1,left_m=0,yaw_deg=0))
                    self.assertEqual(store.sim.ticks,tick)

    def test_base_pose_rejects_noop_nonbase_drift_contact_and_unknown(self):
        from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState
        config=dict(forward_m=.1,left_m=0.,yaw_deg=0.)
        for fault in ('noop','joint','contact','unknown','nan','frequency'):
            with self.subTest(fault=fault):
                apply,store,predicates,contact = self.pose_fixture()
                if fault == 'noop': store.robot.set_position_orientation=lambda *a,**kw: None
                if fault == 'joint': store.sim.step_physics=lambda: store.robot.j.__setitem__(7,.1)
                if fault == 'nan': store.robot.p[0]=float('nan')
                if fault == 'frequency': store.sim.get_sim_step_dt=lambda:1/60
                after=dict(available=True,pairs=[dict(robot_link='r',other_link='table',kind='external')])
                if fault == 'unknown': contact=dict(available=False)
                with patch('benchmarks.b1k2026.evaluation.spatial_truth.robot_contacts',
                           side_effect=[contact,after] if fault == 'contact' else None,
                           return_value=contact):
                    with self.assertRaises(InvalidStageState): apply(store,predicates,config)

    def test_base_pose_restore_renders_before_model_observation_and_keeps_receipt(self):
        from benchmarks.b1k2026.evaluation.isaac_stage_backend import DOOR_OPEN_STAGE
        backend,calls = self.backend()
        backend.configure_base_pose(dict(forward_m=.1,left_m=0,yaw_deg=0))
        backend.predicates.objects={'microwave': object()}
        backend.predicates.goals={'door':dict(stage_id=DOOR_OPEN_STAGE,
            door_completion=dict(start_rad=0.,target_rad=1.55,tolerance_rad=.03))}
        backend.predicates.truth=lambda ref: dict(open=False)
        backend.evaluator.env.get_obs=lambda: ([{'head::rgb':torch.zeros(2,2,3,dtype=torch.uint8)}],{})
        with patch('benchmarks.b1k2026.evaluation.isaac_stage_backend.microwave_door_readback',
                   return_value=dict(angle_rad=0.)), patch(
                   'benchmarks.b1k2026.evaluation.isaac_stage_backend.apply_stage_base_pose',
                   side_effect=lambda *a: (calls.append('pose') or dict(physics_only_steps=4))):
            backend.restore('snapshot')
        self.assertLess(calls.index('restore'),calls.index('pose'))
        self.assertLess(calls.index('pose'),calls.index('render'))
        self.assertEqual(calls.count('render'),3)
        self.assertEqual(backend.base_pose_receipt['render_steps'],3)
        self.assertTrue(backend.base_pose_receipt['after_rgb_sha256'])

    def test_base_pose_invalid_receipt_survives_actual_backend_runner_boundary(self):
        from benchmarks.b1k2026.evaluation.isaac_stage_backend import DOOR_OPEN_STAGE
        from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState
        backend,calls=self.backend()
        backend.predicates.objects={'microwave':object()}
        backend.predicates.goals={'door':dict(stage_id=DOOR_OPEN_STAGE,door_completion=dict(start_rad=0.))}
        backend.predicates.truth=lambda ref:dict(open=False)
        u=unit();u['stages']=u['stages'][:1];u['stages'][0]['stage_id']=DOOR_OPEN_STAGE
        u['state_ref']='snapshot';u['stage_base_pose']=dict(forward_m=0.,left_m=0.,yaw_deg=0.)
        error=InvalidStageState('base pose equal-time preservation/collision gate failed')
        error.base_pose_receipt=dict(state_fields=dict(passed=False,details=[dict(path='particle/velocity')]))
        with patch('benchmarks.b1k2026.evaluation.isaac_stage_backend.microwave_door_readback',return_value=dict(angle_rad=0.)), patch(
                'benchmarks.b1k2026.evaluation.isaac_stage_backend.apply_stage_base_pose',side_effect=error):
            row=run_stage_unit(u,backend,execution='independent',budgets={'a':858})
        self.assertFalse(row['valid'])
        self.assertEqual(row['steps'],0)
        self.assertEqual(row['stage_base_pose_receipt'],error.base_pose_receipt)
        self.assertNotIn('render',calls)

    def test_base_pose_reports_80_degrees_native_open_and_strict_goal_separately(self):
        import math
        from benchmarks.b1k2026.evaluation.isaac_stage_backend import DOOR_OPEN_STAGE
        backend,_=self.backend()
        backend.configure_base_pose(dict(forward_m=0,left_m=0,yaw_deg=0))
        backend.predicates.objects={'microwave':object()}
        backend.predicates.goals={'door':dict(stage_id=DOOR_OPEN_STAGE,
            door_completion=dict(start_rad=0.,target_rad=math.radians(88.8),tolerance_rad=.03))}
        backend.predicates.truth=lambda ref:dict(open=True)
        for angle,strict in ((79.,False),(81.,False),(89.,True)):
            backend.control_ticks += 1
            reading=dict(angle_rad=math.radians(angle),fraction=angle/90,
                lower_rad=0.,upper_rad=math.pi/2,direction=1)
            with patch('benchmarks.b1k2026.evaluation.isaac_stage_backend.microwave_door_readback',return_value=reading):
                self.assertEqual(backend.goal('door'),strict)
            out=backend.door_pose_outcome
            self.assertEqual(out['angle_ge_80_final'],angle>=80.)
            self.assertTrue(out['native_open_final'])
        self.assertEqual(out['peak_opened_angle_deg'],89.)

    def backend(self):
        calls = []
        state = SimpleNamespace(obs=None, metrics=[], video_writer=None)
        def apply(actions, indices):
            self.assertEqual(tuple(actions.shape), (1, 23))
            self.assertEqual(indices, [0])
            calls.append('step')
            return [False], [False], {}
        evaluator = SimpleNamespace(num_envs=1, instance_eval_states=[state],
            env=SimpleNamespace(reset=lambda: calls.append('reset'),
                                get_obs=lambda: ([{'camera': 1}], {})),
            _preprocess_obs=lambda observation, state: observation,
            _batch_obs=lambda: state.obs, _apply_actions=apply,
            policy=SimpleNamespace(reset=lambda: calls.append('policy_reset'),
                forward=lambda obs: (calls.append('infer') or torch.zeros(1, 23))))
        predicates = SimpleNamespace(goals={"a": {"stage_id": "a"}, "b": {"stage_id": "b"}},
            precondition=lambda stage: True,
            goal=lambda ref: calls.count('step') >= {'a': 2, 'b': 4}[ref])
        backend = IsaacStageBackend(evaluator,
            SimpleNamespace(restore=lambda entry: calls.append('restore')),
            {'snapshot': dict(state_ref='snapshot', restore_verified=True)},
            predicates, task_prompt='task', render=lambda: calls.append('render'))
        return backend, calls

    def test_native_control_tick_and_continuous_state(self):
        backend, calls = self.backend()
        result = run_stage_unit(unit(), backend, execution='continuous', budgets={'a': 4, 'b': 4})
        self.assertTrue(result['sequence_success'])
        self.assertEqual(calls.count('step'), 4)
        self.assertEqual(calls.count('infer'), 4)
        self.assertEqual(calls.count('restore'), 1)
        self.assertEqual(calls.count('reset'), 1)
        self.assertEqual(calls.count('policy_reset'), 1)

    def test_restore_refreshes_visual_buffers_before_first_policy_observation(self):
        backend, calls = self.backend()
        view = {'pixel': 0, 'renders': 0}
        def render():
            view['renders'] += 1
            if view['renders'] == 3:
                view['pixel'] = 1
        backend.render = render
        events = []
        backend.record_event = lambda event, **data: events.append((event, data))
        backend.evaluator.env.get_obs = lambda: ([{'camera': view['pixel'],
            'robot::head::rgb': torch.full((2, 2, 3), view['pixel'], dtype=torch.uint8)}], {})
        backend.restore('snapshot')
        self.assertEqual(backend.observe()['camera'], 1)
        self.assertEqual(view['renders'], 3)
        self.assertEqual(calls.count('step'), 0)
        refresh = next(data for event, data in events if event == 'observation_refresh')
        self.assertNotEqual(refresh['before_rgb_sha256'], refresh['after_rgb_sha256'])

    def test_refresh_fingerprints_use_native_preprocessed_nested_observation(self):
        backend, calls = self.backend()
        view = {'pixel': 0}
        backend.render = lambda: view.update(pixel=1)
        backend.evaluator.env.get_obs = lambda: ([{'robot': {'head': {
            'rgb': torch.full((2, 2, 3), view['pixel'], dtype=torch.uint8)}}}], {})
        processed = []
        def preprocess(observation, state):
            # Match the pinned evaluator: get_obs is nested, _preprocess_obs
            # returns the official flatten_obs_dict camera keys.
            processed.append(observation)
            return {'robot::head::rgb': observation['robot']['head']['rgb']}
        backend.evaluator._preprocess_obs = preprocess
        events = []
        backend.record_event = lambda event, **data: events.append((event, data))
        backend.restore('snapshot')
        refresh = next(data for event, data in events if event == 'observation_refresh')
        self.assertEqual(set(refresh['before_rgb_sha256']), {'robot::head::rgb'})
        self.assertEqual(set(refresh['after_rgb_sha256']), {'robot::head::rgb'})
        self.assertNotEqual(refresh['before_rgb_sha256'], refresh['after_rgb_sha256'])
        self.assertEqual(len(processed), 2)
        self.assertEqual(backend.observe()['robot::head::rgb'][0, 0, 0].item(), 1)
        self.assertEqual(calls.count('step'), 0)

    def test_transport_and_unverified_restore_are_invalid(self):
        backend, calls = self.backend()
        backend.evaluator.policy.forward = lambda obs: torch.full((1, 23), float('nan'))
        result = run_stage_unit(unit(), backend, execution='continuous', budgets={'a': 4, 'b': 4})
        self.assertFalse(result['valid'])
        self.assertEqual(calls.count('step'), 0)
        backend.snapshots['snapshot']['restore_verified'] = False
        result = run_stage_unit(unit(), backend, execution='continuous', budgets={'a': 4, 'b': 4})
        self.assertFalse(result['valid'])
        self.assertIn('unverified', result['invalid_reason'])

    def test_evidence_records_reset_and_actual_model_control(self):
        backend, calls = self.backend()
        events = []
        backend.record_event = lambda event, **data: events.append((event, data))
        result = run_stage_unit(unit(), backend, execution='continuous', budgets={'a': 4, 'b': 4})
        self.assertTrue(result['sequence_success'])
        self.assertEqual([e for e, _ in events[:4]],
            ['observation_refresh', 'restored', 'policy_reset', 'model_action'])
        predictions = [data['action'] for event, data in events if event == 'model_action']
        actual = [data['action'] for event, data in events if event == 'step']
        self.assertEqual(predictions, actual)
        self.assertEqual(len(actual), result['steps'])
        self.assertEqual(sum(event == 'restored' for event, _ in events), 1)
        self.assertEqual(sum(event == 'policy_reset' for event, _ in events), 1)


    def test_one_shot_oracle_requires_current_grasp_and_closed_model(self):
        from benchmarks.b1k2026.evaluation.isaac_stage_backend import StageGripperIntervention
        ctl = StageGripperIntervention(dict(mode="oracle_release", hold_ticks=3, release_angle_deg=25))
        action = torch.arange(23, dtype=torch.float64); action[22] = -1
        for sample in ({"right_fingers_m":[.01,.001],"opened_angle_deg":30,"microwave_held_right":False},
                       {"right_fingers_m":[.01,.001],"opened_angle_deg":22,"microwave_held_right":True},
                       {"right_fingers_m":[.01,.001],"opened_angle_deg":30,"microwave_held_right":None}):
            out, _ = ctl.decide(action, sample); self.assertIs(out, action)
        grasp = dict(right_fingers_m=[.01,.001], opened_angle_deg=26, microwave_held_right=True)
        natural = action.clone(); natural[22] = 1
        out, event = ctl.decide(natural, grasp); self.assertIs(out, natural); self.assertIsNone(event)
        for i in range(3):
            out, event = ctl.decide(action, grasp)
            self.assertEqual(event["status"], "trigger" if i == 0 else "hold")
            self.assertTrue(event["privileged_truth"]); self.assertEqual(float(out[22]), 1)
            self.assertTrue(torch.equal(out[:22], action[:22]))
            self.assertEqual(float(action[22]), -1)
        out, event = ctl.decide(action, grasp); self.assertIs(out, action); self.assertEqual(event["status"],"return_model")

    def test_empty_retry_uses_width_only_after_open_and_stable_close(self):
        from benchmarks.b1k2026.evaluation.isaac_stage_backend import StageGripperIntervention
        ctl = StageGripperIntervention(dict(mode="empty_retry", hold_ticks=2))
        action = torch.zeros(23); action[22] = -1
        empty = dict(right_fingers_m=[.0003,.0004])
        for _ in range(5): self.assertIs(ctl.decide(action, empty)[0], action)
        self.assertIs(ctl.decide(action, dict(right_fingers_m=[.03,.03]))[0], action)
        for _ in range(2): self.assertIs(ctl.decide(action, empty)[0], action)
        self.assertIs(ctl.decide(action, {})[0], action)  # unknown resets close streak
        for _ in range(2): self.assertIs(ctl.decide(action, empty)[0], action)
        out, event = ctl.decide(action, empty)
        self.assertEqual(float(out[22]), 1); self.assertFalse(event["privileged_truth"])
        self.assertEqual(event["status"], "trigger")
        self.assertEqual(float(ctl.decide(action, empty)[0][22]), 1)
        for _ in range(5): self.assertIs(ctl.decide(action, empty)[0], action)

    def test_intervention_applied_receipt_follows_native_actuation_and_gate(self):
        from benchmarks.b1k2026.evaluation.isaac_stage_backend import DOOR_OPEN_STAGE
        backend, calls = self.backend()
        backend.active_stage = DOOR_OPEN_STAGE
        backend.configure_gripper_intervention(dict(mode="oracle_release", hold_ticks=2, release_angle_deg=25))
        backend._gripper_measurement = lambda:dict(right_fingers_m=[.01,.001], opened_angle_deg=26,
                                                  microwave_held_right=True)
        events, issued = [], []
        backend.record_event = lambda event, **data:events.append((event, data))
        def apply(actions, indices):
            issued.append(actions.clone()); self.assertFalse(any(e[0] == "stage_gripper_intervention" for e in events))
            return [False], [False], {}
        backend.evaluator._apply_actions = apply
        action = torch.zeros(23); action[3] = 99; action[22] = -1
        backend.step(action)
        self.assertEqual(float(issued[0][0,22]), 1)
        self.assertLess(float(issued[0][0,3]), 2)
        receipt = next(d for e,d in events if e == "stage_gripper_intervention")
        self.assertEqual(receipt["applied_tick"], 1)
        self.assertTrue(receipt["native_step_returned"])
        self.assertEqual(receipt["actual_gripper"], 1)
        self.assertEqual(receipt["post_right_fingers_m"], [.01,.001])
        self.assertEqual(backend.gripper_intervention_receipts, [receipt])
        self.assertEqual(next(d for e,d in events if e == "step")["action"], issued[0][0].tolist())
        backend.configure_gripper_intervention(None)
        events.clear(); backend.step(action)
        self.assertEqual(float(issued[-1][0,22]), -1)
        self.assertFalse(any(e == "stage_gripper_intervention" for e,_ in events))
