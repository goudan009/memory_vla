import unittest
import sys
from types import ModuleType
from unittest.mock import Mock, patch
from benchmarks.b1k2026.simulation.official_replay import callback_boundary,pose_errors,create_official_playback
from benchmarks.b1k2026.simulation.official_raw import make_manifest,FILE


class OfficialReplayTests(unittest.TestCase):
    def test_native_playback_preserves_three_existing_profiles(self):
        modules = {name: ModuleType(name) for name in (
            "omnigibson", "omnigibson.envs", "omnigibson.eval",
            "omnigibson.eval.utils", "omnigibson.eval.utils.eval_utils")}
        wrapper = Mock()
        modules["omnigibson.envs"].HDF5PlaybackWrapper = wrapper
        modules["omnigibson.eval.utils.eval_utils"].PROPRIOCEPTION_INDICES = {
            "R1Pro": {"base": 1, "arm": 2}}
        scene = dict(full_scene_file="scene.json", load_room_instances=["kitchen_0"])
        common = dict(input_path="raw.hdf5", output_path="out.hdf5",
            full_scene_file="scene.json", load_room_instances=["kitchen_0"],
            robot_proprio_keys=["base", "arm"], include_task=True,
            overwrite=False, flush_every_n_traj=1, flush_every_n_steps=0)
        for rgb, dynamic, iterations in ((True, False, 1), (True, True, 1), (False, True, 0)):
            with self.subTest(rgb=rgb, dynamic=dynamic):
                wrapper.reset_mock()
                with patch.dict(sys.modules, modules):
                    env = create_official_playback(scene, raw_path="raw.hdf5",
                        output_path="out.hdf5", rgb=rgb, dynamic=dynamic,
                        render_iterations=iterations)
                expected = dict(common, robot_obs_modalities=["proprio", "rgb"] if rgb else ["proprio"],
                    include_contacts=dynamic, include_robot_control=dynamic,
                    n_render_iterations=iterations)
                if rgb:
                    expected["robot_sensor_config"] = {
                        "VisionSensor": {"sensor_kwargs": {"image_height": 224, "image_width": 224}},
                        "zed_link:Camera:0": {"sensor_kwargs": {
                            "horizontal_aperture": 40.0, "image_height": 224, "image_width": 224}}}
                wrapper.create_from_hdf5.assert_called_once_with(**expected)
                env.load_observation_space.assert_called_once_with()
                env.playback_episode.assert_not_called()

    def test_pinned_callback_contract(self):
        self.assertEqual(callback_boundary(0,0),(0,"initial_load"))
        self.assertEqual(callback_boundary(1,0),(0,"initial_propagated"))
        self.assertEqual(callback_boundary(2,0),(0,"before_action"))
        self.assertEqual(callback_boundary(3,0),(0,"after_action"))
        self.assertEqual(callback_boundary(4,1),(1,"before_action"))
        self.assertEqual(callback_boundary(2+2*780,780),(780,"before_action"))
        with self.assertRaises(ValueError):
            callback_boundary(4,0)

    def test_single_file(self):
        self.assertEqual(make_manifest("a"*40,FILE,123,"b"*64)["resources"][0]["files"][0]["bytes"],123)
        for args in (("main",FILE,123,"b"*64),("a"*40,"../bad",123,"b"*64),
                     ("a"*40,FILE,0,"b"*64),("a"*40,FILE,123,"unknown")):
            with self.assertRaises(ValueError):
                make_manifest(*args)

    def test_quaternion_sign_and_topology(self):
        a=dict(objects={"robot":dict(position=[1.,2.,3.],quaternion=[0.,0.,0.,1.])},robot_joints=[1.,2.])
        b=dict(objects={"robot":dict(position=[1.,2.,3.],quaternion=[0.,0.,0.,-1.])},robot_joints=[1.,2.])
        self.assertEqual(pose_errors(a,b),dict(max_object_position_error=0.,max_object_quaternion_error=0.,max_robot_joint_error=0.))
        with self.assertRaises(ValueError):
            pose_errors(a,dict(objects={},robot_joints=[1.,2.]))
