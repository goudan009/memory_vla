from copy import deepcopy
import json
import math
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pytest

from benchmarks.b1k2026.evaluation import clean_kitchen, full_scene_protocol as protocol
from benchmarks.b1k2026.evaluation.task40_predicates import OBJECTS


class FullSceneProtocolTest(unittest.TestCase):
    def test_two_workers_cover_ten_distinct_instances(self):
        ids = tuple(range(301, 321))
        allocated = [protocol.rollout_instances(ids, [ids[slot]], rollout, 2)[0]
                     for slot in range(2) for rollout in range(5)]
        self.assertEqual(set(allocated), set(ids[:10]))
        self.assertEqual(len(set(allocated)), 10)

    def test_single_worker_covers_ten_distinct_instances(self):
        ids = tuple(range(301, 321))
        self.assertEqual([protocol.rollout_instances(ids, [301], i, 1)[0]
                          for i in range(10)], list(ids[:10]))

    def test_position_error(self):
        self.assertAlmostEqual(protocol.position_error([1, 2, 3], [1.9, 2, 3]), 0.9)
        with self.assertRaises(ValueError):
            protocol.position_error([1, 2, 3], [float("nan"), 2, 3])

    def test_explicit_public_instance_seed_map_is_exact_uint32_mapping(self):
        ids = tuple(range(301, 311))
        mapping = {str(instance): instance * 17 for instance in ids}
        self.assertEqual(protocol.validate_paired_instance_seeds(ids, mapping), mapping)
        self.assertEqual(protocol.paired_rollout_seed([305], mapping), 305 * 17)
        with self.assertRaises(ValueError):
            protocol.validate_paired_instance_seeds(ids, {**mapping, '311': 5})
        with self.assertRaises(ValueError):
            protocol.validate_paired_instance_seeds(ids, {**mapping, '301': True})
        with self.assertRaises(ValueError):
            protocol.paired_rollout_seed([301, 302], mapping)

    def test_missing_paired_instances_uses_only_terminal_scene_ids(self):
        mapping = {str(instance): 762000 + instance for instance in range(301, 311)}
        records = [
            dict(instance_id=301),
            dict(instance_id=303),
            dict(instance_id=302),
            dict(instance_id=304),
        ]
        self.assertEqual(protocol.missing_paired_instances(records, mapping),
                         [305, 306, 307, 308, 309, 310])
        with self.assertRaises(ValueError):
            protocol.missing_paired_instances([*records, dict(instance_id=301)], mapping)
        with self.assertRaises(ValueError):
            protocol.missing_paired_instances([dict(instance_id=311)], mapping)
        with self.assertRaises(ValueError):
            protocol.missing_paired_instances([dict(instance_id='301')], mapping)

    def test_explicit_paired_resume_instances_are_validated_against_the_pair(self):
        self.assertEqual(protocol.validate_paired_resume_instances([305, 307, 309]), (305, 307, 309))
        for invalid in ([], [305, 305], [311], ['305'], [True]):
            with self.assertRaises(ValueError):
                protocol.validate_paired_resume_instances(invalid)

    def test_paired_terminal_progress_separates_completion_validity_and_q(self):
        mapping = {str(instance): 762000 + instance for instance in range(301, 311)}
        records = [
            dict(instance_id=301, seed=mapping['301'], success=True, valid=True),
            dict(instance_id=302, seed=mapping['302'], success=False, valid=True),
            dict(instance_id=303, seed=mapping['303'], success=True, valid=False),
            dict(instance_id=304, seed=mapping['304'], success=False),
            dict(instance_id=305, seed=mapping['305'], success='true', valid=True),
        ]
        progress = protocol.paired_terminal_progress(records, mapping)
        self.assertEqual(progress['completed_instances'], (301, 302, 303, 304, 305))
        self.assertEqual(progress['missing_instances'], tuple(range(306, 311)))
        self.assertEqual(progress['completed_episodes'], 5)
        self.assertEqual(progress['valid_episodes'], 3)
        self.assertEqual(progress['invalid_episodes'], 1)
        self.assertEqual(progress['validity_unknown_episodes'], 1)
        self.assertEqual(progress['successful_episodes'], 2)
        self.assertEqual(progress['failed_episodes'], 2)
        self.assertEqual(progress['q_unknown_episodes'], 1)
        self.assertEqual(progress['valid_successful_episodes'], 1)
        self.assertEqual(progress['valid_failed_episodes'], 1)

    def test_paired_terminal_progress_rejects_duplicate_and_seed_mismatch(self):
        mapping = {str(instance): 762000 + instance for instance in range(301, 311)}
        row = dict(instance_id=301, seed=mapping['301'], success=True, valid=True)
        with self.assertRaises(ValueError):
            protocol.paired_terminal_progress([row, row], mapping)
        with self.assertRaises(ValueError):
            protocol.paired_terminal_progress([dict(row, seed=7)], mapping)

    @patch.object(protocol, "restore_clean_kitchens")  # this unit isolates retry counting
    def test_reset_retry_before_policy(self, restore):
        class Evaluator:
            def __init__(self):
                self.env = SimpleNamespace(reset=lambda: "obs")
                self.instance_eval_states = [object()]
                self._workbench_rollout = 0
                self.loads = 0
                self.settles = 0
            def load_batch(self, instances):
                return self.env.reset()
            def _load_instance_state(self, instance, state):
                self.loads += 1
            def _settle_and_finalize(self, indices):
                self.settles += 1
        protocol.install_scene_guard(Evaluator, None)
        evaluator = Evaluator()
        with patch.object(protocol, "inspect_initial_scene", side_effect=[{"passed":False},{"passed":True}]):
            self.assertEqual(evaluator.load_batch({0:301}), "obs")
        self.assertEqual((evaluator.loads,evaluator.settles),(1,1))
        self.assertEqual(evaluator.env.reset(), "obs")
        with patch.object(protocol, "inspect_initial_scene", return_value={"passed":False}):
            with self.assertRaises(RuntimeError):
                evaluator.load_batch({0:301})
        self.assertEqual((evaluator.loads,evaluator.settles),(3,3))
        self.assertEqual(restore.call_count, 5)


    @patch.object(protocol, "restore_clean_kitchens")  # this fixture has no physical scene
    def test_forwarding_wrapper_reset_is_not_installed_on_inner_env(self, restore):
        class Wrapper:
            def __init__(self):
                object.__setattr__(self, "env", SimpleNamespace(reset=lambda: "obs"))
            def __setattr__(self, key, value):
                setattr(self.env, key, value)
            def reset(self):
                return self.env.reset()
        class Evaluator:
            def __init__(self):
                self.env = Wrapper()
                self._workbench_rollout = 0
            def load_batch(self, instances):
                return self.env.reset()
        protocol.install_scene_guard(Evaluator, None)
        protocol.install_scene_guard(Evaluator, None)
        evaluator = Evaluator()
        original_inner = evaluator.env.env.reset
        with patch.object(protocol, "inspect_initial_scene", return_value={"passed": True}) as inspect:
            self.assertEqual(evaluator.load_batch({0: 301}), "obs")
            inspect.assert_called_once()
        self.assertIs(evaluator.env.env.reset, original_inner)
        self.assertNotIn("reset", vars(evaluator.env))
        self.assertEqual(evaluator.env.reset(), "obs")

class Readback(list):
    def detach(self): return self
    def cpu(self): return self
    def tolist(self): return list(self)


class Body:
    def __init__(self, name, joint=None):
        self.name = name
        self.joints = {} if joint is None else {joint: SimpleNamespace(
            n_dof=1, dof_indices=[0], joint_type="RevoluteJoint")}
        self.n_dof = len(self.joints)
        self.root_link = self
        self.state = dict(root_link=dict(pos=[0, 0, 1], ori=[0, 0, 0, 1],
                                         lin_vel=[0]*3, ang_vel=[0]*3))
        if self.n_dof:
            self.state.update(joint_pos=[0.05], joint_vel=[0])

    def get_position_orientation(self):
        return [Readback(self.state["root_link"][k]) for k in ("pos", "ori")]

    def get_linear_velocity(self):
        return self.state["root_link"]["lin_vel"]

    def get_angular_velocity(self):
        return self.state["root_link"]["ang_vel"]

    def get_joint_velocities(self):
        return self.state["joint_vel"]

    def get_joint_positions(self):
        return self.state["joint_pos"]

    def keep_still(self):
        self.state["root_link"].update(lin_vel=[0]*3, ang_vel=[0]*3)
        if self.n_dof:
            self.state["joint_vel"] = [0]


class Kitchen:
    def __init__(self):
        self.objects = [Body(n) for n in ("robot", "table", "chair", OBJECTS["microwave"], OBJECTS["bag"])]
        self.objects.append(Body("oven_ffitak_0", "j_door"))
        self.bodies = {o.name: o for o in self.objects}
        self.restore_count = 0
        self.update_initial_file()

    def restore(self, scene_file, update_initial_file):
        self.restore_count += 1
        assert update_initial_file is False
        for name, state in scene_file["state"]["registry"]["object_registry"].items():
            # Deliberately borrow (do NOT copy) the passed state. Mutations here
            # must still be isolated from the authoritative baseline.
            self.bodies[name].state = state

    def update_initial_file(self):
        records = {o.name: deepcopy(o.state) for o in self.objects}
        self._initial_file = dict(state={"registry": {"object_registry": records}},
                                  objects_info={"init_info": dict.fromkeys(records)})


@pytest.fixture
def worker(tmp_path, monkeypatch):
    paths = {}
    def resolve(_scene, key, *, mode):
        assert mode == "public_test"
        return paths[key]
    monkeypatch.setitem(sys.modules, "omnigibson.utils.asset_utils", SimpleNamespace(get_task_instance_path=resolve))
    scene = Kitchen()
    b = scene.bodies
    for i in (302, 304, 306, 308, 310):
        tro = dict(robot_poses={}, bag={"root_link": {"pos": [0, i, 1]}},
                   microwave={"root_link": {"pos": [i, 0, 1]}})
        dest = tmp_path / str(i)
        dest.write_text(json.dumps(tro))
        paths[f"k_task_make_microwave_popcorn_instances/{i}-tro_state"] = dest
    task = SimpleNamespace(scene_name="k", activity_name="make_microwave_popcorn", activity_definition_id=0,
                           get_cached_activity_scene_filename=lambda **kw: str(kw["activity_instance_id"]))
    scope = {"bag": b[OBJECTS["bag"]], "microwave": b[OBJECTS["microwave"]], "also_in_scope": b["chair"]}
    accessor = SimpleNamespace(robot=b["robot"], scene=scene, object_scope=scope)

    class Worker:
        def __init__(self):
            self.instance_eval_states = [SimpleNamespace(env_accessor=accessor)]
            self.env = SimpleNamespace(task=task, reset=self.reset)
            self._workbench_rollout = 0
            self.overlay_starts = []
            self.sequence = []
            self.damage_on_reset = lambda: None

        def _load_instance_state(self, instance, _state):
            self.sequence.append("TRO")
            self.overlay_starts.append({name: deepcopy(body.state) for name, body in b.items()})
            b[OBJECTS["microwave"]].state["root_link"]["pos"] = [instance, 0, 1]
            b[OBJECTS["bag"]].state["root_link"]["pos"] = [0, instance, 1]

        def _settle_and_finalize(self, _indices):
            self.sequence.append("settle")
            scene.update_initial_file()

        def reset(self):
            self.sequence.append("reset")
            scene.restore(deepcopy(scene._initial_file), False)
            self.damage_on_reset()
            return "new obs"

        def load_batch(self, items):
            for idx, instance in items.items():
                self._load_instance_state(instance, self.instance_eval_states[idx])
            self._settle_and_finalize(list(items))
            assert self.env.reset() == "new obs"
            self.sequence.append("policy")

    protocol.install_scene_guard(Worker, tmp_path)
    return Worker(), scene


def damage(scene):
    b = scene.bodies
    b["table"].state["root_link"].update(pos=[0.15, 0, 1], ori=[0, 0, 1, 0],
                                         lin_vel=[10, 0, 0], ang_vel=[0, 5, 0])
    b["oven_ffitak_0"].state.update(joint_pos=[1.3], joint_vel=[0.9])


def receipts(tmp_path):
    return [json.loads(line) for line in (tmp_path / "initial-scene-checks.jsonl").read_text().splitlines()]


def test_five_successive_native_overlays_keep_full_kitchen_and_own_tro(worker, tmp_path):
    ev, scene = worker
    for ordinal, i in enumerate((302, 304, 306, 308, 310)):
        ev._workbench_rollout = ordinal
        ev.load_batch({0: i})
        assert scene.bodies[OBJECTS["bag"]].state["root_link"]["pos"] == [0, i, 1]
        assert scene.bodies[OBJECTS["microwave"]].state["root_link"]["pos"] == [i, 0, 1]
        clean = ev.overlay_starts[-1]
        assert clean["table"]["root_link"] == dict(pos=[0, 0, 1], ori=[0, 0, 0, 1], lin_vel=[0]*3, ang_vel=[0]*3)
        assert clean["oven_ffitak_0"]["joint_pos"] == [0.05]
        assert clean["oven_ffitak_0"]["joint_vel"] == [0]
        assert scene.bodies["table"].state == clean["table"]
        damage(scene)
        # Emulate an outside update of upstream's mutable reset cache too.
        scene.update_initial_file()
    rows = receipts(tmp_path)
    assert scene.restore_count == 5 + 4  # native resets + pre-TRO restores, never rewrite cold start
    assert len({r["checks"][0]["background"]["snapshot_id"] for r in rows}) == 1
    assert [row["attempt"] for row in rows] == [1]*5
    assert ev.sequence == ["TRO", "settle", "reset", "policy"]*5
    for row in rows:
        check = row["checks"][0]
        assert check["passed"] and row["passed"]
        assert set(check["background"]["objects"]) == {"table", "chair", "oven_ffitak_0"}
        assert check["background"]["objects"]["oven_ffitak_0"]["joints"]["j_door"]["observed"] == [0.05]


def test_persistent_post_reset_damage_rejects_before_policy_with_named_errors(worker, tmp_path):
    ev, scene = worker
    ev.damage_on_reset = lambda: damage(scene)
    with pytest.raises(RuntimeError, match="no policy rollout scored"):
        ev.load_batch({0: 302})
    assert ev.sequence == ["TRO", "settle", "reset"] * 3
    assert all(s["oven_ffitak_0"]["joint_pos"] == [0.05] for s in ev.overlay_starts)
    assert ev._workbench_initial_scene_valid == {0: False}
    for row in receipts(tmp_path):
        assert not row["passed"]
        bg = row["checks"][0]["background"]["objects"]
        assert bg["table"]["position_error_m"] == pytest.approx(.15)
        assert bg["table"]["orientation_error_rad"] == pytest.approx(math.pi)
        assert bg["oven_ffitak_0"]["joints"]["j_door"]["max_error"] == pytest.approx(1.25)
        assert not bg["oven_ffitak_0"]["passed"]


def test_transient_post_reset_drift_recovers_on_clean_retry(worker, tmp_path):
    ev, scene = worker
    def once():
        damage(scene)
        ev.damage_on_reset = lambda: None
    ev.damage_on_reset = once
    ev.load_batch({0: 302})
    assert [r["passed"] for r in receipts(tmp_path)] == [False, True]
    assert ev.sequence.count("policy") == 1


def test_quaternion_sign_and_nonfinite_gate(worker, tmp_path):
    ev, scene = worker
    root = lambda: scene.bodies["table"].state["root_link"]
    ev.damage_on_reset = lambda: root().update(ori=[0, 0, 0, -1])
    ev.load_batch({0: 302})
    assert receipts(tmp_path)[0]["checks"][0]["background"]["objects"]["table"]["orientation_error_rad"] == 0
    ev.damage_on_reset = lambda: root().update(pos=[float("nan"), 1, 2])
    with pytest.raises(RuntimeError, match="no policy rollout scored"):
        ev.load_batch({0: 304})
    assert "nonfinite" in receipts(tmp_path)[-1]["checks"][0]["background"]["objects"]["table"]["error"]


def test_multi_environment_freezes_before_any_overlay_and_only_restores_selected_slot():
    scenes = [Kitchen(), Kitchen()]
    states = [SimpleNamespace(env_accessor=SimpleNamespace(scene=s)) for s in scenes]
    ev = SimpleNamespace(instance_eval_states=states)
    scenes[1].bodies["table"].state["root_link"]["pos"] = [20, 0, 1]
    scenes[1].update_initial_file()
    clean_kitchen.restore_clean_kitchens(ev, {0: 302})
    damage(scenes[0])
    damage(scenes[1])
    scenes[1].update_initial_file()
    clean_kitchen.restore_clean_kitchens(ev, {1: 304})
    assert scenes[1].bodies["table"].state["root_link"]["pos"] == [20, 0, 1]
    assert scenes[0].bodies["table"].state["root_link"]["pos"] == [.15, 0, 1]

def test_velocity_only_drift_blocks_policy(worker, tmp_path):
    ev, scene = worker
    def only_velocity():
        scene.bodies["table"].state["root_link"]["lin_vel"] = [0.15, 0, 0]
        scene.bodies["oven_ffitak_0"].state["joint_vel"] = [0.33]
    ev.damage_on_reset = only_velocity
    with pytest.raises(RuntimeError, match="no policy rollout scored"):
        ev.load_batch({0: 302})
    rows = receipts(tmp_path)
    assert len(rows) == 3
    bg = rows[-1]["checks"][0]["background"]["objects"]
    assert bg["table"]["velocity"]["linear_m_s"]["error"] == pytest.approx(.15)
    assert bg["oven_ffitak_0"]["joints"]["j_door"]["velocity"]["error"] == pytest.approx(.33)
    assert "policy" not in ev.sequence


def test_slider_uses_metres_and_incomplete_joint_map_fails_closed():
    drawer = Body("cabinet", "slide")
    drawer.joints["slide"].joint_type = "PrismaticJoint"
    saved = deepcopy(drawer.state)
    drawer.state["joint_pos"][0] += 0.006
    check = clean_kitchen._check_object(drawer, saved)
    assert not check["passed"] and check["joints"]["slide"]["unit"] == "m"
    drawer.joints.clear()
    with pytest.raises(ValueError, match="incomplete joint coverage"):
        clean_kitchen._check_object(drawer, saved)


def test_incomplete_original_kitchen_never_overlays_or_scores(worker, tmp_path):
    ev, scene = worker
    del scene._initial_file["state"]["registry"]["object_registry"]["table"]
    with pytest.raises(RuntimeError, match="incomplete original"):
        ev.load_batch({0: 302})
    assert ev.sequence == []
    row, = receipts(tmp_path)
    assert not row["passed"] and row["phase"] == "before_tro"
    assert row["checks"][0]["instance_id"] == 302


if __name__ == "__main__":
    unittest.main()
