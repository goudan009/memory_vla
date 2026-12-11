import hashlib
from pathlib import Path
import tempfile
import unittest

from benchmarks.b1k2026.simulation.official_replay import official_scene_spec


class OfficialSceneSpecTest(unittest.TestCase):
    def test_uses_upstream_task_scene_and_room_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            script=root/"OmniGibson/scripts/learning/replay_obs.py"
            script.parent.mkdir(parents=True)
            scene=root/"scene.json"
            scene.write_text("{}")
            script.write_text(
                "def _get_task_name_from_task_id(task_id):\n"
                "    assert task_id == 40\n"
                "    return 'task40'\n"
                "def _load_challenge_available_tasks():\n"
                "    return {'task40':[{'scene_model':'native_scene'}]}\n"
                "def _find_full_scene_file(task, scene):\n"
                "    assert (task, scene) == ('task40','native_scene')\n"
                "    return "+repr(str(scene))+"\n"
                "def _load_room_instances(task):\n"
                "    assert task == 'task40'\n"
                "    return ['kitchen_0']\n"
            )
            result=official_scene_spec(root,40)
            self.assertEqual(result["full_scene_file"],str(scene))
            self.assertEqual(result["load_room_instances"],["kitchen_0"])
            self.assertEqual(result["upstream_script_sha256"],hashlib.sha256(script.read_bytes()).hexdigest())
            self.assertEqual(result["full_scene_sha256"],hashlib.sha256(scene.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
