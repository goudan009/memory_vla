import unittest
from benchmarks.b1k2026.stages import StageRegistry
from benchmarks.b1k2026.stages.request import resolve_stage_request


class StageRequestTest(unittest.TestCase):
    def setUp(self):
        self.registry = StageRegistry(dict(schema_version=1, task_id=40,
            dataset_revision="fixture", annotation_revision="fixture", task_prompt="fixture",
            stages=[dict(stage_id=i, label=i) for i in ("a", "b", "c")],
            episodes=[dict(source_episode_id=0,length=10,occurrences=[])]))

    def resolve(self, ids, *, kind="eval", execution="continuous", language="task",
                verified=False, skill=False, sha=None, task_id=40):
        return resolve_stage_request(self.registry,dict(stage_ids=ids, execution=execution,
            language=language, registry_sha256=sha or self.registry.sha256), task_id=task_id,
            kind=kind, execution_verified=verified, skill_language_verified=skill)

    def test_native_unchanged(self):
        self.assertIsNone(self.resolve(["a","b","c"]))

    def test_disabled_partial(self):
        with self.assertRaises(ValueError):
            self.resolve(["a"])
        with self.assertRaises(ValueError):
            self.resolve(["a"], verified=True, language="skill")

    def test_selection(self):
        self.assertEqual(self.resolve(["c","a"], verified=True, execution="independent").stage_ids,("a","c"))
        self.assertEqual(self.resolve(["a","c"], kind="train", verified=True).stage_ids,("a","c"))
        with self.assertRaises(ValueError):
            self.resolve(["a","c"], verified=True)

    def test_stale_or_wrong_task(self):
        with self.assertRaises(ValueError):
            self.resolve(["a"], verified=True, sha="bad")
        with self.assertRaises(ValueError):
            self.resolve(["a"], verified=True, task_id=0)


if __name__ == "__main__":
    unittest.main()
