"""Hardware-only resume controls preserve the approved scientific request."""
import copy
import unittest
from benchmarks.b1k2026.training.resume import apply_hardware_resume

class HardwareResumeTest(unittest.TestCase):
    def test_preserve_recipe(self):
        p = dict(request=dict(paired_baseline="train009-relative-quantile-v1", gpus=[0],
             finetune=dict(global_batch_size=8, gradient_accumulation_steps=8, learning_rate=.0001, max_steps=20000),
             stop_after_steps=5000), formal_training=True, recipe_sha256="a"*64)
        before = copy.deepcopy(p)
        for micro in (8,16,32):
            opts=dict(microbatch=micro,gradient_accumulation_steps=64//micro,data_preparation_workers=2,data_prefetch_shards=3)
            after=apply_hardware_resume(p, opts)
            self.assertEqual(p,before)
            self.assertEqual(after["request"],p["request"])
            self.assertEqual(after["recipe_sha256"],p["recipe_sha256"])
            self.assertEqual(after["batch"],dict(world_size=1,microbatch=micro,accumulation=64//micro,effective=64))
        with self.assertRaises(ValueError):
            apply_hardware_resume(p,dict(opts,gradient_accumulation_steps=8))
        with self.assertRaises(ValueError):
            apply_hardware_resume(p,dict(opts,data_prefetch_shards=1))
