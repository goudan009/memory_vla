import copy
import json
import unittest
from pathlib import Path

from benchmarks.b1k2026.training.config import validate_two_gpu, validate_four_gpu, fingerprint
from benchmarks.b1k2026.training.paired_baseline import RECIPE, validate_recipe

ROOT = Path(__file__).resolve().parents[1]


class PairedBaselineTests(unittest.TestCase):
    def setUp(self):
        self.request = json.loads((ROOT/'Output/B1k2026/v0/v01/workflow/matched-v00-baseline-v093.json').read_text())['candidate_request']
        self.request.pop('device')
        self.request['paired_baseline'] = RECIPE
        self.request['gpus'] = [0, 1]

    def test_exact_approved_recipe_and_two_to_four_preflight(self):
        validate_two_gpu(self.request)
        engineering = copy.deepcopy(self.request)
        engineering.update(run_id=self.request['run_id']+'__preflight001', engineering_only=True,
                           preflight_only=True, stop_after_steps=4, pause_after_steps=2)
        validate_two_gpu(engineering, stage_preflight=True)
        plan = dict(request=self.request, data_manifest_sha256='data', source_revision='source', adapter_source_sha256={})
        proof = dict(plan, request=engineering)
        self.assertEqual(fingerprint(plan), fingerprint(proof))
        self.request['gpus'] = [2, 3]
        validate_recipe(self.request)

    def test_ordinary_v00_rules_not_relaxed(self):
        self.request.pop('paired_baseline')
        with self.assertRaises(ValueError):
            validate_two_gpu(self.request)

    def test_no_marker_geometry_hardware_sampling_or_recipe_escape(self):
        changes = [dict(paired_baseline='other'), dict(version='V_0_1'), dict(gpus=[0, 1, 2, 3]),
                   dict(gpus=[0, 2]), dict(seed=43), dict(microbatch=16), dict(kinematic_geometry={}),
                   dict(checkpoint_steps=[2000, 4000]), dict(sampling_mode='global_random'),
                   dict(stage_selection={}), dict(data_preparation_workers=2)]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_recipe(dict(self.request, **change))
        for section, field, value in [('finetune', 'learning_rate', 3e-5), ('finetune', 'warmup_ratio', .05),
                                      ('finetune', 'max_steps', 6000), ('training', 'save_total_limit', 5),
                                      ('training', 'lr_scheduler_type', 'constant_with_warmup')]:
            altered = copy.deepcopy(self.request)
            altered[section][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_recipe(altered)
        with self.assertRaises(ValueError):
            validate_four_gpu(self.request)


if __name__ == '__main__':
    unittest.main()
