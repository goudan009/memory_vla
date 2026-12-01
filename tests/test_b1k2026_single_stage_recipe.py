"""Single-A100 stage recipes retain native scientific and recovery checks."""
import json
from pathlib import Path
import unittest

from benchmarks.b1k2026.training.config import validate_single_gpu


class SingleStageRecipeTest(unittest.TestCase):
    def recipe(self, preflight=False):
        root = Path(__file__).resolve().parents[1]
        request = json.loads((root / 'configs/b1k2026_task40_two_gpu.example.json').read_text())
        request.update(run_id='b1k2026__v0__v00__train008', gpus=[0], microbatch=8,
                       engineering_only=False, preflight_only=False,
                       formal_training_number=8, observation_stride=1, sampling_phase=0,
                       stage_selection=dict(stage_ids=['task040_1967bff4ce71'],
                                            execution='continuous', language='task',
                                            registry_sha256='a' * 64))
        request['finetune'].update(global_batch_size=8, gradient_accumulation_steps=8)
        request['training']['use_ddp'] = False
        for key in ('stop_after_steps', 'pause_after_steps', 'supersedes_run'):
            request.pop(key, None)
        if preflight:
            request.update(run_id=request['run_id'] + '__preflight002',
                           engineering_only=True, preflight_only=True,
                           stop_after_steps=4, pause_after_steps=2)
        return request

    def test_approved_single_stage_formal_and_strict_preflight(self):
        validate_single_gpu(self.recipe())
        validate_single_gpu(self.recipe(True), stage_preflight=True)

    def test_stage_admission_preserves_batch_science_and_pause_checks(self):
        for field, value in (('seed', 43), ('microbatch', 16), ('observation_stride', 8)):
            request = self.recipe()
            request[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_single_gpu(request)
        request = self.recipe()
        request['finetune']['gradient_accumulation_steps'] = 4
        with self.assertRaises(ValueError):
            validate_single_gpu(request)
        request = self.recipe(True)
        request['pause_after_steps'] = 4
        with self.assertRaises(ValueError):
            validate_single_gpu(request, stage_preflight=True)

    def test_stage_support_does_not_admit_unapproved_full_task_stride1(self):
        request = self.recipe()
        request.pop('stage_selection')
        with self.assertRaisesRegex(ValueError, 'Stride8'):
            validate_single_gpu(request)


if __name__ == '__main__':
    unittest.main()
