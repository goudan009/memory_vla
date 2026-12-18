"""Recovery settings are opt-in, fingerprinted and separate from historical trials."""
import unittest
from pathlib import Path
from workbench.jobs.auto_evaluation import validate_config, validate_configs
from benchmarks.b1k2026.evaluation.auto_evaluation import matching_result
from benchmarks.b1k2026.evaluation.stage_bundle import bind_recovery, RECOVERY_SOURCES

DOOR = 'task040_8f4e844fcf43'
SELECTION = dict(stage_ids=[DOOR], registry_sha256='a'*64, language='task', execution='independent')
CAPTURE = '20261201-001920-c8eb0e81'
CONFIG = dict(steps=[20000], scope='stage', seed=62, episodes=10, stage_selection=SELECTION,
              stage_budget_steps=2000, capture_job_id=CAPTURE, require_dual_environment=True,
              diagnostic_mode='video')


class RecoveryProtocol(unittest.TestCase):
    def test_distinct_configurations(self):
        self.assertNotIn('recovery_mode', validate_config(CONFIG))
        configs = [dict(CONFIG,recovery_mode=mode) for mode in ['native-v1','feedback-v1']]
        self.assertEqual(validate_configs(configs), configs)
        for changes in [dict(recovery_mode='unknown'), dict(require_dual_environment=False),
                        dict(diagnostic_mode='vision'),dict(stage_selection=dict(SELECTION,stage_ids=['bad']))]:
            with self.assertRaises(ValueError):
                validate_config(dict(configs[0],**changes))

    def test_non_interchangeable_results(self):
        plan = dict(selection=SELECTION,registry_sha256='a'*64,stage_budget_steps=2000,
                    bundle_job=CAPTURE,door_completion=dict(target_rad=1.55),source_sha256={})
        record = dict(state='complete',checkpoint_sha256='xy',instance=0,task_id=40,seed=62,
                      stage_plan=plan,stage_summary=dict(remaining_units=0,stages=[dict(stage_id=DOOR,valid=10)]))
        for m in [None, 'native-v1','feedback-v1']:
            bind_recovery(Path(__file__).resolve().parents[1],plan,m)
            self.assertEqual(set(plan['source_sha256']), set(RECOVERY_SOURCES) if m else set())
            for expected in [None,'native-v1','feedback-v1']:
                self.assertEqual(matching_result(record,'xy',SELECTION,10,62,0,2000,None,CAPTURE,'video',expected),m==expected)
