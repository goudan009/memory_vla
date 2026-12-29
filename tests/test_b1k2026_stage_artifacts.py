import tempfile
import unittest
from benchmarks.b1k2026.evaluation.stage_artifacts import write_stage_artifact,read_stage_artifact


class StageArtifactTests(unittest.TestCase):
    def test_bound_sidecar(self):
        unit=dict(unit_id="u",source_episode_id=1,state_ref="s",execution="independent",
            stages=[dict(stage_id="a",occurrence_id="a")])
        plan=dict(protocol="diagnostic-stage-v1",units=[unit])
        result=dict(unit,valid=True,stages=[dict(stage_id="a",occurrence_id="a",status="success")])
        with tempfile.TemporaryDirectory() as root:
            s=write_stage_artifact(root,plan,[result])
            self.assertEqual(s["remaining_units"],0)
            self.assertEqual(read_stage_artifact(root,plan),s)
            with self.assertRaises(ValueError):
                read_stage_artifact(root,dict(plan,extra=True))
            with self.assertRaises(ValueError):
                write_stage_artifact(root,plan,[dict(result,state_ref="other")])

    def test_gripper_intervention_identity_cannot_be_lost(self):
        config=dict(mode="empty_retry",hold_ticks=12)
        unit=dict(unit_id="u",source_episode_id=1,state_ref="s",execution="independent",stage_gripper_intervention=config,
                  stages=[dict(stage_id="a",occurrence_id="a")])
        plan=dict(protocol="diagnostic-stage-v1",units=[unit])
        result=dict(unit,valid=True,stages=[dict(stage_id="a",occurrence_id="a",status="success")])
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(write_stage_artifact(root,plan,[result])["remaining_units"],0)
            with self.assertRaisesRegex(ValueError,"gripper intervention identity"):
                write_stage_artifact(root,plan,[dict(result,stage_gripper_intervention=None)])
