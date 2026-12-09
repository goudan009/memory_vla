"""CPU contracts for parameterized stage starts; no simulator or GPU."""
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from benchmarks.b1k2026.simulation.parameterized_stage import (
    MODE,PICK,STAGE_IDS,validate_request,source_certificate
)

def request(**changes):
    value=dict(kind="b1k2026_stage_restore",mode=MODE,phase="inspect",gpu=1,
        episode=8180,stage_id=PICK,frame=None,offsets_cm=[0,-5,5],
        clearance_m=.2,seed=42,max_steps=300,notes="paired native frame test")
    value.update(changes)
    return value

class FrameContract(unittest.TestCase):
    def test_inspect(self):
        self.assertEqual(validate_request(request())["offsets_cm"],[0,-5,5])

    def test_reject_invalid_inputs(self):
        for changes in (
            {"frame":True},{"frame":-1},{"offsets_cm":[0,0]},
            {"offsets_cm":[5]},{"offsets_cm":[0,11]},
            {"offsets_cm":[0,float("nan")]},{"offsets_cm":[0,True]},
            {"clearance_m":.19},{"gpu":2},{"max_steps":1201},
            {"stage_id":STAGE_IDS[1]},{"command":"unexpected"},
        ):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                validate_request(request(**changes))

    def test_nonpick_only_unmodified(self):
        validate_request(request(stage_id=STAGE_IDS[1],offsets_cm=[0],clearance_m=0))

    def test_run_receipt_and_weight_required(self):
        with self.assertRaises(ValueError):validate_request(request(phase="run"))
        validate_request(request(phase="run",positive_job="20261209-123456-abcdef12",
                                 port=5591,checkpoint_sha256="a"*64))

    @patch("benchmarks.b1k2026.evaluation.stage_bundle.selected_bundle")
    @patch("benchmarks.b1k2026.evaluation.stage_bundle.catalog_root")
    @patch("benchmarks.b1k2026.stages.registry.StageRegistry")
    @patch("benchmarks.b1k2026.simulation.parameterized_stage.read")
    def test_frame_interval_uses_certified_stage(self,read,registry,catalog,bundle):
        from benchmarks.b1k2026.simulation.official_stage_store import FORMAT,PROTOCOL
        catalog.return_value=Path("/unused")
        entry=dict(source=dict(start_action_index=100,end_action_index_exclusive=200),
                   snapshot_format=FORMAT,state_sha256="a"*64)
        bundle.return_value=dict(job_id="job",sha256="b"*64,root=Path("/unused"),
            certified={"pick":dict(stage_id=PICK,goal_ref="goal")},
            bundle=dict(protocol=PROTOCOL,entries={"pick":entry},goals={"goal":dict(stage_id=PICK)}))
        self.assertEqual(source_certificate(Path("/unused"),request())["frame"],100)
        self.assertEqual(source_certificate(Path("/unused"),request(frame=150))["frame"],150)
        for n in (99,200):
            with self.assertRaises(ValueError):source_certificate(Path("/unused"),request(frame=n))
        with self.assertRaises(ValueError):
            source_certificate(Path("/unused"),request(stage_id=STAGE_IDS[1],offsets_cm=[0],clearance_m=0))

if __name__=="__main__":unittest.main()
