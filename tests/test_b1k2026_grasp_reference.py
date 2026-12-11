import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np

from benchmarks.b1k2026.diagnostics.grasp_reference import (
    STAGE, arm_held, calibrate, compare, describe, extract, fit, quaternion, trajectory, main,
)
from benchmarks.b1k2026.evaluation.behavior_diagnostics import rotation


class GraspReferenceTests(unittest.TestCase):
    def fixture(self, episode=8000, split="train"):
        occ = {"stage_id":STAGE,"occurrence_id":"grasp","start":10,"end":15}
        raw = {"path":"demo.hdf5","group":"demo_0","sha256":"test"}
        registry={episode:{"split":split,"raw_hdf5":raw,"occurrences":[occ]}}
        samples=[]
        for i in range(11,16):
            state={"object_poses":{"bag":{"position":[2,0,0],"quaternion":[0,0,0,1]}},
                   "grasp_frames":{"right":{"frame_id":"verified","position":[2.1,0,0],"quaternion":[0,0,0,1]}},
                   "grasp_by_arm":{"right":"IsGraspingState.TRUE" if i>=13 else "IsGraspingState.FALSE"}}
            samples.append({"frame":i,"physical_state":state})
        report={"source":{"episode":episode,"split":split,"raw":raw,"occurrence":occ},
                "passed":True,"restore_verified":True,"runtime_dt":{"control":1/30},"samples":samples}
        return report,registry

    def test_relative_onset(self):
        report,registry=self.fixture()
        result=extract(report,registry)
        self.assertEqual(result["frame"],13)
        self.assertEqual(result["pre_hold_frame"],12)
        np.testing.assert_allclose(result["position"],[.1,0,0])
        self.assertIsNone(arm_held({"truth":{"held":True}},"right"))

    def test_rotation_roundtrip(self):
        for q in ([0,0,0,1],[1,0,0,0],[0,0,np.sqrt(.5),np.sqrt(.5)],[.5,.5,.5,.5]):
            r=rotation(q)
            np.testing.assert_allclose(rotation(quaternion(r)),r,atol=1e-10)

    def test_missing_or_non_native(self):
        report,registry=self.fixture()
        report["restore_verified"]=False
        with self.assertRaises(ValueError): extract(report,registry)
        report["restore_verified"]=True
        report["samples"][2]["physical_state"]["grasp_by_arm"]["right"]="unknown"
        with self.assertRaises(ValueError): extract(report,registry)

    def test_fit_compare_and_unknown(self):
        train=[]
        for ep in range(8000,8005):
            report,registry=self.fixture(ep)
            train.append(extract(report,registry))
        reference=fit(train,.02,.2)
        states=[s["physical_state"] for s in report["samples"]]
        result=compare(states,reference)
        self.assertTrue(result["entered_region"])
        self.assertEqual(result["first_confirmed_hold_tick"],2)
        self.assertAlmostEqual(result["nearest"]["distance_m"],0)
        self.assertEqual(describe(train)["n"],5)
        unknown=compare([{"grasp_by_arm":{}}],reference)
        self.assertIsNone(unknown["entered_region"])
        self.assertIsNone(unknown["ever_held"])
        with self.assertRaises(ValueError): fit(train[:1],.02,.2)
        with self.assertRaises(ValueError): fit([train[0]]*5,.02,.2)
        train[-1]["split"]="validation"
        with self.assertRaises(ValueError): fit(train,.02,.2)

    def test_calibration_and_closing_command(self):
        train=[]
        for ep in range(8000,8010):
            report,registry=self.fixture(ep)
            for sample in report["samples"]:
                g=sample["physical_state"]["grasp_frames"]["right"]
                x=(ep-8000)*.01
                g["position"][0]+=x
                g["quaternion"]=[0,0,np.sin(x/2),np.cos(x/2)]
            train.append(extract(report,registry))
        ref=calibrate(train)
        self.assertGreater(ref["position_scale_m"],0)
        self.assertGreater(ref["angle_scale_rad"],0)
        self.assertEqual(ref["calibration_count"],10)
        states=[s["physical_state"] for s in report["samples"]]
        actions=np.zeros((len(states)-1,23))
        actions[:,22]=[1,-1,-1,1]
        result=compare(states,ref,actions)
        self.assertEqual(result["closing_command_ticks"],[2])
        self.assertIsNotNone(result["at_closing_command"][0]["geometry"])

    def test_historical_grasp_enum_serialization(self):
        for v in ("1",1,"TRUE","IsGraspingState.TRUE",True):
            self.assertIs(arm_held({"grasp_by_arm":{"right":v}},"right"),True)
        for v in ("-1",-1,"FALSE","IsGraspingState.FALSE",False):
            self.assertIs(arm_held({"grasp_by_arm":{"right":v}},"right"),False)
        for v in ("0",0,"UNKNOWN","IsGraspingState.UNKNOWN",None):
            self.assertIsNone(arm_held({"grasp_by_arm":{"right":v}},"right"))

    def test_trajectory_evidence_and_missing_geometry(self):
        report,registry=self.fixture()
        report["samples"][0]["physical_state"]["grasp_frames"]["right"]=None
        result=trajectory(report,registry)
        self.assertEqual(result["mode"],"certified_native")
        self.assertEqual(result["measured_frames"],4)
        self.assertIsNone(result["position_m"][0])
        self.assertEqual(result["frames"],[11,12,13,14,15])
        report["restore_verified"]=False
        report["semantics"]="official recorded-state playback; contact readback"
        for sample in report["samples"]: sample["frame"]-=1
        result=trajectory(report,registry)
        self.assertEqual(result["mode"],"recorded_state_readback")
        self.assertEqual(result["frames"],[10,11,12,13,14])
        with self.assertRaises(ValueError): extract(report,registry)
        report["samples"].pop()
        with self.assertRaises(ValueError): trajectory(report,registry)

    def test_cli_with_validation_reference(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[]
            for episode,split in ((8000,"train"),(8001,"train"),(8002,"validation")):
                report,registry=self.fixture(episode,split)
                row=registry[episode]
                row.update(source_episode_id=episode,length=15,task_instance_id=episode)
                row["raw_hdf5"].update(path=str(root/"demo.hdf5"),sha256="a"*64)
                rows.append(row)
                (root/f"native-{episode}.json").write_text(json.dumps(report))
            registry_path=root/"registry.json"
            registry_path.write_text(json.dumps(dict(schema_version=1,task_id=40,
                dataset_revision="fixture",annotation_revision="fixture",task_prompt="fixture",
                stages=[dict(stage_id=STAGE,label="grasp")],episodes=rows)))
            output=root/"result.json"
            with patch("sys.argv",["grasp_reference","--registry",str(registry_path),
                    "--reports-root",str(root),"--output",str(output),
                    "--position-scale-m","0.02","--angle-scale-deg","10","--min-demos","2"]):
                main()
            result=json.loads(output.read_text())
            self.assertEqual(result["observed_counts"],{"train":2,"validation":1})
            self.assertEqual(len(result["validation_distances"]),1)
            self.assertTrue(result["validation_distances"][0]["in_reference_region"])

    def test_world_rigid_transform_invariance(self):
        report,registry=self.fixture()
        original=extract(report,registry)
        q=[0,0,np.sqrt(.5),np.sqrt(.5)]
        r=rotation(q)
        for sample in report["samples"]:
            state=sample["physical_state"]
            for pose in (state["object_poses"]["bag"],state["grasp_frames"]["right"]):
                pose["position"]=(r@np.array(pose["position"])+[1,2,3]).tolist()
                pose["quaternion"]=q
        moved=extract(report,registry)
        np.testing.assert_allclose(original["position"],moved["position"],atol=1e-10)
        np.testing.assert_allclose(rotation(original["quaternion"]),rotation(moved["quaternion"]),atol=1e-10)

if __name__=="__main__":
    unittest.main()
