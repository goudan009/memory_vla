import unittest
import importlib.util

from workbench.artifacts.l2_evidence import compact

HAS_NUMPY=importlib.util.find_spec('numpy') is not None


def sample(tick=0, mask=True):
    cam=dict(name="head",wire_key="rgb",rows=2,cols=2,thumbnail="NOT_IN_REPORT",
             geometry_status="verified_identity")
    capture=dict(cameras=[cam], attention=[dict(layer="dit.02",query_count=4,
        context_max_error=0.,maps=[dict(name="head",weights=[.1,.1,.4,.4])])],
        errors=["language_attention_unavailable"])
    s=dict(control_tick=tick,observation_sha256="a"*64,request_id="b"*64,capture=capture)
    if mask:
        s["target_masks"]=dict(target_key="bag",cameras={"rgb":dict(
            png="NOT_IN_REPORT",alignment="verified",token_target_coverage=[0,0,1,1],
            camera_geometry=dict(status="captured_unverified",projection=[[1]*4]*4),
            rgb_fingerprint=dict(sha256="c"*64))},
            metrics=[dict(camera="head",layer="dit.02",target_visible=True)])
    return s


class CompactEvidenceTests(unittest.TestCase):
    def test_compact_evidence_omits_images_and_counts_missing(self):
        result=compact(dict(available=True,native_capture=dict(samples=[sample(),sample(60,False)])))
        assert result["status"]["vlm"]=="not_recorded"
        assert result["status"]["dit"]=="recorded"
        assert result["status"]["geometry"]=="raw_calibration_captured_unverified"
        assert len(result["frames"])==2
        first=result["first_decision"][0]
        self.assertAlmostEqual(first["enrichment"],1.6)
        assert result["frames"][1]["status"]=="missing_mask"
        assert result["frames"][1]["enrichment"] is None
        assert "NOT_IN_REPORT" not in repr(result)
        assert len(result["calibration"])==1
        assert result["sampling"][0]["errors"]==["language_attention_unavailable"]
    
    
    def test_legacy_is_separate_and_no_native_is_explicit(self):
        r=compact(dict(target_attention=[dict(control_tick=0,rows=[dict(camera="head",kind="semantic_weight",enrichment=.7)],decoded_chunk=[1,2])]))
        assert not r["first_decision"]
        assert r["status"]["native_samples"]==0
        assert r["legacy"][0]["enrichment"]==.7
        assert "decoded_chunk" not in repr(r)


@unittest.skipUnless(HAS_NUMPY, 'native NumPy environment required')
class NativeGeometryTests(unittest.TestCase):
    def test_token_inverse_geometry(self):
        import numpy as np
        from benchmarks.b1k2026.evaluation.l2_geometry_metrics import token_centers_raw
        cam=dict(rows=2,cols=2,raw_grid_aligned=True,token_geometry=dict(
            kind="qwen_full_frame_resize_v1",source_hw=[100,100],token_hw=[56,56]))
        np.testing.assert_allclose(token_centers_raw(cam,[100,100]),[[24.5,24.5],[74.5,24.5],[24.5,74.5],[74.5,74.5]])
        cam.pop("raw_grid_aligned")
        cam["verified_rgb_geometry"]=dict(kind="n17_square_eval_v1",input=200,
            first_resize=100,crop_xyxy=[25,25,75,75],output=100)
        np.testing.assert_allclose(token_centers_raw(cam,[200,200]),[[74.5,74.5],[124.5,74.5],[74.5,124.5],[124.5,124.5]])
        cam.pop("verified_rgb_geometry")
        with self.assertRaises(ValueError):
            token_centers_raw(cam,[200,200])
    
    
    def test_camera_evidence_reads_existing_annotator_only(self):
        import numpy as np
        from benchmarks.b1k2026.evaluation.target_mask_capture import _InstanceSensorReader
        class Annotator:
            def get_data(self):
                return dict(renderProductResolution=[100,80],cameraProjection=np.eye(4),
                            cameraViewTransform=np.eye(4),metersPerSceneUnit=1.,cameraModel="pinhole")
        class Sensor:
            _annotators={"camera_params":Annotator()}
            @property
            def camera_parameters(self):
                raise AssertionError("must never call rendering property")
        reader=_InstanceSensorReader.__new__(_InstanceSensorReader)
        reader.sensor=Sensor()
        reader.geometry_attach_error=None
        assert reader.camera_evidence([80,100,3])["status"]=="captured_unverified"
        assert reader.camera_evidence([80,90,3])["status"]=="unavailable"
