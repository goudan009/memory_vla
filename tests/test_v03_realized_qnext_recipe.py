import pytest
from benchmarks.b1k2026.training import v03_visual_submission as v
from benchmarks.b1k2026.training import quantile_baseline as q

def request(corrected=True):
    return dict(version="V_0_3", run_id="b1k2026__v0__v03__train002__preflight001",
        engineering_only=True, preflight_only=True, enqueue=False,
        kinematic_visual=dict(model_spec=v.VISUAL,geometry_reference=v.REFERENCE_GEOMETRY),
        action_normalization=v.QNEXT_NORMALIZATION if corrected else v.NORMALIZATION,
        data_manifest=str(v.QNEXT_MANIFEST) if corrected else "/nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json",
        finetune=dict(v.FT),training=dict(v.TR),base_checkpoint=v.BASE,base_sha256=v.BASE_SHA,
        gpus=[2] if corrected else [0],microbatch=32,effective_batch=64,seed=42,
        gradient_checkpointing=True,video_backend="torchcodec",decode_only_used_frames=True,
        data_preparation_workers=2,data_prefetch_shards=3,video_decode_threads=0,
        sampling_mode="global_random",sampling_phase=0,observation_stride=1,
        stop_after_steps=4,checkpoint_steps=[2,4],pause_after_steps=2,minimum_free_mib=44000)

def test_corrected_and_legacy_recipes():
    v.validate_recipe(request(),device="a100")
    v.validate_recipe(request(False),device="a100")
    for change in (dict(data_manifest="old"),dict(gpus=[1,2]),dict(action_normalization={}),dict(whole_body_fk={})):
        with pytest.raises(ValueError):
            v.validate_recipe(dict(request(),**change),device="a100")

def test_corrected_reference_selection(monkeypatch):
    from benchmarks.b1k2026.data import realized_a100
    monkeypatch.setattr(realized_a100,"accepted",lambda: {"manifest_sha256":"verified"})
    monkeypatch.setattr(realized_a100,"reference_statistics",lambda: {"corrected":True})
    assert q.reference_statistics(request()) == {"corrected":True}

def test_corrected_manifest_mismatch(monkeypatch):
    from benchmarks.b1k2026.data import realized_a100
    monkeypatch.setattr(realized_a100,"accepted",lambda: {"manifest_sha256":"verified"})
    with pytest.raises(ValueError,match="corrected data manifest mismatch"):
        v.verify_plan({"request":request(),"data_manifest_sha256":"old"})
