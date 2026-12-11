"""Regression coverage for V0.3 formal training admission."""
import copy
import json
import pytest

from benchmarks.b1k2026.training import v03_visual_submission as v

RUN = "b1k2026__v0__v03__train001"
PREFLIGHT = RUN + "__preflight001"


def request(formal):
    value = dict(
        benchmark="b1k2026", version="V_0_3",
        run_id=RUN if formal else PREFLIGHT,
        engineering_only=not formal, preflight_only=not formal,
        base_checkpoint=v.BASE, base_sha256=v.BASE_SHA,
        gpus=[0], microbatch=32, effective_batch=64, seed=42,
        gradient_checkpointing=True, video_backend="torchcodec",
        decode_only_used_frames=True, data_preparation_workers=2,
        data_prefetch_shards=3, video_decode_threads=0,
        sampling_mode="global_random", sampling_phase=0,
        observation_stride=1, minimum_free_mib=44000,
        action_normalization=copy.deepcopy(v.NORMALIZATION),
        kinematic_visual=copy.deepcopy(dict(model_spec=v.VISUAL,
                                              geometry_reference=v.REFERENCE_GEOMETRY)),
        finetune=dict(v.FT), training=dict(v.TR),
        enqueue=formal,
        stop_after_steps=20000 if formal else 4,
        checkpoint_steps=[2000,5000,10000,15000,20000] if formal else [2,4],
    )
    if formal:
        value.update(formal_training_number=1, accept_preflight=PREFLIGHT,
                     depends_on=[PREFLIGHT])
        value["finetune"]["save_steps"] = 1000
    else:
        value["pause_after_steps"] = 2
    return value


def test_exact_preflight_and_formal_recipe():
    v.validate_recipe(request(False), device="a100")
    v.validate_recipe(request(True), device="a100")


@pytest.mark.parametrize("updates", [
    {"accept_preflight": "b1k2026__v0__v03__train002__preflight001"},
    {"depends_on": []}, {"enqueue": False}, {"cleanup_preflight": True},
    {"pause_after_steps": 2}, {"stop_after_steps": 5000},
    {"whole_body_fk": {}}, {"checkpoint_steps": [2000,20000]},
])
def test_formal_rejects_changed_recipe(updates):
    req = request(True)
    req.update(updates)
    with pytest.raises(ValueError):
        v.validate_recipe(req, device="a100")


def test_training_gate_requires_completed_preflight(tmp_path):
    folder = tmp_path / "preflight001"
    folder.mkdir()
    saved = dict(run_id=PREFLIGHT, request=request(False),
                 data_manifest_sha256=v.DATA_SHA, source_revision="native",
                 adapter_source_sha256={"model": "same"}, recipe_sha256="recipe")
    (folder / "job.json").write_text(json.dumps(saved))
    (folder / "status.json").write_text(json.dumps(dict(state="paused", step=2)))
    plan = dict(output=str(tmp_path), request=request(True),
                data_manifest_sha256=v.DATA_SHA, source_revision="native",
                adapter_source_sha256={"model": "same"})
    with pytest.raises(ValueError, match="complete matching"):
        v.verify_formal_preflight(plan)
    (folder / "status.json").write_text(json.dumps(dict(state="complete", step=4)))
    plan["adapter_source_sha256"]["model"] = "different"
    with pytest.raises(ValueError, match="source changed"):
        v.verify_formal_preflight(plan)
