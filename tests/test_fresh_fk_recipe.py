"""CPU-only recipe regression for independent FK training."""
import copy
import json
from pathlib import Path

import pytest

from benchmarks.b1k2026.training.v02_fk_submission import (
    validate_recipe, initialization, fresh_recipe, GENERIC_SHA, GENERIC_PATH, FRESH_RECIPE,
    QUANTILE_RECIPE, DEPENDENCY,
)


def request():
    path = Path(__file__).resolve().parents[1]/"Output/B1k2026/v0/v02/workflow/formal-train001-request.json"
    req=json.loads(path.read_text())
    req.update(run_id="b1k2026__v0__v02__train002", formal_training_number=2,
        base_checkpoint=GENERIC_PATH,base_sha256=GENERIC_SHA,gpus=[0,1],enqueue=True,
        depends_on=[DEPENDENCY],checkpoint_steps=[5000,10000,15000,20000])
    req["whole_body_fk"].update(recipe=FRESH_RECIPE,target_ratio=.15)
    req["finetune"].update(global_batch_size=16,gradient_accumulation_steps=4,
        learning_rate=1e-4,warmup_ratio=.05,max_steps=20000,save_steps=5000)
    req["training"].update(use_ddp=True,lr_scheduler_type="cosine")
    return req


def quantile_request(microbatch=32):
    req=request()
    req.update(run_id="b1k2026__v0__v02__train005", formal_training_number=5,
        gpus=[1], depends_on=["b1k2026__v0__v02__train002"],
        checkpoint_steps=[5000,10000,15000,20000], microbatch=microbatch,
        data_preparation_workers=2, data_prefetch_shards=3, video_decode_threads=0)
    req.pop("stop_after_steps", None)
    req["finetune"].update(global_batch_size=microbatch,
        gradient_accumulation_steps=64//microbatch,save_steps=5000)
    req["training"].update(use_ddp=False)
    req["whole_body_fk"].update(recipe=QUANTILE_RECIPE,target_ratio=.15)
    return req


def test_independent_recipe_and_lineage():
    req=request()
    assert fresh_recipe(req)
    assert validate_recipe(req,device="a100")["target_ratio"]==.15
    assert initialization(req)["parent_step"]==0
    assert initialization(req)["parent_sha256"]==GENERIC_SHA


@pytest.mark.parametrize("microbatch,accumulation",[(32,2),(16,4)])
def test_quantile_full_budget_accepts_verified_async_loading(microbatch, accumulation):
    req=quantile_request(microbatch)
    assert validate_recipe(req,device="a100")["target_ratio"]==.15
    assert req["finetune"]["gradient_accumulation_steps"]==accumulation
    assert "stop_after_steps" not in req


def test_quantile_allows_optional_two_k_checkpoint_without_stopping():
    req=quantile_request()
    req["checkpoint_steps"]=[2000,5000,10000,15000,20000]
    validate_recipe(req,device="a100")


@pytest.mark.parametrize("change",[
    {"microbatch":8,"data_preparation_workers":2,"data_prefetch_shards":3},
    {"stop_after_steps":5000},
    {"checkpoint_steps":[2000,5000]},
    {"data_preparation_workers":1},
    {"data_prefetch_shards":1},
    {"video_decode_threads":1},
])
def test_quantile_rejects_unverified_or_stopping_recipes(change):
    req=quantile_request()
    req.update(change)
    if "microbatch" in change:
        req["finetune"].update(global_batch_size=change["microbatch"],
            gradient_accumulation_steps=64//change["microbatch"])
    with pytest.raises(ValueError):
        validate_recipe(req,device="a100")


@pytest.mark.parametrize("change",[
    {"enqueue":False},{"depends_on":[]},{"action_representation":"absolute_joint_v1"},
    {"base_sha256":"wrong"},{"gpus":[0,0]},
])
def test_invalid_recipe(change):
    req=request()
    req.update(change)
    with pytest.raises(ValueError):
        validate_recipe(req,device="a100")


def test_old_pilot_unchanged():
    path=Path(__file__).resolve().parents[1]/"Output/B1k2026/v0/v02/workflow/formal-train001-request.json"
    req=json.loads(path.read_text())
    assert not fresh_recipe(req)
    assert validate_recipe(req,device="a100")["target_ratio"]==.075
    assert initialization(req)["parent_step"]==20000
