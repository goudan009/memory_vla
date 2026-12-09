"""CPU-only recipe regression for independent FK training."""
import copy
import json
from pathlib import Path

import pytest

from benchmarks.b1k2026.training.v02_fk_submission import (
    validate_recipe, initialization, fresh_recipe, GENERIC_SHA, GENERIC_PATH, FRESH_RECIPE, DEPENDENCY,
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


def test_independent_recipe_and_lineage():
    req=request()
    assert fresh_recipe(req)
    assert validate_recipe(req,device="a100")["target_ratio"]==.15
    assert initialization(req)["parent_step"]==0
    assert initialization(req)["parent_sha256"]==GENERIC_SHA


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
