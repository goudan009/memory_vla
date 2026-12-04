"""Pinned source integration checks, not simulated calibration acceptance."""
import ast
import os
from pathlib import Path

import pytest

from benchmarks.b1k2026.kinematic_geometry_overlay import render, PINS
from benchmarks.b1k2026.kinematic_geometry_inputs import load_reference


def test_extended_native_geometry_overlay():
    root=os.environ.get("R1PRO_NATIVE_SOURCE")
    if not root:
        pytest.skip("requires actual pinned N1.7 source checkout")
    files=render(Path(root))
    assert len(files)==10
    for path,source in files.items():
        ast.parse(source,filename=path)
    p=files["gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py"]
    assert "body_valid=not drop_state" in p
    assert "assert_raw_state_groups(state_data, geometry_metadata)" in p
    assert "batch_evidence(batch, order" in p
    loader=files["gr00t/data/dataset/lerobot_episode_loader.py"]
    assert "cols.update(RAW_COLUMNS)" in loader
    w=files["gr00t/eval/eval_b1k_wrapper.py"]
    assert "inference_metadata(prop_state[i,0], original_hw, self.obs_size)" in w
    m=files["gr00t/model/gr00t_n1d7/gr00t_n1d7.py"]
    assert "packed geometry image mask differs from native backbone image mask" in m
    assert m.count("self.kinematic_spatial.correct(")==2
    assert "actions = actions + dt * pred_velocity * vel_strength" in m
    assert "action_loss = F.mse_loss(pred_actions, velocity" in m
    assert "gr00t/model/modules/qwen3_backbone.py" in PINS
    assert "gr00t/model/modules/qwen3_backbone.py" not in files


def test_missing_calibration_reference_fails(tmp_path):
    with pytest.raises(ValueError,match="manifest"):
        load_reference({"path":str(tmp_path/"absent.json"),"sha256":"0"*64})
