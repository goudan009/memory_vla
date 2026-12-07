"""CPU contract tests for the opt-in spatial residual, not a training launch."""
import os
from pathlib import Path

import pytest
import torch

from benchmarks.b1k2026.spatial_residual import R1ProSpatialResidual, render_native_overlay


def fixture():
    torch.manual_seed(19)
    module = R1ProSpatialResidual(32, 24, 16)
    vl = torch.randn(2, 12, 32)
    image = torch.zeros(2, 12, dtype=torch.bool)
    image[0, 1:5] = True
    image[1, 3:9] = True
    valid = torch.ones_like(image)
    valid[:, -1] = False
    state = torch.randn(2, 1, 132)
    hidden = torch.randn(2, 16, 24)
    base = torch.randn(2, 16, 132)
    return module, vl, image, valid, state, hidden, base


def test_identity_then_gradient():
    m, vl, image, valid, state, hidden, base = fixture()
    predicted = m.correct(hidden, base, m.prepare(vl, image, valid, state))
    torch.testing.assert_close(predicted, base, rtol=0, atol=0)
    target = torch.randn_like(base)
    loss = (predicted[..., :23] - target[..., :23]).square().mean()
    loss.backward()
    assert sum(h.weight.grad.abs().sum().item() for h in m.heads) > 0
    assert m.key.weight.grad.abs().sum().item() == 0
    torch.optim.SGD(m.parameters(), lr=0.1).step()
    m.zero_grad(set_to_none=True)
    pred = m.correct(hidden, base, m.prepare(vl, image, valid, state))
    torch.testing.assert_close(pred[..., 23:], base[..., 23:], rtol=0, atol=0)
    (pred[..., :23] - target[..., :23]).square().mean().backward()
    for weight in (m.key.weight, m.value.weight, m.body[4].weight):
        assert weight.grad is not None and torch.isfinite(weight.grad).all()
        assert weight.grad.abs().sum().item() > 0


def test_visual_mask_and_empty_row():
    m, vl, image, valid, state, hidden, base = fixture()
    with torch.no_grad():
        for head in m.heads:
            head.weight.fill_(0.05)
        image[1] = False
        reference = m.correct(hidden, base, m.prepare(vl, image, valid, state))
        edited = vl.clone()
        edited[~(image & valid)] = float("nan")
        masked = m.correct(hidden, base, m.prepare(edited, image, valid, state))
        torch.testing.assert_close(masked, reference, rtol=0, atol=0)
        torch.testing.assert_close(masked[1], base[1], rtol=0, atol=0)
        edited[0, 1] = torch.randn_like(edited[0, 1])
        changed = m.correct(hidden, base, m.prepare(edited, image, valid, state))
        assert not torch.equal(changed[0, :, :23], reference[0, :, :23])
        torch.testing.assert_close(changed[..., 23:], base[..., 23:], rtol=0, atol=0)


def test_reload_preserves_parameters_and_output():
    m, vl, image, valid, state, hidden, base = fixture()
    with torch.no_grad():
        m.heads[4].weight.fill_(0.03)
    clone = R1ProSpatialResidual(32, 24, 16)
    clone.load_state_dict(m.state_dict(), strict=True)
    a = m.correct(hidden, base, m.prepare(vl, image, valid, state))
    b = clone.correct(hidden, base, clone.prepare(vl, image, valid, state))
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert not torch.equal(a, base)


def test_meta_construction_and_fresh_reset():
    with torch.device("meta"):
        m = R1ProSpatialResidual(32, 24, 16)
    m.to_empty(device="cpu")
    m.reset_parameters()
    assert all(torch.isfinite(p).all() for p in m.parameters())
    assert all(torch.count_nonzero(h.weight) == 0 for h in m.heads)


def test_pinned_overlay():
    path = os.environ.get("R1PRO_NATIVE_SOURCE")
    if not path:
        pytest.skip("set R1PRO_NATIVE_SOURCE to the verified pinned native checkout")
    root = Path(path)
    overlay = render_native_overlay(root)
    assert len(overlay) == 3
    src = overlay["gr00t/model/gr00t_n1d7/gr00t_n1d7.py"]
    assert src.count("self.spatial_residual.prepare(") == 2
    assert src.count("self.spatial_residual.correct(") == 2
    assert "actions = actions + dt * pred_velocity * vel_strength" in src
    assert "action_loss = F.mse_loss(pred_actions, velocity" in src
    cfg = overlay["gr00t/configs/model/gr00t_n1d7.py"]
    assert "r1pro_spatial_residual: bool = False" in cfg
