"""CPU tests with synthetic geometry; never a claim about R1Pro calibration."""
import os
from pathlib import Path

import pytest
import torch

from benchmarks.b1k2026.kinematic_spatial_residual import KinematicSpatialResidual, relative_edges
from benchmarks.b1k2026.kinematic_spatial_overlay import render


def spec():
    return dict(parents=[-1, 0, 1, 0, 3],
                node_attrs=[[0, 0], [1, 0], [0, 1], [1, 0], [0, 1]],
                action_to_node=[-1, 1, 3], visual_dim=16, hidden_dim=24,
                dynamic_dim=2, width=16, heads=4, tree_layers=2)


def fixture():
    torch.manual_seed(13)
    m = KinematicSpatialResidual(**spec())
    b, s = 2, 12
    image = torch.ones(b, s, dtype=torch.bool)
    image[:, 0] = False
    ray = image.clone()
    ray[:, -1] = False
    pose = torch.eye(4).repeat(b, 5, 1, 1)
    pose[:, 1:, :3, 3] = torch.randn(b, 4, 3)
    inputs = dict(visual=torch.randn(b, s, 16), image_mask=image,
                  attention_mask=torch.ones_like(image), pose=pose,
                  dynamic=torch.randn(b, 5, 2), ray_origin=torch.randn(b, s, 3),
                  ray_direction=torch.randn(b, s, 3), ray_valid=ray,
                  body_valid=torch.ones(b, dtype=torch.bool))
    flow = dict(hidden=torch.randn(b, 8, 24), noisy_action=torch.randn(b, 8, 12),
                base_velocity=torch.randn(b, 8, 12), flow_time=torch.rand(b))
    return m, inputs, flow


def output(m, inputs, flow):
    return m.correct(**flow, prepared=m.prepare(**inputs))


def test_exact_initial_identity_and_later_gradients():
    m, inputs, flow = fixture()
    base = flow["base_velocity"]
    predicted = output(m, inputs, flow)
    torch.testing.assert_close(predicted, base, rtol=0, atol=0)
    target = torch.randn_like(base)
    loss = (predicted[..., :3] - target[..., :3]).square().mean()
    loss.backward()
    assert m.out.weight.grad.abs().sum() > 0
    assert m.geometry[-1].weight.grad.abs().sum() == 0
    torch.optim.SGD(m.parameters(), lr=0.1).step()
    m.zero_grad(set_to_none=True)
    predicted = output(m, inputs, flow)
    torch.testing.assert_close(predicted[..., 3:], base[..., 3:], rtol=0, atol=0)
    (predicted[..., :3] - target[..., :3]).square().mean().backward()
    for parameter in (m.geometry[-1].weight, m.body_tree[0].down[0].weight,
                      m.fused_tree[0].up[0].weight, m.k.weight, m.v.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_geometry_and_visual_dependence_after_nonzero_readout():
    m, inputs, flow = fixture()
    with torch.no_grad():
        m.out.weight.fill_(0.05)
        a = output(m, inputs, flow)
        changed = dict(inputs, ray_direction=-inputs["ray_direction"])
        b = output(m, changed, flow)
        assert not torch.allclose(a[..., :3], b[..., :3], rtol=0, atol=1e-7)
        changed = dict(inputs, visual=inputs["visual"].clone())
        changed["visual"][:, 2] += torch.randn_like(changed["visual"][:, 2])
        c = output(m, changed, flow)
        assert not torch.allclose(a[..., :3], c[..., :3], rtol=0, atol=1e-7)


def test_missing_geometry_and_padding_bypass():
    m, inputs, flow = fixture()
    with torch.no_grad():
        m.out.weight.fill_(0.05)
        inputs["body_valid"][1] = False
        inputs["pose"][1] = float("nan")
        inputs["dynamic"][1] = float("nan")
        a = output(m, inputs, flow)
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a[1], flow["base_velocity"][1], rtol=0, atol=0)
        inputs["ray_origin"][:, -1] = float("nan")
        inputs["ray_direction"][:, -1] = float("nan")
        inputs["visual"][:, -1] = float("nan")
        b = output(m, inputs, flow)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        inputs["ray_valid"][:] = False
        torch.testing.assert_close(output(m, inputs, flow), flow["base_velocity"], rtol=0, atol=0)


def test_fk_relative_transform_and_static_reset():
    m, inputs, flow = fixture()
    p = inputs["pose"]
    r = relative_edges(p, torch.tensor([0]), torch.tensor([1]))
    torch.testing.assert_close(r[:, 0, -3:], p[:, 1, :3, 3])
    with torch.no_grad():
        m.action_to_node.fill_(0)
        m.body_tree[0].parent.fill_(0)
        m.reset_fresh_adapter()
        assert m.action_to_node.tolist() == [5, 1, 3]
        assert m.body_tree[0].parent.tolist() == [0, 1, 0, 3]
        assert torch.count_nonzero(m.out.weight) == 0


def test_save_reload_and_invalid_mapping():
    m, inputs, flow = fixture()
    with torch.no_grad():
        m.out.weight.fill_(0.05)
    clone = KinematicSpatialResidual(**spec())
    clone.load_state_dict(m.state_dict(), strict=True)
    torch.testing.assert_close(output(m, inputs, flow), output(clone, inputs, flow),
                               rtol=0, atol=0)
    bad = spec()
    bad["parents"] = [-1, 0, 2, 0, 3]
    with pytest.raises(ValueError):
        KinematicSpatialResidual(**bad)


def test_native_overlay_anchors():
    native = os.environ.get("R1PRO_NATIVE_SOURCE")
    if not native:
        pytest.skip("set R1PRO_NATIVE_SOURCE to pinned upstream checkout")
    out = render(Path(native))
    assert len(out) == 3
    src = out["gr00t/model/gr00t_n1d7/gr00t_n1d7.py"]
    assert src.count("self.kinematic_spatial.correct(") == 2
    assert src.count("spatial = self._prepare_kinematic_spatial(") == 2
    assert "actions = actions + dt * pred_velocity * vel_strength" in src
    assert "action_loss = F.mse_loss(pred_actions, velocity" in src
    assert "kinematic_spatial_config: dict | None = None" in out["gr00t/configs/model/gr00t_n1d7.py"]
