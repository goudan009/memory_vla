"""CPU checks of V0.2 loss math. Real R1Pro asset/controller parity is separate."""
from types import SimpleNamespace
import math
import torch
from benchmarks.b1k2026.whole_body_fk_loss import (
    WholeBodyFK, fk_position_loss, combine_loss, calibrated_weight,
)


def fixture():
    left, right = torch.eye(4), torch.eye(4)
    right[1, 3] = 2.
    geometry = SimpleNamespace(
        parents=[-1, 0, 1, 0, 3],
        link_indices={"left": 2, "right": 4},
        action_to_node=[-1, -1, -1, 1, 3] + [-1] * 18,
        joints=[(0, 1, 2, "revolute", left, [0., 0., 1.], (0, 1., 0.)),
                (0, 3, 4, "revolute", right, [0., 0., 1.], (1, 1., 0.))],
    )
    return WholeBodyFK(geometry, tcp_links=("left", "right"),
                       tcp_offsets=[[1., 0., 0.], [1., 0., 0.]],
                       dt=1., velocity_frame="body")


def test_fk_joint_and_base():
    fk = fixture()
    a = torch.zeros(1, 2, 23)
    a[..., 0] = 1.
    a[:, 0, 3] = math.pi / 2
    p = fk(a, torch.zeros(1, 61))
    expected = torch.tensor([[[[1., 1., 0.], [2., 2., 0.]],
                              [[3., 0., 0.], [3., 2., 0.]]]])
    torch.testing.assert_close(p, expected, atol=1e-6, rtol=0)


def test_body_twist_integration():
    a = torch.zeros(1, 1, 23)
    a[..., 0] = 1.
    a[..., 2] = math.pi / 2
    p = fixture()(a, torch.zeros(1, 61))
    r = 2 / math.pi
    torch.testing.assert_close(p[0, 0, 0], torch.tensor([r, r + 1., 0.]),
                               atol=1e-6, rtol=0)


def inputs():
    clean = torch.zeros(1, 3, 23)
    noisy = clean.clone()
    prediction = clean.clone().requires_grad_()
    return dict(fk=fixture(), prediction=prediction, noisy=noisy, clean=clean,
                tau_data=torch.tensor([.5]), action_mask=torch.ones_like(clean, dtype=torch.bool),
                raw_state=torch.zeros(1, 61), decode_physical=lambda a: a)


def test_identical_clean_zero_and_disabled_native_identity():
    args = inputs()
    loss = fk_position_loss(**args)
    assert loss.item() == 0.
    native = args["prediction"].square().mean()
    assert combine_loss(native, weight=0.) is native


def test_finite_gradient_mask_and_calibration():
    args = inputs()
    with torch.no_grad():
        args["prediction"][0, 0, 0] = .2
        args["prediction"][0, 1:, 0] = 1.
    args["action_mask"][0, 1, 0] = False
    # The invalid second step breaks the valid trajectory prefix.
    loss = fk_position_loss(**args)
    torch.testing.assert_close(loss, torch.tensor(.0025), atol=1e-6, rtol=0)
    p = args["prediction"]
    g, = torch.autograd.grad(loss, p, retain_graph=True)
    assert torch.isfinite(g).all() and g[0, 0, 0] != 0
    assert torch.count_nonzero(g[:, 1:]) == 0
    native = p.square().mean()
    w = calibrated_weight(native, loss, p, .075)
    assert math.isfinite(w) and w > 0.
