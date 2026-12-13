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


def test_native_decoder_reference_not_cumulative():
    from benchmarks.b1k2026.r1pro_fk_action_decode import R1ProFKActionDecoder
    stats = {"new_embodiment": {"action": {"base": {"q01": [-1.]*3, "q99": [1.]*3}},
                                 "relative_action": {}}}
    for name, n in (("torso", 4), ("left_arm", 7), ("right_arm", 7)):
        stats["new_embodiment"]["relative_action"][name] = {
            "min": [[-.2]*n for _ in range(16)], "max": [[.2]*n for _ in range(16)]}
    decoder = R1ProFKActionDecoder(stats)
    raw = torch.zeros(1, 61)
    raw[:, 53:57] = .3
    raw[:, 3:10] = .5
    raw[:, 28:35] = -.5
    a = torch.full((1, 8, 23), .5, requires_grad=True)
    p = decoder(a, raw)
    torch.testing.assert_close(p[..., :3], torch.tensor([.375,.375,.5]).expand(1,8,3))
    torch.testing.assert_close(p[..., 3:7], torch.full((1,8,4), .4))
    torch.testing.assert_close(p[..., 7:14], torch.full((1,8,7), .6))
    torch.testing.assert_close(p[..., 15:22], torch.full((1,8,7), -.4))
    p.sum().backward()
    assert torch.isfinite(a.grad).all()
    assert a.grad[..., 14].abs().sum() == 0


def test_episode_boundary_masks_remaining_steps():
    args = inputs()
    with torch.no_grad():
        args["prediction"][:, 1:, 0] = 1.
    args["step_valid"] = torch.tensor([[True,False,False]])
    loss = fk_position_loss(**args)
    assert loss.item() == 0.
    loss.backward()
    assert torch.count_nonzero(args["prediction"].grad) == 0


def test_gripper_link_is_not_joint_command():
    fk = fixture()
    geometry = SimpleNamespace(
        parents=[-1,0,1,0,3], link_indices={"left":2,"right":4},
        action_to_node=[-1,-1,-1,1,3]+[-1]*9+[2]+[-1]*7+[4],
        joints=[(0,1,2,"revolute",torch.eye(4),[0.,0.,1.],(0,1.,0.)),
                (0,3,4,"revolute",torch.eye(4),[0.,0.,1.],(1,1.,0.))])
    real = WholeBodyFK(geometry,tcp_links=("left","right"),
                       tcp_offsets=[[0.,0.,-.06],[0.,0.,-.06]],dt=1/30,
                       velocity_frame="body")
    assert 14 not in real.needed_actions and 22 not in real.needed_actions


def test_pose_rotation_analytical_and_gradient():
    args = inputs()
    args["tau_data"] = torch.tensor([.5])
    with torch.no_grad():
        args["prediction"][0, 0, 3] = math.pi
    p, o = fk_position_loss(**args, return_orientation=True)
    # Left rotates 90 degrees, right unchanged. Mean over two arms,
    # three samples and tau^2 weighting: 2 * .5 / 3 * .25.
    torch.testing.assert_close(o, torch.tensor(1/12), atol=1e-6, rtol=0)
    torch.testing.assert_close(p, fk_position_loss(**args))
    g, = torch.autograd.grad(o, args["prediction"])
    assert torch.isfinite(g).all() and g[0,0,3].abs() > 0
    assert g[...,0:2].abs().sum() == 0
    assert g[...,14].abs().sum() == 0


def test_pose_zero_boundary_and_base_rotation():
    args = inputs()
    p, o = fk_position_loss(**args, return_orientation=True)
    assert p.item() == o.item() == 0
    with torch.no_grad():
        args["prediction"][0,1:,2] = 1.
    args["step_valid"] = torch.tensor([[True,False,False]])
    p, o = fk_position_loss(**args, return_orientation=True)
    assert p.item() == o.item() == 0
    (p+o).backward()
    assert torch.count_nonzero(args["prediction"].grad) == 0
    a = torch.zeros(1,1,23)
    a[...,2] = math.pi/2
    _, r = fixture()(a, torch.zeros(1,61), return_rotations=True)
    expected = torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    torch.testing.assert_close(r[0,0,0], expected, atol=1e-6, rtol=0)
