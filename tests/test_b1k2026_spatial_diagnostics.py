import numpy as np
import pytest
import torch
from benchmarks.b1k2026.kinematic_spatial_residual import KinematicSpatialResidual
from benchmarks.b1k2026.evaluation.spatial_diagnostics import capture_spatial,pixel_token_map,camera_attention

def model():
    torch.manual_seed(9)
    a=KinematicSpatialResidual(parents=[-1,0],node_attrs=torch.zeros(2,4),
        action_to_node=[0,1,-1],visual_dim=6,hidden_dim=8,dynamic_dim=2,width=8,heads=2,tree_layers=1).eval()
    torch.nn.init.normal_(a.out.weight)
    return a

def inputs():
    return dict(visual=torch.randn(2,5,6),image_mask=torch.tensor([[0,1,1,0,1],[0,1,1,0,1]],dtype=torch.bool),
        attention_mask=torch.ones(2,5,dtype=torch.bool),pose=torch.eye(4).repeat(2,2,1,1),
        dynamic=torch.zeros(2,2,2),ray_origin=torch.randn(2,5,3),ray_direction=torch.randn(2,5,3),
        ray_valid=torch.tensor([[0,1,0,0,1],[0,1,0,0,1]],dtype=torch.bool),body_valid=torch.tensor([True,False]))

def test_observer_preserves_output_and_padding():
    a=model();data=inputs()
    args=dict(hidden=torch.randn(2,4,8),noisy_action=torch.randn(2,4,5),
        base_velocity=torch.randn(2,4,5),flow_time=torch.tensor([.3,.3]))
    with torch.no_grad():
        base=a.correct(**args,prepared=a.prepare(**data))
        rng=torch.random.get_rng_state().clone()
        with capture_spatial(a) as trace:
            measured=a.correct(**args,prepared=a.prepare(**data))
        assert torch.equal(rng,torch.random.get_rng_state())
        assert torch.equal(base,measured)
        assert torch.equal(measured[...,3:],args["base_velocity"][...,3:])
        assert trace["attention"]["context_max_abs_error"]<=1e-3
        att=trace["attention"]["fused_weight"]
        assert np.all(att[0,...,[0,2,3]]==0)
        assert np.all(att[1]==0)
        assert np.all(trace["flow"][0]["delta"][1]==0)
        assert np.allclose(att[0].sum(axis=-1),1)
        assert "prepare" not in a.__dict__
        assert "correct" not in a.__dict__
        assert not a.q._forward_hooks

def test_projection_crop_and_roi():
    v=dict(name="head",original_hw=[4,6],augmented_hw=[4,4],rows=2,cols=2,
        token_indices=[1,2,4,5],valid=[True,False,True,True],
        original_from_augmented=[[1,0,1],[0,1,0],[0,0,1]],valid_domains=[])
    p=pixel_token_map(v)
    assert (p[:,0]==-1).all() and (p[:,-1]==-1).all()
    assert (p[:2,1:3]==1).all() and (p[:2,3:5]==-1).all()
    a=np.array([0,.6,0,0,.2,.2])
    heat,valid,s=camera_attention(a,v,target_mask=p==1)
    assert s["camera_mass"]==pytest.approx(1)
    assert s["target_mass"]==pytest.approx(.6)
    assert s["target_enrichment_within_camera"]==pytest.approx(1.8)
    assert not valid[0,4] and heat[0,4]==0
    _,_,s=camera_attention(a,v,target_mask=p==-1)
    assert s["target_visible"] is False and s["target_mass"] is None

def test_cleanup_after_failure():
    a=model()
    with pytest.raises(RuntimeError):
        with capture_spatial(a):
            raise RuntimeError("test")
    assert not a.q._forward_hooks and "prepare" not in a.__dict__
