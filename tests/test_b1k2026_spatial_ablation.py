import pytest
import torch
from benchmarks.b1k2026.evaluation.spatial_ablation import residual_lambda, install
from benchmarks.b1k2026.kinematic_spatial_residual import KinematicSpatialResidual


def test_actual_te_wire_precision_is_preserved():
    import numpy as np
    from benchmarks.b1k2026.evaluation.spatial_ablation import _array
    # Native TE uses float64 weighted averaging after float32 decoded chunks.
    action=torch.tensor([1.0+1e-10,-.25+1e-11],dtype=torch.float64)
    actual=_array(action)
    assert actual.dtype==np.float64
    assert np.array_equal(actual,action.numpy())
    ids=torch.tensor([2**40+1],dtype=torch.int64)
    assert np.array_equal(_array(ids),ids.numpy())


def test_native_one_exact_zero_bypass_and_padding():
    torch.manual_seed(12)
    model=KinematicSpatialResidual(parents=[-1,0],node_attrs=torch.zeros(2,4),
        action_to_node=[0,1,-1],visual_dim=6,hidden_dim=8,dynamic_dim=2,width=8,heads=2,tree_layers=1).eval()
    torch.nn.init.normal_(model.out.weight)
    inputs=dict(visual=torch.randn(1,3,6),image_mask=torch.ones(1,3,dtype=torch.bool),
        attention_mask=torch.ones(1,3,dtype=torch.bool),pose=torch.eye(4).repeat(1,2,1,1),
        dynamic=torch.zeros(1,2,2),ray_origin=torch.randn(1,3,3),ray_direction=torch.randn(1,3,3),
        ray_valid=torch.ones(1,3,dtype=torch.bool),body_valid=torch.ones(1,dtype=torch.bool))
    with torch.no_grad():
        args=dict(hidden=torch.randn(1,4,8),noisy_action=torch.randn(1,4,5),
            base_velocity=torch.randn(1,4,5),flow_time=torch.tensor([.3]),prepared=model.prepare(**inputs))
        native=model.correct(**args)
        before={k:v.clone() for k,v in model.state_dict().items()}
        with residual_lambda(model,1):
            one=model.correct(**args)
        with residual_lambda(model,0):
            zero=model.correct(**args)
        assert torch.equal(native,one)
        assert zero is args['base_velocity']
        assert torch.equal(native[...,3:],zero[...,3:])
        assert not torch.equal(native[...,:3],zero[...,:3])
        assert 'correct' not in model.__dict__
        assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())


def test_lambda_cleanup_failure_and_invalid():
    class Adapter:
        training=False
        def correct(self,**kwargs):raise RuntimeError('native failure')
    a=Adapter();original=a.correct
    with pytest.raises(RuntimeError):
        with residual_lambda(a,0):a.correct(base_velocity=torch.ones(2))
    assert a.correct==original
    for v in (.5,True,-1,2):
        with pytest.raises(ValueError):
            with residual_lambda(a,v):pass
    with pytest.raises(ValueError):install(None,'/unused','x','not-registered')


def test_opt_in_command_default_unchanged():
    from benchmarks.b1k2026.evaluation.runner import policy_command
    spec=dict(argv=['python','-u','/native/scripts/b1k/serve_b1k.py'],cwd='/native',
        version='V_0_1',kinematic_runtime={'source_sha256':{}},session_isolation='connection-v1',
        language={},checkpoint_sha256='a'*64)
    original=policy_command(spec)
    assert '--residual-diagnostic' not in original
    spec.update(residual_diagnostic='lambda0',residual_diagnostic_output='/outputs/diagnostic')
    command=policy_command(spec)
    assert command[command.index('--residual-diagnostic')+1]=='lambda0'
    assert '--kinematic-runtime' in command


def test_capture_accepts_real_connection_identity_without_inventing_unit(tmp_path):
    import json
    import numpy as np
    from benchmarks.b1k2026.evaluation.spatial_diagnostics import save_capture
    trace={'attention':{'fused_weight':np.ones((1,1,1,1)),
        'image_mask':np.ones((1,1),dtype=bool),'context_max_abs_error':0},
        'flow':[{k:np.zeros((1,1,1)) for k in
            ('time','base_velocity','delta','corrected_velocity','effective_delta')}]}
    identity=dict(checkpoint_sha256='c'*64,connection_id='connection-real-test',
        decision_id='control-tick-0',observation_sha256='o'*64)
    path=tmp_path/'capture.npz'
    save_capture(path,trace,[[{'token_indices':[0]}]],identity=identity,node_names=['global'])
    with np.load(path,allow_pickle=False) as z:
        actual=json.loads(str(z['metadata_json']))['identity']
    assert actual==identity and 'unit_id' not in actual
