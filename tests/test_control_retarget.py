import numpy as np
from benchmarks.b1k2026.data.control_retarget import Chain,solve_step,pose_error
from benchmarks.b1k2026.kinematic_geometry_inputs import transform,axis_rotation

def test_bounded_position_orientation():
    def fk(q):return transform(axis_rotation([0,0,1],q[0]),[q[1],0,0])
    target=fk([.04,.03])
    q,m,r=solve_step(fk,target,np.zeros(2),np.array([-1.,-1.]),np.ones(2))
    assert m<1e-5 and r<1e-5
    q,m,r=solve_step(fk,fk([.6,.5]),np.zeros(2),np.array([-1.,-1.]),np.ones(2))
    assert np.max(np.abs(q))<=.100000001 and m>.3

def test_chain_known_transform(tmp_path):
    urdf=tmp_path/'robot.urdf'
    urdf.write_text('<robot name="test"><link name="base"/><link name="tip"/><joint name="q" type="revolute"><parent link="base"/><child link="tip"/><origin xyz="1 0 0"/><axis xyz="0 0 1"/><limit lower="-1" upper="1"/></joint></robot>')
    c=Chain(urdf,'base','tip',['q'])
    assert np.linalg.norm(pose_error(c.fk([.2]),transform(axis_rotation([0,0,1],.2),[1,0,0])))<1e-10

def test_approach_start_excludes_contact_and_short_tail():
    from benchmarks.b1k2026.data.control_retarget import select_approach_start
    def row(d,held=False,contact=False):
        return dict(physical_state=dict(truth=dict(held=held,grasp_unknown=False,on_bar=not held,open=True),
            grasp_frames={'right':{'position':[d,0,0]}},object_poses={'bag':{'position':[0,0,0]}},
            physical_contacts={'right':{'fingers':[{'known':True,'pairs':[['a','b']] if contact else []},{'known':True,'pairs':[]}]}}))
    rows=[row(.8),row(.29,contact=True),row(.28)]+[row(.1)]*30+[row(.01,held=True)]
    assert select_approach_start(rows,'right')==2

def test_initial_seed_numeric_projection_does_not_expand_bounds():
    from benchmarks.b1k2026.data.control_retarget import initial_ik_seed
    import numpy as np
    import pytest
    lo=np.array([-1.,-1.]);hi=np.array([1.,1.])
    seed,delta=initial_ik_seed([1.0000014,-.5],lo,hi)
    assert np.all(seed<=hi) and np.all(seed>=lo)
    assert 1e-6<delta<2e-6
    with pytest.raises(ValueError,match='beyond numeric'):
        initial_ik_seed([1.001,-.5],lo,hi)

def test_anchored_path_is_continuous_in_both_directions():
    from benchmarks.b1k2026.data.control_retarget import solve_anchored_path
    def fk(q):return transform(axis_rotation([0,0,1],q[0]),[q[1],0,0])
    target=[fk([i*.03,i*.02]) for i in range(5)]
    q,e=solve_anchored_path(fk,target,2,np.array([.06,.04]),np.array([-1.,-1.]),np.ones(2))
    assert np.max(e[:,0])<1e-5
    assert np.max(e[:,1])<.01
    assert np.max(np.abs(np.diff(q,axis=0)))<=.10

def test_pose_tradeoff_keeps_hard_joint_and_step_limits():
    from benchmarks.b1k2026.data.control_retarget import solve_step
    def fk(q):return transform(axis_rotation([0,0,1],q[0]),[q[0],0,0])
    target=transform(axis_rotation([0,0,1],.2),[.03,0,0])
    q,m,rad=solve_step(fk,target,np.zeros(1),np.array([-.04]),np.array([.04]))
    assert -.04<=q[0]<=.04
    assert np.isfinite(m+rad)

def test_resampling_preserves_original_poses():
    from benchmarks.b1k2026.data.control_retarget import resample_poses
    src=[transform(axis_rotation([0,0,1],i*.1),[i*.1,0,0]) for i in range(3)]
    dst=resample_poses(src,4)
    assert len(dst)==9
    assert np.allclose(dst[::4],src)
    assert np.allclose(dst[1][:3,3],[.025,0,0])
