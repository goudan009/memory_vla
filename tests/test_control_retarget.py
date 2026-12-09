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
